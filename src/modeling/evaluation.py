"""Threshold selection and metric evaluation — Stages 2 & 3 of the modeling pipeline.

This module is **deliberately decoupled** from the training-time estimator
stack (catboost, xgboost, lightgbm).  It only depends on numpy, pandas,
sklearn metrics, and the threshold helpers — so it can be imported from
inference-only environments (e.g. an Azure AutoML scoring env) without
pulling in the local training dependencies.

Three-stage modeling pipeline at a glance
-----------------------------------------
Stage 1  ``train_models``       (in ``model_pipeline``) — expensive; run once per dataset.
Stage 2  ``select_thresholds``  (here)                  — cheap; re-run on every user interaction.
Stage 3  ``evaluate_models``    (here)                  — cheap; re-run after each threshold selection.

A ``ModelStore`` is the dict produced by Stage 1 and consumed by Stages 2 & 3.
Top-level keys:

- ``"label_col"``    : str
- ``"features"``     : list[str]
- ``"cache_status"`` : dict[str, str]   model_name -> "hit" | "miss" | "loaded"
- ``"splits"``       : dict             full split_data (X/y matrices)
- ``"models"``       : dict[str, dict]  per-model artifact + cached probabilities
    model_name -> {
        ``"model"``        : fitted estimator,
        ``"uses_filled"``  : bool,
        ``"train_proba"``  : np.ndarray,
        ``"val_proba"``    : np.ndarray,
        ``"test_proba"``   : np.ndarray,
        ``"cache_status"`` : str,
    }
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.modeling.metrics import evaluate_binary_classification
from src.modeling.thresholds import select_threshold

# Shared type alias kept in sync with model_pipeline.ModelStore.
ModelStore = dict[str, object]


# ---------------------------------------------------------------------------
# Stage 2 — Select thresholds (cheap, re-run on every user interaction)
# ---------------------------------------------------------------------------


def select_thresholds(
    model_store: ModelStore,
    *,
    method: str = "min_recall",
    print_progress: bool = False,
    **kwargs,
) -> dict[str, dict]:
    """Select the optimal threshold / K for each model using the given method.

    This is the **cheap** Stage 2.  Re-run it instantly whenever the user
    changes parameters — no retraining.

    Parameters
    ----------
    model_store
        Output of ``train_models`` (or any dict matching the ``ModelStore``
        contract — e.g. the AutoML evaluator builds one from downloaded pkls).
    method
        Threshold selection strategy (all evaluated on **validation** data):

        - ``"min_recall"``          — maximise precision subject to a recall
          floor.  kwarg: ``min_recall_failure`` (float, default 0.15).
          Stores a float ``threshold``; downstream uses ``proba >= t``.
        - ``"precision_at_k"``      — minimum stops to flag to reach a recall
          floor.  kwarg: ``min_recall_failure`` (float, default 0.15).
          Stores a float ``k_rate``; downstream uses top-K selection.
        - ``"intervention_cost"``   — sweep every K on the validation set,
          pick the K that minimises ``FP*cost_fp + FN*cost_fn``.
          kwargs: ``cost_fn`` (float), ``cost_fp`` (float).
          Stores a float ``k_rate``; downstream uses top-K selection.
    print_progress
        Print the selected threshold/K per model.
    **kwargs
        Passed through to the chosen threshold method.

    Returns
    -------
    dict[str, dict]
        Per-model result with keys:

        - ``threshold``  : float probability cut-off, or ``None`` for K-based
          methods.
        - ``k_rate``     : float fraction of stops to flag, or ``None`` for
          probability-based methods.  Use in deployment as
          ``max(1, round(k_rate * N_today))``.
        - ``method``     : str — the method used.
        - ``val_pred``, ``val_proba``.
    """
    _K_METHODS = {"precision_at_k", "intervention_cost"}
    y_val = np.asarray(model_store["splits"]["y_val"])
    results: dict[str, dict] = {}

    for model_name, model_data in model_store["models"].items():
        val_proba = model_data["val_proba"]
        threshold_or_k, val_pred = select_threshold(y_val, val_proba, method, **kwargs)

        if method in _K_METHODS:
            k_rate: float | None = float(threshold_or_k)
            threshold: float | None = None
        else:
            k_rate = None
            threshold = float(threshold_or_k)

        if print_progress:
            val_metrics_tmp = evaluate_binary_classification(
                f"{model_name} (val, {method})", y_val, val_pred, val_proba,
                verbose=False,
            )
            prec = val_metrics_tmp["precision_1"]
            rec = val_metrics_tmp["recall_1"]
            if k_rate is not None:
                k_abs = max(1, round(k_rate * len(val_proba)))
                print(
                    f"[{model_name}] k={k_abs} stops ({k_rate:.2%} of batch)  "
                    f"precision={prec:.4f}  recall={rec:.4f}"
                )
            else:
                print(
                    f"[{model_name}] threshold={threshold:.4f}  "
                    f"precision={prec:.4f}  recall={rec:.4f}"
                )

        results[model_name] = {
            "threshold": threshold,
            "k_rate": k_rate,
            "method": method,
            "val_pred": val_pred,
            "val_proba": val_proba,
        }

    return results


# ---------------------------------------------------------------------------
# Stage 3 helpers — top-K prediction utilities
# ---------------------------------------------------------------------------


def _predict_top_k(proba: np.ndarray, k: int) -> np.ndarray:
    """Flag the top-K stops by predicted probability (1 = flagged, 0 = not)."""
    sorted_idx = np.argsort(proba)[::-1]
    pred = np.zeros(len(proba), dtype=int)
    pred[sorted_idx[:k]] = 1
    return pred


def _predict_top_k_rate(proba: np.ndarray, k_rate: float) -> np.ndarray:
    """Flag the top-K stops where K = ``max(1, round(k_rate * N))``.

    Using a rate instead of an absolute count makes the decision rule
    robust to batches of different sizes (e.g. lighter days vs. peak days).
    """
    k = max(1, round(k_rate * len(proba)))
    return _predict_top_k(proba, k)


# ---------------------------------------------------------------------------
# Stage 3 — Evaluate on test (cheap, re-run after each threshold selection)
# ---------------------------------------------------------------------------


def evaluate_models(
    model_store: ModelStore,
    threshold_results: dict[str, dict],
    *,
    selection_criterion: str = "pr_auc",
    cost_fn: float | None = None,
    cost_fp: float | None = None,
    cost_tp: float = 0.0,
    print_progress: bool = True,
) -> dict[str, object]:
    """Evaluate every model on train/validation/test using its selected threshold,
    then choose the best model using **validation-set** metrics.

    This is the **cheap** Stage 3.  It uses only the cached probabilities
    stored in ``model_store["models"][name]`` — no model inference, no data
    loading.  Because of that, this function is also reusable from
    inference-only environments that hold pre-scored probabilities (the
    AutoML evaluator under ``src.automl_jobs.evaluate_aml`` does exactly that).

    Parameters
    ----------
    model_store
        Output of ``train_models`` (or any dict matching the ``ModelStore``
        contract).
    threshold_results
        Output of ``select_thresholds``.
    selection_criterion
        How to pick the best model (always using **validation** data):

        - ``"pr_auc"`` (default) — highest validation PR-AUC.  This is
          threshold-agnostic and does not need cost parameters.
        - ``"intervention_cost"`` — lowest validation intervention cost
          (``FP*cost_fp + FN*cost_fn - TP*cost_tp``).  Requires *cost_fn* and *cost_fp*.
    cost_fn
        Cost of a missed failure (false negative).  Required when
        ``selection_criterion="intervention_cost"``.
    cost_fp
        Cost of a false alarm (false positive).  Required when
        ``selection_criterion="intervention_cost"``.
    print_progress
        Print per-model test metrics and the best-model recommendation.

    Returns
    -------
    dict with keys:

    - ``best_model``         : name of the recommended model (selected on
      **validation** data — test data is never used for selection).
    - ``selection_criterion`` : ``"pr_auc"`` or ``"intervention_cost"``.
    - ``val_cost_by_model``  : dict ``model_name -> cost`` when criterion is
      ``intervention_cost``; otherwise ``None``.
    - ``best_threshold``     : float threshold for the best model, or ``None``
      if ``"precision_at_k"`` was used.
    - ``best_k_rate``        : float fraction of stops to flag for the best model,
      or ``None`` if a probability-based method was used.
    - ``train_summary`` / ``val_summary`` / ``test_summary`` /
      ``train_metrics`` / ``val_metrics`` / ``test_metrics`` /
      ``outputs`` / ``label_col``.
    """
    if selection_criterion not in ("pr_auc", "intervention_cost"):
        raise ValueError(
            f"Unknown selection_criterion {selection_criterion!r}. "
            "Choose from: 'pr_auc', 'intervention_cost'."
        )
    if selection_criterion == "intervention_cost":
        if cost_fn is None or cost_fp is None:
            raise ValueError(
                "Both cost_fn and cost_fp are required when "
                "selection_criterion='intervention_cost'."
            )

    y_train = np.asarray(model_store["splits"]["y_train"])
    y_val = np.asarray(model_store["splits"]["y_val"])
    y_test = np.asarray(model_store["splits"]["y_test"])

    # Pass costs through to evaluate_binary_classification so the metric dicts
    # include intervention_cost when the user provides cost parameters.
    cost_kwargs: dict[str, float] = {}
    if cost_fn is not None and cost_fp is not None:
        cost_kwargs = {"cost_fn": cost_fn, "cost_fp": cost_fp, "cost_tp": cost_tp}

    if print_progress:
        print("\n--- Test evaluation (using selected thresholds) ---")

    train_metrics: dict[str, dict] = {}
    val_metrics: dict[str, dict] = {}
    test_metrics: dict[str, dict] = {}
    outputs: dict[str, dict] = {}

    for model_name, t_data in threshold_results.items():
        threshold = t_data["threshold"]   # float or None
        k_rate = t_data.get("k_rate")     # float or None
        train_proba = model_store["models"][model_name]["train_proba"]
        val_proba = t_data["val_proba"]
        val_pred = t_data["val_pred"]
        test_proba = model_store["models"][model_name]["test_proba"]

        if k_rate is not None:
            train_pred = _predict_top_k_rate(train_proba, k_rate)
            # Scale K to the test-set size so the flag rate stays consistent.
            test_pred = _predict_top_k_rate(test_proba, k_rate)
        else:
            train_pred = (train_proba >= threshold).astype(int)
            test_pred = (test_proba >= threshold).astype(int)

        train_name = f"{model_name} (train)"
        train_metrics[train_name] = evaluate_binary_classification(
            train_name, y_train, train_pred, train_proba, verbose=False,
            **cost_kwargs,
        )

        val_name = f"{model_name} (val)"
        val_metrics[val_name] = evaluate_binary_classification(
            val_name, y_val, val_pred, val_proba, verbose=False,
            **cost_kwargs,
        )

        test_name = f"{model_name} (test)"
        test_metrics[test_name] = evaluate_binary_classification(
            test_name, y_test, test_pred, test_proba, verbose=print_progress,
            **cost_kwargs,
        )

        outputs[model_name] = {
            "threshold": threshold,
            "k_rate": k_rate,
            "train_proba": train_proba,
            "train_pred": train_pred,
            "val_proba": val_proba,
            "val_pred": val_pred,
            "test_proba": test_proba,
            "test_pred": test_pred,
        }

    train_summary = pd.DataFrame(train_metrics).T
    val_summary = pd.DataFrame(val_metrics).T
    test_summary = pd.DataFrame(test_metrics).T

    # ---- Model selection — ALWAYS on validation data ----
    val_cost_by_model: dict[str, float] | None = None

    if selection_criterion == "intervention_cost":
        val_cost_by_model = {
            model_name: val_metrics[f"{model_name} (val)"]["intervention_cost"]
            for model_name in threshold_results
        }
        best_model = min(
            val_cost_by_model,
            key=lambda n: (val_cost_by_model[n], n),
        )
    else:
        # pr_auc — select by highest validation PR-AUC
        best_model = max(
            threshold_results,
            key=lambda n: val_metrics[f"{n} (val)"].get("pr_auc", 0),
        )

    best_threshold = threshold_results[best_model]["threshold"]
    best_k_rate = threshold_results[best_model].get("k_rate")

    if print_progress:
        cols = ["precision_1", "recall_1", "f1_1", "pr_auc"]
        if "intervention_cost" in next(iter(val_metrics.values())):
            cols = cols + ["intervention_cost"]
        print("\nTraining summary:")
        print(train_summary[cols].to_string())
        print("\nValidation summary:")
        print(val_summary[cols].to_string())
        print("\nTest summary:")
        print(test_summary[cols].to_string())
        if selection_criterion == "intervention_cost" and val_cost_by_model is not None:
            print(
                f"\nBest model (by min validation intervention cost): {best_model}  "
                f"(cost={val_cost_by_model[best_model]:.4f})"
            )
        elif best_k_rate is not None:
            print(
                f"\nBest model (by validation PR-AUC): {best_model}  "
                f"(flag top {best_k_rate:.2%} of stops)"
            )
        else:
            print(
                f"\nBest model (by validation PR-AUC): {best_model}  "
                f"(threshold={best_threshold:.4f})"
            )

    return {
        "label_col": model_store["label_col"],
        "best_model": best_model,
        "selection_criterion": selection_criterion,
        "val_cost_by_model": val_cost_by_model,
        "best_threshold": best_threshold,
        "best_k_rate": best_k_rate,
        "outputs": outputs,
        "train_summary": train_summary,
        "val_summary": val_summary,
        "test_summary": test_summary,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
