"""Train, threshold-tune, and evaluate the baseline model family.

Three-stage pipeline
--------------------
Stage 1  ``train_models``       — expensive; run once per dataset, results cached.
Stage 2  ``select_thresholds``  — cheap; re-run on every user interaction.
Stage 3  ``evaluate_models``    — cheap; re-run after each threshold selection.

``run_baseline_models`` is a backward-compatible wrapper that runs all three
stages in sequence with the original ``min_recall`` threshold method.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config.paths import MODEL_CACHE_DIR
from src.modeling.metrics import evaluate_binary_classification
from src.modeling.model_cache import (
    build_cache_signature,
    load_cached_model,
    save_cached_model,
)
from src.modeling.model_specs import ModelSpec, build_default_model_specs
from src.modeling.splits import prepare_split_data, prepare_split_frames, build_X_y
from src.modeling.thresholds import select_threshold

# A ModelStore is the output of train_models (Stage 1).
# Top-level keys:
#   "label_col"    : str
#   "features"     : list[str]
#   "cache_status" : dict[str, str]       model_name -> "hit" | "miss"
#   "splits"       : dict                 full split_data (X/y matrices)
#   "models"       : dict[str, dict]      per-model artifact + probabilities
#       model_name -> {
#           "model"        : fitted estimator,
#           "uses_filled"  : bool,
#           "train_proba"  : np.ndarray,
#           "val_proba"    : np.ndarray,
#           "test_proba"   : np.ndarray,
#           "cache_status" : str,
#       }
ModelStore = dict[str, object]


# ---------------------------------------------------------------------------
# Stage 1 — Train models (expensive, run once)
# ---------------------------------------------------------------------------


def train_models(
    *,
    df: pd.DataFrame | None = None,
    split_frames: dict[str, object] | None = None,
    features: list[str],
    label: str | list[str] | tuple[str, ...],
    delivery_labels: list[str],
    failed_labels: list[str],
    rate_labels: list[str],
    normalize_features: bool = True,
    random_state: int = 42,
    use_mild_weights: bool = False,
    model_specs: list[ModelSpec] | None = None,
    use_model_cache: bool = True,
    force_retrain: bool = False,
    model_cache_dir: str | Path = MODEL_CACHE_DIR,
    print_progress: bool = True,
) -> ModelStore:
    """
    Train (or load from cache) all models and compute val/test probabilities.

    This is the **expensive** Stage 1.  Call it once per dataset, then pass
    the returned ``ModelStore`` to ``select_thresholds`` and ``evaluate_models``
    as many times as needed without repeating the training cost.

    Parameters
    ----------
    df
        Full processed dataframe to split.  Required when ``split_frames`` is
        not provided.
    split_frames
        Pre-computed split frames from ``prepare_split_frames``.  Skips the
        costly split-and-impute step when provided.
    features
        Column names used as model input features.
    label
        Target column name (or one-element sequence).
    delivery_labels, failed_labels, rate_labels
        Column label groups used by the imputation step.
    normalize_features
        Apply train-fitted z-score normalization to imputed feature matrices.
    random_state
        Random seed passed to default model specs.
    use_mild_weights
        Pass ``scale_pos_weight = sqrt(n_neg / n_pos)`` to XGBoost.
    model_specs
        Override the default 5-model set.
    use_model_cache
        Load previously saved artifacts when the cache key matches.
    force_retrain
        Skip cache lookup and always re-fit every model.
    model_cache_dir
        Directory for persisted model artifacts.
    print_progress
        Print per-model training status and cache summary.

    Returns
    -------
    ModelStore
        Dict carrying fitted models, val/test probabilities, split data, and
        cache metadata.  Pass directly to ``select_thresholds``.
    """
    label_col = _resolve_label_col(label)

    if split_frames is not None:
        split_data = {
            **split_frames,
            **build_X_y(
                split_frames,
                features=features,
                label_col=label_col,
                normalize_features=normalize_features,
            ),
        }
    else:
        if df is None:
            raise ValueError(
                "Provide either `df` (full dataset) or pre-computed `split_frames` "
                "from `prepare_split_frames`."
            )
        split_data = prepare_split_data(
            df=df,
            features=features,
            label_col=label_col,
            delivery_labels=delivery_labels,
            failed_labels=failed_labels,
            rate_labels=rate_labels,
            normalize_features=normalize_features,
        )

    y_train = split_data["y_train"]
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight_mild = float(np.sqrt(n_neg / n_pos)) if n_pos > 0 else 1.0
    spw = scale_pos_weight_mild if use_mild_weights else 1.0

    if model_specs is None:
        model_specs = build_default_model_specs(
            random_state=random_state,
            xgb_scale_pos_weight=spw,
            use_mild_weights=use_mild_weights,
        )

    cache_root = Path(model_cache_dir)
    models_out: dict[str, dict] = {}
    cache_status: dict[str, str] = {}

    for model_name, model, uses_filled in model_specs:
        model_data = _train_single_model(
            model_name=model_name,
            model=model,
            uses_filled=uses_filled,
            split_data=split_data,
            features=features,
            label_col=label_col,
            use_model_cache=use_model_cache,
            force_retrain=force_retrain,
            cache_root=cache_root,
            print_progress=print_progress,
        )
        models_out[model_name] = model_data
        cache_status[model_name] = model_data["cache_status"]

    if print_progress:
        print("\nModel cache status:")
        print(pd.Series(cache_status))

    return {
        "label_col": label_col,
        "features": features,
        "cache_status": cache_status,
        "splits": split_data,
        "models": models_out,
    }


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
    """
    Select the optimal threshold / K for each model using the given method.

    This is the **cheap** Stage 2.  Re-run it instantly whenever the user
    changes parameters — no retraining.

    Parameters
    ----------
    model_store
        Output of ``train_models``.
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
# Stage 3 helpers
# ---------------------------------------------------------------------------


def _predict_top_k(proba: np.ndarray, k: int) -> np.ndarray:
    """Flag the top-K stops by predicted probability (1 = flagged, 0 = not)."""
    sorted_idx = np.argsort(proba)[::-1]
    pred = np.zeros(len(proba), dtype=int)
    pred[sorted_idx[:k]] = 1
    return pred


def _predict_top_k_rate(proba: np.ndarray, k_rate: float) -> np.ndarray:
    """Flag the top-K stops where K = max(1, round(k_rate * N)).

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
    """
    Evaluate each model on train/validation/test using its selected threshold,
    and choose the best model using **validation-set** metrics.

    This is the **cheap** Stage 3.  It uses only cached probabilities — no
    model inference, no data loading.

    Parameters
    ----------
    model_store
        Output of ``train_models``.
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


# ---------------------------------------------------------------------------
# Backward-compatible wrapper
# ---------------------------------------------------------------------------


def run_baseline_models(
    *,
    df: pd.DataFrame | None = None,
    split_frames: dict[str, object] | None = None,
    features: list[str],
    label: str | list[str] | tuple[str, ...],
    selection_criterion: str = "pr_auc",
    min_recall_failure: float = 0.01,
    cost_fn: float | None = None,
    cost_fp: float | None = None,
    cost_tp: float = 0.0,
    use_mild_weights: bool = False,
    random_state: int = 42,
    delivery_labels: list[str],
    failed_labels: list[str],
    rate_labels: list[str],
    normalize_features: bool = True,
    model_specs: list[ModelSpec] | None = None,
    print_progress_train: bool = True,
    print_progress_thresh: bool = False,
    print_progress_eval: bool = False,
    use_model_cache: bool = True,
    force_retrain: bool = False,
    model_cache_dir: str | Path = MODEL_CACHE_DIR,
) -> dict[str, object]:
    """
    One-shot wrapper: runs all three stages in sequence.

    The threshold tuning method is derived from ``selection_criterion``:

    - ``"pr_auc"``             → ``precision_at_k`` threshold tuning.
      kwarg: ``min_recall_failure`` — recall floor.
    - ``"intervention_cost"``  → cost-sweep threshold tuning (sweeps every
      possible K on validation data, picks the one minimising
      ``FP*cost_fp + FN*cost_fn``).
      kwargs: ``cost_fn``, ``cost_fp`` — both required.

    For interactive or frontend use-cases, call the three stages separately:
    ``train_models`` → ``select_thresholds`` → ``evaluate_models``.
    """
    if selection_criterion not in ("pr_auc", "intervention_cost"):
        raise ValueError(
            f"Unknown selection_criterion {selection_criterion!r}. "
            "Choose from: 'pr_auc', 'intervention_cost'."
        )
    if selection_criterion == "intervention_cost":
        if cost_fn is None or cost_fp is None:
            raise ValueError(
                "Provide both `cost_fn` and `cost_fp` when using "
                "selection_criterion='intervention_cost'."
            )

    # Threshold method is fully determined by the selection criterion.
    threshold_method = (
        "intervention_cost" if selection_criterion == "intervention_cost"
        else "precision_at_k"
    )
    thresh_kwargs: dict[str, object] = (
        {"cost_fn": cost_fn, "cost_fp": cost_fp, "cost_tp": cost_tp}
        if selection_criterion == "intervention_cost"
        else {"min_recall_failure": min_recall_failure}
    )

    model_store = train_models(
        df=df,
        split_frames=split_frames,
        features=features,
        label=label,
        delivery_labels=delivery_labels,
        failed_labels=failed_labels,
        rate_labels=rate_labels,
        normalize_features=normalize_features,
        random_state=random_state,
        use_mild_weights=use_mild_weights,
        model_specs=model_specs,
        use_model_cache=use_model_cache,
        force_retrain=force_retrain,
        model_cache_dir=model_cache_dir,
        print_progress=print_progress_train,
    )

    threshold_results = select_thresholds(
        model_store,
        method=threshold_method,
        print_progress=print_progress_thresh,
        **thresh_kwargs,
    )

    results = evaluate_models(
        model_store,
        threshold_results,
        selection_criterion=selection_criterion,
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        cost_tp=cost_tp,
        print_progress=print_progress_eval,
    )

    # Merge extra keys expected by existing callers.
    return {
        **results,
        "models": {
            name: model_store["models"][name]["model"] for name in model_store["models"]
        },
        "best_thresholds": {
            name: t_data["k_rate"] if t_data.get("k_rate") is not None else t_data["threshold"]
            for name, t_data in threshold_results.items()
        },
        "cache_status": model_store["cache_status"],
        "splits": model_store["splits"],
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _train_single_model(
    *,
    model_name: str,
    model: object,
    uses_filled: bool,
    split_data: dict[str, object],
    features: list[str],
    label_col: str,
    use_model_cache: bool,
    force_retrain: bool,
    cache_root: Path,
    print_progress: bool,
) -> dict[str, object]:
    """
    Fit one model (or load from cache) and compute train/val/test probabilities.

    Returns a dict with keys: model, uses_filled, train_proba, val_proba,
    test_proba, cache_status.
    """
    X_train, y_train = _select_inputs_for_model(split_data, uses_filled, stage="train")
    X_val, _y_val = _select_inputs_for_model(split_data, uses_filled, stage="val")
    X_test, _y_test = _select_inputs_for_model(split_data, uses_filled, stage="test")

    signature = build_cache_signature(
        model=model,
        model_name=model_name,
        X_train=X_train,
        y_train=y_train,
        features=features,
        label_col=label_col,
        uses_filled=uses_filled,
    )

    cache_hit = False
    if use_model_cache and not force_retrain:
        loaded = load_cached_model(
            model=model,
            model_name=model_name,
            cache_root=cache_root,
            signature=signature,
        )
        if loaded is not None:
            model = loaded
            cache_hit = True
            if print_progress:
                print(f"[{model_name}] cache hit: loaded fitted model artifact.")

    if not cache_hit:
        if print_progress:
            print(f"[{model_name}] cache miss: fitting model...", flush=True)
        # Pass val data when the model accepts it (e.g. TabularNNClassifier
        # uses it for early stopping).  Fall back silently for models that
        # don't support the kwargs.
        try:
            model.fit(X_train, y_train, X_val=X_val, y_val=_y_val)
        except (TypeError, ValueError):
            model.fit(X_train, y_train)
        if use_model_cache:
            save_cached_model(
                model=model,
                model_name=model_name,
                cache_root=cache_root,
                signature=signature,
            )
        if print_progress:
            print(f"[{model_name}] done. Model artifact saved.", flush=True)

    train_proba: np.ndarray = model.predict_proba(X_train)[:, 1]
    val_proba: np.ndarray = model.predict_proba(X_val)[:, 1]
    test_proba: np.ndarray = model.predict_proba(X_test)[:, 1]

    return {
        "model": model,
        "uses_filled": uses_filled,
        "train_proba": train_proba,
        "val_proba": val_proba,
        "test_proba": test_proba,
        "cache_status": "hit" if cache_hit else "miss",
    }


def _select_inputs_for_model(
    split_data: dict[str, object],
    uses_filled: bool,
    *,
    stage: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Select model inputs for train/val/test from prepared split data.

    Returns `(X, y)` for the requested stage, using filled features when requested.
    """
    if stage == "train":
        X = split_data["X_train_f"] if uses_filled else split_data["X_train"]
        y = split_data["y_train"]
    elif stage == "val":
        X = split_data["X_val_f"] if uses_filled else split_data["X_val"]
        y = split_data["y_val"]
    elif stage == "test":
        X = split_data["X_test_f"] if uses_filled else split_data["X_test"]
        y = split_data["y_test"]
    else:
        raise ValueError("stage must be one of: train, val, test")
    return X, y


def _resolve_label_col(label: str | list[str] | tuple[str, ...]) -> str:
    """Normalize label input and return a single target column name."""
    if isinstance(label, str):
        return label
    if isinstance(label, (list, tuple)) and len(label) == 1:
        return label[0]
    raise ValueError("Set `label` to the target column name or a one-element sequence.")


# ---------------------------------------------------------------------------
# Usage example
# ---------------------------------------------------------------------------
#
# ── Stage 1: train once (expensive, results cached to disk) ──────────────
#
#   model_store = train_models(
#       df=df,
#       features=my_features,
#       label="ifFailed_dlvry",
#       delivery_labels=delivery_labels,
#       failed_labels=failed_labels,
#       rate_labels=rate_labels,
#   )
#
# ── Stage 2: select threshold — re-run instantly on every user interaction ─
#
#   # Option A: minimum recall constraint (dispatcher wants to catch ≥40% of failures)
#   thresholds = select_thresholds(
#       model_store, method="min_recall", min_recall_failure=0.40
#   )
#
#   # Option B: select model by lowest intervention cost
#   thresholds = select_thresholds(
#       model_store, method="min_recall", min_recall_failure=0.40
#   )
#   results = evaluate_models(
#       model_store, thresholds,
#       selection_criterion="intervention_cost", cost_fn=80.0, cost_fp=5.0
#   )
#
#   # Option C: "how many stops do I need to flag to catch ≥40% of failures?"
#   thresholds = select_thresholds(
#       model_store, method="precision_at_k", min_recall_failure=0.40
#   )
#   # thresholds[model_name]["k"]       → absolute count on validation set
#   # thresholds[model_name]["k_rate"]  → fraction of batch to flag (use this in deployment)
#   # In deployment: K = max(1, round(k_rate * N_today))
#
# ── Stage 3: evaluate on test & recommend best model (cheap) ─────────────
#
#   results = evaluate_models(model_store, thresholds)
#
#   print(results["best_model"])        # e.g. "CatBoost"
#   print(results["best_threshold"])    # float, or None if precision_at_k was used
#   print(results["best_k_rate"])       # float flag-rate, or None if prob method was used
#   print(results["test_summary"])      # DataFrame with all model metrics
#
# ── One-shot call — threshold method is now configurable ─────────────────
#
#   # Default (min_recall):
#   results = run_baseline_models(df=df, features=..., label=..., ...)
#
#   # Cost-based model selection:
#   results = run_baseline_models(
#       ..., selection_criterion="intervention_cost", cost_fn=80.0, cost_fp=5.0
#   )
#
#   # Precision@K (minimum stops to flag for ≥40% recall):
#   results = run_baseline_models(
#       ..., threshold_method="precision_at_k", min_recall_failure=0.40
#   )
