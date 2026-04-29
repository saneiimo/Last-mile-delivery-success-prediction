"""Evaluate AutoML-trained models in the same shape as ``evaluate_models``.

This module mirrors the Stage 3 evaluation in
``src.modeling.model_pipeline.evaluate_models`` but sources its fitted
estimators from ``AML_outputs/`` (downloaded by
``inspect_automl_results.py``) instead of training them locally.

Each ``AML_outputs/model_<rank>/`` folder contains exactly three files
shipped by Azure AutoML — a ``.pkl`` (fitted sklearn pipeline with an
embedded ``DataTransformer`` featurization step), a ``.py`` inference
script (ignored), and a ``.yml`` dependency spec (ignored).  The pipeline
accepts the *raw* dataframe; we only have to drop
``AMLJobConfig.cols_to_drop`` and the target column before calling
``predict`` / ``predict_proba``.

Public entry point: :func:`evaluate_aml_models`.
"""

from __future__ import annotations

import pickle
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.automl_jobs.config import AMLJobConfig

# Import Stages 2 & 3 directly from ``evaluation`` (not via ``model_pipeline``)
# so this module stays free of the local training stack — catboost / xgboost
# / lightgbm are NOT pulled in.  That means the AutoML inference env only
# needs the AutoML pkl's own deps to run end-to-end.
from src.modeling.evaluation import evaluate_models, select_thresholds


# Folders downloaded from AutoML are named "model_1", "model_2", ...; rank 1
# is the best model by primary metric.
_MODEL_DIR_PATTERN = re.compile(r"^model_(\d+)$")


# ---------------------------------------------------------------------------
# Discovery + loading
# ---------------------------------------------------------------------------


def _discover_model_dirs(aml_outputs_dir: Path) -> list[tuple[int, Path]]:
    """Find every ``model_<rank>/`` folder under ``aml_outputs_dir``.

    Returns a list of ``(rank, folder)`` tuples sorted by rank ascending so
    rank 1 (best) is processed first.  No model count is hardcoded — the
    caller works with whatever AutoML downloaded.
    """
    if not aml_outputs_dir.exists():
        raise FileNotFoundError(
            f"AML outputs directory not found: {aml_outputs_dir}. "
            "Run src.automl_jobs.inspect_automl_results first."
        )

    found: list[tuple[int, Path]] = []
    for child in aml_outputs_dir.iterdir():
        if not child.is_dir():
            continue
        match = _MODEL_DIR_PATTERN.match(child.name)
        if match:
            found.append((int(match.group(1)), child))

    if not found:
        raise FileNotFoundError(
            f"No model_<rank> folders found under {aml_outputs_dir}."
        )

    found.sort(key=lambda item: item[0])
    return found


def _find_pkl(model_dir: Path) -> Path:
    """Locate the single ``model.pkl`` shipped inside a downloaded run.

    AutoML nests artifacts under ``named-outputs/.../model.pkl``, so we
    search recursively rather than assuming a fixed depth.
    """
    candidates = list(model_dir.rglob("*.pkl"))
    if not candidates:
        raise FileNotFoundError(f"No .pkl file found in {model_dir}.")
    if len(candidates) > 1:
        # Prefer the conventional name when more than one is present.
        named = [p for p in candidates if p.name == "model.pkl"]
        if named:
            return named[0]
    return candidates[0]


def _load_pickle(pkl_path: Path) -> Any:
    """Load a fitted AutoML pipeline, suppressing benign XGBoost version warnings.

    The loaded object is an sklearn ``Pipeline`` whose terminal step is an
    AutoML estimator (e.g. ``PreFittedSoftVotingClassifier``).  Loading
    requires the same azureml-* packages used during training (see the
    ``conda.yaml`` shipped alongside the pkl).
    """
    with warnings.catch_warnings():
        # XGBoost prints a UserWarning when a model trained with one minor
        # version is loaded under another — harmless for inference.
        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*XGBoost.*")
        with open(pkl_path, "rb") as f:
            return pickle.load(f)


def _final_estimator_name(pipeline: Any) -> str:
    """Return a short, human-readable name for the pipeline's terminal estimator.

    AutoML pipelines end with something like ``PreFittedSoftVotingClassifier``
    or a single-model classifier; using the class name keeps the result
    label informative without exposing internal Azure run IDs.
    """
    try:
        steps = getattr(pipeline, "steps", None)
        if steps:
            return type(steps[-1][1]).__name__
    except Exception:  # pragma: no cover — defensive only
        pass
    return type(pipeline).__name__


# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------


def _prepare_X_y(
    df: pd.DataFrame, config: AMLJobConfig
) -> tuple[pd.DataFrame, np.ndarray]:
    """Split a raw split dataframe into model input ``X`` and label vector ``y``.

    Drops ``config.cols_to_drop`` and ``config.target_column`` to match what
    AutoML saw at training time (see ``helpers.build_mltable_folder_from_parquet``).
    """
    if config.target_column not in df.columns:
        raise KeyError(
            f"Target column '{config.target_column}' missing from dataframe."
        )

    y = df[config.target_column].to_numpy()
    drop_cols = list(config.cols_to_drop) + [config.target_column]
    X = df.drop(columns=drop_cols, errors="ignore")
    return X, y


def _resolve_split_frames(
    config: AMLJobConfig,
    *,
    train_df: pd.DataFrame | None,
    valid_df: pd.DataFrame | None,
    test_df: pd.DataFrame | None,
) -> dict[str, pd.DataFrame]:
    """Return a ``{split: dataframe}`` mapping, preferring user-supplied frames.

    Each split independently falls back to reading the parquet declared in
    ``config.parquet_path_by_split()`` when its dataframe argument is None,
    so callers can override any subset (e.g. pass a custom test slice while
    letting train/valid load from disk).
    """
    supplied: dict[str, pd.DataFrame | None] = {
        "train": train_df,
        "valid": valid_df,
        "test": test_df,
    }
    paths = config.parquet_path_by_split()

    frames: dict[str, pd.DataFrame] = {}
    for split, df in supplied.items():
        if df is not None:
            frames[split] = df
            continue
        path = paths[split]
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {split} parquet at {path}. "
                f"Either materialize it or pass {split}_df explicitly."
            )
        frames[split] = pd.read_parquet(path)
    return frames


# ---------------------------------------------------------------------------
# Build a ModelStore-shaped dict so we can reuse the existing Stage-2/3 logic
# ---------------------------------------------------------------------------


def _build_model_store(
    *,
    config: AMLJobConfig,
    train_df: pd.DataFrame | None,
    valid_df: pd.DataFrame | None,
    test_df: pd.DataFrame | None,
    print_progress: bool,
) -> dict[str, object]:
    """Load every AutoML model, score the splits, and return a ``ModelStore``.

    The returned dict matches the structure consumed by
    ``select_thresholds`` and ``evaluate_models``:

    - ``label_col``: target column name
    - ``features``: feature column names (post drop)
    - ``cache_status``: per-model "loaded" marker (kept for API parity)
    - ``splits``: dict with ``X_train``/``y_train``/... for each split
    - ``models``: per-model dict carrying ``model``, ``train_proba``,
      ``val_proba``, ``test_proba``, ``cache_status``, ``uses_filled``
    """
    # ---- Load splits + drop AutoML-excluded columns ----
    frames = _resolve_split_frames(
        config, train_df=train_df, valid_df=valid_df, test_df=test_df
    )
    X_train, y_train = _prepare_X_y(frames["train"], config)
    X_val, y_val = _prepare_X_y(frames["valid"], config)
    X_test, y_test = _prepare_X_y(frames["test"], config)

    splits: dict[str, object] = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        # Filled variants are unused by AutoML pipelines (they featurize
        # internally) but we mirror the keys so uses_filled=False is a no-op.
        "X_train_f": X_train,
        "X_val_f": X_val,
        "X_test_f": X_test,
    }

    # ---- Discover and score every downloaded AutoML model ----
    model_dirs = _discover_model_dirs(config.aml_outputs_dir)
    models_out: dict[str, dict] = {}
    cache_status: dict[str, str] = {}

    for rank, model_dir in model_dirs:
        pkl_path = _find_pkl(model_dir)
        if print_progress:
            print(
                f"[model_{rank}] loading {pkl_path.relative_to(config.aml_outputs_dir)}"
            )
        pipeline = _load_pickle(pkl_path)

        model_name = f"{_final_estimator_name(pipeline)}_AML_{rank}"

        # AutoML pipelines accept the raw dataframe; predict_proba returns
        # P(class=0)/P(class=1) — column 1 is failure probability.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            # AutoML pipelines return either a numpy array or a 2-column
            # DataFrame; coerce to ndarray so positional [:, 1] always works.
            train_proba = np.asarray(pipeline.predict_proba(X_train))[:, 1]
            val_proba = np.asarray(pipeline.predict_proba(X_val))[:, 1]
            test_proba = np.asarray(pipeline.predict_proba(X_test))[:, 1]


        models_out[model_name] = {
            "model": pipeline,
            "uses_filled": False,
            "train_proba": train_proba,
            "val_proba": val_proba,
            "test_proba": test_proba,
            "cache_status": "loaded",
        }
        cache_status[model_name] = "loaded"

        if print_progress:
            print(f"[model_{rank}] scored as '{model_name}'")

    return {
        "label_col": config.target_column,
        "features": list(X_train.columns),
        "cache_status": cache_status,
        "splits": splits,
        "models": models_out,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def evaluate_aml_models(
    *,
    train_df: pd.DataFrame | None = None,
    valid_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    config: AMLJobConfig | None = None,
    threshold_method: str = "min_recall",
    threshold_kwargs: dict[str, object] | None = None,
    selection_criterion: str = "pr_auc",
    cost_fn: float | None = None,
    cost_fp: float | None = None,
    cost_tp: float = 0.0,
    print_progress: bool = True,
) -> dict[str, object]:
    """Evaluate every downloaded AutoML model with the same metrics as
    :func:`src.modeling.model_pipeline.evaluate_models`.

    Workflow (mirrors the locally-trained pipeline):

    1. Discover every ``model_<rank>/`` folder under
       ``config.aml_outputs_dir`` — no hardcoded count.
    2. Load each ``model.pkl`` (a fitted sklearn pipeline that handles
       featurization internally).
    3. Use the supplied train/valid/test dataframes when given; otherwise
       read the parquets declared in ``config.parquet_path_by_split()``.
       Drop ``config.cols_to_drop`` and ``config.target_column`` from each
       frame to match what AutoML saw at training time.
    4. Compute train/val/test probabilities for every model.
    5. Run the standard threshold selection on validation probabilities
       and the standard evaluation across all three splits.

    Models are labelled ``{ClassName}_AML_{rank}`` (e.g.
    ``PreFittedSoftVotingClassifier_AML_1``) so they are obviously
    distinguishable from locally-trained baselines.

    Parameters
    ----------
    train_df, valid_df, test_df
        Optional raw split dataframes (must contain the target column).
        Each one independently falls back to reading the corresponding
        parquet from ``config.parquet_path_by_split()`` when ``None``.
        Useful for notebook flows that already have splits in memory
        (e.g. from ``prepare_split_frames``) and want to avoid round-
        tripping through disk.
    config
        ``AMLJobConfig`` instance.  Defaults to ``AMLJobConfig()``.
    threshold_method
        Forwarded to :func:`select_thresholds` — ``"min_recall"``,
        ``"precision_at_k"``, or ``"intervention_cost"``.
    threshold_kwargs
        Extra kwargs for the threshold method (e.g.
        ``{"min_recall_failure": 0.4}`` or
        ``{"cost_fn": 80.0, "cost_fp": 5.0}``).
    selection_criterion, cost_fn, cost_fp, cost_tp
        Forwarded to :func:`evaluate_models`.
    print_progress
        Print loading and per-model scoring updates.

    Returns
    -------
    dict
        Same keys and shape as :func:`evaluate_models`'s return value
        (``best_model``, ``train_summary``, ``val_summary``,
        ``test_summary``, ``train_metrics``, ``val_metrics``,
        ``test_metrics``, ``outputs``, ``best_threshold``,
        ``best_k_rate``, ``val_cost_by_model``, ``selection_criterion``,
        ``label_col``).
    """
    config = config or AMLJobConfig()
    threshold_kwargs = dict(threshold_kwargs or {})

    # Stage 1-equivalent: load + score AutoML models into a ModelStore.
    model_store = _build_model_store(
        config=config,
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        print_progress=print_progress,
    )

    # Stage 2: pick thresholds on validation probabilities.
    threshold_results = select_thresholds(
        model_store,
        method=threshold_method,
        print_progress=print_progress,
        **threshold_kwargs,
    )

    # Stage 3: full metric breakdown + best-model selection.
    return evaluate_models(
        model_store,
        threshold_results,
        selection_criterion=selection_criterion,
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        cost_tp=cost_tp,
        print_progress=print_progress,
    )


if __name__ == "__main__":
    # Run inside an environment that matches the AutoML model's conda.yaml
    # (azureml-train-automl-runtime, sklearn 1.5.1, xgboost 1.5.2, etc.) and
    # has the train/valid/test parquets at config.processed_dir.
    results = evaluate_aml_models(
        threshold_method="min_recall",
        threshold_kwargs={"min_recall_failure": 0.15},
        selection_criterion="pr_auc",
        print_progress=True,
    )
    print("\nBest model:", results["best_model"])
    print("\nTest summary:")
    print(results["test_summary"])
