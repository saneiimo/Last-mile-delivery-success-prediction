"""Train, threshold-tune, and evaluate the baseline model family."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from src.config.paths import MODEL_CACHE_DIR
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.modeling.metrics import evaluate_binary_classification
from src.modeling.model_cache import (
    build_cache_signature,
    load_cached_model,
    save_cached_model,
)
from src.modeling.splits import prepare_split_data, prepare_split_frames, build_X_y
from src.modeling.thresholds import tune_threshold_max_precision_failure

ModelSpec = tuple[str, object, bool]


def build_default_model_specs(
    *,
    random_state: int,
    xgb_scale_pos_weight: float,
    use_mild_weights: bool,
) -> list[ModelSpec]:
    xgb_kwargs = {}
    if use_mild_weights:
        xgb_kwargs["scale_pos_weight"] = xgb_scale_pos_weight

    return [
        # uses_filled=True means model receives NaN-imputed matrices.
        (
            "LightGBM",
            lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                random_state=random_state,
                n_jobs=-1,
            ),
            True,
        ),
        (
            "XGBoost",
            xgb.XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                n_jobs=-1,
                eval_metric="logloss",
                **xgb_kwargs,
            ),
            True,
        ),
        (
            "CatBoost",
            CatBoostClassifier(
                iterations=300,
                learning_rate=0.05,
                depth=6,
                loss_function="Logloss",
                random_seed=random_state,
                verbose=False,
            ),
            False,
        ),
        (
            "LogisticRegression",
            Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000,
                            random_state=random_state,
                            solver="lbfgs",
                        ),
                    ),
                ]
            ),
            True,
        ),
        (
            "DecisionTree",
            DecisionTreeClassifier(max_depth=8, random_state=random_state),
            True,
        ),
    ]


def run_baseline_models(
    *,
    df: pd.DataFrame | None = None,
    split_frames: dict[str, object] | None = None,
    features: list[str],
    label: str | list[str] | tuple[str, ...],
    min_recall_failure: float = 0.01,
    use_mild_weights: bool = False,
    random_state: int = 42,
    delivery_labels: list[str],
    failed_labels: list[str],
    rate_labels: list[str],
    normalize_features: bool = True,
    model_specs: list[ModelSpec] | None = None,
    print_progress: bool = True,
    use_model_cache: bool = True,
    force_retrain: bool = False,
    model_cache_dir: str | Path = MODEL_CACHE_DIR,
) -> dict[str, object]:
    """
    Train baseline models, tune validation thresholds for precision on class 1,
    and evaluate on validation and test (with fixed validation thresholds).

    Pass `model_specs` to override the default 5-model baseline set.
    Optional label-group lists are used to apply train-based imputation rules.
    Optionally caches fitted model artifacts and reuses them when the training
    inputs and model parameters are unchanged.

    Parameters
    ----------
    df
        The processed dataframe to split. Required when ``split_frames`` is not
        provided.
    split_frames
        Pre-computed split frames from ``prepare_split_frames``.  When provided,
        the expensive split-and-impute step is skipped and only ``build_X_y`` is
        called.  Pass this when experimenting with different ``features`` lists on
        the same dataset to avoid redundant work.
    use_model_cache
        If True, load previously-fitted model artifacts when a cache key built
        from train data + model parameters matches.
    force_retrain
        If True, bypass cache lookup and always re-fit each model.
    model_cache_dir
        Directory used to persist model artifacts.

    Either ``df`` or ``split_frames`` must be supplied.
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

    models: dict[str, object] = {}
    outputs: dict[str, dict[str, object]] = {}
    best_thresholds: dict[str, float] = {}
    val_metrics: dict[str, dict[str, float]] = {}
    test_metrics: dict[str, dict[str, float]] = {}
    cache_status: dict[str, str] = {}
    cache_root = Path(model_cache_dir)

    for model_name, model, uses_filled in model_specs:
        fit_result = _fit_and_validate_model(
            model_name=model_name,
            model=model,
            uses_filled=uses_filled,
            split_data=split_data,
            min_recall_failure=min_recall_failure,
            use_mild_weights=use_mild_weights,
            xgb_scale_pos_weight=spw,
            print_progress=print_progress,
            use_model_cache=use_model_cache,
            force_retrain=force_retrain,
            cache_root=cache_root,
            features=features,
            label_col=label_col,
        )

        models[model_name] = fit_result["model"]
        best_thresholds[model_name] = fit_result["threshold"]
        val_metrics[fit_result["val_name"]] = fit_result["val_metric_row"]
        cache_status[model_name] = fit_result["cache_status"]

        outputs[model_name] = {
            "val_proba": fit_result["val_proba"],
            "val_pred": fit_result["val_pred"],
            "threshold": fit_result["threshold"],
            "cache_status": fit_result["cache_status"],
        }

    if print_progress:
        print("\n--- Test evaluation (using validation thresholds) ---")

    for model_name, _, uses_filled in model_specs:
        test_result = _evaluate_model_on_test(
            model_name=model_name,
            model=models[model_name],
            uses_filled=uses_filled,
            threshold=best_thresholds[model_name],
            split_data=split_data,
            print_progress=print_progress,
        )
        test_metrics[test_result["test_name"]] = test_result["test_metric_row"]

        outputs[model_name]["test_proba"] = test_result["test_proba"]
        outputs[model_name]["test_pred"] = test_result["test_pred"]

    validation_summary = pd.DataFrame(val_metrics).T
    test_summary = pd.DataFrame(test_metrics).T

    if print_progress:
        print("\nValidation summary (tuned thresholds):")
        print(validation_summary.to_string())
        print("\nBest thresholds (from validation only):")
        print(pd.Series(best_thresholds))
        if use_model_cache:
            print("\nModel cache status:")
            print(pd.Series(cache_status))

    return {
        "label_col": label_col,
        "models": models,
        "outputs": outputs,
        "cache_status": cache_status,
        "best_thresholds": best_thresholds,
        "validation_summary": validation_summary,
        "test_summary": test_summary,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "splits": split_data,
    }


def _fit_and_validate_model(
    *,
    model_name: str,
    model: object,
    uses_filled: bool,
    split_data: dict[str, object],
    min_recall_failure: float,
    use_mild_weights: bool,
    xgb_scale_pos_weight: float,
    print_progress: bool,
    use_model_cache: bool,
    force_retrain: bool,
    cache_root: Path,
    features: list[str],
    label_col: str,
) -> dict[str, object]:
    """
    Fit one model on training data and evaluate/tune threshold on validation data.

    Returns a dict containing fitted model, selected threshold, validation metric row,
    and validation predictions/probabilities.
    """
    # CatBoost can consume NaNs directly; others use the fillna(0) path.
    X_train_in, y_train = _select_inputs_for_model(
        split_data, uses_filled, stage="train"
    )
    X_val_in, y_val = _select_inputs_for_model(split_data, uses_filled, stage="val")
    cache_signature = build_cache_signature(
        model=model,
        model_name=model_name,
        X_train=X_train_in,
        y_train=y_train,
        features=features,
        label_col=label_col,
        uses_filled=uses_filled,
    )

    cache_hit = False
    if use_model_cache and not force_retrain:
        loaded_model = load_cached_model(
            model=model,
            model_name=model_name,
            cache_root=cache_root,
            signature=cache_signature,
        )
        if loaded_model is not None:
            model = loaded_model
            cache_hit = True
            if print_progress:
                print(f"[{model_name}] cache hit: loaded fitted model artifact.")

    if not cache_hit:
        model.fit(X_train_in, y_train)
        if use_model_cache:
            save_cached_model(
                model=model,
                model_name=model_name,
                cache_root=cache_root,
                signature=cache_signature,
            )
            if print_progress:
                print(f"[{model_name}] cache miss: trained and saved model artifact.")

    y_val_proba = model.predict_proba(X_val_in)[:, 1]
    t_best, y_val_pred = tune_threshold_max_precision_failure(
        y_val.to_numpy(),
        y_val_proba,
        min_recall_failure=min_recall_failure,
    )

    if print_progress:
        _print_threshold_message(
            model_name=model_name,
            threshold=t_best,
            use_mild_weights=use_mild_weights,
            xgb_scale_pos_weight=xgb_scale_pos_weight,
        )

    val_name = f"{model_name} (val, tuned threshold)"
    val_metric_row = evaluate_binary_classification(
        val_name,
        y_val,
        y_val_pred,
        y_val_proba,
        verbose=print_progress,
    )

    return {
        "model": model,
        "cache_status": "hit" if cache_hit else "miss",
        "threshold": t_best,
        "val_name": val_name,
        "val_metric_row": val_metric_row,
        "val_proba": y_val_proba,
        "val_pred": y_val_pred,
    }


def _evaluate_model_on_test(
    *,
    model_name: str,
    model: object,
    uses_filled: bool,
    threshold: float,
    split_data: dict[str, object],
    print_progress: bool,
) -> dict[str, object]:
    """
    Run one fitted model on test data using a fixed threshold.

    Returns a dict with test metric row plus test predictions/probabilities.
    """
    X_test_in, y_test = _select_inputs_for_model(split_data, uses_filled, stage="test")
    y_test_proba = model.predict_proba(X_test_in)[:, 1]
    y_test_pred = (y_test_proba >= threshold).astype(int)

    test_name = f"{model_name} (test)"
    test_metric_row = evaluate_binary_classification(
        test_name,
        y_test,
        y_test_pred,
        y_test_proba,
        verbose=print_progress,
    )
    return {
        "test_name": test_name,
        "test_metric_row": test_metric_row,
        "test_proba": y_test_proba,
        "test_pred": y_test_pred,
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


def _print_threshold_message(
    *,
    model_name: str,
    threshold: float,
    use_mild_weights: bool,
    xgb_scale_pos_weight: float,
) -> None:
    """Print a standardized per-model threshold summary line."""
    if model_name == "XGBoost" and use_mild_weights:
        print(
            f"\n[{model_name}] best threshold (val, precision focus): {threshold:.4f} "
            f"(scale_pos_weight={xgb_scale_pos_weight:.4f})"
        )
    else:
        print(
            f"\n[{model_name}] best threshold (val, precision focus): {threshold:.4f}"
        )


def _resolve_label_col(label: str | list[str] | tuple[str, ...]) -> str:
    """Normalize label input and return a single target column name."""
    if isinstance(label, str):
        return label
    if isinstance(label, (list, tuple)) and len(label) == 1:
        return label[0]
    raise ValueError("Set `label` to the target column name or a one-element sequence.")
