"""Train, threshold-tune, and evaluate the baseline model family."""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.modeling.metrics import evaluate_binary_classification
from src.modeling.splits import create_train_test_val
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
    df: pd.DataFrame,
    features: list[str],
    label: str | list[str] | tuple[str, ...],
    min_recall_failure: float = 0.01,
    use_mild_weights: bool = False,
    random_state: int = 42,
    delivery_labels: list[str],
    failed_labels: list[str],
    rate_labels: list[str],
    model_specs: list[ModelSpec] | None = None,
    print_progress: bool = True,
) -> dict[str, object]:
    """
    Train baseline models, tune validation thresholds for precision on class 1,
    and evaluate on validation and test (with fixed validation thresholds).

    Pass `model_specs` to override the default 5-model baseline set.
    Optional label-group lists are used to apply train-based imputation rules.

    `df` is the processed dataframe which is split in this function to train/val/test
    """
    label_col = _resolve_label_col(label)
    split_data = _prepare_split_data(
        df=df,
        features=features,
        label_col=label_col,
        delivery_labels=delivery_labels,
        failed_labels=failed_labels,
        rate_labels=rate_labels,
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
        )

        models[model_name] = fit_result["model"]
        best_thresholds[model_name] = fit_result["threshold"]
        val_metrics[fit_result["val_name"]] = fit_result["val_metric_row"]

        outputs[model_name] = {
            "val_proba": fit_result["val_proba"],
            "val_pred": fit_result["val_pred"],
            "threshold": fit_result["threshold"],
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

    return {
        "label_col": label_col,
        "models": models,
        "outputs": outputs,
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

    model.fit(X_train_in, y_train)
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


def _prepare_split_data(
    *,
    df: pd.DataFrame,
    features: list[str],
    label_col: str | list[str] | tuple[str, ...],
    delivery_labels: list[str] | None = None,
    failed_labels: list[str] | None = None,
    rate_labels: list[str] | None = None,
) -> dict[str, object]:
    """
    Build chronological train/validation/test splits and feature matrices.

    Imputation is fit on train only, then applied to train/val/test:
    - For delivery/failed aggregate count columns (in `delivery_labels` or
      `failed_labels`) that contain "sum", missing values are imputed to 0.0.
      Rationale: missing usually means no historical attempts/failures exist.
    - For failure-rate columns (in `rate_labels`) that contain "mean", missing
      values are imputed with a train-derived prior:
      `overall_failures / overall_deliveries`, where both totals come from the
      linked train columns for that rate feature (e.g., if a terminal-level a
      rolling/expanding failure rate is being imputed a rolling/expanding
      terminal-level pair of failed deliveries and total deliveries).
    - Columns listed in these groups that do not follow expected naming
      conventions raise warnings so imputation can be reviewed.

    Returns a dict with raw split dataframes, X/y per split, train-based
    imputed matrices (`X_*_f`), and the per-column imputation values used.
    """
    # Accept either a string label or a one-item sequence for convenience.
    label_col = _resolve_label_col(label_col)
    train_df, valid_df, test_df = create_train_test_val(df)

    X_train = train_df[features]
    y_train = train_df[label_col].astype(int)
    X_val = valid_df[features]
    y_val = valid_df[label_col].astype(int)
    X_test = test_df[features]
    y_test = test_df[label_col].astype(int)

    # Convert to sets for O(1) membership checks while scanning feature columns.
    delivery_labels_set = set(delivery_labels or [])
    failed_labels_set = set(failed_labels or [])
    rate_labels_set = set(rate_labels or [])

    imputation_values: dict[str, float] = {}
    for col in features:
        in_delivery_or_failed = col in delivery_labels_set or col in failed_labels_set
        in_rate = col in rate_labels_set

        if in_delivery_or_failed:
            if "sum" in col:
                # Count-like history features: no history => zero prior count.
                imputation_values[col] = 0.0
            else:
                warnings.warn(
                    (
                        f"Column '{col}' is in delivery_labels/failed_labels but does not "
                        "contain 'sum'. Check imputation for this feature."
                    ),
                    stacklevel=2,
                )
        elif in_rate:
            if "mean" in col:
                # Impute the missing fail rate with
                # Example:
                #   fail_rate_5d_mean_terminal
                #       -> deliveries_5d_sum_terminal
                #       -> failed_deliveries_5d_sum_terminal
                delivery_col = col.replace("fail_rate", "deliveries", 1).replace(
                    "_mean_", "_sum_"
                )
                failed_col = col.replace("fail_rate", "failed_deliveries", 1).replace(
                    "_mean_", "_sum_"
                )

                if (
                    delivery_col not in train_df.columns
                    or failed_col not in train_df.columns
                ):
                    warnings.warn(
                        (
                            f"Could not find linked columns for rate '{col}'. "
                            f"Expected '{failed_col}' and '{delivery_col}'. "
                            "Falling back to train mean of the rate column."
                        ),
                        stacklevel=2,
                    )
                    fallback_mean = float(X_train[col].mean())
                    imputation_values[col] = (
                        0.0 if np.isnan(fallback_mean) else fallback_mean
                    )
                    continue

                total_deliveries = float(train_df[delivery_col].sum(skipna=True))
                total_failures = float(train_df[failed_col].sum(skipna=True))
                if total_deliveries <= 0:
                    warnings.warn(
                        (
                            f"Linked deliveries total for rate '{col}' is <= 0 in train. "
                            "Using 0.0 as prior fail rate fallback."
                        ),
                        stacklevel=2,
                    )
                    imputation_values[col] = 0.0
                else:
                    # Prior fail rate from train only: overall failures / overall deliveries.
                    imputation_values[col] = total_failures / total_deliveries
            else:
                warnings.warn(
                    (
                        f"Column '{col}' is in rate_labels but does not contain 'mean'. "
                        "Check imputation for this feature."
                    ),
                    stacklevel=2,
                )

    # Apply the same train-derived fill values to every split (no leakage from val/test).
    X_train_f = X_train.copy()
    X_val_f = X_val.copy()
    X_test_f = X_test.copy()
    for col, value in imputation_values.items():
        X_train_f[col] = X_train_f[col].fillna(value)
        X_val_f[col] = X_val_f[col].fillna(value)
        X_test_f[col] = X_test_f[col].fillna(value)

    # Final NA audit for downstream modeling inputs/targets.
    def _warn_if_missing_in_series(name: str, s: pd.Series) -> None:
        missing_count = int(np.asarray(s.isna()).sum())
        if missing_count > 0:
            warnings.warn(
                (
                    f"{name} contains missing values "
                    f"(column: '{getattr(s, 'name', name)}', n_missing={missing_count})."
                ),
                stacklevel=2,
            )

    def _warn_if_missing_in_frame(name: str, frame: pd.DataFrame) -> None:
        missing_cols = frame.columns[frame.isna().any()].tolist()
        if missing_cols:
            warnings.warn(
                (f"{name} contains missing values in columns: {missing_cols}"),
                stacklevel=2,
            )

    _warn_if_missing_in_series("y_train", y_train)
    _warn_if_missing_in_series("y_val", y_val)
    _warn_if_missing_in_series("y_test", y_test)
    _warn_if_missing_in_frame("X_train_f", X_train_f)
    _warn_if_missing_in_frame("X_val_f", X_val_f)
    _warn_if_missing_in_frame("X_test_f", X_test_f)

    return {
        "train_df": train_df,
        "valid_df": valid_df,
        "test_df": test_df,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "X_train_f": X_train_f,
        "X_val_f": X_val_f,
        "X_test_f": X_test_f,
        "imputation_values": imputation_values,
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
