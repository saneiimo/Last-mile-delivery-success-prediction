import warnings
import numpy as np
import pandas as pd
from collections.abc import Sequence
from sklearn.preprocessing import StandardScaler
import re
from src.config.config import TRAIN_VAL_TEST, DATE_COL, GLOBAL_PRIOR_KEY


def prepare_split_data(
    *,
    df: pd.DataFrame,
    features: list[str],
    label_col: str,
    delivery_labels: list[str] | None = None,
    failed_labels: list[str] | None = None,
    rate_labels: list[str] | None = None,
    normalize_features: bool = False,
    global_key: str = GLOBAL_PRIOR_KEY,
) -> dict[str, object]:
    """
    Split data chronologically, apply train-fitted imputation and optional normalization.
    """
    train_df, valid_df, test_df = create_train_test_val(df)

    X_train = train_df[features]
    y_train = train_df[label_col].astype(int)
    X_val = valid_df[features]
    y_val = valid_df[label_col].astype(int)
    X_test = test_df[features]
    y_test = test_df[label_col].astype(int)

    X_train_f, X_val_f, X_test_f, imputation_values = _impute_features_from_train(
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        delivery_labels=delivery_labels,
        failed_labels=failed_labels,
        rate_labels=rate_labels,
        global_key=global_key,
    )

    norm_stats: dict[str, dict[str, float]] = {}
    normalized_cols: list[str] = []
    if normalize_features:
        X_train_f, X_val_f, X_test_f, norm_stats, normalized_cols = (
            _normalize_features_from_train(
                X_train_f=X_train_f,
                X_val_f=X_val_f,
                X_test_f=X_test_f,
            )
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
        "X_train_f": X_train_f,  # These (_f) are the imputed and normalized features
        "X_val_f": X_val_f,
        "X_test_f": X_test_f,
        "imputation_values": imputation_values,
        "normalization_stats": norm_stats,
        "normalized_columns": normalized_cols,
    }


def create_train_test_val(
    df: pd.DataFrame,
    train_val_test_split: Sequence[float] = TRAIN_VAL_TEST,
    date_col: str = DATE_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a dataframe into chronological train/valid/test sets by whole dates.
    """
    train_size, valid_size, test_size = train_val_test_split
    total = train_size + valid_size + test_size
    if abs(total - 1.0) > 1e-9:
        raise ValueError("train_size + valid_size + test_size must equal 1.0")

    tmp = df.copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col])

    unique_dates = pd.Series(sorted(tmp[date_col].dropna().unique()))
    n_dates = len(unique_dates)

    train_end = int(n_dates * train_size)
    valid_end = train_end + int(n_dates * valid_size)

    train_dates = unique_dates.iloc[:train_end]
    valid_dates = unique_dates.iloc[train_end:valid_end]
    test_dates = unique_dates.iloc[valid_end:]

    train_df = tmp[tmp[date_col].isin(train_dates)].copy()
    valid_df = tmp[tmp[date_col].isin(valid_dates)].copy()
    test_df = tmp[tmp[date_col].isin(test_dates)].copy()

    return train_df, valid_df, test_df


def _impute_features_from_train(
    *,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    global_key: str,
    delivery_labels: list[str] | None,
    failed_labels: list[str] | None,
    rate_labels: list[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """
    Fit imputation using training-split statistics and apply it to train/val/test feature frames.

    **Delivery / failed count features** (in ``delivery_labels`` or ``failed_labels``):
    Names containing ``sum`` are filled with 0. Others only raise a warning.

    **Rolling fail-rate features** (in ``rate_labels``):
    Names containing ``mean`` use row-wise imputation: swap the suffix after the last ``_``
    for ``global_key`` to get the prior column (e.g. ``fail_rate_10d_mean_FSA`` →
    ``fail_rate_10d_mean_global``). Each missing rate is filled from that prior on the same
    row in the corresponding full dataframe (``train_df`` / ``valid_df`` / ``test_df``).
    Where the prior is still NaN, the training-set global fail rate
    ``P(fail | delivery)`` is used.

    If the prior column is missing entirely, falls back to the training mean of the rate
    column (scalar ``fillna``). Rate columns without ``mean`` in the name only warn.

    For mean-rate columns imputed via a prior, ``imputation_values[col]`` stores the scalar
    global fail rate used when the row-wise prior is NaN (for logging, not the full rule).
    """
    _validate_same_columns(
        X_train,
        X_val,
        X_test,
        context="_impute_features_from_train",
    )

    delivery_labels_set = set(delivery_labels or [])
    failed_labels_set = set(failed_labels or [])
    rate_labels_set = set(rate_labels or [])
    n_delivered = int(train_df["ifDelivery"].eq(1).sum())
    global_fail_rate = (
        float(train_df["ifFailed_dlvry"].eq(1).sum() / n_delivered)
        if n_delivered
        else float("nan")
    )

    if np.isnan(global_fail_rate):
        raise ValueError(
            "global_fail_rate is NaN: training split has no deliveries, Check the training split."
        )

    imputation_values: dict[str, float] = {}
    # (feature_name, matching *_mean_{global_key} column on train/valid/test)
    mean_rate_rowwise: list[tuple[str, str]] = []

    for col in X_train.columns:
        in_delivery_or_failed = col in delivery_labels_set or col in failed_labels_set
        in_rate = col in rate_labels_set

        if in_delivery_or_failed:
            if "sum" in col:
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
            if "mean" not in col:
                warnings.warn(
                    (
                        f"Column '{col}' is in rate_labels but does not contain 'mean'. "
                        "Check imputation for this feature."
                    ),
                    stacklevel=2,
                )
                continue
            # (e.g. ``fail_rate_10d_mean_FSA`` → ``fail_rate_10d_mean_global``)
            prior_col = col.replace(col.rsplit("_", 1)[-1], global_key, 1)

            if prior_col not in train_df.columns:
                warnings.warn(
                    (
                        f"Could not find linked column for rate '{col}'. "
                        f"Expected '{prior_col}'. "
                        "Falling back to train mean of the rate column."
                    ),
                    stacklevel=2,
                )
                fallback_mean = float(X_train[col].mean())
                imputation_values[col] = (
                    0.0 if np.isnan(fallback_mean) else fallback_mean
                )
                continue

            mean_rate_rowwise.append((col, prior_col))

    X_train_f = X_train.copy()
    X_val_f = X_val.copy()
    X_test_f = X_test.copy()

    for col, value in imputation_values.items():
        X_train_f[col] = X_train_f[col].fillna(value)
        X_val_f[col] = X_val_f[col].fillna(value)
        X_test_f[col] = X_test_f[col].fillna(value)

    for col, prior_col in mean_rate_rowwise:
        X_train_f[col] = X_train_f[col].fillna(
            train_df.reindex(X_train.index)[prior_col].fillna(global_fail_rate)
        )
        X_val_f[col] = X_val_f[col].fillna(
            valid_df.reindex(X_val.index)[prior_col].fillna(global_fail_rate)
        )
        X_test_f[col] = X_test_f[col].fillna(
            test_df.reindex(X_test.index)[prior_col].fillna(global_fail_rate)
        )
        imputation_values[col] = float(global_fail_rate)

    return X_train_f, X_val_f, X_test_f, imputation_values


def _normalize_features_from_train(
    *,
    X_train_f: pd.DataFrame,
    X_val_f: pd.DataFrame,
    X_test_f: pd.DataFrame,
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]], list[str]
]:
    """
    Fit z-score normalization on train and apply to train/val/test.

    Uses sklearn's StandardScaler while preserving current behavior:
    - only non-binary numeric columns are normalized
    - fit is train-only
    - NaNs are preserved (fit/transform done on non-null rows per column)
    """
    X_train_n = X_train_f.copy()
    X_val_n = X_val_f.copy()
    X_test_n = X_test_f.copy()

    _validate_same_columns(
        X_train_n,
        X_val_n,
        X_test_n,
        context="_normalize_features_from_train",
    )

    norm_stats: dict[str, dict[str, float]] = {}
    normalized_cols: list[str] = []

    for col in X_train_n.columns:
        if not pd.api.types.is_numeric_dtype(X_train_n[col]):
            continue

        train_non_null = X_train_n[col].dropna()
        unique_vals = set(train_non_null.unique().tolist())
        # Don't normalize binary columns
        if unique_vals and unique_vals.issubset({0, 1}):
            continue

        if train_non_null.empty:
            warnings.warn(
                f"Column '{col}' has no non-null train values; skipping normalization.",
                stacklevel=2,
            )
            continue

        scaler = StandardScaler()
        scaler.fit(train_non_null.to_numpy().reshape(-1, 1))
        mean = float(scaler.mean_[0])
        std = float(scaler.scale_[0])
        if np.isnan(mean) or np.isnan(std) or std <= 0:
            warnings.warn(
                (
                    f"Column '{col}' has invalid normalization stats "
                    f"(mean={mean}, std={std}); skipping normalization."
                ),
                stacklevel=2,
            )
            continue

        train_mask = X_train_n[col].notna()
        val_mask = X_val_n[col].notna()
        test_mask = X_test_n[col].notna()

        # Ensure target columns can store float normalized values.
        X_train_n[col] = X_train_n[col].astype("float64")
        X_val_n[col] = X_val_n[col].astype("float64")
        X_test_n[col] = X_test_n[col].astype("float64")

        X_train_n.loc[train_mask, col] = scaler.transform(
            X_train_n.loc[train_mask, col].to_numpy().reshape(-1, 1)
        ).ravel()
        X_val_n.loc[val_mask, col] = scaler.transform(
            X_val_n.loc[val_mask, col].to_numpy().reshape(-1, 1)
        ).ravel()
        X_test_n.loc[test_mask, col] = scaler.transform(
            X_test_n.loc[test_mask, col].to_numpy().reshape(-1, 1)
        ).ravel()

        norm_stats[col] = {"mean": mean, "std": std}
        normalized_cols.append(col)

    return X_train_n, X_val_n, X_test_n, norm_stats, normalized_cols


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


def _validate_same_columns(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    context: str,
) -> None:
    """Ensure train/val/test share identical columns in identical order."""
    train_cols = list(X_train.columns)
    val_cols = list(X_val.columns)
    test_cols = list(X_test.columns)
    if train_cols != val_cols or train_cols != test_cols:
        raise ValueError(
            f"{context}: X_train, X_val, and X_test must have identical columns in "
            "the same order."
        )
