import warnings
import numpy as np
import pandas as pd
from collections.abc import Sequence, Mapping
from sklearn.preprocessing import StandardScaler
from src.feature_eng.rolling_features import (
    add_logit_and_se,
    _extract_name_tag,
    _delivery_col_to_rate_col,
)
from src.config.config import (
    TRAIN_VAL_TEST,
    DATE_COL,
    GLOBAL_PRIOR_KEY,
    DELIVERY_FLAG_COL,
    FAILED_FLAG_COL,
    ALPHA,
    EVENT_DATETIME_FORMAT,
)


def prepare_split_data(
    *,
    df: pd.DataFrame,
    delivery_labels: list[str],
    failed_labels: list[str],
    rate_labels: list[str],
    features: list[str],
    label_col: str,
    global_key: str = GLOBAL_PRIOR_KEY,
    train_val_test_split: Sequence[float] = TRAIN_VAL_TEST,
    date_col: str = DATE_COL,
    alpha_by_feature: Mapping[str, float] = ALPHA,
    normalize_features: bool = False,
) -> dict[str, object]:
    """
    Convenience one-shot wrapper: split, impute, then build feature/label matrices.

    Calls ``prepare_split_frames`` (expensive: split + impute + recompute) followed
    by ``build_X_y`` (cheap: slice + normalize) and merges both results.

    When experimenting with different feature subsets on the same dataset, prefer
    calling ``prepare_split_frames`` once and ``build_X_y`` repeatedly to avoid
    redundant splitting and imputation.

    Returns a merged dict with all keys from both functions:

    From ``prepare_split_frames``:
    - ``train_df`` / ``valid_df`` / ``test_df``: raw chronological splits.
    - ``train_df_f`` / ``valid_df_f`` / ``test_df_f``: imputed copies of each split.
    - ``imputation_values``: ``dict[str, float]`` of per-column imputation scalars.

    From ``build_X_y``:
    - ``X_train`` / ``X_val`` / ``X_test``: raw feature subsets (before imputation).
    - ``y_train`` / ``y_val`` / ``y_test``: integer label Series.
    - ``X_train_f`` / ``X_val_f`` / ``X_test_f``: imputed (and optionally normalized)
      feature subsets — the ``_f`` suffix stands for "filled".
    - ``normalization_stats``: ``dict[str, dict[str, float]]`` with ``mean``/``std``.
    - ``normalized_columns``: list of column names that were normalized.
    """
    split_frames = prepare_split_frames(
        df=df,
        delivery_labels=delivery_labels,
        failed_labels=failed_labels,
        rate_labels=rate_labels,
        global_key=global_key,
        train_val_test_split=train_val_test_split,
        date_col=date_col,
        alpha_by_feature=alpha_by_feature,
    )

    xy = build_X_y(
        split_frames,
        features=features,
        label_col=label_col,
        normalize_features=normalize_features,
    )

    return {**split_frames, **xy}


def prepare_split_frames(
    *,
    df: pd.DataFrame,
    delivery_labels: list[str],
    failed_labels: list[str],
    rate_labels: list[str],
    global_key: str = GLOBAL_PRIOR_KEY,
    train_val_test_split: Sequence[float] = TRAIN_VAL_TEST,
    date_col: str = DATE_COL,
    alpha_by_feature: Mapping[str, float] = ALPHA,
) -> dict[str, object]:
    """
    Chronologically split *df*, apply train-fitted imputation, and patch derived
    features (logit, SE, log-count) on imputed rows.

    This is the **expensive** step in the pipeline (DataFrame copies, row-wise
    fill, derived-feature recomputation).  Call it **once** per dataset and pass
    the returned dict to ``build_X_y`` for each feature-set experiment.

    Returns a dict with keys:

    - ``train_df`` / ``valid_df`` / ``test_df``: raw chronological splits.
    - ``train_df_f`` / ``valid_df_f`` / ``test_df_f``: imputed copies of each split,
      with ``_logit``, ``_SE``, and ``_logcount`` columns patched where the source
      was previously NaN.
    - ``imputation_values``: ``dict[str, float]`` of per-column imputation scalars
      (for rate columns imputed row-wise, stores the global-fail-rate fallback).
    """
    train_df, valid_df, test_df = create_train_test_val(
        df, train_val_test_split, date_col
    )

    train_df_f, valid_df_f, test_df_f, imputation_values = _impute_features_from_train(
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        delivery_labels=delivery_labels,
        failed_labels=failed_labels,
        rate_labels=rate_labels,
        global_key=global_key,
        alpha_by_feature=alpha_by_feature,
    )

    for frame in (train_df_f, valid_df_f, test_df_f):
        _recompute_derived_after_imputation(
            frame,
            rate_labels=rate_labels,
            delivery_labels=delivery_labels,
        )

    return {
        "train_df": train_df,
        "valid_df": valid_df,
        "test_df": test_df,
        "train_df_f": train_df_f,
        "valid_df_f": valid_df_f,
        "test_df_f": test_df_f,
        "imputation_values": imputation_values,
    }


def build_X_y(
    split_frames: dict[str, object],
    *,
    features: list[str],
    label_col: str,
    normalize_features: bool = False,
) -> dict[str, object]:
    """
    Slice feature / label subsets from pre-computed split frames and optionally normalize.

    Takes the dict produced by ``prepare_split_frames`` and extracts the requested
    ``features`` and ``label_col``.  This is the **cheap** step — can be called
    repeatedly with different ``features`` lists on the same ``split_frames`` without
    repeating the expensive split-and-impute work.

    Parameters
    ----------
    split_frames
        Dict returned by ``prepare_split_frames``.
    features
        Column names to use as model features.
    label_col
        Column name of the binary target variable.
    normalize_features
        If True, apply train-fitted z-score normalization to the ``X_*_f`` matrices.

    Returns
    -------
    dict with keys:

    - ``X_train`` / ``X_val`` / ``X_test``: raw feature subsets (before imputation).
    - ``y_train`` / ``y_val`` / ``y_test``: integer label Series.
    - ``X_train_f`` / ``X_val_f`` / ``X_test_f``: imputed (and optionally normalized)
      feature subsets — the ``_f`` suffix stands for "filled".
    - ``normalization_stats``: ``dict[str, dict[str, float]]`` with ``mean``/``std``.
    - ``normalized_columns``: list of column names that were normalized.
    """
    train_df = split_frames["train_df"]
    valid_df = split_frames["valid_df"]
    test_df = split_frames["test_df"]
    train_df_f = split_frames["train_df_f"]
    valid_df_f = split_frames["valid_df_f"]
    test_df_f = split_frames["test_df_f"]

    X_train = train_df[features]
    X_train_f = train_df_f[features]
    y_train = train_df[label_col].astype(int)
    X_val = valid_df[features]
    X_val_f = valid_df_f[features]
    y_val = valid_df[label_col].astype(int)
    X_test = test_df[features]
    X_test_f = test_df_f[features]
    y_test = test_df[label_col].astype(int)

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

    for name, series in [("y_train", y_train), ("y_val", y_val), ("y_test", y_test)]:
        _warn_if_missing_in_series(name, series)
    for name, frame in [
        ("X_train_f", X_train_f),
        ("X_val_f", X_val_f),
        ("X_test_f", X_test_f),
    ]:
        _warn_if_missing_in_frame(name, frame)

    return {
        "X_train": X_train,
        "X_train_f": X_train_f,
        "y_train": y_train,
        "X_val": X_val,
        "X_val_f": X_val_f,
        "y_val": y_val,
        "X_test": X_test,
        "X_test_f": X_test_f,
        "y_test": y_test,
        "normalization_stats": norm_stats,
        "normalized_columns": normalized_cols,
    }


def create_train_test_val(
    df: pd.DataFrame,
    train_val_test_split: Sequence[float] = TRAIN_VAL_TEST,
    date_col: str = DATE_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a dataframe into chronological train/valid/test sets by whole dates."""
    train_size, valid_size, test_size = train_val_test_split
    total = train_size + valid_size + test_size
    if abs(total - 1.0) > 1e-9:
        raise ValueError("train_size + valid_size + test_size must equal 1.0")

    tmp = df.copy()
    # Parse datetime-like column; avoid .str operations when already datetime.
    if not pd.api.types.is_datetime64_any_dtype(tmp[date_col]):
        tmp[date_col] = pd.to_datetime(
            tmp[date_col].astype("string").str.strip(),
            format=EVENT_DATETIME_FORMAT,
            errors="raise",
        )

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
    global_key: str,
    delivery_labels: list[str],
    failed_labels: list[str],
    rate_labels: list[str],
    alpha_by_feature: Mapping[str, float] = ALPHA,
    delivery_flag_col: str = DELIVERY_FLAG_COL,
    failed_flag_col: str = FAILED_FLAG_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """
    Fit imputation using training-split statistics and apply it to train/val/test.

    **Delivery / failed count features** (in ``delivery_labels`` or ``failed_labels``):
    Names containing ``sum`` are filled with 0. Others only raise a warning.

    **Familiarity rate features** (``fam_score_*_rate``):
    NaN when the driver had zero historical stops within the spatial cap — i.e., completely
    unfamiliar territory. Imputed with a Bayesian-smoothed cascade:

    ``smoothed = (n_failed + α × global_rate) / (n_delivered + α)``

    (1) smoothed ``(terminal_id, route_id)`` fail rate  (α = ``ALPHA["route"]``),
    (2) smoothed ``terminal_id`` fail rate               (α = ``ALPHA["terminal"]``),
    (3) ``global_fail_rate``.

    Smoothing pulls sparse routes toward the global prior so that a route with
    only 1–2 observations doesn't dominate. Falls back to scalar ``global_fail_rate``
    if ``terminal_id`` or ``route_id`` are absent from the data.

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
    For ``fam_score_*_rate``, ``imputation_values[col]`` stores ``global_fail_rate`` as the
    final scalar fallback (the actual imputation is row-wise; see cascade above).
    """
    _validate_same_columns(
        train_df,
        valid_df,
        test_df,
        context="_impute_features_from_train",
    )

    delivery_labels_set = set(delivery_labels)
    failed_labels_set = set(failed_labels)
    rate_labels_set = set(rate_labels)
    n_delivered = int(train_df[delivery_flag_col].eq(1).sum())
    global_fail_rate = (
        float(train_df[failed_flag_col].eq(1).sum() / n_delivered)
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
    fam_rate_cols: list[str] = []

    # Pre-compute Bayesian-smoothed driver-level fail rates from training data for
    # fam_score_*_rate cascade: route → terminal → global.
    # Formula: (n_failed + α × global_rate) / (n_delivered + α)
    # This pulls sparse routes toward the global prior instead of trusting a raw
    # rate from 1-2 deliveries.  α values come from the shared ALPHA config.
    _has_driver_cols = (
        "terminal_id" in train_df.columns and "route_id" in train_df.columns
    )
    if _has_driver_cols:
        _alpha_route = alpha_by_feature.get("route", 25.0)
        _alpha_terminal = alpha_by_feature.get("terminal", 50.0)
        _train_dlvr = train_df[train_df[delivery_flag_col].eq(1)]

        _route_stats = _train_dlvr.groupby(["terminal_id", "route_id"])[
            failed_flag_col
        ].agg(["sum", "count"])
        _route_fail_rate_dict: dict = (
            (_route_stats["sum"] + _alpha_route * global_fail_rate)
            / (_route_stats["count"] + _alpha_route)
        ).to_dict()

        _terminal_stats = _train_dlvr.groupby("terminal_id")[failed_flag_col].agg(
            ["sum", "count"]
        )
        _terminal_fail_rate_dict: dict = (
            (_terminal_stats["sum"] + _alpha_terminal * global_fail_rate)
            / (_terminal_stats["count"] + _alpha_terminal)
        ).to_dict()
    else:
        _route_fail_rate_dict = {}
        _terminal_fail_rate_dict = {}

    for col in train_df.columns:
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
        # -- Familiarity rate imputation --
        # fam_score_*_rate columns contain NaN when the driver had zero historical
        # stops within BANDWIDTH_CAP_KM in the lookback window — i.e., the driver
        # is operating in a completely unfamiliar area with no local track record.
        # Collected here; filled below via a route → terminal → global cascade.
        # fam_score_*_volume columns never contain NaN (0 when no history) and
        # are not listed in any label set, so they pass through untouched.
        elif col.startswith("fam_score_") and col.endswith("_rate"):
            fam_rate_cols.append(col)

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
            alpha_keys = set(alpha_by_feature.keys())
            alpha_keys.add(global_key)
            name_tag = _extract_name_tag(col, alpha_keys)
            # e.g. fail_rate_10d_mean_FSA -> fail_rate_10d_mean_global
            prior_col = col.replace(name_tag, global_key, 1)

            if prior_col not in train_df.columns:
                warnings.warn(
                    (
                        f"Could not find linked column for rate '{col}'. "
                        f"Expected '{prior_col}'. "
                        "Falling back to train mean of the rate column."
                    ),
                    stacklevel=2,
                )
                fallback_mean = float(train_df[col].mean())
                imputation_values[col] = (
                    0.0 if np.isnan(fallback_mean) else fallback_mean
                )
                continue

            mean_rate_rowwise.append((col, prior_col))

    train_df_f = train_df.copy()
    valid_df_f = valid_df.copy()
    test_df_f = test_df.copy()

    for col, value in imputation_values.items():
        train_df_f[col] = train_df_f[col].fillna(value)
        valid_df_f[col] = valid_df_f[col].fillna(value)
        test_df_f[col] = test_df_f[col].fillna(value)

    for col, prior_col in mean_rate_rowwise:
        train_df_f[col] = train_df_f[col].fillna(
            train_df_f[prior_col].fillna(global_fail_rate)
        )
        valid_df_f[col] = valid_df_f[col].fillna(
            valid_df_f[prior_col].fillna(global_fail_rate)
        )
        test_df_f[col] = test_df_f[col].fillna(
            test_df_f[prior_col].fillna(global_fail_rate)
        )
        imputation_values[col] = float(global_fail_rate)

    # Cascade imputation for fam_score_*_rate: route → terminal → global.
    # All lookup dicts are fitted on training data only (no leakage).
    if fam_rate_cols:
        for split_df_f in (train_df_f, valid_df_f, test_df_f):
            if _has_driver_cols:
                route_keys = list(
                    zip(split_df_f["terminal_id"], split_df_f["route_id"])
                )
                row_route_rate = pd.Series(
                    [_route_fail_rate_dict.get(k, float("nan")) for k in route_keys],
                    index=split_df_f.index,
                    dtype="float64",
                )
                row_terminal_rate = split_df_f["terminal_id"].map(
                    _terminal_fail_rate_dict
                )
                cascade = row_route_rate.fillna(row_terminal_rate).fillna(
                    global_fail_rate
                )
            else:
                cascade = pd.Series(
                    global_fail_rate, index=split_df_f.index, dtype="float64"
                )
            for col in fam_rate_cols:
                split_df_f[col] = split_df_f[col].fillna(cascade)
        for col in fam_rate_cols:
            imputation_values[col] = float(global_fail_rate)

    return train_df_f, valid_df_f, test_df_f, imputation_values


def _recompute_derived_after_imputation(
    df: pd.DataFrame,
    *,
    rate_labels: list[str],
    delivery_labels: list[str],
    alpha_by_feature: dict[str, float] = ALPHA,
    global_key: str = GLOBAL_PRIOR_KEY,
    eps: float = 1e-15,
) -> None:
    """
    Patch ``_logit``, ``_SE``, and ``_logcount`` columns on rows that were NaN
    before imputation.

    ``add_logit_and_se`` (in ``rolling_features.py``) creates these derived
    columns from the raw rate/delivery data.  Where the source columns were NaN,
    the derived columns are also NaN.  After ``_impute_features_from_train``
    fills those source NaNs, this function recomputes derived values **only on
    the newly-filled rows**, leaving already-valid rows untouched.

    To avoid duplicating the formula logic, this function delegates to
    ``add_logit_and_se`` directly: it identifies the imputed rows via a NaN
    mask on the derived columns, runs ``add_logit_and_se`` on that row-subset,
    and writes the results back in-place.  Any future change to the formulas
    in ``add_logit_and_se`` is therefore automatically reflected here.

    Operates **in-place** on *df*; returns nothing.

    Recomputation rules (matching ``add_logit_and_se``):
        - ``{rate_col}_logit``       = log(p / (1 - p)),  p clipped to (eps, 1-eps)
        - ``{delivery_col}_SE``      = sqrt(p·(1-p) / (n + alpha))
        - ``{delivery_col}_logcount`` = log(n + 1)
    """

    # Which derived columns exist?
    derived_cols = (
        [f"{c}_logit" for c in rate_labels if f"{c}_logit" in df.columns]
        + [f"{c}_SE" for c in delivery_labels if f"{c}_SE" in df.columns]
        + [f"{c}_logcount" for c in delivery_labels if f"{c}_logcount" in df.columns]
    )
    if not derived_cols:
        return

    # Rows where at least one derived column is NaN → those were imputed
    patch_mask = df[derived_cols].isna().any(axis=1)
    if not patch_mask.any():
        return

    # Strip pre-existing derived [{c}_logit, {c}_SE, {c}_logcount] cols so add_logit_and_se won't duplicate them via concat
    sub_input = df.loc[patch_mask].drop(columns=derived_cols, errors="ignore").copy()

    # Re-run add_logit_and_se on just those rows
    sub, *_ = add_logit_and_se(
        sub_input,
        rate_labels=rate_labels,
        delivery_labels=delivery_labels,
        alpha_by_feature=alpha_by_feature,
        global_key=global_key,
        eps=eps,
    )
    # Write derived columns back (only the imputed rows)
    cols_to_update = [col for col in derived_cols if col in sub.columns]
    df.loc[patch_mask, cols_to_update] = sub[cols_to_update].to_numpy()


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
