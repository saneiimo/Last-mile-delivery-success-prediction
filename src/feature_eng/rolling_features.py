from __future__ import annotations
from itertools import groupby
from collections.abc import Callable, Mapping, MutableSequence, Sequence

import numpy as np
import pandas as pd
from src.config.config import (
    ROLLING_FEATURES,
    ROLLING_DROP_POLICY,
    GLOBAL_PRIOR_KEY,
    ALPHA,
    TIME_WINDOWS,
)


# ---------------------------------------------------------------------------
# Public pipeline entry point
# ---------------------------------------------------------------------------


def add_rolling_fail_rates(
    df: pd.DataFrame,
    *,
    jobs: list[dict[str, object]] | None = None,
    agg_func: str | Callable = "sum",
    include_weekends: bool = False,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """
    Build rolling numerator/denominator features.

    This wrapper supports per-job source policy, which is inside the jobs variable:
    - For jobs with `drop_bad_addresses_for_rolling=False`, rolling stats are
      computed on the full dataframe and merged back onto the same dataframe.
    - For jobs with `drop_bad_addresses_for_rolling=True`, rolling stats are
      computed on a filtered "good-address" dataframe, then merged back onto the
      full dataframe.

    Notes
    -----
    - Jobs are grouped by `name_tag` only for progress logging.
    - `itertools.groupby` requires contiguous keys, so jobs are sorted by
      `name_tag` before iteration.

    Steps
    -----
    1. Group `jobs` by ``name_tag`` (requires jobs sorted by ``name_tag`` so each
       group is contiguous).
    2. For each feature family, run every job in that group on ``df`` via
       ``_add_rolling_fail_rate``.


    Parameters
    ----------
    df
        Row-level delivery attempts; must include columns required by rolling logic.
    jobs
        Rolling job definitions. If ``None``, built from config via
        ``_create_rolling_jobs``. If provided, sorted by ``name_tag`` so
        ``itertools.groupby`` groups correctly.
    agg_func
        Passed through to ``_add_rolling_fail_rate`` for each job (string name or
        callable accepted by pandas ``.agg``). E.g., passing 'sum' makes it compute
        total deliveries and failures for each job.
    include_weekends
        Whether weekend rows participate in rolling windows.

    Returns
    -------
    pd.DataFrame
        Updated ``df``.
    """
    print(" - Adding Rolling Features")
    if jobs is None:
        jobs = _create_rolling_jobs()
    else:
        # itertools.groupby only merges *consecutive* equal keys; sort by name_tag.
        jobs = sorted(jobs, key=lambda j: j["name_tag"])

    # "Good address" policy used for compute_df when job requests dropping bad addresses.
    good_mask = df["street_nam"].notna() & df["street_num_status"].eq("OK")
    good_df = df.loc[good_mask].copy()

    for feature_name, group in groupby(jobs, key=lambda j: j["name_tag"]):
        print(f"\t\t--> Starting to add rolling features for {feature_name}.")

        for job in group:
            drop_bad = bool(job.get("drop_bad_addresses_for_rolling", False))
            compute_df = good_df if drop_bad else df

            # Compute on compute_df, always merge onto full df.
            df, *_rest = _add_rolling_feature(
                compute_df,
                target_df=df,
                name_tag=job["name_tag"],
                col_names=job["col_names"],
                time_window=job["time_window"],
                agg_func=agg_func,
                include_weekends=include_weekends,
            )

        print(f"\t\t--> Finished adding rolling features for {feature_name}.\n")

    print("✓ Rolling features added successfully.\n")
    return df


def smooth_fail_rates(
    df: pd.DataFrame,
    jobs: Sequence[dict[str, object]] | None = None,
    alpha_by_feature: Mapping[str, float] = ALPHA,
    global_key: str = GLOBAL_PRIOR_KEY,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """
    Add global and subgroup smoothed fail-rate columns to `df`.
    Uses the global rolling fail rate as a prior and returns the updated
    dataframe together with the generated column labels for total deliveries,
    failed deliveries, and fail rates.

    Returns
    -------
    tuple[pd.DataFrame, list[str], list[str], list[str]]
        Updated ``df`` and the three label lists returned by
        ``add_smoothed_fail_rates``.
    """

    out = df.copy()

    if jobs is None:
        jobs = _create_rolling_jobs()

    # Lists to keep track of column labels for tot deliveries, failed deliveries, and failed rates
    tot_del_labels = []
    failed_del_labels = []
    fail_rate_labels = []
    labels = [tot_del_labels, failed_del_labels, fail_rate_labels]

    def _append_column_labels(
        label_groups: Sequence[MutableSequence[str]],
        new_labels: Sequence[str],
    ) -> None:
        """
        Append each label in `new_labels` to the corresponding list in `label_groups`.
        """
        for label, group in zip(new_labels, label_groups):
            group.append(label)

    # Find the global jobs used to define the prior fail rates
    # Here we are defining priors for expanding and rolling fail rates
    # based on the respective global fail rates.
    # First let's process the global jobs and find the prior failr rates
    for job in jobs:
        name_tag = str(job["name_tag"])
        if name_tag != global_key:
            continue
        global_total_col = str(job["tot_deliveries_label"])
        global_failed_col = str(job["failed_deliveries_label"])
        global_output_col = str(job["smoothed_fail_rate_label"])

        missing_global_cols = [
            col
            for col in [global_failed_col, global_total_col]
            if col not in out.columns
        ]
        if missing_global_cols:
            raise KeyError(
                f"Missing global columns in dataframe: {missing_global_cols}"
            )

        # Compute the global prior fail rate safely.
        out[global_output_col] = np.divide(
            out[global_failed_col],
            out[global_total_col],
            out=np.full(len(out), np.nan, dtype="float64"),
            where=out[global_total_col].to_numpy() > 0,
        )

        _append_column_labels(
            labels, [global_total_col, global_failed_col, global_output_col]
        )

    # Now, let's add one smoothed fail-rate column per non-global job.
    for job in jobs:
        name_tag = str(job["name_tag"])
        if name_tag == global_key:
            continue

        total_col = str(job["tot_deliveries_label"])
        failed_col = str(job["failed_deliveries_label"])
        output_col = str(job["smoothed_fail_rate_label"])
        alpha = float(alpha_by_feature[name_tag])
        # output_col would be something like: 'fail_rate_5d_mean_{name_tag}'
        # by replacing 'name_tag' with 'global_key' we are getting the
        # column name of the respective prior
        global_output_col = output_col.replace(name_tag, global_key)
        missing_cols = [
            col for col in [failed_col, total_col] if col not in out.columns
        ]
        if missing_cols:
            raise KeyError(f"Missing columns for `{name_tag}`: {missing_cols}")

        numerator = out[failed_col] + alpha * out[global_output_col]
        denominator = out[total_col] + alpha

        out[output_col] = np.divide(
            numerator,
            denominator,
            out=np.full(len(out), np.nan, dtype="float64"),
            where=denominator.to_numpy() > 0,
        )

        # If the feature has no prior history, fall back to the global fail rate.
        out[output_col] = out[output_col].where(
            out[total_col].notna(),
            out[global_output_col],
        )
        _append_column_labels(labels, [total_col, failed_col, output_col])

    print("\tFinished adding smoothed (Bayesian) fail rates.")
    return out, tot_del_labels, failed_del_labels, fail_rate_labels


# ---------------------------------------------------------------------------
# Shared private helpers
# ---------------------------------------------------------------------------


def _create_rolling_jobs(
    rolling_features: dict[str, list[str]] = ROLLING_FEATURES,
    time_windows: list[int | None] = TIME_WINDOWS,
    agg_func: str = "sum",
    drop_policy: Mapping[str, bool] = ROLLING_DROP_POLICY,
) -> list[dict[str, object]]:
    """
    Build rolling job configs.
    Each job includes:
    - grouping columns and window settings
    - output label names
    - `drop_bad_addresses_for_rolling`: whether rolling stats should be computed
      on good addresses only, then merged back to the full dataframe.
    """
    output: list[dict[str, object]] = []

    for name, cols in rolling_features.items():
        drop_bad = bool(drop_policy.get(name, False))
        for window in time_windows:
            base_suffix = f"_{window}d" if window is not None else "_xpdng"
            metric_suffix = f"{base_suffix}_{agg_func}_{name}"
            output.append(
                {
                    "name_tag": name,
                    "col_names": cols,
                    "time_window": window,
                    "tot_deliveries_label": f"deliveries{metric_suffix}",
                    "failed_deliveries_label": f"failed_deliveries{metric_suffix}",
                    "smoothed_fail_rate_label": f"fail_rate{base_suffix}_mean_{name}",
                    "drop_bad_addresses_for_rolling": drop_bad,
                }
            )

    return sorted(output, key=lambda j: j["name_tag"])


def _add_rolling_feature(
    compute_df: pd.DataFrame,
    *,
    target_df: pd.DataFrame | None = None,
    col_names: list[str] | None = None,
    name_tag: str,
    time_window: int | None = 7,
    agg_func: str | Callable = "mean",
    include_weekends: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """
    Compute rolling delivery stats on `compute_df` and merge results onto `target_df`.

    This supports two modes:
    - Standard mode: `target_df is None` (or same as `compute_df`), so rolling
      stats are computed and merged back on the same dataframe. This can be used
      when rolling features are computed on 'street' or 'building' level.
    - Policy mode (e.g., drop-bad-address jobs): rolling stats are computed on
      a filtered `compute_df`, then merged onto the full `target_df`. This can be used
      when rolling features are computed on 'FSA' or 'Terminal' level.

    Parameters
    ----------
    compute_df : pd.DataFrame
        DataFrame used to compute daily aggregates and rolling features.
    target_df : pd.DataFrame | None
        DataFrame to merge computed rolling columns onto. If None, uses
        `compute_df`.
    col_names : list[str]
        Grouping columns used with `event_date` (e.g., ['terminal_id', 'route_id']).
        If empty, rolling is computed globally by date.
    name_tag : str
        Feature family tag used in output column names.
    time_window : int | None
        Number of previous rows in the rolling window. If None, uses expanding
        window up to previous row (via shift(1)).
    agg_func : str | Callable
        Aggregation used for rolling (e.g., 'mean', 'sum', custom callable).
    include_weekends : bool
        Whether weekend rows participate in rolling computation.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, str, str]
        - merged_df: `target_df` with rolling numerator/denominator columns merged
        - rolling_daily: per-day grouped table with rolling columns
        - num_col: numerator label (`failed_deliveries...`)
        - den_col: denominator label (`deliveries...`)
    """
    if target_df is None:
        target_df = compute_df

    group_cols = ["event_date"] + col_names
    required_cols = {"ifFailed", "ifDelivery", "ifFailed_dlvry"}
    missing = [c for c in required_cols if c not in compute_df.columns]
    if missing:
        raise KeyError(f"Missing required columns in compute_df: {missing}")

    # Ensure datetime for grouping/sorting logic.
    if compute_df["event_date"].dtype != "datetime64[ns]":
        compute_df["event_date"] = pd.to_datetime(compute_df["event_date"])

    # 1) Build one row per group/day with daily operational counts.
    agg_daily = compute_df.groupby(group_cols, as_index=False, dropna=False).agg(
        parcels=("ifDelivery", "size"),
        deliveries=("ifDelivery", "sum"),
        pickups=("ifDelivery", lambda s: s.eq(0).sum()),
        failed_stops=("ifFailed", "sum"),
        failed_deliveries=("ifFailed_dlvry", "sum"),
    )

    # Metrics that receive lagged rolling features.
    metric_cols = agg_daily.columns[len(group_cols) :]

    # 2) Add lagged rolling aggregates per group definition.
    # Compute rolling features by subgroup when grouping columns are provided.
    if col_names:
        rolling_daily = (
            agg_daily.groupby(col_names, dropna=False, group_keys=True)
            .apply(
                _compute_rolling_feature,
                time_window=time_window,
                name_tag=name_tag,
                include_weekends=include_weekends,
                metric_cols=metric_cols,
                agg_func=agg_func,
            )
            .reset_index(level=list(range(len(col_names))))
            .reset_index(drop=True)
        )
    else:
        # Global rolling (no subgroup keys).
        rolling_daily = _compute_rolling_feature(
            agg_daily,
            time_window=time_window,
            name_tag=name_tag,
            include_weekends=include_weekends,
            metric_cols=metric_cols,
            agg_func=agg_func,
        ).reset_index(drop=True)

    # Keep naming consistent with the aggregation used above.
    base_suffix = f"_{time_window}d" if time_window is not None else "_xpdng"
    metric_suffix = f"{base_suffix}_{agg_func}_{name_tag}"
    num_col = f"failed_deliveries{metric_suffix}"
    den_col = f"deliveries{metric_suffix}"

    # Keep one row per merge key to prevent row multiplication on merge.
    merge_cols = group_cols + [num_col, den_col]
    rolling_for_merge = rolling_daily[merge_cols].drop_duplicates(subset=group_cols)

    # If columns already exist on target_df, replace them cleanly.
    existing = [c for c in [num_col, den_col] if c in target_df.columns]
    target_base = target_df.drop(columns=existing) if existing else target_df

    merged_df = target_base.merge(rolling_for_merge, on=group_cols, how="left")

    # Compute fail rate safely: NaN when denominator is 0 or missing.
    # f_rate_colname = f"fail_rate{base_suffix}_mean_{name_tag}"
    # rolling_daily[f_rate_colname] = np.divide(
    #     rolling_daily[num_col],
    #     rolling_daily[den_col],
    #     out=np.full(len(rolling_daily), np.nan, dtype="float64"),
    #     where=rolling_daily[den_col].to_numpy() > 0,
    # )

    return merged_df, rolling_daily, num_col, den_col


# col_name = 'FSA'
# tmp = rolling_daily.assign(
#     _pc_freq=rolling_daily[col_name].map(rolling_daily[col_name].value_counts()),
#     _event_date=pd.to_datetime(rolling_daily["event_date"])
# )

# rolling_daily_sorted = rolling_daily.loc[
#     tmp.sort_values(
#         by=["_pc_freq", col_name, "_event_date"],
#         ascending=[False, True, True]
#     ).index
# ]


def _compute_rolling_feature(
    group_df: pd.DataFrame,
    metric_cols: Sequence[str],
    name_tag: str,
    time_window: int | None = None,
    min_per: bool = False,
    include_weekends: bool = True,
    agg_func: str | Callable = "mean",
) -> pd.DataFrame:
    """
    Add lagged rolling means for metric columns within one group.

    Behavior:
    - Rows are sorted by `event_date`.
    - Current row is excluded from its own rolling stats (via shift(1)).
    - include_weekends=True:
      rolling is computed on all rows (row-count window).
    - include_weekends=False:
      rolling is computed on weekday rows only; weekend output remains NaN.

    Parameters
    ----------
    group_df : pd.DataFrame
        One group from groupby.apply(...).
    metric_cols : Sequence[str]
        Input metric columns to roll.
    name_tag : str
        The name of the feature we are computing rolling mean for (e.g., route, terminal, postal_code, ...)
    time_window : int | None
        Number of previous rows. If None, use expanding mean up to previous row.
    min_per : bool
        If true the min number of observations in window required to have a value
        would be equal time_window, meaning that the first 'time_window' rows wouldn't
        have a value, otherwise the min number of obs in window to have a value is 1.
    include_weekends : bool
        Whether weekend rows participate in the rolling computation.
    agg_func : str | Callable
        Aggregating function to be applied on the rolling window (e.g., "mean", "sum", "median", "max", "min").

    Returns
    -------
    pd.DataFrame
        Original group_df with out_cols added.
    """
    base_suffix = f"_{time_window}d" if time_window is not None else f"_xpdng"
    metric_suffix = base_suffix + f"_{agg_func}" + f"_{name_tag}"
    out_cols = [name + metric_suffix for name in metric_cols]

    required_cols = {"event_date", *metric_cols}
    if not include_weekends:
        required_cols.add("is_weekend")

    if "is_weekend" not in group_df.columns:
        group_df["is_weekend"] = group_df["event_date"].dt.day_of_week >= 5

    missing = [c for c in required_cols if c not in group_df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    result = group_df.sort_values("event_date").copy()

    # Select rows used for rolling
    if include_weekends:
        roll_base = result.loc[:, list(metric_cols)]
    else:
        weekday_mask = ~result["is_weekend"]
        roll_base = result.loc[weekday_mask, list(metric_cols)]

    # Compute lagged rolling mean
    if time_window is None:
        rolled = roll_base.expanding(min_periods=1).agg(agg_func).shift(1)
    else:
        if time_window <= 0:
            raise ValueError("`time_window` must be a positive integer or None.")
        rolled = (
            roll_base.rolling(
                window=time_window, min_periods=time_window if min_per else 1
            )
            .agg(agg_func)
            .shift(1)
        )

    # Assign safely by index alignment
    result.loc[:, list(out_cols)] = np.nan
    result.loc[rolled.index, list(out_cols)] = rolled.to_numpy()

    return result
