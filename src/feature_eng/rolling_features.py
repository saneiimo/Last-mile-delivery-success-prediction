from __future__ import annotations
from itertools import groupby
from collections.abc import Callable, Mapping, MutableSequence, Sequence

import numpy as np
import pandas as pd
from src.config.config import ROLLING_FEATURES, TIME_WINDOWS, GLOBAL_PRIOR_KEY, ALPHA


# ---------------------------------------------------------------------------
# Public pipeline entry point
# ---------------------------------------------------------------------------
def build_rolled_smoothed_fail_rates(
    df: pd.DataFrame,
    *,
    jobs: list[dict[str, object]] | None = None,
    agg_func: str | Callable = "sum",
    include_weekends: bool = False,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """
    Apply all rolling-fail-rate jobs, then add smoothed (Bayesian) fail-rate columns.

    Steps
    -----
    1. Group `jobs` by ``name_tag`` (requires jobs sorted by ``name_tag`` so each
       group is contiguous).
    2. For each feature family, run every job in that group on ``df`` via
       ``_add_rolling_fail_rate``.
    3. After every rolling job has run, call ``add_smoothed_fail_rates`` once with
       the full ``jobs`` list.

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
        callable accepted by pandas ``.agg``).
    include_weekends
        Whether weekend rows participate in rolling windows.

    Returns
    -------
    tuple[pd.DataFrame, list[str], list[str], list[str]]
        Updated ``df`` and the three label lists returned by
        ``add_smoothed_fail_rates``.
    """
    print(" - Adding Rolling Features")
    if jobs is None:
        jobs = _create_rolling_jobs()
    else:
        # itertools.groupby only merges *consecutive* equal keys; sort by name_tag.
        jobs = sorted(jobs, key=lambda j: j["name_tag"])

    for feature_name, group in groupby(jobs, key=lambda j: j["name_tag"]):
        print(f"\t\t--> Starting to add rolling features for {feature_name}.")
        for job in group:
            df, *_rest = _add_rolling_fail_rate(
                df,
                name_tag=job["name_tag"],
                col_names=job["col_names"],
                time_window=job["time_window"],
                agg_func=agg_func,
                include_weekends=include_weekends,
            )
        print(f"\t\t--> Finished adding rolling features for {feature_name}.\n")

    df, delivery_labels, failed_labels, rate_labels = _add_smoothed_fail_rates(
        df=df,
        jobs=jobs,
    )
    print("\tFinished adding smoothed (Bayesian) fail rates.")
    print("✓ Feature engineering finished successfully.\n")
    return df, delivery_labels, failed_labels, rate_labels


# ---------------------------------------------------------------------------
# Shared private helpers
# ---------------------------------------------------------------------------


def _add_smoothed_fail_rates(
    df: pd.DataFrame,
    jobs: Sequence[dict[str, object]],
    alpha_by_feature: Mapping[str, float] = ALPHA,
    global_key: str = GLOBAL_PRIOR_KEY,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """
    Add global and subgroup smoothed fail-rate columns to `df`.
    Uses the global rolling fail rate as a prior and returns the updated
    dataframe together with the generated column labels for total deliveries,
    failed deliveries, and fail rates.
    """

    out = df.copy()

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

    # Find the single global job used to define the prior fail rate.
    global_jobs = [job for job in jobs if job["name_tag"] == global_key]
    if len(global_jobs) != 1:
        raise ValueError(
            f"Expected exactly one `{global_key}` job, found {len(global_jobs)}."
        )

    global_job = global_jobs[0]
    global_total_col = str(global_job["tot_deliveries_label"])
    global_failed_col = str(global_job["failed_deliveries_label"])
    global_output_col = str(global_job["smoothed_fail_rate_label"])

    missing_global_cols = [
        col for col in [global_failed_col, global_total_col] if col not in out.columns
    ]
    if missing_global_cols:
        raise KeyError(f"Missing global columns in dataframe: {missing_global_cols}")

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
    # Add one smoothed fail-rate column per non-global job.
    for job in jobs:
        name_tag = str(job["name_tag"])
        if name_tag == global_key:
            continue

        total_col = str(job["tot_deliveries_label"])
        failed_col = str(job["failed_deliveries_label"])
        output_col = str(job["smoothed_fail_rate_label"])
        alpha = float(alpha_by_feature[name_tag])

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

    return out, tot_del_labels, failed_del_labels, fail_rate_labels


def _create_rolling_jobs(
    rolling_features: dict[str, list[str]] = ROLLING_FEATURES,
    time_windows: list[int | None] = TIME_WINDOWS,
    global_key: str = GLOBAL_PRIOR_KEY,
    agg_func: str = "sum",
) -> list[dict[str, str | list[str] | int | None]]:
    """
    Build job configs for rolling-feature runs.

    `rolling_features` maps each `name_tag` to the list of `col_names`
    later passed to `add_rolling_fail_rate()`. `time_windows` contains
    the `time_window` values to compute for each feature definition.
    `global_key` is the feature name that should only use `time_window=None`.
    """
    output = []

    for name, cols in rolling_features.items():
        windows = [None] if name == global_key else time_windows
        for window in windows:
            base_suffix = f"_{window}d" if window is not None else "_xpdng"
            metric_suffix = f"{base_suffix}_{agg_func}_{name}"
            smoothed_fail_rate_label = f"fail_rate{base_suffix}_mean_{name}"

            failed_deliveries_label = f"failed_deliveries{metric_suffix}"
            tot_deliveries_label = f"deliveries{metric_suffix}"
            output.append(
                {
                    "name_tag": name,
                    "col_names": cols,
                    "time_window": window,
                    "tot_deliveries_label": tot_deliveries_label,
                    "failed_deliveries_label": failed_deliveries_label,
                    "smoothed_fail_rate_label": smoothed_fail_rate_label,
                }
            )

    return sorted(output, key=lambda j: j["name_tag"])


def _add_rolling_fail_rate(
    df: pd.DataFrame,
    *,
    col_names: list[str],
    name_tag: str,
    time_window: int | None = 7,
    agg_func: str | Callable = "mean",
    include_weekends: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """
    Build daily rolling features and merge fail-rate back to row-level df.
    Although the input dataframe is sorted by event_date, rolling windows are computed
    by row order, not calendar dates. For example, a 3-day rolling value on Friday will
    use Monday, Tuesday, and Thursday if Wednesday is missing.

    Parameters
    ----------
    col_names : List[str]
        The name of the features we are computing rolling mean for (e.g., ['terminal_id', 'route_id'])
        This functions group rows based on ["event_date"] + col_names
    name_tag : str
        Used for naming the output metrics
    time_window : int | None
        Number of previous rows. If None, use expanding mean up to previous row.
    min_per : bool
        If true the min number of observations in window required to have a value
        would be equal time_window, meaning that the first 'time_window' rows wouldn't
        have a value, otherwise the min number of obs in window to have a value is 1.
    include_weekends : bool
        - include_weekends=True:
            rolling is computed on all rows (row-count window).
        - include_weekends=False:
            rolling is computed on weekday rows only; weekend output remains NaN.
    agg_func : str | Callable
        Aggregating function to be applied on the rolling window (e.g., "mean", "sum", "median", "max", "min")

    Returns
    -------
    df_out : pd.DataFrame
        Input df with fail-rate feature merged in.
    rolling_daily : pd.DataFrame
        Route-day dataframe with rolling features.
    f_rate_colname : str
        Name of the merged fail-rate column. Depends on name_tag and
        time_window would be f"fail_rate{base_suffix}_mean_{name_tag}"
        e.g., name_tag = 'terminal' and time_window = '7d' then the column name
        would be 'fail_rate_7d_mean_terminal'
    """

    group_cols = ["event_date"] + col_names
    required_cols = {"ifFailed", "ifDelivery", "ifFailed_dlvry"}
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    if df["event_date"].dtype != "datetime64[ns]":
        df["event_date"] = pd.to_datetime(df["event_date"])

    # 1) Build one row per route-day with daily operational counts.
    agg_daily = df.groupby(group_cols, as_index=False, dropna=False).agg(
        parcels=("ifFailed", "size"),
        deliveries=("ifDelivery", "sum"),  # assumes ifDelivery in {0,1}
        pickups=(
            "ifDelivery",
            lambda s: s.eq(0).sum(),
        ),  # avoids counting NaN as pickup
        failed_stops=("ifFailed", "sum"),
        failed_deliveries=("ifFailed_dlvry", "sum"),
    )

    # Metrics that will receive lagged rolling features.
    metric_cols = agg_daily.columns[len(group_cols) :]

    # 2) Add lagged rolling aggregates per col_names.
    # Compute rolling features by subgroup when grouping columns are provided.
    if col_names:
        rolling_daily = (
            agg_daily.groupby(col_names, dropna=False, group_keys=True)
            .apply(
                _add_rolling_features,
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
        # With no grouping columns, compute a single global rolling series.
        rolling_daily = _add_rolling_features(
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
    f_rate_colname = f"fail_rate{base_suffix}_mean_{name_tag}"

    num_col = f"failed_deliveries{metric_suffix}"
    den_col = f"deliveries{metric_suffix}"

    # # 3) Compute fail rate safely: NaN when denominator is 0 or missing.
    # rolling_daily[f_rate_colname] = np.divide(
    #     rolling_daily[num_col],
    #     rolling_daily[den_col],
    #     out=np.full(len(rolling_daily), np.nan, dtype="float64"),
    #     where=rolling_daily[den_col].to_numpy() > 0,
    # )

    # # 4) Merge route-day rolling fail rate back to row-level data.
    # df_out = df.merge(
    #     rolling_daily[group_cols + [f_rate_colname, den_col]],
    #     on=group_cols,
    #     how="left",
    # )

    # 3) Compute fail rate safely: NaN when denominator is 0 or missing.
    rolling_daily[f_rate_colname] = np.divide(
        rolling_daily[num_col],
        rolling_daily[den_col],
        out=np.full(len(rolling_daily), np.nan, dtype="float64"),
        where=rolling_daily[den_col].to_numpy() > 0,
    )

    # 4) Merge route-day rolling fail rate back to row-level data.
    df_out = df.merge(
        rolling_daily[group_cols + [num_col, den_col]],
        on=group_cols,
        how="left",
    )
    return df_out, rolling_daily, num_col, den_col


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


def _add_rolling_features(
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
