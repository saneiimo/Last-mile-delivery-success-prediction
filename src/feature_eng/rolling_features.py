from __future__ import annotations
from typing import Sequence, Callable, Literal, List
import numpy as np
import pandas as pd


def _add_rolling_features(
    group_df: pd.DataFrame,
    metric_cols: Sequence[str],
    name_tag: str,
    time_window: int | None = None,
    min_per: bool = False,
    include_weekends: bool = True,
    agg_func: Literal["mean", "sum", "median", "max", "min"] | Callable = "mean",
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
    agg_func : Literal | Callable
        Aggregating function to be applied on the rolling window.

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


def add_rolling_fail_rate(
    df: pd.DataFrame,
    *,
    col_names: List[str],
    name_tag: str,
    time_window: int | None = 7,
    agg_func: str = "sum",
    include_weekends: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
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
    agg_func : Literal | Callable
        Aggregating function to be applied on the rolling window.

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
