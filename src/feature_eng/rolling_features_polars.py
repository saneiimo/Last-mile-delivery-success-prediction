"""
Polars-accelerated rolling feature computation.

Drop-in replacement for ``add_rolling_fail_rates`` / ``add_rolling_fail_rates_copy``
from ``rolling_features.py``.  Accepts a pandas DataFrame, does all heavy
computation in Polars (Rust/Arrow), and returns a pandas DataFrame so
downstream code is unaffected.
"""
from __future__ import annotations

from itertools import groupby
from collections.abc import Callable

import numpy as np
import pandas as pd
import polars as pl

from src.config.config import (
    ROLLING_FEATURES,
    ROLLING_DROP_POLICY,
    TIME_WINDOWS,
)


# Re-export helpers that callers may need.
from src.feature_eng.rolling_features import (  # noqa: F401
    _create_rolling_jobs,
    smooth_fail_rates,
    add_logit_and_se,
)

from src.data_loader.preprocessing import drop_bad_addresses

# ── public entry point ────────────────────────────────────────────────────


def add_rolling_fail_rates_polars(
    df: pd.DataFrame,
    *,
    jobs: list[dict[str, object]] | None = None,
    agg_func: str | Callable = "sum",
    include_weekends: bool = False,
) -> pd.DataFrame:
    """
    Polars-accelerated version of ``add_rolling_fail_rates``.

    Parameters & return value are identical to the original so it can be
    swapped in without changing any downstream code.
    """
    print(" - Adding Rolling Features (polars)")
    if jobs is None:
        jobs = _create_rolling_jobs()
    else:
        jobs = sorted(jobs, key=lambda j: j["name_tag"])

    # Ensure datetime dtype before anything else.
    if df["event_date"].dtype != "datetime64[ns]":
        df["event_date"] = pd.to_datetime(df["event_date"])

    good_df = drop_bad_addresses(df=df, street_colname='street_nam', street_num_stat_colname='street_num_status', OK_stat_name='OK')


    for feature_name, group in groupby(jobs, key=lambda j: j["name_tag"]):
        print(f"\t\t--> Starting to add rolling features for {feature_name}.")

        group_list = list(group)
        drop_bad = bool(group_list[0].get("drop_bad_addresses_for_rolling", False))
        compute_df = good_df if drop_bad else df
        col_names: list[str] = group_list[0]["col_names"]
        group_cols = ["event_date"] + col_names

        # ── Step 1: aggregate daily (pandas → polars) ─────────────────
        agg_daily_pl = _aggregate_daily_polars(compute_df, group_cols)

        # Filter weekends if needed.
        if not include_weekends:
            agg_daily_pl = agg_daily_pl.with_columns(
                (pl.col("event_date").dt.weekday() >= 6).alias("is_weekend")
            )
        # Sort once.
        sort_cols = col_names + ["event_date"] if col_names else ["event_date"]
        agg_daily_pl = agg_daily_pl.sort(sort_cols)

        # ── Step 2: rolling for ALL time windows ──────────────────────
        metric_cols = ["deliveries", "failed_deliveries"]
        all_rolling_cols: list[str] = []

        for job in group_list:
            tw = job["time_window"]
            base_suffix = f"_{tw}d" if tw is not None else "_xpdng"
            metric_suffix = f"{base_suffix}_{agg_func}_{feature_name}"

            rolled_pl = _compute_rolling_polars(
                agg_daily_pl,
                metric_cols=metric_cols,
                col_names=col_names,
                time_window=tw,
                agg_func=agg_func,
                include_weekends=include_weekends,
            )
            # Rename metric cols to final names.
            rename_map = {m: f"{m}{metric_suffix}" for m in metric_cols}
            rolled_pl = rolled_pl.rename(rename_map)

            new_names = list(rename_map.values())
            agg_daily_pl = agg_daily_pl.with_columns(
                [rolled_pl[n].alias(n) for n in new_names]
            )
            all_rolling_cols.extend(new_names)

        # ── Step 3: single merge back onto pandas df ──────────────────
        merge_cols = group_cols + all_rolling_cols
        rolling_pd = (
            agg_daily_pl.select(merge_cols)
            .unique(subset=group_cols)
            .to_pandas()
        )

        existing = [c for c in all_rolling_cols if c in df.columns]
        if existing:
            df = df.drop(columns=existing)

        df = df.merge(rolling_pd, on=group_cols, how="left")
        print(f"\t\t--> Finished adding rolling features for {feature_name}.\n")

    print("Rolling features added successfully (polars).\n")
    # Intentionally no df.copy() here: consolidating all merge-accumulated
    # blocks into a single contiguous array requires allocating the full df
    # size again and fails with MemoryError on large datasets.  Fragmented
    # blocks are already in memory and functionally correct.
    return df


# ── helpers ───────────────────────────────────────────────────────────────


def _aggregate_daily_polars(
    compute_df: pd.DataFrame,
    group_cols: list[str],
) -> pl.DataFrame:
    """Aggregate row-level data to one row per (group × day) in Polars."""
    # Convert only the columns we need to Polars.
    needed = list(set(group_cols + ["ifDelivery", "ifFailed", "ifFailed_dlvry"]))
    plf = pl.from_pandas(compute_df[needed])

    agg_daily = plf.group_by(group_cols).agg(
        pl.col("ifDelivery").count().alias("parcels"),
        pl.col("ifDelivery").sum().alias("deliveries"),
        pl.col("ifFailed").sum().alias("failed_stops"),
        pl.col("ifFailed_dlvry").sum().alias("failed_deliveries"),
    ).with_columns(
        (pl.col("parcels") - pl.col("deliveries")).alias("pickups"),
    )
    return agg_daily


def _compute_rolling_polars(
    agg_daily: pl.DataFrame,
    *,
    metric_cols: list[str],
    col_names: list[str],
    time_window: int | None,
    agg_func: str | Callable = "sum",
    include_weekends: bool = True,
) -> pl.DataFrame:
    """
    Vectorised grouped rolling in Polars.

    Semantics match the original:
    - row-count based window (not calendar-time based)
    - shift(1) to exclude the current day
    - weekends get null when include_weekends=False
    """
    # Filter weekends if needed.
    if not include_weekends and "is_weekend" in agg_daily.columns:
        work = agg_daily.filter(~pl.col("is_weekend"))
    else:
        work = agg_daily

    # Build rolling expressions for each metric.
    agg_fn = _polars_agg_func(agg_func)
    rolled_exprs = []
    for m in metric_cols:
        if time_window is None:
            # Expanding = cum_agg, then shift.
            expr = agg_fn(m, expanding=True).shift(1).alias(m)
        else:
            expr = agg_fn(m, window=time_window).shift(1).alias(m)
        rolled_exprs.append(expr)

    if col_names:
        result = work.with_columns(
            [e.over(col_names) for e in rolled_exprs]
        )
    else:
        result = work.with_columns(rolled_exprs)

    # If we filtered weekends, we need to join back to get nulls for weekend rows.
    if not include_weekends and "is_weekend" in agg_daily.columns:
        # Build a frame with just the rolling cols + a row‐index for joining.
        result_subset = result.select(
            [pl.col("__row_idx__")] + [pl.col(m) for m in metric_cols]
        ) if "__row_idx__" in result.columns else None

        # Simpler approach: use the original index. Add row numbers to both.
        agg_with_idx = agg_daily.with_row_index("__idx__")
        work_with_idx = agg_with_idx.filter(~pl.col("is_weekend"))

        rolled_work = work_with_idx.with_columns(
            [e.over(col_names) for e in rolled_exprs]
        ) if col_names else work_with_idx.with_columns(rolled_exprs)

        # Rejoin onto full frame.
        rolled_subset = rolled_work.select(
            [pl.col("__idx__")] + [pl.col(m) for m in metric_cols]
        )
        full = agg_with_idx.drop(metric_cols).join(
            rolled_subset, on="__idx__", how="left"
        ).drop("__idx__")
        return full.select(metric_cols)

    return result.select(metric_cols)


def _polars_agg_func(agg_func: str | Callable):
    """Return a callable that builds the right polars rolling expression."""
    if isinstance(agg_func, str):
        name = agg_func.lower()
    else:
        raise ValueError(
            "Polars rolling only supports string agg_func names "
            f"(sum, mean, min, max, median), got {agg_func!r}"
        )

    def _build(col: str, window: int | None = None, expanding: bool = False):
        c = pl.col(col)
        if expanding:
            # Polars cum_sum / cum_mean etc.
            if name == "sum":
                return c.cum_sum()
            elif name == "mean":
                return c.cum_mean()
            elif name == "min":
                return c.cum_min()
            elif name == "max":
                return c.cum_max()
            elif name == "median":
                # No built-in cum_median; fall back to rolling with large window.
                return c.rolling_median(window_size=10**9, min_samples=1)
            else:
                raise ValueError(f"Unsupported expanding agg: {name}")
        else:
            if name == "sum":
                return c.rolling_sum(window_size=window, min_samples=1)
            elif name == "mean":
                return c.rolling_mean(window_size=window, min_samples=1)
            elif name == "min":
                return c.rolling_min(window_size=window, min_samples=1)
            elif name == "max":
                return c.rolling_max(window_size=window, min_samples=1)
            elif name == "median":
                return c.rolling_median(window_size=window, min_samples=1)
            else:
                raise ValueError(f"Unsupported rolling agg: {name}")

    return _build
