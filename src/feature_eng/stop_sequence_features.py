"""Stop-wise route sequence features.

Unlike the parcel-wise ``add_route_sequence_features`` in feature_main.py,
which assigns a sequence number to every *parcel scan*, the functions here
treat each unique address as one *stop* and assign stop order within a
terminal-route-day.  All parcels at the same stop receive the same
``stop_num`` and ``route_progress_ratio``.

A stop is the unique combination of:
    (street_num_numeric, full_street_name, municip_nam, prov)

Typical usage (mirrors the parcel-wise counterpart in preprocessing.py)
-----------------------------------------------------------------------
    from src.feature_eng.stop_sequence_features import (
        add_stop_sequence_features,
        add_stop_seq_features_in_time_win,
    )

    df = add_stop_seq_features_in_time_win(
        df,
        stop_num_label="stop_num",
        route_prog_label="route_progress_ratio",
    )
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from datetime import time

from src.config.config import (
    DATETIME_COL,
    EVENT_DATETIME_FORMAT,
    START_TIME,
    END_TIME,
)
from src.data_loader.dedup_temporal import DEFAULT_ADDRESS_KEY
from src.data_loader.preprocessing import filter_by_time_window

# Columns that define a unique stop (address-level identity).
STOP_KEY: tuple[str, ...] = DEFAULT_ADDRESS_KEY  # (street_num_numeric, full_street_name, municip_nam, prov)

# Columns that define a route on a given calendar day.
ROUTE_DAY_KEY: list[str] = ["event_date", "terminal_id", "route_id"]


def add_stop_sequence_features(
    df: pd.DataFrame,
    stop_num_label: str = "stop_num",
    route_prog_label: str = "route_progress_ratio",
    *,
    address_key: tuple[str, ...] | list[str] = STOP_KEY,
    route_day_key: list[str] = ROUTE_DAY_KEY,
    datetime_col: str = DATETIME_COL,
) -> pd.DataFrame:
    """Assign stop-level sequence features to every row in *df*.

    Algorithm
    ---------
    1. Encode the composite (route-day, stop) key as a single integer via
       ``ngroup()`` — one hash pass over all key columns, no string joins.
    2. For each route-day, find the earliest scan time per stop.
    3. Rank stops by first-scan time within each route-day → ``stop_num``.
    4. Normalize to [0, 1] → ``route_progress_ratio``.
    5. Write features back to *df* via ``map()`` on the integer stop key —
       O(n) lookup, no merge/join.

    This avoids a multi-column string merge on the full frame, which is the
    dominant cost at 5-6 M rows.

    Parameters
    ----------
    df:
        Row-level delivery attempts.  Must contain *datetime_col*,
        all columns in *route_day_key*, and all columns in *address_key*.
    stop_num_label:
        Output column name for the 1-based stop order.
    route_prog_label:
        Output column name for the normalized stop position within the route.
    address_key:
        Column names that together identify one unique stop.
    route_day_key:
        Column names that identify one route on one calendar day.
    datetime_col:
        Column holding the event timestamp.

    Returns
    -------
    pd.DataFrame
        Input df with *stop_num_label* and *route_prog_label* added (no copy).
        Rows with any NaN in *address_key* receive NaN for both features.
    """
    address_key = list(address_key)
    stop_cols = route_day_key + address_key
    required_cols = [datetime_col] + stop_cols
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"add_stop_sequence_features: missing columns {missing}.\n"
            "Ensure address parsing has been run before calling this function."
        )

    # Ensure datetime column is parsed — avoid a copy if already correct dtype.
    if not pd.api.types.is_datetime64_any_dtype(df[datetime_col]):
        df = df.copy()
        df[datetime_col] = pd.to_datetime(
            df[datetime_col].astype("string").str.strip(),
            format=EVENT_DATETIME_FORMAT,
            errors="raise",
        )

    if "event_date" not in df.columns:
        df["event_date"] = df[datetime_col].dt.normalize()

    # ── Step 1: encode (route-day, stop) as one integer — single hash pass ──
    # Rows with any null in address_key get code -1.
    valid_mask = df[address_key].notna().all(axis=1)

    stop_key = pd.Series(-1, index=df.index, dtype="int64")
    stop_key[valid_mask] = (
        df.loc[valid_mask, stop_cols]
        .groupby(stop_cols, sort=False)
        .ngroup()
    )

    # ── Step 2: earliest scan time per stop key ──
    # Work only on valid rows; keep minimum columns.
    work = df.loc[valid_mask, route_day_key + [datetime_col]].copy()
    work["_stop_key"] = stop_key.loc[valid_mask]

    first_scan: pd.Series = work.groupby("_stop_key")[datetime_col].min()

    # ── Step 3: build stop-level frame (one row per stop) for ranking ──
    stop_df = (
        work.drop_duplicates(subset=["_stop_key"])
        [["_stop_key"] + route_day_key]
        .copy()
    )
    stop_df["_first_scan"] = stop_df["_stop_key"].map(first_scan)

    # Single sort: route-day then first scan time.
    stop_df.sort_values(route_day_key + ["_first_scan"], kind="stable", inplace=True)

    stop_df["_stop_num"] = stop_df.groupby(route_day_key, sort=False).cumcount() + 1
    stop_df["_stop_count"] = (
        stop_df.groupby(route_day_key, sort=False)["_stop_num"].transform("size")
    )

    # ── Step 4: route_progress_ratio on the stop frame ──
    denom = (stop_df["_stop_count"] - 1).to_numpy()
    stop_df["_route_prog"] = np.divide(
        stop_df["_stop_num"] - 1,
        denom,
        out=np.zeros(len(stop_df), dtype="float64"),
        where=denom > 0,
    )

    # ── Step 5: map back via integer key — O(n), no merge ──
    stop_num_map: pd.Series = stop_df.set_index("_stop_key")["_stop_num"]
    route_prog_map: pd.Series = stop_df.set_index("_stop_key")["_route_prog"]

    df[stop_num_label] = stop_key.map(stop_num_map).astype("float64")
    df[route_prog_label] = stop_key.map(route_prog_map).astype("float64")
    # Rows with stop_key == -1 (invalid address) map to NaN automatically.

    return df


def add_stop_seq_features_in_time_win(
    df: pd.DataFrame,
    stop_num_label: str = "stop_num",
    route_prog_label: str = "route_progress_ratio",
    *,
    start_time: time | None = START_TIME,
    end_time: time | None = END_TIME,
    address_key: tuple[str, ...] | list[str] = STOP_KEY,
    route_day_key: list[str] = ROUTE_DAY_KEY,
    datetime_col: str = DATETIME_COL,
) -> pd.DataFrame:
    """Add stop sequence features from a time-windowed copy back to all rows.

    Mirrors ``_add_route_seq_features_in_time_win`` in preprocessing.py, but
    operates at the *stop* level rather than the *parcel* level.

    The stop ordering is computed only on scans that fall inside the delivery
    time window (``start_time`` to ``end_time``).  Rows outside the window are
    kept in the output but receive NaN for both sequence columns.

    Parameters
    ----------
    df:
        Full, unfiltered DataFrame.
    stop_num_label:
        Output column name for the 1-based stop order.
    route_prog_label:
        Output column name for the normalized stop position.
    start_time / end_time:
        Time-of-day bounds for the delivery window.  Pass ``None`` to leave
        a side of the interval unbounded.
    address_key:
        Columns that uniquely identify one stop.
    route_day_key:
        Columns that identify one route on one calendar day.
    datetime_col:
        Column holding the event timestamp.

    Returns
    -------
    pd.DataFrame
        All original rows with *stop_num_label* and *route_prog_label* added.
        Rows outside the time window receive NaN for both columns.
    """
    # Initialize output columns as NaN — rows outside the window stay NaN.
    df[stop_num_label] = pd.Series(index=df.index, dtype="float64")
    df[route_prog_label] = pd.Series(index=df.index, dtype="float64")

    filtered = filter_by_time_window(
        df,
        start_time=start_time,
        end_time=end_time,
        datetime_col=datetime_col,
    )

    filtered = add_stop_sequence_features(
        filtered,
        stop_num_label=stop_num_label,
        route_prog_label=route_prog_label,
        address_key=address_key,
        route_day_key=route_day_key,
        datetime_col=datetime_col,
    )

    df.loc[filtered.index, stop_num_label] = filtered[stop_num_label].values
    df.loc[filtered.index, route_prog_label] = filtered[route_prog_label].values

    return df
