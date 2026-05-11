"""Stop-sequence and route-load features for delivery route analysis.

This module provides two families of features, both operating at the
*stop* level (each unique address is one stop):

Stop-sequence features
    Assign each row a 1-based stop order and a normalized route-progress
    ratio within a terminal-route-day.  All parcels at the same stop
    receive the same values.
    See :func:`add_stop_sequence_features` and
    :func:`add_stop_seq_features_in_time_win`.

Route-day load features
    Compute the number of unique stops and the parcel count on a route
    for a given operational day [START_TIME, next START_TIME).
    See :func:`add_route_load_features`.

A stop is defined by the unique combination of address columns in ``STOP_KEY``:
    (street_num_numeric, full_street_name, municip_nam, prov)

Typical usage
-------------
    from src.feature_eng.route_features import (
        add_stop_seq_features_in_time_win,
        add_route_load_features,
    )

    df = add_stop_seq_features_in_time_win(df)
    df = add_route_load_features(df)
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
STOP_KEY: tuple[str, ...] = (
    DEFAULT_ADDRESS_KEY  # (street_num_numeric, full_street_name, municip_nam, prov)
)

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
        df.loc[valid_mask, stop_cols].groupby(stop_cols, sort=False).ngroup()
    )

    # ── Step 2: earliest scan time per stop key ──
    # Work only on valid rows; keep minimum columns.
    work = df.loc[valid_mask, route_day_key + [datetime_col]].copy()
    work["_stop_key"] = stop_key.loc[valid_mask]

    first_scan: pd.Series = work.groupby("_stop_key")[datetime_col].min()

    # ── Step 3: build stop-level frame (one row per stop) for ranking ──
    stop_df = work.drop_duplicates(subset=["_stop_key"])[
        ["_stop_key"] + route_day_key
    ].copy()
    stop_df["_first_scan"] = stop_df["_stop_key"].map(first_scan)

    # Single sort: route-day then first scan time.
    stop_df.sort_values(route_day_key + ["_first_scan"], kind="stable", inplace=True)

    stop_df["_stop_num"] = stop_df.groupby(route_day_key, sort=False).cumcount() + 1
    stop_df["_stop_count"] = stop_df.groupby(route_day_key, sort=False)[
        "_stop_num"
    ].transform("size")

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


def add_route_load_features(
    df: pd.DataFrame,
    num_stops_label: str = "route_num_stops",
    num_parcels_label: str = "route_num_parcels",
    *,
    address_key: tuple[str, ...] | list[str] = STOP_KEY,
    route_key: list[str] | None = None,
    pin_col: str = "pin",
    datetime_col: str = DATETIME_COL,
    start_time: time = START_TIME,
) -> pd.DataFrame:
    """Add route-day load features using operational days [START_TIME, next START_TIME).

    For each operational route-day, computes:

    * ``route_num_stops``       — number of distinct delivery addresses visited.
    * ``log_route_num_stops``   — log1p transform of the above.
    * ``route_num_parcels``     — number of parcel rows attempted (not unique PINs,
                                  since the same PIN may appear at different addresses).
    * ``log_route_num_parcels`` — log1p transform of the above.

    The operational day mirrors ``_add_route_daily_load_in_operational_day``:
    timestamps are shifted back by *start_time* and floored to the calendar
    date, so events from ``start_time`` to the next day's ``start_time`` are
    treated as one route-day.

    Uses the same ``ngroup()``-based encoding as :func:`add_stop_sequence_features`
    to reduce composite stop-key comparisons to a single integer hash pass,
    keeping memory and CPU cost linear in the number of rows.

    Parameters
    ----------
    df:
        Row-level delivery attempts.  Must contain *pin_col*, *datetime_col*,
        all columns in *route_key*, and all columns in *address_key*.
    num_stops_label:
        Output column name for the unique stop count per operational route-day.
    num_parcels_label:
        Output column name for the parcel row count per operational route-day.
    address_key:
        Column names that together identify one unique stop.
    route_key:
        Non-date columns that identify one route (default: ``["terminal_id", "route_id"]``).
        The operational-day component is computed internally from *datetime_col*.
    pin_col:
        Column holding the parcel identifier (PIN).
    datetime_col:
        Column holding the event timestamp.
    start_time:
        Start of the operational day.  Events from ``start_time`` to the next
        day's ``start_time`` are grouped together.

    Returns
    -------
    pd.DataFrame
        Input df with *num_stops_label*, ``log_<num_stops_label>``,
        *num_parcels_label*, and ``log_<num_parcels_label>`` added (no copy).
        Rows with any NaN in *address_key* are excluded from the stop count.
    """
    if route_key is None:
        route_key = ["terminal_id", "route_id"]

    address_key = list(address_key)
    required_cols = [pin_col, datetime_col] + route_key + address_key
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"add_route_load_features: missing columns {missing}.\n"
            "Ensure address parsing has been run before calling this function."
        )

    if not pd.api.types.is_datetime64_any_dtype(df[datetime_col]):
        df = df.copy()
        df[datetime_col] = pd.to_datetime(
            df[datetime_col].astype("string").str.strip(),
            format=EVENT_DATETIME_FORMAT,
            errors="raise",
        )

    # Operational day: shift by start_time and floor to calendar date —
    # identical to _add_route_daily_load_in_operational_day.
    start_offset = pd.Timedelta(
        hours=start_time.hour, minutes=start_time.minute, seconds=start_time.second
    )
    df["_op_day_tmp"] = (df[datetime_col] - start_offset).dt.floor("D")
    route_day_key = ["_op_day_tmp"] + route_key

    # ── Stop count: encode (op-day, route, stop) as a single integer ──────
    # Rows with any NaN in address_key get NaN stop_key and are excluded from
    # the nunique count (pandas groupby.nunique skips NaN by default).
    stop_cols = route_day_key + address_key
    valid_mask = df[address_key].notna().all(axis=1)
    stop_key = pd.Series(np.nan, index=df.index, dtype="float64")
    stop_key[valid_mask] = (
        df.loc[valid_mask, stop_cols]
        .groupby(stop_cols, sort=False)
        .ngroup()
        .astype("float64")
    )

    df["_stop_key_tmp"] = stop_key
    df[num_stops_label] = df.groupby(route_day_key)["_stop_key_tmp"].transform(
        "nunique"
    )
    df["log_" + num_stops_label] = np.log1p(df[num_stops_label])

    # ── Parcel count: row count per operational route-day ─────────────────
    # Uses transform("count") rather than nunique because the same PIN can
    # appear at different addresses on the same day (valid distinct attempts).
    df[num_parcels_label] = df.groupby(route_day_key)[pin_col].transform("count")
    df["log_" + num_parcels_label] = np.log1p(df[num_parcels_label])

    df.drop(columns=["_stop_key_tmp", "_op_day_tmp"], inplace=True)

    return df
