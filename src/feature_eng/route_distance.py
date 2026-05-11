"""Route distance feature engineering.

Computes the total distance (km) travelled on each route-day,
approximating the route as a sequence of ordered stops traversed
in a Manhattan (N-S then E-W) fashion using the Haversine formula
for geodesic accuracy.

Pipeline
--------
1. Filter rows to the delivery time window [start_time, end_time].
2. Deduplicate near-simultaneous scans at the same address with
   :func:`~src.data_loader.dedup_temporal.dedup_temporal_duplicates`,
   so each surviving row represents one unique stop visit.
3. Order surviving stops by scan time within each route-day.
4. Compute the Manhattan-Haversine segment distance between each
   consecutive stop pair — fully vectorised, no Python loops.
5. Sum segment distances per route-day and broadcast the result back
   to every row in the original (full) DataFrame.

Manhattan-Haversine decomposition
----------------------------------
For each consecutive stop pair (lat1, lon1) → (lat2, lon2)::

    lat_mid = (lat1 + lat2) / 2
    d_ns    = R · |Δlat|                                         (meridional arc)
    d_ew    = R · 2 · arcsin(|cos(lat_mid) · sin(Δlon / 2)|)    (parallel arc)
    d       = d_ns + d_ew

where R = 6 371.009 km (mean Earth radius, WGS-84).

Typical usage
-------------
    from src.feature_eng.route_distance import add_route_distance

    df = add_route_distance(df)   # adds "route_len_km" to every row
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from datetime import time

from src.config.config import DATETIME_COL, EVENT_DATETIME_FORMAT, START_TIME, END_TIME
from src.data_loader.dedup_temporal import (
    dedup_temporal_duplicates,
    DEFAULT_ADDRESS_KEY,
    OUTCOME_COL,
)
from src.data_loader.preprocessing import filter_by_time_window

# ── Constants ─────────────────────────────────────────────────────────────────

_EARTH_RADIUS_KM: float = 6_371.009  # mean Earth radius, WGS-84
_DEFAULT_ROUTE_DAY_KEY: list[str] = ["event_date", "terminal_id", "route_id"]


# ── Private Haversine helper ──────────────────────────────────────────────────


def _manhattan_haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Vectorised Manhattan-Haversine distance (N-S + E-W) in km.

    Decomposes the path between two points into independent north-south
    and east-west components, each computed with the Haversine formula so
    angular coordinates are handled correctly on the sphere.

    N-S component (Δlon = 0)
        The Haversine formula with Δlon = 0 simplifies exactly to
        ``R · |Δlat|``, the length of the meridional arc.

    E-W component (Δlat = 0, evaluated at midpoint latitude)
        ``R · 2 · arcsin(|cos(lat_mid) · sin(Δlon / 2)|)``

    Parameters
    ----------
    lat1, lon1 :
        Origin coordinates in decimal degrees.
    lat2, lon2 :
        Destination coordinates in decimal degrees.

    Returns
    -------
    np.ndarray
        Manhattan-Haversine distance in km. NaN inputs propagate to NaN output.
    """
    lat1_r = np.radians(lat1)
    lat2_r = np.radians(lat2)
    lat_mid = 0.5 * (lat1_r + lat2_r)
    dlat = lat2_r - lat1_r
    dlon = np.radians(lon2 - lon1)

    # N-S: exact meridional arc length
    d_ns = _EARTH_RADIUS_KM * np.abs(dlat)

    # E-W: Haversine restricted to a parallel arc at the midpoint latitude.
    # np.clip guards against floating-point rounding just outside [-1, 1].
    arg = np.clip(np.abs(np.cos(lat_mid) * np.sin(0.5 * dlon)), 0.0, 1.0)
    d_ew = _EARTH_RADIUS_KM * 2.0 * np.arcsin(arg)

    return d_ns + d_ew


# ── Public API ────────────────────────────────────────────────────────────────


def add_route_distance(
    df: pd.DataFrame,
    dist_label: str = "route_len_km",
    *,
    lat_col: str = "gps_latitude",
    lon_col: str = "gps_longitude",
    address_key: tuple[str, ...] | list[str] = DEFAULT_ADDRESS_KEY,
    route_day_key: list[str] | None = None,
    datetime_col: str = DATETIME_COL,
    outcome_col: str = OUTCOME_COL,
    start_time: time | None = START_TIME,
    end_time: time | None = END_TIME,
    temporal_radius: pd.Timedelta | str = "30s",
) -> pd.DataFrame:
    """Add total route distance (km) per route-day to every row in *df*.

    For each route-day the surviving stops are ordered by scan time; the
    total distance is the sum of Manhattan-Haversine segment distances
    between consecutive stops.  The result is broadcast back so every row
    belonging to the same route-day receives the same value.

    Parameters
    ----------
    df :
        Row-level delivery attempts. Must contain *lat_col*, *lon_col*,
        *datetime_col*, *outcome_col*, all columns in *route_day_key*
        (``event_date`` is derived from *datetime_col* if absent), and
        all columns in *address_key*.
    dist_label :
        Name of the output column added to *df*.
    lat_col / lon_col :
        GPS coordinate columns in decimal degrees.
    address_key :
        Columns that together identify one unique stop.
    route_day_key :
        Columns defining one route on one calendar day.
        Defaults to ``["event_date", "terminal_id", "route_id"]``.
    datetime_col :
        Event timestamp column.
    outcome_col :
        Binary outcome column required by :func:`dedup_temporal_duplicates`.
    start_time / end_time :
        Delivery window bounds.  Only scans within this window contribute
        to the distance calculation.
    temporal_radius :
        Passed to :func:`dedup_temporal_duplicates`; consecutive scans at
        the same address within this radius are collapsed to one stop.

    Returns
    -------
    pd.DataFrame
        Input *df* with *dist_label* added (no full-frame copy).
        Route-days with no valid in-window data receive NaN.
        Stop segments with NaN coordinates contribute 0 to the route total.
    """
    if route_day_key is None:
        route_day_key = _DEFAULT_ROUTE_DAY_KEY

    address_key = list(address_key)

    # ── Validate columns (event_date may be derived from datetime_col) ────
    required = (
        [lat_col, lon_col, datetime_col, outcome_col]
        + address_key
        + [c for c in route_day_key if c != "event_date"]
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"add_route_distance: missing columns {missing}.\n"
            "Ensure preprocessing and address parsing have been run first."
        )

    # ── Parse datetime; derive event_date if absent ────────────────────────
    if not pd.api.types.is_datetime64_any_dtype(df[datetime_col]):
        df = df.copy()
        df[datetime_col] = pd.to_datetime(
            df[datetime_col].astype("string").str.strip(),
            format=EVENT_DATETIME_FORMAT,
            errors="raise",
        )

    if "event_date" not in df.columns:
        df["event_date"] = df[datetime_col].dt.normalize()

    # ── Step 1: restrict to delivery window ───────────────────────────────
    filtered = filter_by_time_window(
        df, start_time=start_time, end_time=end_time, datetime_col=datetime_col
    )
    if filtered.empty:
        df[dist_label] = np.nan
        return df

    # ── Step 2: collapse near-duplicate stop visits ────────────────────────
    deduped = dedup_temporal_duplicates(
        filtered,
        datetime_col=datetime_col,
        temporal_radius=temporal_radius,
        address_key=address_key,
        outcome_col=outcome_col,
    )

    # ── Step 3: order stops by scan time within each route-day ────────────
    deduped = deduped.sort_values(
        route_day_key + [datetime_col], kind="stable"
    ).copy()  # copy silences SettingWithCopyWarning for the assignments below

    # ── Step 4: next-stop coordinates (last stop per group → NaN) ─────────
    # groupby(sort=False) respects the existing sort order; no re-sort needed.
    deduped["_lat_next"] = deduped.groupby(route_day_key, sort=False)[lat_col].shift(-1)
    deduped["_lon_next"] = deduped.groupby(route_day_key, sort=False)[lon_col].shift(-1)

    # ── Step 5: vectorised segment distances ──────────────────────────────
    # NaN propagates automatically for: last stop of each group (lat_next
    # is NaN) and stops with missing coordinates.
    # groupby.sum(skipna=True, default) counts those NaN segments as 0.
    deduped["_seg_dist_km"] = _manhattan_haversine_km(
        deduped[lat_col].to_numpy(),
        deduped[lon_col].to_numpy(),
        deduped["_lat_next"].to_numpy(),
        deduped["_lon_next"].to_numpy(),
    )

    # ── Step 6: total distance per route-day ──────────────────────────────
    route_dist = deduped.groupby(route_day_key, sort=False)["_seg_dist_km"].sum()

    # ── Step 7: broadcast back to every row in the original df ────────────
    # Many-to-one left merge preserves df's row count and order.
    # Using .values strips the merge's RangeIndex so assignment aligns
    # positionally with df's original (possibly non-contiguous) index.
    lookup = route_dist.to_frame(name=dist_label).reset_index()
    df[dist_label] = (
        df[route_day_key].merge(lookup, on=route_day_key, how="left")[dist_label].values
    )

    return df
