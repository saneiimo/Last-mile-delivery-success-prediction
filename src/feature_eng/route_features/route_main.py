"""Route feature engineering pipeline.

Single entry-point that chains all route-level feature steps in the
correct order:

    1. Stop-sequence features  — :func:`add_stop_seq_features_in_time_win`
    2. Route-day load features — :func:`add_route_load_features`
    3. Route distance          — :func:`add_route_distance`

Typical usage
-------------
    from src.feature_eng.route_features import add_route_features

    df = add_route_features(
        df,
        stop_num_label="seq_num",
        route_prog_label="route_progress_ratio",
        dist_label="route_len_km",
    )
"""

from __future__ import annotations

import pandas as pd
from datetime import time

from src.config.config import START_TIME, END_TIME
from src.feature_eng.route_features.route_sequence import (
    add_stop_seq_features_in_time_win,
    add_route_load_features,
)
from src.feature_eng.route_features.route_distance import add_route_distance


def add_route_features(
    df: pd.DataFrame,
    *,
    stop_num_label: str = "stop_num",
    route_prog_label: str = "route_progress_ratio",
    num_stops_label: str = "route_num_stops",
    num_parcels_label: str = "route_num_parcels",
    dist_label: str = "route_len_km",
    start_time: time = START_TIME,
    end_time: time = END_TIME,
) -> pd.DataFrame:
    """Run the full route feature engineering pipeline.

    Applies three feature-engineering steps in sequence and returns
    the DataFrame with all route feature columns added.

    Steps
    -----
    1. **Stop-sequence features** (:func:`add_stop_seq_features_in_time_win`)
       Assigns each row a 1-based stop order (*stop_num_label*) and a
       normalised stop position (*route_prog_label*), computed only on
       scans within the delivery window.  Out-of-window rows receive NaN.

    2. **Route-day load features** (:func:`add_route_load_features`)
       Counts unique stops (*num_stops_label*) and total parcel rows
       (*num_parcels_label*) per operational day [start_time, next
       start_time).  Log-transformed variants are also added automatically.

    3. **Route distance** (:func:`add_route_distance`)
       Computes the total Manhattan-Haversine path length (km) for each
       route-day after deduplicating near-simultaneous stop visits.

    Parameters
    ----------
    df :
        Row-level delivery attempts after preprocessing and address parsing.
        Must contain the columns required by each individual step.
    stop_num_label :
        Output column for the 1-based stop order within a route-day.
    route_prog_label :
        Output column for the normalised stop position [0, 1].
    num_stops_label :
        Output column for the unique stop count per operational route-day.
    num_parcels_label :
        Output column for the parcel row count per operational route-day.
    dist_label :
        Output column for the total route distance in km.
    start_time / end_time :
        Delivery window bounds shared by the stop-sequence and distance steps.

    Returns
    -------
    pd.DataFrame
        Input *df* with all five route feature columns added (plus log
        transforms for the load features).
    """
    print(" - Adding route features")

    df = add_stop_seq_features_in_time_win(
        df,
        stop_num_label=stop_num_label,
        route_prog_label=route_prog_label,
        start_time=start_time,
        end_time=end_time,
    )
    df = add_route_load_features(
        df,
        num_stops_label=num_stops_label,
        num_parcels_label=num_parcels_label,
        start_time=start_time,
    )
    df = add_route_distance(
        df,
        dist_label=dist_label,
        start_time=start_time,
        end_time=end_time,
    )

    df["parcel_to_stop"] = df[num_parcels_label] / df[num_stops_label].replace(0, pd.NA)

    df["stop_density"] = df[dist_label] / df[num_stops_label].replace(0, pd.NA)

    print("  Route features added successfully.")
    return df
