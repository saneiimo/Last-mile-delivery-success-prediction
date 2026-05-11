"""Route feature engineering package.

Provides a full pipeline function and individual feature functions for
stop sequencing, route load counting, and geodesic route distance.

Quick start
-----------
Run the complete pipeline in one call::

    from src.feature_eng.route_features import add_route_features

    df = add_route_features(
        df,
        stop_num_label="seq_num",
        route_prog_label="route_progress_ratio",
        dist_label="route_len_km",
    )

Individual functions are also importable for selective use::

    from src.feature_eng.route_features import (
        add_stop_seq_features_in_time_win,
        add_route_load_features,
        add_route_distance,
    )

Sub-modules
-----------
route_sequence
    Stop-sequence (``stop_num``, ``route_progress_ratio``) and route-load
    (``route_num_stops``, ``route_num_parcels``) features.
route_distance
    Total route distance in km via Manhattan-Haversine decomposition.
route_main
    Pipeline orchestrator — calls the above in the correct order.
"""

from src.feature_eng.route_features.route_main import add_route_features
from src.feature_eng.route_features.route_sequence import (
    add_stop_sequence_features,
    add_stop_seq_features_in_time_win,
    add_route_load_features,
    STOP_KEY,
    ROUTE_DAY_KEY,
)
from src.feature_eng.route_features.route_distance import add_route_distance

__all__ = [
    # Pipeline
    "add_route_features",
    # Stop-sequence & load
    "add_stop_sequence_features",
    "add_stop_seq_features_in_time_win",
    "add_route_load_features",
    # Distance
    "add_route_distance",
    # Constants
    "STOP_KEY",
    "ROUTE_DAY_KEY",
]
