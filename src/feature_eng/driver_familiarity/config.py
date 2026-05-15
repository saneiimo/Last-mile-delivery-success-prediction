"""
Configuration constants for the adaptive KDE driver familiarity feature.

All constants here are the single source of truth — downstream scripts
reference these symbols directly and hardcode nothing.
"""

from __future__ import annotations

# Maximum allowed adaptive bandwidth in kilometres.
#
# Dual purpose:
#   (1) Caps the adaptive bandwidth so it cannot blow up when historical
#       data is sparse — the bandwidth never exceeds this value.
#   (2) Defines the hard spatial cutoff: no historical stop beyond this
#       distance from a query point contributes to the familiarity score,
#       regardless of k.  The BallTree candidate query uses this radius.
BANDWIDTH_CAP_KM: float = 25.0

# Look-back window for gathering a driver's historical stops.
MAX_HISTORY_DAYS: int = 365

# List of k values (nearest-neighbour counts) for adaptive bandwidth.
DEFAULT_K_NEIGHBORS: list[int] = [5, 10]

# Rolling-window equivalents for exponential decay.
#
# Each value d represents the number of days at which a past delivery retains
# only THRESHOLD_PCT of its original weight — directly analogous to using a
# hard rolling window of d days.  A delivery made exactly d days ago is
# assigned weight THRESHOLD_PCT; a delivery made today has weight 1.0.
EQUIVALENT_DAYS: list[int] = [1, 3, 7, 10, 30, 90]

# Weight-retention threshold used to convert each equivalent_days value into
# a decay rate λ.
#
# Mathematical relationship:
#     exp(-λ × d) = THRESHOLD_PCT
#     λ = -ln(THRESHOLD_PCT) / d
#
# Analogy to a hard rolling window: just as a 7-day rolling window ignores
# deliveries older than 7 days, λ computed with equivalent_days=7 assigns
# only THRESHOLD_PCT weight to a delivery 7 days ago and negligible weight
# beyond that.  THRESHOLD_PCT does NOT appear in feature names or any
# downstream function signature — it is consumed solely by kde_utils.py to
# produce the λ dict that is passed forward.
THRESHOLD_PCT: float = 0.05

# Earth radius used for km ↔ radian conversion (haversine metric).
EARTH_RADIUS_KM: float = 6371.0
from src.config.config import DATE_COL, FAILED_FLAG_COL, LAT_COL, LON_COL, ROUTE_ID

# Column names expected in the input DataFrame.
LAT_COL = LAT_COL
LON_COL = LON_COL
DATE_COL = DATE_COL  # date-level grouping column
DRIVER_COLS = ROUTE_ID
OUTCOME_COL = FAILED_FLAG_COL  # binary: 1 = failed delivery
