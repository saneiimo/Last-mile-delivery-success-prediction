"""
Pure mathematical utilities for the adaptive KDE driver familiarity feature.

No I/O, no pandas, no side effects — all functions operate on numpy arrays
and plain Python scalars so they can be tested and reused in isolation.
"""
from __future__ import annotations

import math
import numpy as np

from src.feature_eng.driver_familiarity.config import (
    BANDWIDTH_CAP_KM,
    EARTH_RADIUS_KM,
    EQUIVALENT_DAYS,
    THRESHOLD_PCT,
)

# Pre-computed cap in radians, derived from config — used throughout this module.
_BANDWIDTH_CAP_RAD: float = BANDWIDTH_CAP_KM / EARTH_RADIUS_KM


# ---------------------------------------------------------------------------
# Decay-rate utilities
# ---------------------------------------------------------------------------


def compute_lambdas(
    equivalent_days: list[int],
    threshold_pct: float,
) -> dict[int, float]:
    """
    Compute exponential decay rates λ for a list of rolling-window equivalents.

    For each d in equivalent_days, computes λ such that a delivery d days ago
    retains exactly threshold_pct of its original weight:

        exp(-λ × d) = threshold_pct
        λ = -ln(threshold_pct) / d

    This makes each λ directly analogous to a rolling window of d days:
    just as a 7-day rolling window ignores deliveries older than 7 days,
    λ computed with equivalent_days=7 assigns only threshold_pct weight
    to a delivery 7 days ago, and negligible weight beyond that.

    Args:
        equivalent_days: list of window sizes in days, e.g. [1, 3, 7, 10, 30, 90].
                         Sourced from config.EQUIVALENT_DAYS.
        threshold_pct:   weight retention at the window boundary, e.g. 0.05.
                         Sourced from config.THRESHOLD_PCT.

    Returns:
        dict mapping each equivalent_days value to its corresponding λ.
        e.g. {7: 0.4284, 30: 0.0999, 90: 0.0333}
    """
    if threshold_pct <= 0 or threshold_pct >= 1:
        raise ValueError(f"threshold_pct must be in (0, 1), got {threshold_pct}")
    log_thresh = -math.log(threshold_pct)
    return {d: log_thresh / d for d in equivalent_days}


# Singleton lambdas dict computed once from config values.
LAMBDAS: dict[int, float] = compute_lambdas(EQUIVALENT_DAYS, THRESHOLD_PCT)


# ---------------------------------------------------------------------------
# Haversine distance
# ---------------------------------------------------------------------------


def haversine_distances(
    coords_query: np.ndarray,
    coords_ref: np.ndarray,
) -> np.ndarray:
    """
    Vectorized haversine distances between every query point and every reference point.

    Args:
        coords_query: shape (N, 2), columns [latitude_deg, longitude_deg].
        coords_ref:   shape (M, 2), columns [latitude_deg, longitude_deg].

    Returns:
        distances: shape (N, M), great-circle distances in kilometres.
    """
    coords_query = np.asarray(coords_query, dtype=np.float64)
    coords_ref = np.asarray(coords_ref, dtype=np.float64)

    lat1 = np.deg2rad(coords_query[:, 0:1])   # (N, 1)
    lon1 = np.deg2rad(coords_query[:, 1:2])   # (N, 1)
    lat2 = np.deg2rad(coords_ref[:, 0])        # (M,)
    lon2 = np.deg2rad(coords_ref[:, 1])        # (M,)

    dlat = lat2 - lat1          # broadcast → (N, M)
    dlon = lon2 - lon1          # broadcast → (N, M)

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    return EARTH_RADIUS_KM * c   # (N, M) in km


# ---------------------------------------------------------------------------
# Adaptive bandwidth
# ---------------------------------------------------------------------------


def adaptive_bandwidth(
    distances_within_cap_rad: np.ndarray,
    k: int,
    bandwidth_cap_rad: float = _BANDWIDTH_CAP_RAD,
) -> float:
    """
    Compute the adaptive bandwidth for one stop given its candidate set.

    The candidate set is all historical stops already filtered to within
    bandwidth_cap_rad.  Distances must be provided in radians (haversine
    metric), sorted ascending.

    Rules:
        - n >= k  →  bandwidth = distance to the k-th nearest neighbour
                      (already within cap, so no further capping needed)
        - 1 <= n < k  →  bandwidth = bandwidth_cap_rad
        - n == 0  →  not meaningful; caller should skip kernel computation

    Args:
        distances_within_cap_rad: 1-D array of distances in radians, sorted
                                   ascending, all values <= bandwidth_cap_rad.
        k:                         number of nearest neighbours for bandwidth.
        bandwidth_cap_rad:         maximum bandwidth in radians (fallback when
                                   candidate count is insufficient).

    Returns:
        Bandwidth in radians.
    """
    n = len(distances_within_cap_rad)
    if n >= k:
        bw = float(distances_within_cap_rad[k - 1])
        # k-th distance is 0 when k or more historical stops share the exact
        # same coordinates as each other (e.g. undeduplicated GPS scans at
        # the same address).  A zero bandwidth makes the Gaussian kernel
        # undefined; fall back to the cap so computation remains stable.
        return bw if bw > 0.0 else float(bandwidth_cap_rad)
    return float(bandwidth_cap_rad)


# ---------------------------------------------------------------------------
# Gaussian kernel
# ---------------------------------------------------------------------------


def gaussian_kernel(
    distances: np.ndarray,
    bandwidth: float,
) -> np.ndarray:
    """
    Evaluate the standard Gaussian kernel at the given distances.

        K(d, h) = exp(-0.5 × (d / h)²)

    The kernel is not normalised by a constant factor because the familiarity
    scores are defined as weighted sums, not density estimates.

    Args:
        distances: 1-D array of distances in the same unit as bandwidth
                   (radians when using haversine metric).
        bandwidth: positive scalar bandwidth in the same unit.

    Returns:
        1-D array of kernel values in (0, 1].  Equal to 1.0 at distance 0,
        decays monotonically to 0 as distance increases.
    """
    d = np.asarray(distances, dtype=np.float64)
    if bandwidth <= 0:
        raise ValueError(f"bandwidth must be positive, got {bandwidth}")
    return np.exp(-0.5 * (d / bandwidth) ** 2)
