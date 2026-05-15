"""
Tests for src/feature_eng/driver_familiarity/kde_utils.py.

Test inventory
--------------
test_compute_lambdas_mathematical_relationship
    For every (equivalent_days, lambda) pair, verify exp(-lambda * d) ≈ threshold_pct
    to within floating-point tolerance.

test_compute_lambdas_keys
    Returned dict has exactly the keys matching the input equivalent_days list.

test_compute_lambdas_invalid_threshold
    Raises ValueError for threshold_pct outside (0, 1).

test_haversine_zero_distance
    Haversine returns 0 km for identical coordinate pairs.

test_haversine_known_pair
    Haversine between two known cities is close to the published great-circle distance.

test_haversine_output_shape
    Output shape is (N, M) for (N, 2) query and (M, 2) reference.

test_adaptive_bandwidth_enough_neighbors
    When candidate count >= k, bandwidth = distance to k-th nearest neighbour.

test_adaptive_bandwidth_sparse_fewer_than_k
    When 1 <= candidate count < k, bandwidth = bandwidth_cap_rad.

test_adaptive_bandwidth_empty_not_called
    An empty candidate array returns cap (caller should skip this case, but
    the function itself returns cap without error).

test_gaussian_kernel_peaks_at_zero
    kernel(0, h) = 1.0 for any positive bandwidth.

test_gaussian_kernel_range
    All kernel values are in (0, 1].

test_gaussian_kernel_monotone_decay
    Kernel value is strictly decreasing with distance.

test_gaussian_kernel_invalid_bandwidth
    Raises ValueError for non-positive bandwidth.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from src.feature_eng.driver_familiarity.kde_utils import (
    adaptive_bandwidth,
    compute_lambdas,
    gaussian_kernel,
    haversine_distances,
)
from src.feature_eng.driver_familiarity.config import BANDWIDTH_CAP_KM, EARTH_RADIUS_KM

_CAP_RAD = BANDWIDTH_CAP_KM / EARTH_RADIUS_KM


# ---------------------------------------------------------------------------
# compute_lambdas
# ---------------------------------------------------------------------------


def test_compute_lambdas_mathematical_relationship():
    """For each λ, exp(-λ × d) must equal threshold_pct to float tolerance."""
    equivalent_days = [1, 3, 7, 10, 30, 90]
    threshold_pct = 0.05
    lambdas = compute_lambdas(equivalent_days, threshold_pct)

    for d, lam in lambdas.items():
        retention = math.exp(-lam * d)
        assert abs(retention - threshold_pct) < 1e-12, (
            f"d={d}: exp(-{lam:.6f}×{d}) = {retention:.8f}, expected {threshold_pct}"
        )


def test_compute_lambdas_keys():
    """Returned dict must have exactly the keys from equivalent_days."""
    equivalent_days = [7, 30, 90]
    lambdas = compute_lambdas(equivalent_days, threshold_pct=0.1)
    assert set(lambdas.keys()) == set(equivalent_days)
    assert len(lambdas) == len(equivalent_days)


def test_compute_lambdas_invalid_threshold():
    """threshold_pct outside (0, 1) must raise ValueError."""
    with pytest.raises(ValueError):
        compute_lambdas([7], threshold_pct=0.0)
    with pytest.raises(ValueError):
        compute_lambdas([7], threshold_pct=1.0)
    with pytest.raises(ValueError):
        compute_lambdas([7], threshold_pct=-0.1)


# ---------------------------------------------------------------------------
# haversine_distances
# ---------------------------------------------------------------------------


def test_haversine_zero_distance():
    """Haversine distance from a point to itself must be 0."""
    coords = np.array([[43.6532, -79.3832]])
    d = haversine_distances(coords, coords)
    np.testing.assert_allclose(d, 0.0, atol=1e-8)


def test_haversine_known_pair():
    """Toronto to Montreal: known great-circle distance ≈ 504 km."""
    toronto = np.array([[43.6532, -79.3832]])
    montreal = np.array([[45.5017, -73.5673]])
    d = haversine_distances(toronto, montreal)
    assert d.shape == (1, 1)
    # Published great-circle distance ≈ 504 km; allow ±2 km for rounding.
    assert abs(float(d[0, 0]) - 504.0) < 2.0, f"Got {float(d[0, 0]):.1f} km"

    print(f"\n  Toronto→Montreal: {float(d[0, 0]):.1f} km (expect ≈504 km)")


def test_haversine_output_shape():
    """Output shape must be (N, M) for N query points and M reference points."""
    query = np.array([[43.0, -79.0], [44.0, -80.0], [45.0, -81.0]])   # N=3
    ref = np.array([[43.5, -79.5], [44.5, -80.5]])                      # M=2
    d = haversine_distances(query, ref)
    assert d.shape == (3, 2)


def test_haversine_symmetry():
    """haversine(A→B) must equal haversine(B→A) to float tolerance."""
    a = np.array([[43.6532, -79.3832]])
    b = np.array([[45.5017, -73.5673]])
    d_ab = haversine_distances(a, b)[0, 0]
    d_ba = haversine_distances(b, a)[0, 0]
    assert abs(d_ab - d_ba) < 1e-8, f"Asymmetry: {d_ab} vs {d_ba}"


# ---------------------------------------------------------------------------
# adaptive_bandwidth
# ---------------------------------------------------------------------------


def test_adaptive_bandwidth_enough_neighbors():
    """With n >= k candidates, bandwidth = distance to the k-th nearest."""
    dists = np.array([0.001, 0.002, 0.003, 0.004, 0.005, 0.006])  # sorted
    k = 3
    bw = adaptive_bandwidth(dists, k, _CAP_RAD)
    assert bw == pytest.approx(dists[k - 1])


def test_adaptive_bandwidth_sparse_fewer_than_k():
    """With 1 <= n < k candidates, bandwidth = bandwidth_cap_rad."""
    dists = np.array([0.001, 0.002])  # only 2 candidates
    k = 5
    bw = adaptive_bandwidth(dists, k, _CAP_RAD)
    assert bw == pytest.approx(_CAP_RAD)


def test_adaptive_bandwidth_exactly_k():
    """With exactly k candidates, bandwidth = distance to the k-th (last)."""
    k = 4
    dists = np.linspace(0.001, 0.004, k)
    bw = adaptive_bandwidth(dists, k, _CAP_RAD)
    assert bw == pytest.approx(dists[k - 1])


def test_adaptive_bandwidth_empty_returns_cap():
    """Empty candidate array falls through to cap (caller skips, but no crash)."""
    bw = adaptive_bandwidth(np.array([]), k=5, bandwidth_cap_rad=_CAP_RAD)
    assert bw == pytest.approx(_CAP_RAD)


# ---------------------------------------------------------------------------
# gaussian_kernel
# ---------------------------------------------------------------------------


def test_gaussian_kernel_peaks_at_zero():
    """Kernel evaluated at distance 0 must equal 1.0."""
    k = gaussian_kernel(np.array([0.0]), bandwidth=0.01)
    assert k[0] == pytest.approx(1.0)


def test_gaussian_kernel_range():
    """All kernel values must be in (0, 1] for non-negative distances."""
    distances = np.linspace(0.0, 0.05, 100)
    k = gaussian_kernel(distances, bandwidth=0.01)
    assert (k > 0).all()
    assert (k <= 1.0 + 1e-12).all()


def test_gaussian_kernel_monotone_decay():
    """Kernel must be strictly decreasing as distance increases from 0."""
    distances = np.linspace(0.0, 0.1, 50)
    k = gaussian_kernel(distances, bandwidth=0.02)
    diffs = np.diff(k)
    assert (diffs <= 0).all(), "Kernel is not monotonically non-increasing"
    # Strictly decreasing except at distance 0 pair (first diff may be 0 numerically).
    assert (diffs[1:] < 0).all(), "Kernel should be strictly decreasing past d=0"


def test_gaussian_kernel_invalid_bandwidth():
    """Non-positive bandwidth must raise ValueError."""
    with pytest.raises(ValueError):
        gaussian_kernel(np.array([0.01]), bandwidth=0.0)
    with pytest.raises(ValueError):
        gaussian_kernel(np.array([0.01]), bandwidth=-0.5)
