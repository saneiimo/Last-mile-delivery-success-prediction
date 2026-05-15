"""
Tests for src/feature_eng/driver_familiarity/familiarity_features.py.

All cases use a fully synthetic DataFrame — no data files required.

Coordinate layout
-----------------
TORONTO  ≈ (43.650, -79.380)  — anchor cluster, used for most history
NEARBY   ≈ (43.655, -79.385)  — ~0.8 km from TORONTO, well within 25 km cap
HAMILTON ≈ (43.250, -79.870)  — ~68 km from TORONTO, beyond 25 km cap

Drivers
-------
(T1, R1)  — the primary test driver; exercises multiple scenarios across dates
(T2, R1)  — a second driver; verifies independence of driver histories
(T1, R2)  — a third driver; same terminal as T1 but different route

Test inventory
--------------
test_feature_naming_correct
    All expected fam_score_{ed}d_{k}nn_volume / _rate columns are present.

test_no_threshold_pct_in_column_names
    THRESHOLD_PCT does not appear in any output column name.

test_temporal_discipline_first_date_has_zero_volume
    The first date for each driver has no prior history → volume=0 for every combo.

test_temporal_discipline_first_date_has_nan_rate
    Same first-date rows have NaN rate.

test_sparse_history_produces_valid_rate
    When 0 < n_history < k (within cap), rate is a finite float in [0, 1].

test_sparse_history_volume_positive
    Same sparse-history rows have volume > 0.

test_beyond_cap_gives_zero_volume
    A query stop far (> BANDWIDTH_CAP_KM) from all historical stops → volume=0.

test_beyond_cap_gives_nan_rate
    Same far stop → rate=NaN.

test_sufficient_history_volume_and_rate
    When n_history >= max(k_neighbors), volume > 0 and rate in [0, 1].

test_volume_always_nonnegative
    No negative volume values anywhere in the output.

test_rate_bounded_zero_to_one_where_not_nan
    All non-NaN rate values are in [0, 1].

test_driver_histories_are_independent
    History of (T1, R1) does not bleed into (T2, R1).
"""
from __future__ import annotations

import pandas as pd

from src.feature_eng.driver_familiarity.config import (
    DEFAULT_K_NEIGHBORS,
    EQUIVALENT_DAYS,
    THRESHOLD_PCT,
)
from src.feature_eng.driver_familiarity.familiarity_features import (
    compute_familiarity_features,
    _feature_names,
)
from src.feature_eng.driver_familiarity.kde_utils import compute_lambdas

# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

# Geographic anchors.
TORONTO = (43.650, -79.380)
NEARBY = (43.655, -79.385)      # ~0.8 km from TORONTO
NORTH = (43.700, -79.410)       # ~6 km north — still well within 25 km cap
EAST = (43.665, -79.320)        # ~4 km east
HAMILTON = (43.250, -79.870)    # ~68 km from TORONTO → beyond BANDWIDTH_CAP_KM

_D1 = pd.Timestamp("2024-01-01")
_D5 = pd.Timestamp("2024-01-05")
_D10 = pd.Timestamp("2024-01-10")

# k and lambdas used in all tests (from config — consistent with production).
_K = DEFAULT_K_NEIGHBORS
_LAMBDAS = compute_lambdas(EQUIVALENT_DAYS, THRESHOLD_PCT)


def _row(terminal, route, date, lat, lon, outcome):
    return {
        "terminal_id": terminal,
        "route_id": route,
        "event_date": date,
        "gps_latitude": lat,
        "gps_longitude": lon,
        "ifFailed_dlvry": outcome,
    }


def _build_df() -> pd.DataFrame:
    """
    Synthetic dataset with 3 drivers across 3 dates.

    (T1, R1):
      _D1  → 1 stop at TORONTO   (no history → vol=0, rate=NaN)
      _D5  → 2 stops at NEARBY   (1 prior stop within cap → sparse: n=1 < k=5)
      _D10 → 1 stop at HAMILTON  (2 prior stops exist but all >68 km away → vol=0)

    (T2, R1):
      _D1  → 7 stops at TORONTO/NORTH/EAST (no history → vol=0, rate=NaN)
      _D5  → 2 stops at TORONTO  (7 prior stops within cap → n>=k=5 → full KDE)

    (T1, R2):
      _D1  → 2 stops at TORONTO  (no history → vol=0, rate=NaN)
    """
    rows = [
        # (T1, R1) ─ primary test driver
        _row("T1", "R1", _D1, *TORONTO, 0),        # idx 0: first date, no history

        _row("T1", "R1", _D5, *NEARBY, 1),          # idx 1: sparse (1 prior)
        _row("T1", "R1", _D5, *TORONTO, 0),         # idx 2: same date, same group

        _row("T1", "R1", _D10, *HAMILTON, 0),       # idx 3: beyond cap (priors in Toronto)

        # (T2, R1) ─ second driver with enough history
        _row("T2", "R1", _D1, *TORONTO, 0),         # idx 4
        _row("T2", "R1", _D1, *NORTH, 1),           # idx 5
        _row("T2", "R1", _D1, *EAST, 0),            # idx 6
        _row("T2", "R1", _D1, *TORONTO, 1),         # idx 7
        _row("T2", "R1", _D1, *NORTH, 0),           # idx 8
        _row("T2", "R1", _D1, *EAST, 1),            # idx 9
        _row("T2", "R1", _D1, *TORONTO, 0),         # idx 10 — 7 stops total on D1

        _row("T2", "R1", _D5, *TORONTO, 1),         # idx 11: 7 prior stops → n>=k=5
        _row("T2", "R1", _D5, *NEARBY, 0),          # idx 12

        # (T1, R2) ─ third driver (different route from T1R1)
        _row("T1", "R2", _D1, *TORONTO, 0),         # idx 13: no history
        _row("T1", "R2", _D1, *NORTH, 1),           # idx 14: no history
    ]
    df = pd.DataFrame(rows).reset_index(drop=True)
    df["event_date"] = pd.to_datetime(df["event_date"])
    return df


# Compute once for all tests.
_DF = _build_df()
_OUT = compute_familiarity_features(_DF.copy(), lambdas=_LAMBDAS, k_neighbors=_K, verbose=False)


# ---------------------------------------------------------------------------
# Feature naming
# ---------------------------------------------------------------------------


def test_feature_naming_correct():
    """All expected fam_score_*_volume and _rate columns must be present."""
    expected = _feature_names(_LAMBDAS, _K)
    for col in expected:
        assert col in _OUT.columns, f"Missing expected column: {col}"


def test_no_threshold_pct_in_column_names():
    """THRESHOLD_PCT must not appear (even as a substring) in any column name."""
    fam_cols = [c for c in _OUT.columns if c.startswith("fam_score_")]
    thresh_str = str(THRESHOLD_PCT).replace(".", "")
    for col in fam_cols:
        assert thresh_str not in col, (
            f"Column '{col}' appears to contain threshold_pct ({THRESHOLD_PCT})"
        )
    # Also check no 'd' = THRESHOLD_PCT decimal form sneaks in (belt-and-suspenders).
    for col in fam_cols:
        parts = col.split("_")
        # Valid pattern: fam_score_{ed}d_{k}nn_{volume|rate}
        assert len(parts) == 5, f"Unexpected column name format: {col}"
        assert parts[0] == "fam"
        assert parts[1] == "score"
        assert parts[2].endswith("d") and parts[2][:-1].isdigit()
        assert parts[3].endswith("nn") and parts[3][:-2].isdigit()
        assert parts[4] in ("volume", "rate")


# ---------------------------------------------------------------------------
# Temporal discipline (no leakage)
# ---------------------------------------------------------------------------


def test_temporal_discipline_first_date_has_zero_volume():
    """First date for every driver has no prior history → volume=0."""
    vol_cols = [c for c in _OUT.columns if c.endswith("_volume")]

    # (T1, R1) on _D1: index 0
    row = _OUT[((_OUT["terminal_id"] == "T1") & (_OUT["route_id"] == "R1")
                & (_OUT["event_date"] == _D1))]
    for col in vol_cols:
        assert (row[col] == 0.0).all(), f"Expected vol=0 for T1/R1/_D1, col={col}"

    # (T2, R1) on _D1: indices 4-10
    row2 = _OUT[((_OUT["terminal_id"] == "T2") & (_OUT["route_id"] == "R1")
                 & (_OUT["event_date"] == _D1))]
    for col in vol_cols:
        assert (row2[col] == 0.0).all(), f"Expected vol=0 for T2/R1/_D1, col={col}"

    # (T1, R2) on _D1: indices 13-14
    row3 = _OUT[((_OUT["terminal_id"] == "T1") & (_OUT["route_id"] == "R2")
                 & (_OUT["event_date"] == _D1))]
    for col in vol_cols:
        assert (row3[col] == 0.0).all(), f"Expected vol=0 for T1/R2/_D1, col={col}"


def test_temporal_discipline_first_date_has_nan_rate():
    """First date for every driver → NaN rate (since volume=0)."""
    rate_cols = [c for c in _OUT.columns if c.endswith("_rate")]

    for driver in [("T1", "R1"), ("T2", "R1"), ("T1", "R2")]:
        row = _OUT[((_OUT["terminal_id"] == driver[0])
                    & (_OUT["route_id"] == driver[1])
                    & (_OUT["event_date"] == _D1))]
        for col in rate_cols:
            assert row[col].isna().all(), (
                f"Expected NaN rate for {driver}/_D1, col={col}"
            )


# ---------------------------------------------------------------------------
# Sparse history (0 < n_history < k)
# ---------------------------------------------------------------------------


def test_sparse_history_produces_valid_rate():
    """(T1, R1) on _D5 has 1 prior stop (< k=5) within cap → finite rate in [0, 1]."""
    row = _OUT[((_OUT["terminal_id"] == "T1") & (_OUT["route_id"] == "R1")
                & (_OUT["event_date"] == _D5))]
    rate_cols = [c for c in _OUT.columns if c.endswith("_rate")]
    for col in rate_cols:
        vals = row[col].dropna()
        assert len(vals) == len(row), (
            f"Expected no NaN rate for sparse-history group (T1/R1/_D5), col={col}"
        )
        assert (vals >= 0.0).all() and (vals <= 1.0).all()


def test_sparse_history_volume_positive():
    """(T1, R1) on _D5 → volume > 0 (candidate set has 1 stop)."""
    row = _OUT[((_OUT["terminal_id"] == "T1") & (_OUT["route_id"] == "R1")
                & (_OUT["event_date"] == _D5))]
    vol_cols = [c for c in _OUT.columns if c.endswith("_volume")]
    for col in vol_cols:
        assert (row[col] > 0).all(), (
            f"Expected volume>0 for sparse-history group (T1/R1/_D5), col={col}"
        )


# ---------------------------------------------------------------------------
# Beyond-cap query stop
# ---------------------------------------------------------------------------


def test_beyond_cap_gives_zero_volume():
    """(T1, R1) on _D10 at HAMILTON — all historical stops (in Toronto area)
    are ~68 km away, beyond BANDWIDTH_CAP_KM=25 km → volume=0."""
    row = _OUT[((_OUT["terminal_id"] == "T1") & (_OUT["route_id"] == "R1")
                & (_OUT["event_date"] == _D10))]
    vol_cols = [c for c in _OUT.columns if c.endswith("_volume")]
    for col in vol_cols:
        assert (row[col] == 0.0).all(), (
            f"Expected vol=0 for beyond-cap stop (T1/R1/_D10), col={col}"
        )


def test_beyond_cap_gives_nan_rate():
    """(T1, R1) on _D10 at HAMILTON → rate=NaN (no candidates within cap)."""
    row = _OUT[((_OUT["terminal_id"] == "T1") & (_OUT["route_id"] == "R1")
                & (_OUT["event_date"] == _D10))]
    rate_cols = [c for c in _OUT.columns if c.endswith("_rate")]
    for col in rate_cols:
        assert row[col].isna().all(), (
            f"Expected NaN rate for beyond-cap stop (T1/R1/_D10), col={col}"
        )


# ---------------------------------------------------------------------------
# Sufficient history
# ---------------------------------------------------------------------------


def test_sufficient_history_volume_and_rate():
    """(T2, R1) on _D5 has 7 prior stops within cap (>= k=5) → full KDE."""
    row = _OUT[((_OUT["terminal_id"] == "T2") & (_OUT["route_id"] == "R1")
                & (_OUT["event_date"] == _D5))]
    vol_cols = [c for c in _OUT.columns if c.endswith("_volume")]
    rate_cols = [c for c in _OUT.columns if c.endswith("_rate")]
    for col in vol_cols:
        assert (row[col] > 0).all(), f"Expected vol>0, col={col}"
    for col in rate_cols:
        assert row[col].notna().all(), f"Expected non-NaN rate, col={col}"
        assert (row[col] >= 0.0).all() and (row[col] <= 1.0).all()


# ---------------------------------------------------------------------------
# Global constraints
# ---------------------------------------------------------------------------


def test_volume_always_nonnegative():
    """No volume column may contain a negative value."""
    vol_cols = [c for c in _OUT.columns if c.endswith("_volume")]
    for col in vol_cols:
        assert (_OUT[col] >= 0).all(), f"Negative volume found in {col}"


def test_rate_bounded_zero_to_one_where_not_nan():
    """Non-NaN rate values must lie in [0, 1]."""
    rate_cols = [c for c in _OUT.columns if c.endswith("_rate")]
    for col in rate_cols:
        non_nan = _OUT[col].dropna()
        if len(non_nan) == 0:
            continue
        assert (non_nan >= 0.0).all() and (non_nan <= 1.0).all(), (
            f"Rate out of [0,1] in {col}: min={non_nan.min():.4f}, max={non_nan.max():.4f}"
        )


# ---------------------------------------------------------------------------
# Driver independence
# ---------------------------------------------------------------------------


def test_driver_histories_are_independent():
    """(T1, R1) history must not influence (T2, R1) features and vice versa.

    Specifically: (T1, R1) on _D5 has 1 prior stop; (T2, R1) on _D5 has 7.
    Both groups can only differ in familiarity volume/rate if they use
    independent histories — if histories leaked, volumes would be equal.
    """
    t1r1_d5 = _OUT[((_OUT["terminal_id"] == "T1") & (_OUT["route_id"] == "R1")
                    & (_OUT["event_date"] == _D5))]
    t2r1_d5 = _OUT[((_OUT["terminal_id"] == "T2") & (_OUT["route_id"] == "R1")
                    & (_OUT["event_date"] == _D5))]

    vol_cols = [c for c in _OUT.columns if c.endswith("_volume")]
    for col in vol_cols:
        # (T2, R1) has 7 priors and (T1, R1) has only 1 — volumes should differ.
        v1 = float(t1r1_d5[col].mean())
        v2 = float(t2r1_d5[col].mean())
        assert v1 != v2, (
            f"Volumes identical ({v1:.4f}) for T1R1 and T2R1 on _D5 — "
            f"histories may not be independent in col={col}"
        )
