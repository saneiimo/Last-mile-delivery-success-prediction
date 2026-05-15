"""
End-to-end smoke tests for driver_familiarity_main.run_familiarity_pipeline.

Test inventory
--------------
test_smoke_output_shape
    Pipeline produces exactly the same number of rows as input, with all
    expected feature columns appended.

test_smoke_all_expected_columns_present
    All fam_score_{ed}d_{k}nn_volume / _rate columns from config are present.

test_smoke_no_leakage_first_date_volume_zero
    Every stop on the earliest date for each driver has volume=0 across all
    feature columns (no future data leaked into history).

test_smoke_no_leakage_first_date_rate_nan
    Same first-date stops have NaN rate.

test_smoke_later_dates_may_have_nonzero_volume
    At least one later-date stop has volume > 0 (confirms the pipeline is
    actually computing features, not just returning zeros everywhere).

test_smoke_volume_nonnegative
    No volume column contains a negative value.

test_smoke_rate_bounded
    All non-NaN rate values are in [0, 1].
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from src.feature_eng.driver_familiarity.config import (
    DEFAULT_K_NEIGHBORS,
    EQUIVALENT_DAYS,
    THRESHOLD_PCT,
)
from src.feature_eng.driver_familiarity.kde_utils import compute_lambdas
from src.feature_eng.driver_familiarity.familiarity_features import _feature_names
from src.feature_eng.driver_familiarity.driver_familiarity_main import (
    run_familiarity_pipeline,
)

# ---------------------------------------------------------------------------
# Synthetic dataset
# ---------------------------------------------------------------------------

_LAMBDAS = compute_lambdas(EQUIVALENT_DAYS, THRESHOLD_PCT)
_EXPECTED_COLS = _feature_names(_LAMBDAS, DEFAULT_K_NEIGHBORS)

_D1 = pd.Timestamp("2024-03-01")
_D2 = pd.Timestamp("2024-03-05")
_D3 = pd.Timestamp("2024-03-10")

# Toronto-area coordinates — all within 25 km of each other.
_COORDS = [
    (43.650, -79.380),
    (43.660, -79.400),
    (43.670, -79.360),
    (43.640, -79.390),
    (43.680, -79.410),
]


def _make_synthetic_df() -> pd.DataFrame:
    """Build a synthetic dataset with 3 drivers across 3 dates."""
    rows = []
    drivers = [("T1", "R1"), ("T2", "R1"), ("T1", "R2")]

    rng = np.random.default_rng(0)

    for date in [_D1, _D2, _D3]:
        for terminal, route in drivers:
            n_stops = 5
            for i in range(n_stops):
                lat, lon = _COORDS[i % len(_COORDS)]
                # Add slight jitter to avoid identical coordinates.
                lat += rng.uniform(-0.002, 0.002)
                lon += rng.uniform(-0.002, 0.002)
                rows.append({
                    "terminal_id": terminal,
                    "route_id": route,
                    "event_date": date,
                    "gps_latitude": lat,
                    "gps_longitude": lon,
                    "ifFailed_dlvry": int(rng.integers(0, 2)),
                    "some_other_col": rng.uniform(),
                })

    df = pd.DataFrame(rows).reset_index(drop=True)
    df["event_date"] = pd.to_datetime(df["event_date"])
    return df


_DF = _make_synthetic_df()
_OUT = run_familiarity_pipeline(_DF.copy(), verbose=False)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_smoke_output_shape():
    """Output must have the same number of rows as input."""
    assert len(_OUT) == len(_DF), (
        f"Row count changed: {len(_DF)} → {len(_OUT)}"
    )
    assert len(_OUT.columns) > len(_DF.columns), "No columns were added"


def test_smoke_all_expected_columns_present():
    """All fam_score_* columns from config must be present in the output."""
    for col in _EXPECTED_COLS:
        assert col in _OUT.columns, f"Missing expected column: {col}"


def test_smoke_no_leakage_first_date_volume_zero():
    """Every stop on _D1 (the earliest date) must have volume=0."""
    vol_cols = [c for c in _OUT.columns if c.endswith("_volume")]
    first_date_mask = _OUT["event_date"] == _D1

    for col in vol_cols:
        vals = _OUT.loc[first_date_mask, col]
        assert (vals == 0.0).all(), (
            f"Non-zero volume on first date in col={col}: {vals[vals != 0].tolist()}"
        )


def test_smoke_no_leakage_first_date_rate_nan():
    """Every stop on _D1 (the earliest date) must have NaN rate."""
    rate_cols = [c for c in _OUT.columns if c.endswith("_rate")]
    first_date_mask = _OUT["event_date"] == _D1

    for col in rate_cols:
        vals = _OUT.loc[first_date_mask, col]
        assert vals.isna().all(), (
            f"Non-NaN rate on first date in col={col}: "
            f"{vals.dropna().tolist()[:3]}"
        )


def test_smoke_later_dates_may_have_nonzero_volume():
    """At least one stop after _D1 must have a positive volume in each vol col."""
    vol_cols = [c for c in _OUT.columns if c.endswith("_volume")]
    later_mask = _OUT["event_date"] > _D1

    for col in vol_cols:
        vals = _OUT.loc[later_mask, col]
        assert (vals > 0).any(), (
            f"All later-date volumes are zero in col={col} — "
            "pipeline may not be computing features"
        )


def test_smoke_volume_nonnegative():
    """No volume column may contain a negative value."""
    vol_cols = [c for c in _OUT.columns if c.endswith("_volume")]
    for col in vol_cols:
        assert (_OUT[col] >= 0).all(), f"Negative volume in {col}"


def test_smoke_rate_bounded():
    """All non-NaN rate values must lie in [0, 1]."""
    rate_cols = [c for c in _OUT.columns if c.endswith("_rate")]
    for col in rate_cols:
        non_nan = _OUT[col].dropna()
        if len(non_nan) == 0:
            continue
        assert (non_nan >= 0.0).all() and (non_nan <= 1.0).all(), (
            f"Rate out of [0,1] in {col}: min={non_nan.min():.4f}, "
            f"max={non_nan.max():.4f}"
        )


def test_smoke_non_fam_columns_preserved():
    """Columns from the input that aren't familiarity features must be untouched."""
    assert "some_other_col" in _OUT.columns
    pd.testing.assert_series_equal(
        _OUT["some_other_col"].reset_index(drop=True),
        _DF["some_other_col"].reset_index(drop=True),
    )
