"""Tests for reference-time injection in time-sensitivity sweep functions.

Verifies that:
1. The actual attempt timestamp is included as an extra grid point on the
   reference day (for both functions) when it falls within the window and is
   not already on the regular grid.
2. When the attempt time IS already on the grid, no duplicate point is added.
3. The ``is_reference`` column correctly marks exactly one point per function
   call (the injected or matched grid point).
4. ``catboost_prob_vs_day_and_time`` only injects on the reference day, not on
   the other four weekday sweeps.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Minimal stub model
# ---------------------------------------------------------------------------

class _ConstantModel:
    """Returns a fixed probability for every row so we can focus on structure."""

    def __init__(self, p: float = 0.3):
        self._p = p

    def predict_proba(self, X):  # noqa: N803
        n = len(X)
        return np.column_stack([np.full(n, 1 - self._p), np.full(n, self._p)])


class _MinuteAwareModel:
    """Returns probability = event_minute / 1440 so proba varies with time."""

    def predict_proba(self, X):  # noqa: N803
        minutes = X["event_minute"].to_numpy(dtype=float)
        p = minutes / 1440.0
        return np.column_stack([1 - p, p])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_row(ts: str = "2024-03-05 14:37:00") -> pd.Series:
    """Minimal feature row compatible with both sweep functions."""
    return pd.Series(
        {
            "event_datetime": pd.Timestamp(ts),
            "event_date": pd.Timestamp(ts).date(),
            "event_minute": int(pd.Timestamp(ts).hour * 60 + pd.Timestamp(ts).minute),
            "is_Monday": 0,
            "is_Tuesday": 1,
            "is_Wednesday": 0,
            "is_Thursday": 0,
            "is_Friday": 0,
            "actual": 1,
        }
    )


FEATURES = ["event_minute", "is_Monday", "is_Tuesday", "is_Wednesday", "is_Thursday"]


# ---------------------------------------------------------------------------
# Tests — catboost_prob_vs_time_of_day
# ---------------------------------------------------------------------------

class TestCatboostProbVsTimeOfDay:
    def _call(self, row, start="08:00", end="18:00", freq=15):
        from src.modeling.time_sensitivity import catboost_prob_vs_time_of_day
        return catboost_prob_vs_time_of_day(
            model=_ConstantModel(),
            row=row,
            feature_columns=FEATURES,
            start_time=start,
            end_time=end,
            freq_minutes=freq,
        )

    def test_reference_injected_when_off_grid(self):
        # 14:37 is not on the 15-min grid (14:30, 14:45 are) → should be inserted
        row = _make_row("2024-03-05 14:37:00")
        curve, _ = self._call(row)
        assert 877 in curve["event_minute"].values, "14:37 = 877 min should be in curve"
        assert curve["is_reference"].sum() == 1

    def test_reference_not_duplicated_when_on_grid(self):
        # 14:30 = 870 is on the 15-min grid → no extra point
        row = _make_row("2024-03-05 14:30:00")
        curve, _ = self._call(row)
        count_870 = (curve["event_minute"] == 870).sum()
        assert count_870 == 1, "14:30 should appear exactly once (no duplicate)"
        assert curve["is_reference"].sum() == 1

    def test_reference_outside_window_not_injected(self):
        # 07:00 = 420 is before start_time=08:00 → not injected
        row = _make_row("2024-03-05 07:00:00")
        curve, _ = self._call(row)
        assert 420 not in curve["event_minute"].values
        # is_reference should still be 0 (no reference in range)
        assert curve["is_reference"].sum() == 0

    def test_curve_sorted_by_minute(self):
        row = _make_row("2024-03-05 14:37:00")
        curve, _ = self._call(row)
        mins = curve["event_minute"].tolist()
        assert mins == sorted(mins)


# ---------------------------------------------------------------------------
# Tests — catboost_prob_vs_day_and_time
# ---------------------------------------------------------------------------

class TestCatboostProbVsDayAndTime:
    def _call(self, row, start="08:00", end="18:00", freq=15):
        from src.modeling.time_sensitivity import catboost_prob_vs_day_and_time
        return catboost_prob_vs_day_and_time(
            model=_ConstantModel(),
            row=row,
            feature_columns=FEATURES,
            start_time=start,
            end_time=end,
            freq_minutes=freq,
        )

    def test_reference_injected_on_reference_day_only(self):
        # 14:37 → off grid; should appear only in the reference day's rows
        row = _make_row("2024-03-05 14:37:00")  # Tuesday
        curves, ref = self._call(row)

        ref_day = ref["day_name"]  # "Tuesday"
        ref_minute = 877  # 14:37

        ref_day_curves = curves[curves["day_name"] == ref_day]
        other_curves = curves[curves["day_name"] != ref_day]

        assert ref_minute in ref_day_curves["event_minute"].values
        assert ref_minute not in other_curves["event_minute"].values

    def test_is_reference_marks_exactly_one_point(self):
        row = _make_row("2024-03-05 14:37:00")
        curves, _ = self._call(row)
        assert curves["is_reference"].sum() == 1

    def test_is_reference_false_on_non_reference_days(self):
        row = _make_row("2024-03-05 14:37:00")
        curves, ref = self._call(row)
        ref_day = ref["day_name"]
        other = curves[curves["day_name"] != ref_day]
        assert other["is_reference"].sum() == 0

    def test_no_duplicate_when_on_grid(self):
        row = _make_row("2024-03-05 14:30:00")  # 870 = on 15-min grid
        curves, ref = self._call(row)
        ref_day_curves = curves[curves["day_name"] == ref["day_name"]]
        count_870 = (ref_day_curves["event_minute"] == 870).sum()
        assert count_870 == 1

    def test_five_weekdays_covered(self):
        row = _make_row("2024-03-05 14:37:00")  # Tuesday
        curves, _ = self._call(row)
        assert curves["day_name"].nunique() == 5

    def test_proba_varies_with_minute(self):
        """With a minute-aware model, probabilities should differ across time steps."""
        from src.modeling.time_sensitivity import catboost_prob_vs_day_and_time
        row = _make_row("2024-03-05 14:37:00")
        curves, _ = catboost_prob_vs_day_and_time(
            model=_MinuteAwareModel(),
            row=row,
            feature_columns=FEATURES,
            start_time="08:00",
            end_time="18:00",
            freq_minutes=15,
        )
        ref_day_curves = curves[curves["day_name"] == "Tuesday"]
        assert ref_day_curves["proba_failure"].nunique() > 1, (
            "Probabilities must vary with time on the reference day"
        )
