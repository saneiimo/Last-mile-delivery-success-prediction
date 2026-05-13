"""Tests for src/feature_eng/weather_features.py.

Test inventory
--------------
test_live_last_10_days
    **Live network test.**  Fetches real archive weather for three synthetic
    GTA terminals over the past 10 days and prints the enriched dataframe so
    the output can be inspected manually.  Run this test to see actual values.

test_add_weather_features_all_columns_present
    Mocked: verifies all expected columns appear in the output frame after a
    successful fetch.

test_add_weather_features_no_mutation
    Mocked: verifies the input dataframe is not mutated when copy_df=True.

test_derived_flags_correct_from_wmo_codes
    Pure logic (no HTTP): checks that is_precipitation, is_snowing and
    is_adverse_weather are set correctly for a hand-crafted set of WMO codes.

test_forecast_column_names_normalised
    Mocked: verifies that the forecast-API variable names (wind_speed_10m_max,
    weather_code) are renamed to the canonical archive names before merging.

test_graceful_on_api_failure
    Mocked: verifies that a terminal whose HTTP request raises an exception
    does not crash the function; weather columns should be NaN for that
    terminal but rows from a succeeding terminal should be populated.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.feature_eng.weather_features import (
    WX_COLS,
    _add_derived_wx_flags,
    _ADVERSE_CODES,
    _PRECIP_CODES,
    _SNOW_CODES,
    add_weather_features,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_GTA_TERMINALS = {
    "T01": (43.6532, -79.3832),  # Toronto downtown
    "T02": (43.7315, -79.7624),  # Brampton
    "T03": (43.8561, -79.3370),  # Markham
}

_TODAY = date.today()


def _make_df(n_days: int = 10, terminals: dict | None = None) -> pd.DataFrame:
    """Build a minimal synthetic events dataframe for the given date range."""
    if terminals is None:
        terminals = _GTA_TERMINALS
    rows = []
    for tid, (lat, lon) in terminals.items():
        for offset in range(n_days):
            dt = pd.Timestamp(
                _TODAY - timedelta(days=n_days - 1 - offset)
            ) + pd.Timedelta(hours=10)
            rows.append(
                {
                    "event_datetime": dt,
                    "terminal_id": tid,
                    "gps_latitude": lat,
                    "gps_longitude": lon,
                }
            )
    return pd.DataFrame(rows)


def _fake_archive_response(lat: float, lon: float, start: date, end: date) -> dict:
    """Return a minimal Open-Meteo archive JSON payload for the given range."""
    dates = pd.date_range(start=str(start), end=str(end), freq="D")
    n = len(dates)
    return {
        "daily": {
            "time": [d.strftime("%Y-%m-%d") for d in dates],
            "temperature_2m_max": [float(i % 15) for i in range(n)],
            "temperature_2m_min": [float(-(i % 8)) for i in range(n)],
            "precipitation_sum": [float(i % 3) for i in range(n)],
            "snowfall_sum": [0.0] * n,
            "windspeed_10m_max": [float(10 + i % 10) for i in range(n)],
            "weathercode": [0 if i % 3 != 0 else 61 for i in range(n)],
        }
    }


def _make_mock_get(start: date, end: date):
    """Return a requests.get mock that serves _fake_archive_response."""

    def _side_effect(url, params=None, timeout=60):
        lat = float(params.get("latitude", 43.65))
        lon = float(params.get("longitude", -79.38))
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = _fake_archive_response(lat, lon, start, end)
        return mock_resp

    return _side_effect


# ---------------------------------------------------------------------------
# Live test — makes real HTTP requests, prints output for manual inspection
# ---------------------------------------------------------------------------


@pytest.mark.live
def test_live_last_10_days():
    """Fetch real Open-Meteo archive data for three GTA terminals over the last
    10 days and print the enriched dataframe.

    This test makes actual HTTP requests to archive-api.open-meteo.com.
    Skip it in offline / CI environments with:

        pytest -m "not live"

    Run it on its own to inspect the weather output:

        pytest tests/test_weather_features.py::test_live_last_10_days -v -s
    """
    df = _make_df(n_days=10)

    print("\n=== INPUT (first 5 rows) ===")
    print(df.head().to_string(index=False))

    out = add_weather_features(df, use_forecast=False)

    display_cols = [
        "event_datetime",
        "terminal_id",
        "temperature_2m_max_c",
        "temperature_2m_min_c",
        "precipitation_sum_mm",
        "snowfall_sum_cm",
        "windspeed_10m_max_kmh",
        "weathercode",
        "is_precipitation",
        "is_snowing",
        "is_adverse_weather",
    ]

    print("\n=== WEATHER FEATURES — LAST 10 DAYS (all terminals) ===")
    print(out[display_cols].to_string(index=False))

    print("\n=== NULL RATES ===")
    print(out[WX_COLS].isna().mean().round(4).to_string())

    print("\n=== SUMMARY STATS ===")
    print(out[WX_COLS].describe().round(2).to_string())

    # Basic sanity checks even for the live test.
    assert set(WX_COLS).issubset(out.columns), "Missing WX_COLS in output."
    for flag in ("is_precipitation", "is_snowing", "is_adverse_weather"):
        assert flag in out.columns
        assert out[flag].isin([0, 1]).all(), f"{flag} contains values other than 0/1."


# ---------------------------------------------------------------------------
# Mocked unit tests — no network required
# ---------------------------------------------------------------------------


def test_add_weather_features_all_columns_present():
    """All WX_COLS and derived flags must be present in the output."""
    df = _make_df(n_days=5, terminals={"T01": (43.6532, -79.3832)})
    start = _TODAY - timedelta(days=4)
    end = _TODAY

    with patch(
        "src.feature_eng.weather_features.requests.get",
        side_effect=_make_mock_get(start, end),
    ):
        out = add_weather_features(df)

    expected_new_cols = WX_COLS + [
        "is_precipitation",
        "is_snowing",
        "is_adverse_weather",
    ]
    for col in expected_new_cols:
        assert col in out.columns, f"Expected column '{col}' not found."

    print("\n=== ALL COLUMNS PRESENT: OUTPUT COLUMNS ===")
    print(sorted(out.columns.tolist()))


def test_add_weather_features_no_mutation():
    """The caller's dataframe must not be mutated when copy_df=True (default)."""
    df = _make_df(n_days=3, terminals={"T01": (43.6532, -79.3832)})
    original_cols = set(df.columns)
    original_shape = df.shape

    start = _TODAY - timedelta(days=2)
    end = _TODAY

    with patch(
        "src.feature_eng.weather_features.requests.get",
        side_effect=_make_mock_get(start, end),
    ):
        _ = add_weather_features(df, copy_df=True)

    assert set(df.columns) == original_cols, "Input dataframe columns were mutated."
    assert df.shape == original_shape, "Input dataframe shape was mutated."


def test_derived_flags_correct_from_wmo_codes():
    """Derived binary flags must match the WMO code group definitions."""
    # Build a frame with one row per code of interest.
    test_cases = [
        # (weathercode, expected_is_precip, expected_is_snow, expected_is_adverse)
        (0, 0, 0, 0),  # clear sky
        (3, 0, 0, 0),  # overcast (no precip)
        (45, 0, 0, 1),  # fog (adverse, not counted as precip)
        (61, 1, 0, 0),  # slight rain
        (65, 1, 0, 1),  # heavy rain (adverse)
        (71, 1, 1, 0),  # slight snow
        (75, 1, 1, 1),  # heavy snow (adverse)
        (95, 1, 0, 1),  # thunderstorm
        (80, 1, 0, 0),  # rain shower (slight)
    ]
    codes, exp_precip, exp_snow, exp_adverse = zip(*test_cases)

    df_flags = pd.DataFrame({"weathercode": list(codes)})
    df_flags = _add_derived_wx_flags(df_flags)

    print("\n=== DERIVED FLAGS TEST: CODE -> FLAGS ===")
    print(
        df_flags[
            ["weathercode", "is_precipitation", "is_snowing", "is_adverse_weather"]
        ].to_string(index=False)
    )

    assert df_flags["is_precipitation"].tolist() == list(exp_precip)
    assert df_flags["is_snowing"].tolist() == list(exp_snow)
    assert df_flags["is_adverse_weather"].tolist() == list(exp_adverse)

    # Every code in each set must flip the respective flag.
    for code in _PRECIP_CODES:
        row = pd.DataFrame({"weathercode": [code]})
        assert (
            _add_derived_wx_flags(row)["is_precipitation"].iloc[0] == 1
        ), f"WMO code {code} should set is_precipitation=1"
    for code in _SNOW_CODES:
        row = pd.DataFrame({"weathercode": [code]})
        assert (
            _add_derived_wx_flags(row)["is_snowing"].iloc[0] == 1
        ), f"WMO code {code} should set is_snowing=1"


def test_forecast_column_names_normalised():
    """Forecast-API names (wind_speed_10m_max, weather_code) must be renamed."""
    df = _make_df(n_days=3, terminals={"T01": (43.6532, -79.3832)})
    start = _TODAY - timedelta(days=2)
    end = _TODAY
    n = (end - start).days + 1
    dates = pd.date_range(start=str(start), end=str(end), freq="D")

    # Simulate forecast endpoint returning the different variable names.
    forecast_payload = {
        "daily": {
            "time": [d.strftime("%Y-%m-%d") for d in dates],
            "temperature_2m_max": [10.0] * n,
            "temperature_2m_min": [2.0] * n,
            "precipitation_sum": [0.0] * n,
            "snowfall_sum": [0.0] * n,
            "wind_speed_10m_max": [15.0] * n,  # forecast name
            "weather_code": [1] * n,  # forecast name
        }
    }

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = forecast_payload

    with patch("src.feature_eng.weather_features.requests.get", return_value=mock_resp):
        out = add_weather_features(df, use_forecast=True)

    assert "windspeed_10m_max_kmh" in out.columns, "windspeed_10m_max_kmh column missing."
    assert "weathercode" in out.columns, "weathercode column missing."
    assert "wind_speed_10m_max" not in out.columns, "Raw forecast name leaked into output."
    assert "weather_code" not in out.columns, "Raw forecast name leaked into output."
    assert "windspeed_10m_max" not in out.columns, "Non-unit-suffixed name leaked into output."
    assert "precipitation_sum_mm" in out.columns, "precipitation_sum_mm column missing."
    assert "snowfall_sum_cm" in out.columns, "snowfall_sum_cm column missing."
    assert "temperature_2m_max_c" in out.columns, "temperature_2m_max_c column missing."

    print("\n=== FORECAST NORMALISATION: OUTPUT COLUMNS ===")
    print([c for c in out.columns if any(x in c for x in ("wind", "weather", "code", "_mm", "_cm", "_c"))])


def test_graceful_on_api_failure():
    """A failing terminal should not crash the function; its rows get NaN weather."""
    terminals = {
        "GOOD": (43.6532, -79.3832),
        "BAD": (43.7315, -79.7624),
    }
    df = _make_df(n_days=3, terminals=terminals)
    start = _TODAY - timedelta(days=2)
    end = _TODAY

    call_count = {"n": 0}

    def _selective_side_effect(url, params=None, timeout=60):
        call_count["n"] += 1
        lat = float(params.get("latitude", 0))
        # The BAD terminal centroid rounds to 43.73 lat — simulate failure.
        if round(lat, 2) == 43.73:
            raise requests.exceptions.ConnectionError("simulated failure")
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = _fake_archive_response(
            lat, float(params.get("longitude", 0)), start, end
        )
        return mock_resp

    import requests  # noqa: PLC0415 — needed only for the exception class

    with patch(
        "src.feature_eng.weather_features.requests.get",
        side_effect=_selective_side_effect,
    ):
        out = add_weather_features(df)

    good_rows = out[out["terminal_id"] == "GOOD"]
    bad_rows = out[out["terminal_id"] == "BAD"]

    print("\n=== GRACEFUL FAILURE: GOOD terminal rows ===")
    print(
        good_rows[
            ["event_datetime", "terminal_id", "temperature_2m_max_c", "weathercode"]
        ].to_string(index=False)
    )
    print("\n=== GRACEFUL FAILURE: BAD terminal rows (should all be NaN) ===")
    print(
        bad_rows[
            ["event_datetime", "terminal_id", "temperature_2m_max_c", "weathercode"]
        ].to_string(index=False)
    )

    assert (
        good_rows[WX_COLS].notna().all(axis=None)
    ), "GOOD terminal has unexpected NaN values."
    assert (
        bad_rows["temperature_2m_max_c"].isna().all()
    ), "BAD terminal should have NaN weather."
