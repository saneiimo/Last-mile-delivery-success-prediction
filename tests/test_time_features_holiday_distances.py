"""Synthetic tests for holiday-distance time features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import holidays  # pyright: ignore[reportMissingImports]

from src.feature_eng.time_features import add_days_to_nearest_holiday


def _distance_to_calendar(date_value, calendar) -> int | pd._libs.missing.NAType:
    """Return absolute min day distance from `date_value` to a holiday calendar."""
    holiday_dates = sorted(pd.Timestamp(d).date() for d in calendar.keys())
    if not holiday_dates:
        return pd.NA
    arr = np.array(holiday_dates, dtype="datetime64[D]")
    diffs = np.abs(arr - np.datetime64(date_value))
    return int(diffs.min().astype("timedelta64[D]").astype(int))


def test_add_days_to_nearest_holiday_datetime_input():
    """Distances should match brute-force federal/provincial calendar distances."""
    df = pd.DataFrame(
        {
            "event_datetime": pd.to_datetime(
                [
                    "2024-07-01 09:15:00",  # Canada Day
                    "2024-07-02 10:30:00",
                    "2024-12-25 08:00:00",  # Christmas
                    "2024-06-24 13:00:00",  # QC holiday (St-Jean-Baptiste)
                ]
            ),
            "prov": ["ON", "ON", "ON", "QC"],
        }
    )

    out = add_days_to_nearest_holiday(df.copy())
    print("\n=== DATETIME INPUT: INPUT DF ===")
    print(df.to_string(index=False))
    print("\n=== DATETIME INPUT: OUTPUT DF ===")
    print(
        out[
            [
                "event_datetime",
                "prov",
                "days_to_nearest_fed_holiday",
                "days_to_nearest_prov_holiday",
            ]
        ].to_string(index=False)
    )

    event_date = out["event_datetime"].dt.date
    years = sorted(event_date.dropna().map(lambda x: x.year).unique().tolist())
    fed_cal = holidays.CA(years=years, categories="government")
    qc_cal = holidays.CA(subdiv="QC", years=years)
    on_cal = holidays.CA(subdiv="ON", years=years)

    expected_fed = [_distance_to_calendar(d, fed_cal) for d in event_date]
    expected_prov = [
        (
            _distance_to_calendar(d, on_cal)
            if p == "ON"
            else _distance_to_calendar(d, qc_cal)
        )
        for d, p in zip(event_date, out["prov"])
    ]

    assert out["days_to_nearest_fed_holiday"].tolist() == expected_fed
    assert out["days_to_nearest_prov_holiday"].tolist() == expected_prov
    assert out.loc[0, "days_to_nearest_fed_holiday"] == 0
    assert out.loc[0, "days_to_nearest_prov_holiday"] == 0


def test_add_days_to_nearest_holiday_string_input_parsed():
    """String datetime input should be parsed only when needed and still compute."""
    df = pd.DataFrame(
        {
            "event_datetime": ["2024-07-01 09:15:00", "2024-07-02 10:30:00"],
            "prov": ["ON", "ON"],
        }
    )

    out = add_days_to_nearest_holiday(df.copy())
    print("\n=== STRING INPUT: INPUT DF ===")
    print(df.to_string(index=False))
    print("\n=== STRING INPUT: OUTPUT DF ===")
    print(
        out[
            [
                "event_datetime",
                "prov",
                "days_to_nearest_fed_holiday",
                "days_to_nearest_prov_holiday",
            ]
        ].to_string(index=False)
    )

    assert pd.api.types.is_datetime64_any_dtype(out["event_datetime"])
    assert out["days_to_nearest_fed_holiday"].tolist() == [0, 1]
    assert out["days_to_nearest_prov_holiday"].tolist() == [0, 1]
