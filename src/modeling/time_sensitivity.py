"""Local time-of-day sensitivity utilities for CatBoost predictions."""

from __future__ import annotations

import datetime as dt
from typing import Union

import pandas as pd
from catboost import CatBoostClassifier

TimeLike = Union[dt.time, str]


def catboost_prob_vs_time_of_day(
    model: CatBoostClassifier,
    row: pd.Series | pd.DataFrame,
    feature_columns: list[str],
    *,
    start_time: TimeLike = dt.time(8, 0),
    end_time: TimeLike = dt.time(19, 0),
    freq_minutes: int = 15,
    datetime_col: str = "event_datetime",
    minute_col: str = "event_minute",
    positive_class_index: int = 1,
) -> pd.DataFrame:
    """
    For one instance, vary event time within the same calendar day and
    return predicted class-1 probability by timestamp.
    """
    if isinstance(row, pd.DataFrame):
        if len(row) != 1:
            raise ValueError("row must contain exactly one row")
        row = row.iloc[0]

    day = row[datetime_col].normalize()
    # Sweep time within the same calendar date to avoid changing day-level features.
    start_ts = pd.Timestamp.combine(day.date(), _as_time(start_time))
    end_ts = pd.Timestamp.combine(day.date(), _as_time(end_time))
    if end_ts < start_ts:
        raise ValueError("end_time must be on or after start_time (same calendar day)")

    time_grid = pd.date_range(
        start=start_ts, end=end_ts, freq=f"{int(freq_minutes)}min"
    )

    records: list[pd.Series] = []
    for ts in time_grid:
        r = row.copy()
        r[datetime_col] = ts
        # Match the project definition in time_features.py: hour*60 + minute.
        r[minute_col] = int(ts.hour * 60 + ts.minute)
        records.append(r)

    batch = pd.DataFrame(records)
    X = batch[feature_columns]
    proba = model.predict_proba(X)

    out = pd.DataFrame(
        {
            datetime_col: time_grid,
            minute_col: batch[minute_col].to_numpy(),
            "proba_failure": proba[:, positive_class_index],
        }
    )
    if proba.shape[1] == 2:
        out["proba_non_failure"] = proba[:, 1 - positive_class_index]
    return out, row[datetime_col]


def _as_time(t: TimeLike) -> dt.time:
    if isinstance(t, dt.time):
        return t
    if isinstance(t, str):
        parsed = pd.to_datetime(t.strip(), errors="coerce")
        if pd.isna(parsed):
            raise ValueError(f"Could not parse time string: {t!r}")
        return parsed.time()
    raise TypeError(f"Unsupported time type: {type(t)}")
