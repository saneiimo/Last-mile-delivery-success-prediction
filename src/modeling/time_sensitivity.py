"""Local time-of-day sensitivity utilities for CatBoost predictions."""

from __future__ import annotations

import datetime as dt
from typing import Union

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from src.config.config import START_TIME, END_TIME, DATE_COL
from src.feature_eng.time_features import _DOW_DUMMY_PREFIX

TimeLike = Union[dt.time, str]

_WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
_ALL_DAY_NAMES = frozenset(
    {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}
)


def catboost_prob_vs_time_of_day(
    model: CatBoostClassifier,
    row: pd.Series | pd.DataFrame,
    feature_columns: list[str],
    *,
    start_time: TimeLike = START_TIME,
    end_time: TimeLike = END_TIME,
    freq_minutes: int = 15,
    datetime_col: str = "event_datetime",
    date_col: str = DATE_COL,
    minute_col: str = "event_minute",
    day_of_week_col: str | None = "dow",
    dow_dummy_prefix: str = _DOW_DUMMY_PREFIX,
    positive_class_index: int = 1,
    normalization_stats: dict[str, dict[str, float]] | None = None,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """
    For one instance, vary event time within the same calendar day and
    return predicted class-1 probability by timestamp.
    """
    if isinstance(row, pd.DataFrame):
        if len(row) != 1:
            raise ValueError("row must contain exactly one row")
        row = row.iloc[0]

    day_date = pd.Timestamp(row[datetime_col]).normalize()
    start_ts = pd.Timestamp.combine(day_date.date(), _as_time(start_time))
    end_ts = pd.Timestamp.combine(day_date.date(), _as_time(end_time))
    if end_ts < start_ts:
        raise ValueError("end_time must be on or after start_time (same calendar day)")

    time_grid = pd.date_range(
        start=start_ts, end=end_ts, freq=f"{int(freq_minutes)}min"
    )

    records: list[pd.Series] = []
    for ts in time_grid:
        records.append(
            _apply_time_updates(
                row,
                ts,
                day_date,
                datetime_col=datetime_col,
                date_col=date_col,
                minute_col=minute_col,
                day_of_week_col=day_of_week_col,
                dow_dummy_prefix=dow_dummy_prefix,
            )
        )

    batch = pd.DataFrame(records)
    predict_batch = batch[feature_columns]
    if normalization_stats:
        predict_batch = predict_batch.copy()
        for col, stats in normalization_stats.items():
            if col in predict_batch.columns:
                predict_batch[col] = (predict_batch[col] - stats["mean"]) / stats["std"]
    proba = model.predict_proba(predict_batch)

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


def catboost_prob_vs_day_and_time(
    model: CatBoostClassifier,
    row: pd.Series | pd.DataFrame,
    feature_columns: list[str],
    *,
    start_time: TimeLike,
    end_time: TimeLike,
    freq_minutes: int = 15,
    datetime_col: str = "event_datetime",
    date_col: str = DATE_COL,
    minute_col: str = "event_minute",
    day_of_week_col: str | None = "dow",
    dow_dummy_prefix: str = _DOW_DUMMY_PREFIX,
    actual_col: str = "actual",
    positive_class_index: int = 1,
    normalization_stats: dict[str, dict[str, float]] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    For one stop instance, sweep ``start_time``→``end_time`` across the next
    five weekdays (Mon-Fri) starting from — and including — the instance's
    reference date, and return predicted failure probability for every
    (day, time) pair together with a reference-marker dict.

    The sweep starts from the scheduled/actual delivery date so earlier
    weekdays in the same calendar week are not included.  For example, a
    Tuesday delivery sweeps Tue → Wed → Thu → Fri → Mon (next week).

    The returned DataFrame is designed for a two-step frontend interaction:

    1. **Stop selected** → call this function once, cache both return values.
    2. **Day selected** → filter ``curves[curves["day_name"] == selected_day]``
       to obtain the intra-day probability curve; overlay the reference marker
       when ``selected_day == reference["day_name"]``.

    Parameters
    ----------
    model
        Fitted CatBoostClassifier.
    row
        Single delivery-attempt instance (Series or one-row DataFrame).
        All features that do not vary with time/day are taken from this row.
    feature_columns
        Ordered list of column names expected by the model.
    start_time, end_time
        Inclusive time-of-day window swept on each weekday.
    freq_minutes
        Step size (minutes) between consecutive time points.
    datetime_col
        Column carrying the full event timestamp.  Used as the reference
        point (actual delivery time for test data; planned time in deployment).
    date_col
        Column carrying the calendar date (updated per weekday if present).
    minute_col
        Column carrying ``hour * 60 + minute`` (updated per time step).
    day_of_week_col
        Column carrying the integer day-of-week (0 = Monday).  Pass ``None``
        to skip updating this feature.
    dow_dummy_prefix
        Prefix used when one-hot encoding day-of-week (e.g. ``"is"`` produces
        ``is_Monday``, ``is_Tuesday``, …).  Any column in the row whose name
        matches ``{prefix}_{DayName}`` is updated automatically.
    actual_col
        Column carrying the ground-truth outcome label.  If present and
        non-null in *row*, ``reference["has_actual"]`` is set to ``True``
        and ``reference["actual"]`` carries the label value.  Missing or
        null means deployment mode (planned time only).
    positive_class_index
        Index of the positive class in ``model.predict_proba`` output.

    Returns
    -------
    curves : pd.DataFrame
        Columns: ``day_name``, ``day_of_week``, ``event_datetime``,
        ``<minute_col>``, ``proba_failure`` (and ``proba_non_failure`` for
        binary models).
    reference : dict
        Marker information for the frontend:

        - ``datetime``    - ``pd.Timestamp`` of the actual / planned time.
        - ``day_name``    - weekday string (e.g. ``"Tuesday"``).
        - ``day_of_week`` - integer 0-4 (Monday = 0).
        - ``minute``      - ``hour * 60 + minute`` of the reference time.
        - ``has_actual``  - ``True`` when a ground-truth label is available
          (test data); ``False`` in deployment (planned time only).
        - ``actual``      - the ground-truth label, or ``None``.
    """
    if isinstance(row, pd.DataFrame):
        if len(row) != 1:
            raise ValueError("row must contain exactly one row")
        row = row.iloc[0]

    t_start = _as_time(start_time)
    t_end = _as_time(end_time)
    if t_end < t_start:
        raise ValueError("end_time must be on or after start_time")

    # --- Reference marker ------------------------------------------------
    ref_ts = pd.Timestamp(row[datetime_col])
    ref_dow = ref_ts.day_of_week  # 0 = Monday … 6 = Sunday
    actual_val = row.get(actual_col) if actual_col in row.index else None
    has_actual = actual_val is not None and not pd.isna(actual_val)
    reference = {
        "datetime": ref_ts,
        "day_name": _WEEKDAY_NAMES[ref_dow] if ref_dow < 5 else None,
        "day_of_week": ref_dow if ref_dow < 5 else None,
        "minute": int(ref_ts.hour * 60 + ref_ts.minute),
        "has_actual": has_actual,
        "actual": int(actual_val) if has_actual else None,
    }

    # --- Five weekdays starting from (and including) the reference date --
    # Walk forward from the reference date; skip weekend days.
    weekday_dates: list[pd.Timestamp] = []
    candidate = ref_ts.normalize()
    while len(weekday_dates) < 5:
        if candidate.day_of_week < 5:
            weekday_dates.append(candidate)
        candidate += pd.Timedelta(days=1)

    # Time offsets are identical for every day; compute once against a dummy origin.
    dummy = pd.Timestamp("2000-01-03")  # a Monday, used only for offset arithmetic
    time_offsets = pd.date_range(
        start=pd.Timestamp.combine(dummy.date(), t_start),
        end=pd.Timestamp.combine(dummy.date(), t_end),
        freq=f"{int(freq_minutes)}min",
    ) - pd.Timestamp.combine(dummy.date(), t_start)

    # --- Build one big batch — single model.predict_proba call -----------
    all_rows: list[pd.Series] = []
    day_names: list[str] = []
    day_ints: list[int] = []
    timestamps: list[pd.Timestamp] = []
    minutes: list[int] = []

    for day_date in weekday_dates:
        dow = day_date.day_of_week
        day_name = _WEEKDAY_NAMES[dow]
        day_start_ts = pd.Timestamp.combine(day_date.date(), t_start)

        for offset in time_offsets:
            ts = day_start_ts + offset
            r = _apply_time_updates(
                row,
                ts,
                day_date,
                datetime_col=datetime_col,
                date_col=date_col,
                minute_col=minute_col,
                day_of_week_col=day_of_week_col,
                dow_dummy_prefix=dow_dummy_prefix,
            )
            all_rows.append(r)
            day_names.append(day_name)
            day_ints.append(dow)
            timestamps.append(ts)
            minutes.append(r[minute_col])

    batch = pd.DataFrame(all_rows)
    predict_batch = batch[feature_columns]
    if normalization_stats:
        predict_batch = predict_batch.copy()
        for col, stats in normalization_stats.items():
            if col in predict_batch.columns:
                predict_batch[col] = (predict_batch[col] - stats["mean"]) / stats["std"]
    proba = model.predict_proba(predict_batch)

    curves = pd.DataFrame(
        {
            "day_name": day_names,
            "day_of_week": day_ints,
            datetime_col: timestamps,
            minute_col: minutes,
            "proba_failure": proba[:, positive_class_index],
        }
    )
    if proba.shape[1] == 2:
        curves["proba_non_failure"] = proba[:, 1 - positive_class_index]

    return curves, reference


def _apply_time_updates(
    row: pd.Series,
    ts: pd.Timestamp,
    day_date: pd.Timestamp,
    *,
    datetime_col: str,
    date_col: str,
    minute_col: str,
    day_of_week_col: str | None,
    dow_dummy_prefix: str,
) -> pd.Series:
    """Return a copy of *row* with every time-derived column updated for *ts*.

    Handles:
    - ``datetime_col`` and ``date_col`` (calendar date)
    - ``minute_col`` (hour * 60 + minute)
    - Cyclical encodings ``event_minute_sin`` / ``event_minute_cos``
    - Integer day-of-week column (``dow_col``)
    - ``event_day_name`` (string day name)
    - ``is_weekend`` flag
    - One-hot day-of-week dummies: any column whose name is
      ``{dow_dummy_prefix}_{DayName}`` (e.g. ``is_Monday``, ``is_Tuesday``, …)
    """
    r = row.copy()
    minute = int(ts.hour * 60 + ts.minute)
    day_name_str = ts.day_name()
    angle = 2 * np.pi * minute / 1440.0

    r[datetime_col] = ts
    r[minute_col] = minute

    if date_col in r.index:
        r[date_col] = day_date.date()
    if day_of_week_col and day_of_week_col in r.index:
        r[day_of_week_col] = ts.dayofweek
    if "event_day_name" in r.index:
        r["event_day_name"] = day_name_str
    if "is_weekend" in r.index:
        r["is_weekend"] = ts.dayofweek >= 5
    if "event_minute_sin" in r.index:
        r["event_minute_sin"] = float(np.sin(angle))
    if "event_minute_cos" in r.index:
        r["event_minute_cos"] = float(np.cos(angle))

    # Day-of-week one-hot dummies: flip exactly the column that matches the
    # current day to 1 and all others to 0.
    prefix = f"{dow_dummy_prefix}_"
    for col in r.index:
        if col.startswith(prefix) and col[len(prefix) :] in _ALL_DAY_NAMES:
            r[col] = int(col[len(prefix) :] == day_name_str)

    return r


def _as_time(t: TimeLike) -> dt.time:
    if isinstance(t, dt.time):
        return t
    if isinstance(t, str):
        parsed = pd.to_datetime(t.strip(), errors="coerce")
        if pd.isna(parsed):
            raise ValueError(f"Could not parse time string: {t!r}")
        return parsed.time()
    raise TypeError(f"Unsupported time type: {type(t)}")
