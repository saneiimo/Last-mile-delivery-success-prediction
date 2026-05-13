"""Feature engineering utilities for customer attempt classification."""

import pandas as pd
import holidays  # pyright: ignore[reportMissingImports]
import numpy as np
from astral import LocationInfo  # pyright: ignore[reportMissingImports]
from astral.sun import sun  # pyright: ignore[reportMissingImports]
from src.config.config import EVENT_DATETIME_FORMAT, DATETIME_COL

_DOW_DUMMY_PREFIX = "is"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:

    # Parse datetime-like column; avoid .str operations when already datetime.
    if not pd.api.types.is_datetime64_any_dtype(df["event_datetime"]):
        df["event_datetime"] = pd.to_datetime(
            df["event_datetime"].astype("string").str.strip(),
            format=EVENT_DATETIME_FORMAT,
            errors="raise",
        )

    # Day name; Mon, Tue, ...
    df["event_day_name"] = df["event_datetime"].dt.day_name()
    # Date; 2025-08-16, ...
    df["event_date"] = df["event_datetime"].dt.normalize()
    # 0: Mon, 1: Tue, ...
    df["dow"] = df["event_datetime"].dt.dayofweek
    # 1: Weekend (Sat and Sun), 0: Weekday
    df["is_weekend"] = df["dow"] >= 5
    # Time feature from Scan Date (minutes since midnight), then cyclical encoding
    df["event_minute"] = (
        df["event_datetime"].dt.hour * 60 + df["event_datetime"].dt.minute
    )
    # 15-minute bin numbers
    df["event_15minute_bin"] = df["event_minute"] // 15
    # angle = 2 * np.pi * df["event_minute"] / 1440.0
    # df["event_minute_sin"] = np.sin(angle)
    # df["event_minute_cos"] = np.cos(angle)
    # One-hot encoding for day of week
    dow_dummies = pd.get_dummies(
        df["event_day_name"], prefix=_DOW_DUMMY_PREFIX, drop_first=True
    )
    df = pd.concat([df, dow_dummies], axis=1)
    return df


def add_holiday_flags(
    df: pd.DataFrame,
    datetime_col: str = "event_datetime",
    province_col: str = "prov",
    copy_df: bool = True,
) -> pd.DataFrame:
    """Add federal and provincial holiday indicator columns for Canada."""
    # Work on a copy by default to avoid mutating caller's dataframe.
    out = df.copy() if copy_df else df
    # If function is run on before parsing the address data using Canada Post address ranges
    # `prov` is the province name matched based on the Canada post data, which doesn't have
    # null values, but `province` which is in the original dataframe contains some missings rows
    province_col = (
        province_col
        if province_col in out.columns
        else ("prov" if "prov" in out.columns else "province")
    )
    # Normalize datetime and province values.
    if not pd.api.types.is_datetime64_any_dtype(out[datetime_col]):
        out[datetime_col] = pd.to_datetime(out[datetime_col], errors="coerce")
    event_date = out[datetime_col].dt.date
    province_code = out[province_col].astype(str).str.strip().str.upper()

    # Build calendars only for years that exist in the data.
    years = sorted(event_date.dropna().map(lambda x: x.year).unique().tolist())

    # Federal holidays (Canada-wide).
    fed_cal = holidays.CA(years=years, categories="government")
    # 1: It's a federal holiday, 0: otherwise
    out["is_fed_holiday"] = event_date.isin(fed_cal).astype("Int64")

    # Provincial holidays by row province.
    prov_cals = {}
    for prov in province_code.dropna().unique():
        try:
            prov_cals[prov] = holidays.CA(subdiv=prov, years=years)
        except Exception:
            prov_cals[prov] = set()

    # Build nullable integer column row-by-row:
    # - NA if date/province is missing
    # - 1 if date is in that province's holiday calendar, else 0
    out["is_prov_holiday"] = pd.array(
        [
            pd.NA if (pd.isna(d) or pd.isna(p)) else int(d in prov_cals.get(p, set()))
            for d, p in zip(event_date, province_code)
        ],
        dtype="Int64",  # keeps 0/1 and supports missing values
    )

    return out


def add_days_to_nearest_holiday(
    df: pd.DataFrame,
    datetime_col: str = "event_datetime",
    province_col: str = "prov",
    copy_df: bool = True,
) -> pd.DataFrame:
    """Add distance-to-nearest federal and provincial holiday features."""
    out = df.copy() if copy_df else df
    province_col = (
        province_col
        if province_col in out.columns
        else ("prov" if "prov" in out.columns else "province")
    )
    if not pd.api.types.is_datetime64_any_dtype(out[datetime_col]):
        out[datetime_col] = pd.to_datetime(out[datetime_col], errors="coerce")
    event_date = out[datetime_col].dt.date
    province_code = out[province_col].astype(str).str.strip().str.upper()

    years = sorted(event_date.dropna().map(lambda x: x.year).unique().tolist())
    unique_dates = sorted(event_date.dropna().unique().tolist())
    if len(unique_dates) == 0:
        out["days_to_nearest_fed_holiday"] = pd.array([pd.NA] * len(out), dtype="Int32")
        out["days_to_nearest_prov_holiday"] = pd.array(
            [pd.NA] * len(out), dtype="Int32"
        )
        return out

    # Federal calendar (shared across rows) and per-province calendars (row-specific).
    fed_cal = holidays.CA(years=years, categories="government")
    prov_cals = {}
    for prov in province_code.dropna().unique():
        try:
            prov_cals[prov] = holidays.CA(subdiv=prov, years=years)
        except Exception:
            prov_cals[prov] = set()

    fed_arr = np.array(
        sorted(pd.Timestamp(d).date() for d in fed_cal.keys()), dtype="datetime64[D]"
    )
    if fed_arr.size == 0:
        fed_date_to_dist = {d: pd.NA for d in unique_dates}
    else:
        fed_date_to_dist = {}
        for d in unique_dates:
            diffs = np.abs(fed_arr - np.datetime64(d))
            fed_date_to_dist[d] = int(diffs.min().astype("timedelta64[D]").astype(int))

    # Build per-province distance maps so we only compute each province/date combination once.
    prov_date_to_dist = {}
    for prov, cal in prov_cals.items():
        holiday_dates = sorted(pd.Timestamp(d).date() for d in cal.keys())
        holiday_arr = np.array(holiday_dates, dtype="datetime64[D]")
        if holiday_arr.size == 0:
            prov_date_to_dist[prov] = {d: pd.NA for d in unique_dates}
            continue
        prov_date_to_dist[prov] = {}
        for d in unique_dates:
            diffs = np.abs(holiday_arr - np.datetime64(d))
            prov_date_to_dist[prov][d] = int(
                diffs.min().astype("timedelta64[D]").astype(int)
            )

    out["days_to_nearest_fed_holiday"] = pd.array(
        [pd.NA if pd.isna(d) else fed_date_to_dist.get(d, pd.NA) for d in event_date],
        dtype="Int32",
    )
    out["days_to_nearest_prov_holiday"] = pd.array(
        [
            (
                pd.NA
                if (pd.isna(d) or pd.isna(p))
                else prov_date_to_dist.get(p, {}).get(d, pd.NA)
            )
            for d, p in zip(event_date, province_code)
        ],
        dtype="Int32",
    )
    return out


def add_sun_time_features(
    df: pd.DataFrame,
    datetime_col: str = DATETIME_COL,
    city: str = "Toronto",
    region: str = "Canada",
    timezone: str = "America/Toronto",
    latitude: float = 43.6532,
    longitude: float = -79.3832,
    copy_df: bool = True,
) -> pd.DataFrame:
    """Add sunrise/sunset-based time features for each event.

    Computes solar times for each unique date using the given geographic
    location, then merges them back onto the dataframe. Added columns:

    - ``minutes_after_sunrise``: signed minutes elapsed since sunrise
      (negative before sunrise, positive after).
    - ``minutes_to_sunset``: signed minutes remaining until sunset
      (positive before sunset, negative after).
    - ``is_daytime``: 1 when the event falls between sunrise and sunset
      (inclusive), 0 otherwise.

    Parameters
    ----------
    df:
        Input dataframe containing an event-datetime column.
    datetime_col:
        Name of the datetime column. Parsed with ``pd.to_datetime`` if not
        already datetime64.
    city:
        City name passed to ``astral.LocationInfo``.
    region:
        Region/country name passed to ``astral.LocationInfo``.
    timezone:
        IANA timezone string used for solar calculations and tz-naive output.
    latitude:
        Geographic latitude of the location in decimal degrees.
    longitude:
        Geographic longitude of the location in decimal degrees.
    copy_df:
        When ``True`` (default) the function operates on a copy so the
        caller's dataframe is not mutated.

    Returns
    -------
    pd.DataFrame
        DataFrame with the new columns appended.
    """
    out = df.copy() if copy_df else df
    if not pd.api.types.is_datetime64_any_dtype(out[datetime_col]):
        out[datetime_col] = pd.to_datetime(out[datetime_col], errors="coerce")
    out["date"] = out[datetime_col].dt.normalize()

    location = LocationInfo(city, region, timezone, latitude, longitude)
    unique_dates = sorted(out["date"].dt.date.dropna().unique())

    sun_rows = []
    for d in unique_dates:
        s = sun(location.observer, date=d, tzinfo=location.timezone)
        sun_rows.append(
            {
                "date": pd.Timestamp(d),
                "sunrise": pd.Timestamp(s["sunrise"]).tz_localize(None),
                "sunset": pd.Timestamp(s["sunset"]).tz_localize(None),
            }
        )

    sun_df = pd.DataFrame(sun_rows)
    out = out.merge(sun_df, on="date", how="left")
    out["minutes_after_sunrise"] = (
        out[datetime_col] - out["sunrise"]
    ).dt.total_seconds() / 60.0
    out["minutes_to_sunset"] = (
        out["sunset"] - out[datetime_col]
    ).dt.total_seconds() / 60.0
    # 1: daytime (sunrise <= event <= sunset), 0: nighttime
    out["is_daytime"] = (
        (out[datetime_col] >= out["sunrise"]) & (out[datetime_col] <= out["sunset"])
    ).astype("int8")
    return out
