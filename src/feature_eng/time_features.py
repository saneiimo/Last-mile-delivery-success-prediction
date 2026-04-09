"""Feature engineering utilities for customer attempt classification."""

import pandas as pd
import holidays
import numpy as np
from src.config.config import EVENT_DATETIME_FORMAT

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
    # # 15-minute bin numbers
    df['event_15minute_bin'] = (df['event_minute'] // 15) * 15
    # Time feature from Scan Date (minutes since midnight), then cyclical encoding
    df["event_minute"] = (
        df["event_datetime"].dt.hour * 60 + df["event_datetime"].dt.minute
    )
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
    province_col = "province" if "prov" not in out.columns else "prov"
    # Normalize datetime and province values.
    event_date = pd.to_datetime(out[datetime_col], errors="coerce").dt.date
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
