"""Feature engineering utilities for customer attempt classification."""

import pandas as pd
import numpy as np
from .time_features import (
    add_time_features,
    add_holiday_flags,
    add_sun_time_features,
    add_days_to_nearest_holiday,
)
from .weather_features import add_weather_features
from src.config.config import (
    SUCCESSFUL_REASON_CODE,
    FAILURE_REASON_CODE,
)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    print(" - Building Basic Features")
    df = add_time_features(df)
    df = add_holiday_flags(df)
    df = add_days_to_nearest_holiday(df)
    df = add_sun_time_features(df)
    df = add_weather_features(df)
    df = _add_address_features(df)
    df = _add_label(df)
    #    df = drop_invalid_rows(df)
    return df


def drop_invalid_rows(
    df: pd.DataFrame,
    *,
    lat_col: str = "gps_latitude",
    lon_col: str = "gps_longitude",
    postal_col: str = "postal_code",
    address_col: str = "address_line",
    city_col: str = "city",
) -> pd.DataFrame:
    """Remove rows without usable address info and validate postal code length.

    A row is kept when all of these are available:
    1) both latitude and longitude,
    2) postal code,
    3) both address line and city.

    Args:
        df: Input DataFrame.
        lat_col: Latitude column name.
        lon_col: Longitude column name.
        postal_col: Postal code column name.
        address_col: Street/address column name.
        city_col: City column name.

    Returns:
        Filtered DataFrame.

    Raises:
        ValueError: If any non-null postal code does not have exactly 6 characters.
    """
    valid_geo = df[lat_col].notna() & df[lon_col].notna()
    valid_postal = df[postal_col].notna()
    valid_text_address = df[address_col].notna() & df[city_col].notna()

    out = df[valid_geo & valid_postal & valid_text_address].copy()

    invld = out[postal_col].notna() & out[postal_col].str.len().ne(6)
    if invld.any():
        bad_rows = out.index[invld].tolist()
        raise ValueError(f"Invalid {postal_col} length at rows: {bad_rows}")

    return out.drop_duplicates()


def _add_address_features(df: pd.DataFrame) -> pd.DataFrame:
    # Add Forward Sortation Area (FSA)
    df["FSA"] = df["postal_code"].str[:3]

    # `if_attempted` is 1 when the parcel PIN was attempted on an earlier day, else 0.
    first_attempt_date = df.groupby("pin")["event_date"].transform("min")
    df["if_attempted"] = (df["event_date"] > first_attempt_date).astype("int8")

    return df


def _add_label(
    df: pd.DataFrame,
    sccss_evnt: list[str] = SUCCESSFUL_REASON_CODE,
    dlvry_evnt: list[str] = SUCCESSFUL_REASON_CODE + FAILURE_REASON_CODE,
) -> pd.DataFrame:
    """
    Add binary label columns for attempt outcome and attempt type.

    Label definitions:
    - `ifFailed`: 1 when the attempt is unsuccessful, else 0.
      Success is defined as `Event Reason Code` in `sccss_evnt`.
    - `ifDelivery`: 1 for delivery attempts, 0 for pickup attempts.
      Delivery is defined as `Scan Event` in `dlvry_evnt`.

    Args:
        df: Cleaned input DataFrame.
        sccss_evnt: Event reason codes considered successful.
        dlvry_evnt: Event reason codes considered delivery attempts.

    Returns:
        The input DataFrame with two inserted columns at the front:
        `ifFailed` and `ifDelivery`.
    """
    # Mark successful attempts using Infohub reason code.
    success = df["event_reason_code"].isin(sccss_evnt)
    df.insert(
        0,
        column="ifFailed",
        value=np.select([~success, success], [1, 0], default=np.nan),
    )

    # Mark delivery attempts using Scan Event and Service Type.
    delivery = df["event_reason_code"].isin(dlvry_evnt)
    df.insert(
        1,
        column="ifDelivery",
        value=np.select([delivery, ~delivery], [1, 0], default=np.nan),
    )

    # Mark failed delivery attempts
    failed_dvlry = df["ifDelivery"].eq(1) & df["ifFailed"].eq(1)
    df.insert(
        2,
        column="ifFailed_dlvry",
        value=np.select([failed_dvlry, ~failed_dvlry], [1, 0], default=np.nan),
    )

    return df
