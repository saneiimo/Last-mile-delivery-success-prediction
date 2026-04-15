"""Utilities to clean the delivery attempts data |."""
from __future__ import annotations
import pandas as pd
import numpy as np

from datetime import time
from src.feature_eng.feature_main import add_route_sequence_features
from src.config.config import (
    FAILURE_REASON_CODE,
    SUCCESSFUL_REASON_CODE,
    EVENT_DATETIME_FORMAT,
    PROV_NAME_TO_CODE,
    DATETIME_COL,
    ROUTE_ID,
    COLS_TO_DROP,
    LATLON_PREC,
    START_TIME,
    END_TIME,
)

def drop_weekends(
    df: pd.DataFrame, isweekend_col: str = 'is_weekend'
) -> pd. DataFrame:
    """Drops weekends"""
    return df[~df[isweekend_col]]

def drop_bad_addresses(
    df: pd.DataFrame, street_colname: str = 'street_nam',
    street_num_stat_colname: str = 'street_num_status', OK_stat_name: str = 'OK'
    ) -> pd.DataFrame:
    """This function should be placed after parse_address function!
    Drops bad addresses; keeps only rows where we have an inferred street name and number"""
    required_cols = [street_colname, street_num_stat_colname, OK_stat_name]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in df: {missing}.\nThis function should be placed after parse_address function!")
    mask = df[street_colname].notna() & df[street_num_stat_colname].eq(OK_stat_name)
    return df.loc[mask].copy().reset_index(drop=True)

def clean_data(
    df: pd.DataFrame,
    seq_label: str,
    route_prog_label: str,
    cols_to_drop: list[str] = COLS_TO_DROP,
    inc_evnt: list[str] = SUCCESSFUL_REASON_CODE + FAILURE_REASON_CODE,
    prec: int = LATLON_PREC,
    start_time: time = START_TIME,
    end_time: time = END_TIME,
) -> pd.DataFrame:
    """
    Run the full cleaning pipeline for RouteHistory data.

    The pipeline:
    1) Standardizes/cleans columns.
    2) Computes route sequence features within the delivery time window and writes
        them back to the full frame; as some parcels are scanned early in the morning
        or late in the afternoon in the terminal (scans done in the terminal)
    3) Drop rows where too much information is missing from the address fields.
    4) Filters to customer-attempt events.

    Args:
        df: Raw input DataFrame.
        inc_evnt: Event names to retain.
        prec: Decimal precision for coordinate rounding.

    Returns:
        Cleaned and filtered DataFrame.
    """
    print(" - Data Preprocessing")
    missing_cols = [col for col in cols_to_drop if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns: {missing_cols}")
    df = _format_cols(df, prec=prec)
    df = _add_route_daily_load_in_operational_day(df)
    df = _add_route_seq_features_in_time_win(
        df,
        seq_label,
        route_prog_label,
        start_time=start_time,
        end_time=end_time,
    )
    
    df = _customer_attempts(df, inc_evnt=inc_evnt)
    df = df.drop(cols_to_drop, axis=1)
    print(f"✓ Data preprocessing finished successfully!\n")

    return df



def _add_route_daily_load_in_operational_day(
    df: pd.DataFrame,
    start_time: time = START_TIME,
    route_col: str = ROUTE_ID,
    event_dt_col: str = DATETIME_COL,
) -> pd.DataFrame:
    """Add route-day load features (num parcels) using operational
    days [START_TIME, next START_TIME)."""

    if not pd.api.types.is_datetime64_any_dtype(df[event_dt_col]):
        df[event_dt_col] = pd.to_datetime(df[event_dt_col], errors="coerce")
    start_offset = pd.Timedelta(
        hours=start_time.hour, minutes=start_time.minute, seconds=start_time.second
    )
    # temporary key only
    op_day = (df[event_dt_col] - start_offset).dt.floor("D")
    # avoids extra merge dataframe
    df["route_daily_load"] = df.groupby([df[route_col], op_day], sort=False)[route_col].transform("size")
    df["log_route_daily_load"] = np.log1p(df["route_daily_load"])
    
    return df

def _add_route_seq_features_in_time_win(
    df: pd.DataFrame,
    seq_label: str,
    route_prog_label: str,
    *,
    start_time: time | None = None,
    end_time: time | None = None,
    datetime_col: str = "event_datetime",
) -> pd.DataFrame:
    """Add route sequence features from a time-windowed copy back to all rows.
    Filters by time window, computes the route seq features within the time window,
    and writes back to the original df.
    Rows outside the time window are kept in the output and receive missing
    values for sequence-derived columns.
    """
    out = df.copy()
    filtered = filter_by_time_window(
        out,
        start_time=start_time,
        end_time=end_time,
        datetime_col=datetime_col,
    )
    filtered = add_route_sequence_features(filtered, seq_label, route_prog_label)
    out[seq_label] = pd.Series(index=out.index, dtype="float64")
    out[route_prog_label] = pd.Series(index=out.index, dtype="float64")

    out.loc[filtered.index, seq_label] = filtered[seq_label]
    out.loc[filtered.index, route_prog_label] = filtered[route_prog_label]

    return out


def filter_by_time_window(
    df: pd.DataFrame,
    start_time: time | None = START_TIME,
    end_time: time | None = END_TIME,
    datetime_col: str = DATETIME_COL,
) -> pd.DataFrame:
    """
    Keep rows whose time-of-day in `datetime_col` falls within the given window,
    i.e, START_TIME ≤ t ≤ END_TIME.

    The comparison uses only the clock time and ignores the calendar date.
    If `start_time` or `end_time` is `None`, that side of the interval is left unbounded.
    """
    out = df.copy()
    s = out[datetime_col]
    if not pd.api.types.is_datetime64_any_dtype(s):
        s = pd.to_datetime(s, format=EVENT_DATETIME_FORMAT, errors="raise")

    mins = s.dt.hour * 60 + s.dt.minute  # fully vectorized int ops
    mask = pd.Series(True, index=df.index)
    if start_time is not None:
        start_m = start_time.hour * 60 + start_time.minute
        mask &= mins >= start_m

    if end_time is not None:
        end_m = end_time.hour * 60 + end_time.minute
        mask &= mins < end_m

    return out.loc[mask]  # no extra copy

def _format_cols(df: pd.DataFrame, prec: int) -> pd.DataFrame:
    """
    Standardize and clean raw RouteHistory columns.

    Steps:
    - Extract route number from the `Route` field.
    - Parse date/time columns into pandas datetime.
    - Round latitude/longitude to a fixed precision.
    - Normalize spacing in `Scan Event`.
    - Remove spaces from postal code fields.
    - Drop duplicate rows.

    Args:
        df: Raw input DataFrame.
        prec: Decimal precision for latitude/longitude rounding.


    Returns:
        A cleaned DataFrame.
    """
    # Rename typo in the column name
    df = df.rename({"gps_longtitude": "gps_longitude"}, axis=1)

    # Convert terminal_id and route_id to 'str' and strip
    df["terminal_id"] = df["terminal_id"].astype(str).str.strip()
    df["route_id"] = df["route_id"].astype(str).str.strip().str.upper()

    # Parse datetime-like column; avoid .str operations when already datetime.
    if not pd.api.types.is_datetime64_any_dtype(df["event_datetime"]):
        df["event_datetime"] = pd.to_datetime(
            df["event_datetime"].astype("string").str.strip(),
            format=EVENT_DATETIME_FORMAT,
            errors="raise",
        )

    # If your province column sometimes has full names, map them to 2-letter codes.
    df["province"] = df["province"].astype(str).str.strip().str.upper()
    df["province"] = df["province"].replace(PROV_NAME_TO_CODE)

    # Normalize postal code format (remove all spaces)
    df["postal_code"] = df["postal_code"].astype(str).str.replace(" ", "", regex=False)

    # Uppercase address components
    df["postal_code"] = df["postal_code"].str.upper()
    df["address_line"] = df["address_line"].str.upper()
    df["city"] = df["city"].str.upper()
    df["province"] = df["province"].str.upper()

    # Round coordinates
    df["gps_latitude"] = df["gps_latitude"].round(prec)
    df["gps_longitude"] = df["gps_longitude"].round(prec)

    # Normalize spacing around hyphens (e.g., "A- B" -> "A - B")
    df["event_description"] = df["event_description"].str.replace(
        r"\s*-\s*", " - ", regex=True
    )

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

    A row is kept when at least one of these is available:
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

    out = df[valid_geo | valid_postal | valid_text_address].copy()

    invld = out[postal_col].notna() & out[postal_col].str.len().ne(6)
    if invld.any():
        bad_rows = out.index[invld].tolist()
        raise ValueError(f"Invalid {postal_col} length at rows: {bad_rows}")

    return out.drop_duplicates()


# def _clean_part(value: Any) -> str:
#     """Normalize one address component to a safe string part."""
#     if value is None:
#         return ""
#     text = str(value).strip()
#     if not text or text.lower() in {"nan", "none", "null", "n/a", "na"}:
#         return ""
#     return text


def _customer_attempts(df: pd.DataFrame, inc_evnt: list[str]) -> pd.DataFrame:
    """
    Keep only rows representing customer-attempt events.

    Args:
        df: Preformatted DataFrame.
        inc_evnt: List of `Scan Event` values to include.

    Returns:
        Filtered DataFrame containing only included events.
    """
    return df[df["event_reason_code"].isin(inc_evnt)].reset_index(drop=True)
