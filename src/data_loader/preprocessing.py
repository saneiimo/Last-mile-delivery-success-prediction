"""Utilities to clean the ShipTrack CSV data."""

import pandas as pd
from src.config.config import (
    FAILURE_REASON_CODE,
    SUCCESSFUL_REASON_CODE,
    EVENT_DATETIME_FORMAT,
    PROV_NAME_TO_CODE,
)


def format_cols(df: pd.DataFrame, prec: int) -> pd.DataFrame:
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

    # Parse datetime-like columns
    df["event_datetime"] = pd.to_datetime(
        df["event_datetime"].str.strip(),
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

    # Drop invalid addresses
    valid_address_1 = df["gps_latitude"].notna() & df["gps_longitude"].notna()
    valid_address_2 = df["postal_code"].notna()
    valid_address_3 = df["address_line"].notna() & df["city"].notna()
    df = df[valid_address_1 | valid_address_2 | valid_address_3]

    # Round coordinates
    df["gps_latitude"] = df["gps_latitude"].round(prec)
    df["gps_longitude"] = df["gps_longitude"].round(prec)

    # Normalize spacing around hyphens (e.g., "A- B" -> "A - B")
    df["event_description"] = df["event_description"].str.replace(
        r"\s*-\s*", " - ", regex=True
    )

    # Ensure all postal codes are consist of 6 characters if they are not null
    invalid = df["postal_code"].notna() & df["postal_code"].str.len().ne(6)

    if invalid.any():
        bad_rows = df.index[invalid].tolist()
        raise ValueError(f"Invalid postal_code at rows: {bad_rows}")

    # Remove exact duplicate rows
    df = df.drop_duplicates()

    return df


# def _clean_part(value: Any) -> str:
#     """Normalize one address component to a safe string part."""
#     if value is None:
#         return ""
#     text = str(value).strip()
#     if not text or text.lower() in {"nan", "none", "null", "n/a", "na"}:
#         return ""
#     return text


def customer_attempts(df: pd.DataFrame, inc_evnt: list[str]) -> pd.DataFrame:
    """
    Keep only rows representing customer-attempt events.

    Args:
        df: Preformatted DataFrame.
        inc_evnt: List of `Scan Event` values to include.

    Returns:
        Filtered DataFrame containing only included events.
    """
    return df[df["event_reason_code"].isin(inc_evnt)].reset_index(drop=True)


def clean_data(
    df: pd.DataFrame,
    inc_evnt: list[str] = SUCCESSFUL_REASON_CODE + FAILURE_REASON_CODE,
    prec: int = 5,
) -> pd.DataFrame:
    """
    Run the full cleaning pipeline for RouteHistory data.

    The pipeline:
    1) Standardizes/cleans columns.
    2) Filters to customer-attempt events.

    Args:
        df: Raw input DataFrame.
        inc_evnt: Event names to retain.
        prec: Decimal precision for coordinate rounding.

    Returns:
        Cleaned and filtered DataFrame.
    """
    df = format_cols(df, prec=prec)
    df = customer_attempts(df, inc_evnt=inc_evnt)
    return df
