"""Street number extraction and validation for address standardization.

This module provides utilities to extract street numbers from messy address
strings and validate them against a canonical lookup table of allowed ranges.
Optimized for vectorized operations on large datasets.

Features
--------
- Handles missing spaces between numbers and street names ("21Avenue Road" -> 21)
- Handles unit/suite prefixes ("Unit 3 - 21 Avenue Road" -> 21)
- Supports multi-word street names
- Handles typos using fuzzy matching (fallback strategy)
- Extracts numeric component from alphanumeric numbers ("130A Clinton St" -> 130)
- Validates street numbers against multiple lookup ranges
- Supports overlapping or disjoint ranges
- Vectorized operations for large datasets

Output Columns
--------------
street_num_extracted : str
    Raw extracted number (e.g., "130A")
street_num_numeric : Int64
    Numeric portion only (nullable integer)
street_num_flagged : int
    1 if out-of-range, 0 otherwise
street_num_status : str
    One of ["OK", "MISSING_NUMBER", "OUT_OF_RANGE"]
"""

import re
from typing import Optional

import pandas as pd
from difflib import SequenceMatcher


# ----------------------------------------------------------
# Utility Functions
# ----------------------------------------------------------


def _numeric_part(value: object) -> Optional[int]:
    """Extract the numeric portion from a street number.

    Handles values like "123A" -> 123, "A123" -> 123, etc.
    Returns None for null or non-numeric values.
    """
    if pd.isna(value):
        return None

    match = re.match(r"(\d+)", str(value))
    return int(match.group(1)) if match else None


def _normalize_text(text: object) -> str:
    """Standardize and normalize address text for matching.

    Converts to uppercase, removes low-value punctuation, and collapses whitespace.
    """
    if pd.isna(text):
        return ""

    text = str(text).upper()
    text = re.sub(r"[#,]", " ", text)
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _fuzzy_contains(address: str, phrase: str, threshold: float = 0.85) -> bool:
    """Check if phrase appears in address using sliding-window fuzzy matching.

    Uses SequenceMatcher to find approximate matches of a multi-word phrase
    within an address, useful for catching typos and variations.
    """
    tokens = address.split()
    phrase_tokens = phrase.split()
    n = len(phrase_tokens)

    if len(tokens) < n:
        return False

    for i in range(len(tokens) - n + 1):
        window = " ".join(tokens[i : i + n])
        score = SequenceMatcher(None, window, phrase).ratio()
        if score >= threshold:
            return True

    return False


# ----------------------------------------------------------
# Core Extraction Logic
# ----------------------------------------------------------


def _extract_street_number(
    row: pd.Series,
    address_col: str,
    street_col: str,
) -> Optional[str]:
    """Extract street number from a single address row.

    Strategy (in order):
    1. Exact match: look for street name followed by number
    2. Fuzzy match: detect street name with typos, use rightmost number
    3. Fallback: use first number found in address

    Args:
        row: DataFrame row with address and street columns.
        address_col: Column name for raw address text.
        street_col: Column name for cleaned street name.

    Returns:
        Extracted street number (possibly with suffix like "130A") or None.
    """
    address = _normalize_text(row[address_col])
    street = _normalize_text(row[street_col])

    if not address:
        return None

    # Fix missing spaces between numbers and letters (e.g., "21Avenue" -> "21 Avenue")
    address = re.sub(r"(\d)([A-Z])", r"\1 \2", address)

    # Try exact street-name match
    if street and street in address:
        pattern = rf"(\d+[A-Z]?)\s+{re.escape(street)}"
        match = re.search(pattern, address)
        if match:
            return match.group(1)

    # Try fuzzy match (handles typos)
    if street and _fuzzy_contains(address, street):
        numbers = re.findall(r"\b\d+[A-Z]?\b", address)
        if numbers:
            return numbers[-1]  # Use rightmost number

    # Fallback: use first number found
    match = re.search(r"\b\d+[A-Z]?\b", address)
    if match:
        return match.group(0)

    return None


# ----------------------------------------------------------
# Main Pipeline
# ----------------------------------------------------------


def extract_street_num(
    df: pd.DataFrame,
    lookup_df_street_num: pd.DataFrame,
    address_col: str = "address_line",
    street_col: str = "street_nam",
    group_cols: Optional[list] = None,
    frm_col: str = "frm_street_num",
    to_col: str = "to_street_num",
) -> pd.DataFrame:
    """Extract and validate street numbers against a lookup table.

    For each address in `df`, extracts the street number and checks if it
    falls within the allowed range for that postal code / street combination.

    Args:
        df: Address dataset to process.
        lookup_df_street_num: Lookup table with columns: postal_code, street_nam,
            street_typ, street_dir, _frm_num, _to_num (street number ranges).
        address_col: Column name for raw address text.
        street_col: Column name for cleaned street name.
        group_cols: Columns used to match lookup ranges. Defaults to
            ["postal_code", "street_nam", "street_typ", "street_dir"].
        frm_col: Column name for range start.
        to_col: Column name for range end.

    Returns:
        DataFrame with columns added:
        - street_num_extracted: Raw extracted number (e.g., "130A")
        - street_num_numeric: Numeric portion only (e.g., 130)
        - street_num_flagged: 1 if out-of-range, 0 otherwise
        - street_num_status: One of ["OK", "MISSING_NUMBER", "OUT_OF_RANGE"]
    """

    if group_cols is None:
        group_cols = ["postal_code", "street_nam", "street_typ", "street_dir"]

    df = df.copy()

    # ------------------------------------------------------
    # Extract street numbers
    # ------------------------------------------------------

    # Extract street numbers from raw addresses.
    df["street_num_extracted"] = df.apply(
        lambda row: _extract_street_number(row, address_col, street_col),
        axis=1,
    )

    # Convert extracted numbers to numeric for range checking.
    df["street_num_numeric"] = (
        df["street_num_extracted"].apply(_numeric_part).astype("Int64")
    )

    # ------------------------------------------------------
    # Prepare lookup
    # ------------------------------------------------------

    # Prepare lookup table (rename postal_code column for consistency).
    lookup = lookup_df_street_num.copy()
    lookup = lookup.rename(columns={"post_cd": "postal_code"})

    # Preserve original row index to allow grouping later.
    df["_orig_idx"] = df.index

    # Merge with lookup table to get allowed ranges for each address.
    merged = df.merge(
        lookup,
        how="left",
        on=group_cols,
    )

    # Check if extracted number falls within allowed range (vectorized).
    merged["_in_range"] = (
        merged["street_num_numeric"].notna()
        & merged[frm_col].notna()
        & (merged["street_num_numeric"] >= merged[frm_col])
        & (merged["street_num_numeric"] <= merged[to_col])
    )

    # If a row matched multiple lookup ranges, mark it as valid if any range matched.
    valid_match = (
        merged.groupby("_orig_idx", sort=False)["_in_range"]
        .any()
        .reindex(df.index, fill_value=False)
    )

    # Build status flags: flagged=1 if out-of-range, status categorizes the reason.
    missing_mask = df["street_num_numeric"].isna()

    df["street_num_flagged"] = 0
    df.loc[(~missing_mask) & (~valid_match), "street_num_flagged"] = 1

    df["street_num_status"] = "OK"
    df.loc[missing_mask, "street_num_status"] = "MISSING_NUMBER"
    df.loc[(~missing_mask) & (~valid_match), "street_num_status"] = "OUT_OF_RANGE"

    # Clean up temporary index column.
    df.drop(columns="_orig_idx", inplace=True)

    return df
