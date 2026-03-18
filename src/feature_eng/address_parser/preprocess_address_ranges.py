"""Utilities to preprocess address ranges data"""

import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype


def preprocess_address_ranges(df: pd.DataFrame, drop_cols: bool = True) -> pd.DataFrame:
    """Clean and standardize the address-ranges DataFrame."""

    if drop_cols:
        # Remove low-value metadata columns not needed downstream.
        cols = [
            "action_cd",
            "rec_type_id",
            "addr_seq_cd",
            "cp_eff_dte",
            "cp_addr_id",
            "sys_upd_usr_nam",
            "sys_upd_dte",
        ]
        df = df.drop(cols, axis=1)

    # Remove '#' from street names so matching is more consistent.
    df["street_nam"] = df["street_nam"].str.replace("#", "")

    # Normalize text columns and convert integer columns to nullable Int64.
    for col_name, d_type in df.dtypes.items():
        if d_type == "str":
            df[col_name] = df[col_name].str.replace(r"\s+", " ", regex=True)
            df[col_name] = df[col_name].str.strip()
            df[col_name] = df[col_name].str.upper()
        if d_type == "int64":
            df[col_name] = df[col_name].astype("Int64")

    # Standardize street-number bounds and fix reversed or missing ranges.
    df = _norm_street_num_bounds(df)
    return df


def _extract_numeric_vec(series: pd.Series) -> pd.Series:
    """Extract integer from values like 123A, A123, or A123B."""
    cleaned = series.astype("string").str.replace(r"\s+", "", regex=True)
    return pd.to_numeric(
        cleaned.str.extract(r"(?i)^[A-Z]*(\d+)[A-Z]*$", expand=False),
        errors="coerce",
    ).astype("Int64")


def _norm_street_num_bounds(
    df: pd.DataFrame,
    frm_col: str = "frm_street_num",
    to_col: str = "to_street_num",
) -> pd.DataFrame:
    """
    Normalize street-number bound columns in an address-range DataFrame.

    This function:
    1. Converts `frm_col` and `to_col` with `_extract_numeric_vec()` when the
       column is string-like (`object` or pandas `string` dtype).
    2. Fills a missing lower bound from the upper bound, and vice versa.
    3. Swaps inverted bounds so the final result always satisfies `frm <= to`.

    Args:
        df: DataFrame containing address range columns.
        frm_col: Column name for the starting street number.
        to_col: Column name for the ending street number.

    Returns:
        A copy of the input DataFrame with normalized nullable-integer bounds.

    Raises:
        KeyError: If either column is missing from the DataFrame.
    """
    missing_cols = [col for col in [frm_col, to_col] if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns: {missing_cols}")

    out = df.copy()

    # Normalize string-like street-number columns into nullable integers.
    for col_name in [frm_col, to_col]:
        if is_object_dtype(out[col_name]) or is_string_dtype(out[col_name]):
            out[col_name] = _extract_numeric_vec(out[col_name])

    # If one side of the range is missing, use the value from the other side.
    out[frm_col] = out[frm_col].fillna(out[to_col])
    out[to_col] = out[to_col].fillna(out[frm_col])

    # Swap bounds wherever the lower bound is greater than the upper bound.
    swap_mask = out[frm_col] > out[to_col]
    frm_values = out[frm_col].copy()

    out.loc[swap_mask, frm_col] = out.loc[swap_mask, to_col]
    out.loc[swap_mask, to_col] = frm_values.loc[swap_mask]

    return out
