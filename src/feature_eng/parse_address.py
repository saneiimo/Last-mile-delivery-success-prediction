"""End-to-end address parsing pipeline for delivery-attempt data.

Consolidates street-name matching and street-number extraction into a single
module. The public entry point is :func:`parse_address`, which loads the
address-ranges master table once and sequentially enriches a delivery DataFrame
with canonical street-name metadata (via :func:`add_street_name`) followed by
validated street numbers (via :func:`add_street_number`).
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from src.feature_eng.address_parser.address_loader import load_address_ranges
from src.feature_eng.address_parser.preprocess_address_ranges import (
    preprocess_address_ranges,
)
from src.feature_eng.address_parser.street_name_parser import match_street_name
from src.feature_eng.address_parser.street_number_parser import extract_street_num
from src.config.config import (
    LOOKUP_COLUMNS,
    DELIVERY_ADDRESS_COLUMNS,
    MATCH_RESULT_COLUMNS,
    STREET_NAME_COLUMNS,
    STREET_NUMBER_RESULT_COLUMNS,
)


# ---------------------------------------------------------------------------
# Public pipeline entry point
# ---------------------------------------------------------------------------


def parse_address(
    delivery_df: pd.DataFrame,
    *,
    address_ranges_df: pd.DataFrame | None = None,
    cache_address_ranges: bool = True,
    name_score_threshold: float = 55.0,
    delivery_columns: Sequence[str] = DELIVERY_ADDRESS_COLUMNS,
    matched_columns: Sequence[str] = MATCH_RESULT_COLUMNS,
    street_name_columns: Sequence[str] = STREET_NAME_COLUMNS,
    result_columns: Sequence[str] = STREET_NUMBER_RESULT_COLUMNS,
    drop_bad_addresses: bool = True,
    drop_weekends: bool = True,
) -> pd.DataFrame:
    """
    Run the full address-parsing pipeline on a delivery-attempt DataFrame.

    Sequentially applies street-name matching (:func:`add_street_name`) and
    street-number extraction and validation (:func:`add_street_number`). The
    address-ranges master table is loaded and preprocessed once and shared
    between both steps to avoid redundant I/O.

    Parameters
    ----------
    delivery_df : pd.DataFrame
            Delivery-attempt data containing customer-declared address fields.
    address_ranges_df : pd.DataFrame | None, default None
            Optional preprocessed address-ranges DataFrame.  When omitted, the
            master file is loaded and preprocessed internally before being passed to
            both pipeline steps.
    cache_address_ranges : bool, default True
            Whether :func:`load_address_ranges` should use its Parquet cache.
            Ignored when ``address_ranges_df`` is supplied directly.
    name_score_threshold : float, default 55.0
            Minimum street-name fuzzy-match score required for a match to be
            retained. Passed through to :func:`add_street_name`.
    delivery_columns : Sequence[str], default DELIVERY_ADDRESS_COLUMNS
            Columns that uniquely identify a declared customer address.  Used as the
            merge key throughout the pipeline.
    matched_columns : Sequence[str], default MATCH_RESULT_COLUMNS
            Canonical street-name columns appended by :func:`add_street_name`.
    street_name_columns : Sequence[str], default STREET_NAME_COLUMNS
            Street-name metadata columns used as part of the deduplication key in
            :func:`add_street_number`.  Should match ``matched_columns``.
    result_columns : Sequence[str], default STREET_NUMBER_RESULT_COLUMNS
            Street-number output columns appended by :func:`add_street_number`.
    drop_bad_addresses: bool, default True
            Drops entries where street name is null or street number is missing or out of range.
    drop_weekends: bool, default True
            Drop rows corresponding to weekends.

    Returns
    -------
    pd.DataFrame
            A copy of ``delivery_df`` enriched with canonical street-name metadata
            and validated street-number fields.

    Raises
    ------
    KeyError
            If any required columns are absent from ``delivery_df``.
    ValueError
            If ``matched_columns`` overlaps with ``delivery_columns``.
    """
    # Load and preprocess the address-ranges master table once so both pipeline
    # steps share the same in-memory object and avoid duplicate I/O.
    print(" - Parsing Addresses")
    if address_ranges_df is None:
        address_ranges_df = load_address_ranges(cache=cache_address_ranges)
        address_ranges_df = preprocess_address_ranges(address_ranges_df)

    # Step 1: match declared addresses to canonical street names.
    df = add_street_name(
        delivery_df,
        name_score_threshold=name_score_threshold,
        delivery_columns=delivery_columns,
        matched_columns=matched_columns,
        address_ranges_df=address_ranges_df,
    )
    print("\t\t--> Added street names")
    # Step 2: extract and validate street numbers using the street-name metadata
    # appended in the previous step.
    df = add_street_number(
        df,
        delivery_columns=delivery_columns,
        street_name_columns=street_name_columns,
        result_columns=result_columns,
        address_ranges_df=address_ranges_df,
    )
    print("\t\t--> Added street numbers")
    df = _compile_full_street_name(df)
    df = df.rename(columns={"prov_stat_cd": "prov"})
    if drop_bad_addresses:
        # Drop bad addresses
        df = drop_bad_addresses(df, street_colname='street_nam', street_num_stat_colname='street_num_status', OK_stat_name='OK')
        df[df["street_nam"].notna() & df["street_num_status"].eq("OK")]
    if drop_weekends:
        # Limit to weekdays
        df = df[~df["is_weekend"]].copy()
    return df


def drop_bad_addresses(
    df: pd.DataFrame, street_colname: str = 'street_nam',
    street_num_stat_colname: str = 'street_num_status', OK_stat_name: str = 'OK'
    ) -> pd.DataFrame:
    """Drops bad addresses; keeps only rows where we have an inferred street name and number"""
    mask = df[street_colname].notna() & df[street_num_stat_colname].eq(OK_stat_name)
    return df.loc[mask].copy().reset_index(drop=True)

# ---------------------------------------------------------------------------
# Shared private helpers
# ---------------------------------------------------------------------------


def _compile_full_street_name(
    df: pd.DataFrame, colname: str = "full_street_name"
) -> pd.DataFrame:
    """Create a full street-name column from name, type, and direction parts."""
    parts = (
        (
            df["street_nam"].fillna("")
            + " "
            + df["street_typ"].fillna("")
            + " "
            + df["street_dir"].fillna("")
        )
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    df["full_street_name"] = parts.mask(parts.eq(""), pd.NA)
    return df


def _validate_required_columns(
    df: pd.DataFrame,
    required_columns: Sequence[str],
    df_name: str,
) -> None:
    """Raise a clear error when an input DataFrame is missing required columns."""
    missing_columns = sorted(set(required_columns) - set(df.columns))
    if missing_columns:
        raise KeyError(f"{df_name} is missing required columns: {missing_columns}")


def _build_street_lookup(
    address_ranges_df: pd.DataFrame,
    lookup_columns: Sequence[str] = LOOKUP_COLUMNS,
) -> pd.DataFrame:
    """Collapse the address-ranges master table to unique street records."""
    _validate_required_columns(
        address_ranges_df,
        lookup_columns,
        df_name="address_ranges_df",
    )
    return (
        address_ranges_df.loc[:, list(lookup_columns)]
        .drop_duplicates(keep="first")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Step 1 — Street-name matching
# ---------------------------------------------------------------------------


def add_street_name(
    delivery_df: pd.DataFrame,
    *,
    name_score_threshold: float = 55.0,
    delivery_columns: Sequence[str] = DELIVERY_ADDRESS_COLUMNS,
    matched_columns: Sequence[str] = MATCH_RESULT_COLUMNS,
    address_ranges_df: pd.DataFrame | None = None,
    cache_address_ranges: bool = True,
) -> pd.DataFrame:
    """
    Enrich delivery records with canonical street fields inferred from declared addresses.

    The function deduplicates customer-declared addresses from the delivery data,
    loads the Canada-wide address-ranges master table when one is not supplied,
    builds a postal-code street lookup, scores candidate street-name matches, and
    merges the surviving high-confidence matches back onto the original delivery
    DataFrame.

    Parameters
    ----------
    delivery_df : pd.DataFrame
            Delivery-attempt data containing customer-declared address fields.
    name_score_threshold : float, default 55.0
            Minimum street-name score required for a match to be retained.
    delivery_columns : Sequence[str], default DELIVERY_ADDRESS_COLUMNS
            Columns that uniquely identify a declared customer address in
            ``delivery_df``.
    matched_columns : Sequence[str], default MATCH_RESULT_COLUMNS
            Canonical address columns copied from the best match back to the output.
            Pass ``("street_nam",)`` if only the cleaned street name is needed.
    address_ranges_df : pd.DataFrame | None, default None
            Optional preprocessed address-ranges DataFrame. When omitted, the
            function loads and preprocesses the master file internally.
    cache_address_ranges : bool, default True
            Whether ``load_address_ranges`` should use its Parquet cache when the
            master address table is loaded inside this function.

    Returns
    -------
    pd.DataFrame
            A copy of ``delivery_df`` with matched street metadata added as new
            columns via a left merge on ``delivery_columns``.

    Raises
    ------
    KeyError
            If any required columns are missing from ``delivery_df`` or the address
            ranges lookup data.
    ValueError
            If a requested output column overlaps with a merge key in
            ``delivery_columns``.
    """
    delivery_columns = tuple(delivery_columns)
    matched_columns = tuple(matched_columns)

    overlapping_columns = sorted(set(delivery_columns) & set(matched_columns))
    if overlapping_columns:
        raise ValueError(
            "matched_columns cannot overlap with delivery_columns: "
            f"{overlapping_columns}"
        )

    _validate_required_columns(delivery_df, delivery_columns, df_name="delivery_df")

    if address_ranges_df is None:
        address_ranges_df = load_address_ranges(cache=cache_address_ranges)
        address_ranges_df = preprocess_address_ranges(address_ranges_df)

    lookup_df_street_name = _build_street_lookup(address_ranges_df)

    # Deduplicate declared addresses so identical customer-entered addresses are
    # parsed and scored once, then merged back onto every matching delivery row.
    declared_addresses = (
        delivery_df.loc[:, list(delivery_columns)]
        .drop_duplicates(keep="first")
        .reset_index(drop=True)
    )
    declared_addresses = declared_addresses.reset_index(names="left_row_id")

    candidate_matches = declared_addresses.merge(
        right=lookup_df_street_name,
        how="left",
        left_on="postal_code",
        right_on="post_cd",
    )

    best_matches_df, _ = match_street_name(
        merged_df=candidate_matches,
        street_df=lookup_df_street_name,
        group_col="left_row_id",
        address_col="address_line",
    )

    selected_match_columns = list(delivery_columns) + list(matched_columns)
    _validate_required_columns(
        best_matches_df,
        required_columns=selected_match_columns + ["name_score"],
        df_name="best_matches_df",
    )

    matched_output = (
        best_matches_df.loc[
            best_matches_df["name_score"] >= name_score_threshold,
            selected_match_columns,
        ]
        .drop_duplicates(keep="first")
        .reset_index(drop=True)
    )

    # Keep merges idempotent: if enrichment columns already exist from a prior
    # run, drop them before merge so pandas does not append _x/_y suffixes.
    cleaned_delivery_df = delivery_df.drop(
        columns=list(matched_columns),
        errors="ignore",
    )

    return cleaned_delivery_df.merge(
        right=matched_output,
        how="left",
        on=list(delivery_columns),
    )


# ---------------------------------------------------------------------------
# Step 2 — Street-number extraction and validation
# ---------------------------------------------------------------------------


def add_street_number(
    delivery_df: pd.DataFrame,
    *,
    delivery_columns: Sequence[str] = DELIVERY_ADDRESS_COLUMNS,
    street_name_columns: Sequence[str] = STREET_NAME_COLUMNS,
    result_columns: Sequence[str] = STREET_NUMBER_RESULT_COLUMNS,
    address_ranges_df: pd.DataFrame | None = None,
    cache_address_ranges: bool = True,
) -> pd.DataFrame:
    """
    Enrich delivery records with extracted and validated street number fields.

    Designed to run after :func:`add_street_name` has already appended canonical
    street-name metadata (``street_nam``, ``street_typ``, etc.) to
    ``delivery_df``.  The function deduplicates on the combined key of declared
    address fields and street-name properties, runs street-number extraction and
    range validation via :func:`extract_street_num`, then merges the results
    back onto the original delivery DataFrame.

    Parameters
    ----------
    delivery_df : pd.DataFrame
            Delivery-attempt data.  Must already contain both the declared address
            columns (see ``delivery_columns``) and the canonical street-name columns
            produced by :func:`add_street_name` (see ``street_name_columns``).
    delivery_columns : Sequence[str], default DELIVERY_ADDRESS_COLUMNS
            Columns that uniquely identify a declared customer address.  Used as the
            merge key when joining results back to ``delivery_df``.
    street_name_columns : Sequence[str], default STREET_NAME_COLUMNS
            Canonical street-name metadata columns already present in
            ``delivery_df``.  These extend the deduplication key so that addresses
            sharing the same declared text but matched to different canonical streets
            are processed independently.
    result_columns : Sequence[str], default STREET_NUMBER_RESULT_COLUMNS
            Output columns from :func:`extract_street_num` to retain and merge back.
    address_ranges_df : pd.DataFrame | None, default None
            Optional preprocessed address-ranges DataFrame used as the street-number
            lookup table.  When omitted, the master file is loaded and preprocessed
            internally.
    cache_address_ranges : bool, default True
            Whether :func:`load_address_ranges` should use its Parquet cache when
            the master address table is loaded inside this function.

    Returns
    -------
    pd.DataFrame
            A copy of ``delivery_df`` with street-number result columns appended via
            a left merge on ``delivery_columns``.

    Raises
    ------
    KeyError
            If any required columns are absent from ``delivery_df``.
    """
    delivery_columns = tuple(delivery_columns)
    street_name_columns = tuple(street_name_columns)
    result_columns = tuple(result_columns)

    # Both declared-address and street-name columns must be present before
    # street numbers can be extracted.
    required_input_columns = list(delivery_columns) + list(street_name_columns)
    _validate_required_columns(
        delivery_df,
        required_columns=required_input_columns,
        df_name="delivery_df",
    )

    if address_ranges_df is None:
        address_ranges_df = load_address_ranges(cache=cache_address_ranges)
        address_ranges_df = preprocess_address_ranges(address_ranges_df)

    # Deduplicate on the composite key (declared address + street-name metadata)
    # so each unique combination is extracted and validated only once, then
    # merged back onto every matching delivery row.
    dedup_columns = list(delivery_columns) + list(street_name_columns)
    declared_addresses = (
        delivery_df.loc[:, dedup_columns]
        .drop_duplicates(keep="first")
        .reset_index(drop=True)
    )
    declared_addresses = declared_addresses.reset_index(names="left_row_id")

    matched_output = extract_street_num(
        df=declared_addresses,
        lookup_df_street_num=address_ranges_df,
    )

    # Retain only the merge key and the newly produced result columns before
    # joining back to prevent column conflicts.
    selected_output_columns = list(delivery_columns) + list(result_columns)
    _validate_required_columns(
        matched_output,
        required_columns=selected_output_columns,
        df_name="matched_output",
    )

    matched_output = (
        matched_output.loc[:, selected_output_columns]
        .drop_duplicates(keep="first")
        .reset_index(drop=True)
    )

    # Keep merges idempotent: if street-number outputs already exist from a
    # prior run, drop them before merge to avoid _x/_y suffix columns.
    cleaned_delivery_df = delivery_df.drop(
        columns=list(result_columns),
        errors="ignore",
    )

    return cleaned_delivery_df.merge(
        right=matched_output,
        how="left",
        on=list(delivery_columns),
    )
