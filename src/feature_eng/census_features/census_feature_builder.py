"""
Census feature builder: aggregate long-format census rows into a DA-level table.

The Statistics Canada Census Profile is delivered as a long-format frame —
one row per (geography, characteristic) pair.  This module transforms that
frame into a wide, DA-indexed feature table suitable for joining onto delivery
data.

Two kinds of features are produced:

  Bracket-aggregated (weighted mean + variance)
  ─────────────────────────────────────────────
  For distributions encoded as population counts across discrete brackets
  (age, income, household size), we assign a midpoint value to each bracket
  ID and compute:

      mean     = Σ(weight_i × midpoint_i) / Σ(weight_i)
      variance = Σ(weight_i × midpoint_i²) / Σ(weight_i) − mean²

  where ``weight_i = count_col`` (C1_COUNT_TOTAL, C2_COUNT_MEN+, or
  C3_COUNT_WOMEN+, depending on which sub-population we are summarising).
  This produces a compact summary of the shape of the distribution within a
  DA without requiring the full bracket vector as model input.

  Point estimates
  ───────────────
  For characteristics where Statistics Canada already publishes a derived
  value (rates, medians, averages, densities), we extract the pre-computed
  number directly from C1_COUNT_TOTAL / C10_RATE_TOTAL / C11_RATE_MEN+ /
  C12_RATE_WOMEN+.

See ``config.py`` for the characteristic ID → midpoint mappings and for the
point-estimate IDs.

Usage
-----
>>> from src.feature_eng.census_features.census_feature_builder import (
...     build_census_features,
... )
>>> features = build_census_features(df_census)
>>> df = df.merge(features, how="left", left_on="DAuid", right_index=True)
"""

from __future__ import annotations

import pandas as pd

from src.feature_eng.census_features.config import (
    AGE_BRACKET_MIDPOINTS,
    CHAR_ID_AGE_AVG,
    CHAR_ID_APT_5PLUS_RATE,
    CHAR_ID_GOV_TRANSFERS_RATE,
    CHAR_ID_HH_1PERSON_RATE,
    CHAR_ID_HH_SIZE_AVG,
    CHAR_ID_INCOME_MEDIAN,
    CHAR_ID_MARKET_INCOME_RATE,
    CHAR_ID_MARRIED_RATE,
    CHAR_ID_OCC_DWELLINGS,
    CHAR_ID_PCT_0_TO_14,
    CHAR_ID_POP_DENSITY,
    CHAR_ID_TOTAL_DWELLINGS,
    HH_SIZE_MIDPOINTS,
    INCOME_BRACKET_MIDPOINTS,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _weighted_stats_by_da(
    census_df: pd.DataFrame,
    id_to_midpoint: dict[int, float],
    count_col: str,
    geo_col: str = "ALT_GEO_CODE",
) -> pd.DataFrame:
    """Compute population-weighted mean and variance for a bracketed feature.

    Filters *census_df* to the characteristic IDs that are keys of
    ``id_to_midpoint``, attaches the corresponding midpoint value as a new
    column, and then computes per-DA weighted statistics in a single groupby
    (no Python-level iteration over DAs).

    The variance is computed via the numerically stable one-pass formula:
        Var(X) = E[X²] − E[X]²

    Parameters
    ----------
    census_df : pd.DataFrame
        Long-format census frame as returned by
        :func:`~src.data_loader.census_DA_loader.load_census_rows_by_da`.
        Must contain columns ``CHARACTERISTIC_ID``, ``geo_col``, and
        ``count_col``.
    id_to_midpoint : dict[int, float]
        Mapping from CHARACTERISTIC_ID to the midpoint value assigned to that
        bracket (e.g. ``{10: 2.5, 11: 7.5}`` for age brackets).
    count_col : str
        Column holding the population weight for each row
        (e.g. ``"C1_COUNT_TOTAL"``, ``"C2_COUNT_MEN+"``,
        ``"C3_COUNT_WOMEN+"``).
    geo_col : str
        Column identifying the DA.  Defaults to ``"ALT_GEO_CODE"`` (the
        8-character DAuid stored in the census profile).

    Returns
    -------
    pd.DataFrame
        Frame indexed by ``geo_col`` with columns ``mean`` and ``variance``,
        one row per DA.  DAs with no matching characteristic rows are absent
        (they will produce NaN when joined).
    """
    # Keep only rows whose characteristic ID is in the bracket mapping.
    mask = census_df["CHARACTERISTIC_ID"].isin(id_to_midpoint)
    br = census_df.loc[mask].copy()

    # Attach midpoint and weight columns.
    br["_m"] = br["CHARACTERISTIC_ID"].map(id_to_midpoint.get).astype(float)
    br["_w"] = br[count_col].astype(float)

    # Pre-compute weighted and weighted-squared terms for the one-pass formula.
    br["_wm"]   = br["_w"] * br["_m"]
    br["_wmsq"] = br["_w"] * br["_m"] * br["_m"]

    g = br.groupby(geo_col)
    total    = g["_w"].sum()
    mean     = g["_wm"].sum() / total
    variance = g["_wmsq"].sum() / total - mean ** 2

    return pd.DataFrame({"mean": mean, "variance": variance})


def _value_by_da(
    census_df: pd.DataFrame,
    char_id: int,
    value_col: str,
    geo_col: str = "ALT_GEO_CODE",
) -> pd.Series:
    """Extract a single characteristic's value for each DA as a float Series.

    Sets the DA identifier (``geo_col``) as the index so the result can be
    used as a column in a DataFrame constructor keyed by DA.

    Parameters
    ----------
    census_df : pd.DataFrame
        Long-format census frame.
    char_id : int
        CHARACTERISTIC_ID to extract (must be unique within each DA).
    value_col : str
        Column to read the value from (e.g. ``"C1_COUNT_TOTAL"``,
        ``"C10_RATE_TOTAL"``).
    geo_col : str
        DA identifier column.  Defaults to ``"ALT_GEO_CODE"``.

    Returns
    -------
    pd.Series
        Float Series indexed by ``geo_col``, one entry per DA.
    """
    return (
        census_df.loc[census_df["CHARACTERISTIC_ID"] == char_id]
        .set_index(geo_col)[value_col]
        .astype(float)
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_census_features(census_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate long-format census rows into a wide DA-level feature table.

    Each row in the output represents one Dissemination Area (indexed by
    ``ALT_GEO_CODE``, the 8-character DAuid).  Columns capture demographic
    and housing characteristics of that DA derived from the 2021 Census
    Profile (98-401-X2021006).

    Feature groups
    --------------
    Age / population
    ~~~~~~~~~~~~~~~~
    * ``age_variance_{total,men,women}``
        Population-weighted variance of the age distribution over 5-year
        brackets (midpoints defined in ``config.AGE_BRACKET_MIDPOINTS``).
        Higher variance ↔ more age-diverse DA.
    * ``age_avg_{total,men,women}``
        Average age directly from CHARACTERISTIC_ID 39 (published by StatCan).
    * ``pct_0_to_14_total``
        Percentage of the population aged 0–14 (CHARACTERISTIC_ID 35).

    Dwellings
    ~~~~~~~~~
    * ``pop_density_per_km2``
        Population density in persons per km² (CHARACTERISTIC_ID 6).
    * ``occupied_dwelling_ratio``
        Fraction of private dwellings that are occupied
        (CHARACTERISTIC_ID 5 / ID 4).  Close to 1.0 in dense residential
        areas; lower in seasonal or vacant housing.
    * ``apt_5plus_storeys_rate``
        Percentage of dwellings in apartment buildings with 5+ storeys
        (CHARACTERISTIC_ID 47, C10_RATE_TOTAL).  Proxy for high-rise density.

    Households
    ~~~~~~~~~~
    * ``hh_1person_rate``
        Percentage of households with a single occupant
        (CHARACTERISTIC_ID 51, C10_RATE_TOTAL).
    * ``hh_size_variance``
        Population-weighted variance of household size (IDs 51–55 with
        midpoints from ``config.HH_SIZE_MIDPOINTS``).
    * ``hh_size_avg``
        Average household size (CHARACTERISTIC_ID 57, C1_COUNT_TOTAL).

    Family status
    ~~~~~~~~~~~~~
    * ``married_rate_{total,men,women}``
        Percentage of the population who are married or in a common-law
        union (CHARACTERISTIC_ID 59, C10/C11/C12 rate columns).

    Income — share rates
    ~~~~~~~~~~~~~~~~~~~~
    * ``market_income_rate_{total,men,women}``
        Percentage with any market income (CHARACTERISTIC_ID 149,
        C1/C2/C3).  Already stored as a percentage in the census profile.
    * ``gov_transfers_rate_{total,men,women}``
        Percentage receiving government transfer payments
        (CHARACTERISTIC_ID 151, C1/C2/C3).

    Income — distribution
    ~~~~~~~~~~~~~~~~~~~~~
    * ``income_avg_{total,men,women}``
        Bracket-weighted mean income (IDs 158–167, 169, 170;
        midpoints from ``config.INCOME_BRACKET_MIDPOINTS``).
    * ``income_variance_{total,men,women}``
        Bracket-weighted income variance (same brackets as ``income_avg``).
    * ``income_median_{total,men,women}``
        Published median total income (CHARACTERISTIC_ID 113, C1/C2/C3).

    Parameters
    ----------
    census_df : pd.DataFrame
        Long-format census frame as returned by
        :func:`~src.data_loader.census_DA_loader.load_census_rows_by_da`.
        Expected columns: ``ALT_GEO_CODE``, ``CHARACTERISTIC_ID``,
        ``C1_COUNT_TOTAL``, ``C2_COUNT_MEN+``, ``C3_COUNT_WOMEN+``,
        ``C10_RATE_TOTAL``, ``C11_RATE_MEN+``, ``C12_RATE_WOMEN+``.

    Returns
    -------
    pd.DataFrame
        Wide feature table indexed by ``DAuid`` (one row per DA), with all
        feature columns described above.  Missing values (NaN) arise when a
        DA has suppressed or unavailable data for a given characteristic.
    """
    # ── Age features ──────────────────────────────────────────────────────────
    age_total = _weighted_stats_by_da(census_df, AGE_BRACKET_MIDPOINTS, "C1_COUNT_TOTAL")
    age_men   = _weighted_stats_by_da(census_df, AGE_BRACKET_MIDPOINTS, "C2_COUNT_MEN+")
    age_women = _weighted_stats_by_da(census_df, AGE_BRACKET_MIDPOINTS, "C3_COUNT_WOMEN+")

    age_stats = pd.DataFrame({
        "age_variance_total": age_total["variance"],
        "age_variance_men":   age_men["variance"],
        "age_variance_women": age_women["variance"],
        # Published average age directly from the census profile (ID 39).
        "age_avg_total":      _value_by_da(census_df, CHAR_ID_AGE_AVG, "C1_COUNT_TOTAL"),
        "age_avg_men":        _value_by_da(census_df, CHAR_ID_AGE_AVG, "C2_COUNT_MEN+"),
        "age_avg_women":      _value_by_da(census_df, CHAR_ID_AGE_AVG, "C3_COUNT_WOMEN+"),
        # Percentage of population aged 0–14 (distribution %, ID 35).
        "pct_0_to_14_total":  _value_by_da(census_df, CHAR_ID_PCT_0_TO_14, "C1_COUNT_TOTAL"),
    })

    # ── Dwelling features ─────────────────────────────────────────────────────
    total_dw = _value_by_da(census_df, CHAR_ID_TOTAL_DWELLINGS, "C1_COUNT_TOTAL")
    occ_dw   = _value_by_da(census_df, CHAR_ID_OCC_DWELLINGS,   "C1_COUNT_TOTAL")

    dwellings = pd.DataFrame({
        "pop_density_per_km2":     _value_by_da(census_df, CHAR_ID_POP_DENSITY, "C1_COUNT_TOTAL"),
        # Fraction of total private dwellings that are occupied.
        "occupied_dwelling_ratio": occ_dw / total_dw,
        # Rate of apartments in buildings with 5+ storeys (C10 = published rate).
        "apt_5plus_storeys_rate":  _value_by_da(census_df, CHAR_ID_APT_5PLUS_RATE, "C10_RATE_TOTAL"),
    })

    # ── Household features ────────────────────────────────────────────────────
    hh = pd.DataFrame({
        "hh_1person_rate":  _value_by_da(census_df, CHAR_ID_HH_1PERSON_RATE, "C10_RATE_TOTAL"),
        "hh_size_variance": _weighted_stats_by_da(
            census_df, HH_SIZE_MIDPOINTS, "C1_COUNT_TOTAL"
        )["variance"],
        "hh_size_avg":      _value_by_da(census_df, CHAR_ID_HH_SIZE_AVG, "C1_COUNT_TOTAL"),
    })

    # ── Marital-status features ───────────────────────────────────────────────
    married = pd.DataFrame({
        "married_rate_total": _value_by_da(census_df, CHAR_ID_MARRIED_RATE, "C10_RATE_TOTAL"),
        "married_rate_men":   _value_by_da(census_df, CHAR_ID_MARRIED_RATE, "C11_RATE_MEN+"),
        "married_rate_women": _value_by_da(census_df, CHAR_ID_MARRIED_RATE, "C12_RATE_WOMEN+"),
    })

    # ── Income share rates (already published as percentages) ─────────────────
    income_rates = pd.DataFrame({
        "market_income_rate_total": _value_by_da(
            census_df, CHAR_ID_MARKET_INCOME_RATE, "C1_COUNT_TOTAL"
        ),
        "market_income_rate_men":   _value_by_da(
            census_df, CHAR_ID_MARKET_INCOME_RATE, "C2_COUNT_MEN+"
        ),
        "market_income_rate_women": _value_by_da(
            census_df, CHAR_ID_MARKET_INCOME_RATE, "C3_COUNT_WOMEN+"
        ),
        "gov_transfers_rate_total": _value_by_da(
            census_df, CHAR_ID_GOV_TRANSFERS_RATE, "C1_COUNT_TOTAL"
        ),
        "gov_transfers_rate_men":   _value_by_da(
            census_df, CHAR_ID_GOV_TRANSFERS_RATE, "C2_COUNT_MEN+"
        ),
        "gov_transfers_rate_women": _value_by_da(
            census_df, CHAR_ID_GOV_TRANSFERS_RATE, "C3_COUNT_WOMEN+"
        ),
    })

    # ── Income bracket-weighted mean & variance ───────────────────────────────
    inc_t = _weighted_stats_by_da(census_df, INCOME_BRACKET_MIDPOINTS, "C1_COUNT_TOTAL")
    inc_m = _weighted_stats_by_da(census_df, INCOME_BRACKET_MIDPOINTS, "C2_COUNT_MEN+")
    inc_w = _weighted_stats_by_da(census_df, INCOME_BRACKET_MIDPOINTS, "C3_COUNT_WOMEN+")

    income_bracket = pd.DataFrame({
        "income_avg_total":      inc_t["mean"],
        "income_avg_men":        inc_m["mean"],
        "income_avg_women":      inc_w["mean"],
        "income_variance_total": inc_t["variance"],
        "income_variance_men":   inc_m["variance"],
        "income_variance_women": inc_w["variance"],
    })

    # ── Median income (published by StatCan, ID 113) ──────────────────────────
    median_income = pd.DataFrame({
        "income_median_total": _value_by_da(census_df, CHAR_ID_INCOME_MEDIAN, "C1_COUNT_TOTAL"),
        "income_median_men":   _value_by_da(census_df, CHAR_ID_INCOME_MEDIAN, "C2_COUNT_MEN+"),
        "income_median_women": _value_by_da(census_df, CHAR_ID_INCOME_MEDIAN, "C3_COUNT_WOMEN+"),
    })

    # ── Concatenate all feature groups ────────────────────────────────────────
    features = pd.concat(
        [age_stats, dwellings, hh, married, income_rates, income_bracket, median_income],
        axis=1,
    )
    features.index.name = "DAuid"

    return features
