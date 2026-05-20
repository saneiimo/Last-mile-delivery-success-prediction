"""
Census Features — PCCF Geocoding + Statistics Canada Census Profile Enrichment
===============================================================================

Overview
--------
This sub-package enriches a delivery DataFrame with census-derived socio-
demographic features at the Dissemination Area (DA) level.  A DA is the
smallest geography for which Statistics Canada publishes a full census profile
(~400-700 dwellings), making it the natural granularity for neighbourhood-level
features in last-mile delivery modelling.

The pipeline executes in three stages:

  1. PCCF geocoding (pccf_geocoding.py)
     Each row in the delivery DataFrame carries a Canada Post postal code.
     The Postal Code Conversion File (PCCF, March 2025 / 2021 Census geography)
     maps every postal code to the Dissemination Area (DAuid) it falls in, plus
     the coordinates of its representative point.  The active PCCF is tried
     first; the retired file is used as a fallback for stale postal codes.
     Rows with no match in either file receive NaN — kept as a data-quality
     signal rather than dropped silently.

  2. Census row loading (src/data_loader/census_DA_loader.py)
     Once every row has a DAuid, we load only the census rows that belong to
     the unique DAs present in the data.  The loader uses a starting-row index
     to seek directly to each geography's block in the multi-GB Statistics
     Canada CSV, reading only the required rows.  Results are cached as Parquet
     so subsequent runs skip the expensive CSV parse.

  3. Census feature building (census_feature_builder.py)
     The long-format census frame (one row per DA × characteristic) is pivoted
     into a wide DA-level feature table.  Bracketed distributions (age, income,
     household size) are summarised as population-weighted means and variances.
     Point estimates (population density, median income, household-size average,
     marital rates) are extracted directly.  The resulting table is then
     left-merged onto the delivery DataFrame keyed by DAuid.

Pipeline entry point
--------------------
``census_main.run_census_enrichment`` is the single function callers should
invoke.  It accepts a DataFrame (or a path to a parquet/csv file), executes the
three stages above, and saves the enriched result to a checkpoint file.

Module layout
-------------
  config.py                — Characteristic ID → midpoint mappings for age,
                             income, and household size brackets; default PCCF
                             column list.  Single source of truth — nothing is
                             hardcoded elsewhere in this sub-package.

  pccf_geocoding.py        — ``add_pccf_geocoding()``: loads active + retired
                             PCCF, filters to SLI=1 (best record per postal
                             code), stacks with active rows winning, and
                             left-merges the requested columns onto the
                             delivery DataFrame.

  census_feature_builder.py — ``build_census_features()``: aggregates the
                             long-format census frame into a DA-level feature
                             table.  Helper functions ``_weighted_stats_by_da``
                             and ``_value_by_da`` do the heavy lifting.

  census_main.py           — Orchestration entry point.  Calls the three
                             stages in order, logs progress, and persists the
                             enriched checkpoint.

Downstream integration
----------------------
The enriched checkpoint (``df_deduped_census.parquet``) is consumed by
``src/modeling/splits.py``, which splits the data into train / validation /
test sets.  NaN census values (postal codes that could not be geocoded, or
DAs that returned no census profile data) are imputed there via the global
training-set mean for each feature, consistent with the imputation applied to
other rate-type features.
"""
