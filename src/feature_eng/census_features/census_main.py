"""
Orchestration entry point for the census enrichment pipeline.

Call :func:`run_census_enrichment` to:

  1. Load a delivery DataFrame (from memory or a parquet/csv path).
  2. Attach PCCF geocoding columns (DAuid, coordinates, geocoding flag).
  3. Load the census profile rows for every unique DA in the data.
  4. Build DA-level census features (age, income, household, dwelling…).
  5. Left-merge the features onto the delivery DataFrame.
  6. Optionally save a parquet checkpoint.

All tunable parameters (PCCF column selection, input/output paths) are
sourced from :mod:`config` and :mod:`src.config.paths` so nothing is
hardcoded here.

Example
-------
>>> from src.feature_eng.census_features.census_main import run_census_enrichment
>>> df_enriched = run_census_enrichment("data/processed/df_deduped.parquet")

Or from another script that already has the DataFrame in memory:

>>> df_enriched = run_census_enrichment(df, save=False)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Union

import pandas as pd

from src.config.paths import CENSUS_ENRICHED_NAME, PROCESSED_DIR
from src.data_loader.census_DA_loader import load_census_rows_by_da
from src.data_loader.checkpoint_io import save_checkpoint
from src.feature_eng.census_features.census_feature_builder import build_census_features
from src.feature_eng.census_features.config import DEFAULT_PCCF_COLS
from src.feature_eng.census_features.pccf_geocoding import add_pccf_geocoding


def run_census_enrichment(
    df: Union[pd.DataFrame, str, Path],
    *,
    pccf_cols: list[str] = DEFAULT_PCCF_COLS,
    include_retired_pccf: bool = True,
    pccf_cache: bool = True,
    census_cache: bool = True,
    save: bool = False,
    output_path: Union[str, Path, None] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run the full census enrichment pipeline on a delivery DataFrame.

    Executes the three stages in order — PCCF geocoding, census row loading,
    and census feature building — then merges the resulting DA-level features
    onto the delivery DataFrame and (optionally) persists a parquet checkpoint.

    Parameters
    ----------
    df : DataFrame | str | Path
        Delivery DataFrame already in memory, or a path to a ``.parquet`` /
        ``.csv`` file.  Must contain a ``postal_code`` column.
    pccf_cols : list[str]
        PCCF columns to attach during geocoding.  Defaults to
        ``DEFAULT_PCCF_COLS`` from ``config.py``
        (``["postal_code", "DAuid", "LAT_PCCF", "LONG_PCCF", "Rep_Pt_Type"]``).
    include_retired_pccf : bool
        If ``True`` (default), consult the retired PCCF as a fallback for
        postal codes absent from the active file.
    pccf_cache : bool
        If ``True`` (default), reuse or write a Parquet cache beside the
        PCCF ``.txt`` file (passed to :func:`~pccf_geocoding.add_pccf_geocoding`).
    census_cache : bool
        If ``True`` (default), reuse or write a Parquet cache beside the
        census CSV file (passed to
        :func:`~src.data_loader.census_DA_loader.load_census_rows_by_da`).
    save : bool
        If ``True`` (default), write the enriched DataFrame to
        ``output_path`` as a parquet checkpoint.
    output_path : str | Path | None
        Destination path for the parquet checkpoint.  When ``None``
        (default), uses ``PROCESSED_DIR / CENSUS_ENRICHED_NAME`` from
        ``src/config/paths.py``.
    verbose : bool
        If ``True`` (default), print progress banners and timing information.

    Returns
    -------
    pd.DataFrame
        Enriched delivery DataFrame with all census feature columns appended.
        Row count and index are identical to the input; unmatched DAs receive
        NaN for all census feature columns.

    Notes
    -----
    The ``DAuid`` column written to the DataFrame during Stage 1 is retained
    in the output.  If the input already has a ``DAuid`` column (e.g. from a
    prior run), Stage 1 will attempt to merge a second ``DAuid`` from the PCCF
    and pandas will suffix it — consider dropping the original column before
    calling this function.
    """
    t_total = time.perf_counter()

    # ── Resolve output path ───────────────────────────────────────────────────
    if output_path is None:
        output_path = PROCESSED_DIR / CENSUS_ENRICHED_NAME

    # ── Stage 0: Load input if a path was supplied ────────────────────────────
    # Resolve to a concrete DataFrame so all subsequent stages are typed correctly.
    if isinstance(df, (str, Path)):
        p = Path(df)
        if verbose:
            print(f"[census_main] Loading input from: {p}")
        df_work: pd.DataFrame = (
            pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
        )
    else:
        df_work = df

    if verbose:
        print("=" * 60)
        print("[census_main] Starting census enrichment pipeline")
        print(f"  Input shape         : {df_work.shape}")
        print(f"  Unique postal codes : {df_work['postal_code'].nunique():,}")
        print(f"  PCCF cols requested : {pccf_cols}")
        print(f"  Include retired PCCF: {include_retired_pccf}")
        print(f"  Cache PCCF          : {pccf_cache}")
        print(f"  Cache census        : {census_cache}")
        print(f"  Save checkpoint     : {save}")
        if save:
            print(f"  Output path         : {output_path}")
        print("=" * 60)

    # ── Stage 1: PCCF geocoding ───────────────────────────────────────────────
    if verbose:
        print("\n[census_main] Stage 1 — PCCF geocoding")

    t1 = time.perf_counter()
    df_work, _active_pccf, _retired_pccf = add_pccf_geocoding(
        df_work,
        pccf_cols=pccf_cols,
        include_retired=include_retired_pccf,
        cache=pccf_cache,
    )

    if verbose:
        n_da_matched = int(df_work["DAuid"].notna().sum())
        pct_matched = 100.0 * n_da_matched / len(df_work)
        print(
            f"\t→ {n_da_matched:,} / {len(df_work):,} rows have a DAuid "
            f"({pct_matched:.1f}%)  [{time.perf_counter() - t1:.1f}s]"
        )

    # ── Stage 2: Census row loading ───────────────────────────────────────────
    if verbose:
        print("\n[census_main] Stage 2 — Loading census profile rows")

    t2 = time.perf_counter()
    df_census, missing_das = load_census_rows_by_da(df_work, cache=census_cache)

    if verbose:
        n_das_requested = int(df_work["DAuid"].dropna().nunique())
        print(
            f"\t→ Census rows loaded for {n_das_requested - len(missing_das):,} / "
            f"{n_das_requested:,} unique DAs  [{time.perf_counter() - t2:.1f}s]"
        )
        if missing_das:
            print(f"\t  DAs not found in census profile: {len(missing_das):,}")

    # ── Stage 3: Feature building ─────────────────────────────────────────────
    if verbose:
        print("\n[census_main] Stage 3 — Building census features")

    t3 = time.perf_counter()
    features = build_census_features(df_census)

    if verbose:
        print(
            f"\t→ Built {len(features.columns)} feature columns "
            f"for {len(features):,} DAs  [{time.perf_counter() - t3:.1f}s]"
        )

    # ── Merge features back onto the delivery DataFrame ───────────────────────
    df_work = df_work.merge(features, how="left", left_on="DAuid", right_index=True)

    if verbose:
        first_feat_col = features.columns[0]
        n_with_features = int(df_work[first_feat_col].notna().sum())
        pct_features = 100.0 * n_with_features / len(df_work)
        print(
            f"\n[census_main] Rows with at least one census feature: "
            f"{n_with_features:,} / {len(df_work):,}  ({pct_features:.1f}%)"
        )

    # ── Save checkpoint ───────────────────────────────────────────────────────
    if save:
        if verbose:
            print(f"\n[census_main] Saving checkpoint to: {output_path}")
        save_checkpoint(df_work, output_path)

    elapsed = time.perf_counter() - t_total
    if verbose:
        print("=" * 60)
        print(f"[census_main] Pipeline complete in {elapsed:.1f}s")
        print(f"  Output shape: {df_work.shape}")
        print("=" * 60)

    return df_work


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Enrich a delivery parquet file with Statistics Canada census "
            "features at the Dissemination Area (DA) level."
        )
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to the input .parquet or .csv file (e.g. data/processed/df_deduped.parquet).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Path for the enriched output parquet file.  "
            "Defaults to PROCESSED_DIR / CENSUS_ENRICHED_NAME from paths.py."
        ),
    )
    parser.add_argument(
        "--no-retired-pccf",
        action="store_true",
        help="Skip the retired PCCF fallback (only use the active file).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable Parquet caching for both the PCCF and the census data.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write the output checkpoint (useful for dry runs / debugging).",
    )

    args = parser.parse_args()

    run_census_enrichment(
        df=args.input,
        include_retired_pccf=not args.no_retired_pccf,
        pccf_cache=not args.no_cache,
        census_cache=not args.no_cache,
        save=not args.no_save,
        output_path=args.output,
        verbose=True,
    )
