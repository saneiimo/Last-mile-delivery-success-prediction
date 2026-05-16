"""
Orchestration script for the adaptive KDE driver familiarity feature.

Mirrors the structure of existing rolling feature main scripts.  Call
``run_familiarity_pipeline`` to add familiarity features to a DataFrame,
or run the script directly to apply to a data file specified via arguments.

At startup, ``compute_lambdas`` is called **once** using the config values.
The resulting ``lambdas`` dict is logged and then passed to
``compute_familiarity_features`` — threshold_pct is not propagated further.

Deduplication toggle
--------------------
Pass ``deduplicate=True`` to clean temporal near-duplicates before computing
familiarity features.  This matters because the KDE history is built from
past stops — if the same physical stop was scanned five times in one minute,
all five rows would otherwise contribute to every future familiarity score,
inflating the weighted sums without adding real information.

When ``deduplicate=True`` the pipeline:
  1. Tags every row of the input df with its original position.
  2. Calls ``dedup_temporal_duplicates`` (grouped by DEFAULT_ADDRESS_KEY)
     to produce a smaller, clean df.
  3. Runs the familiarity pipeline on the clean df.
  4. Writes computed features back to **all** rows of the original df:
       - Kept rows  → direct assignment via the original-position tag.
       - Dropped rows → inherit features from their address-matched
         representative (same driver, date, lat, lon).  The query stop's
         own outcome plays no role in its familiarity features, so a
         dropped duplicate at the same location gets identical scores.
  5. Drops the internal tracking column from the output.
"""
from __future__ import annotations

import time
import pandas as pd

from src.feature_eng.driver_familiarity.config import (
    BANDWIDTH_CAP_KM,
    DATE_COL,
    DEFAULT_K_NEIGHBORS,
    DRIVER_COLS,
    EQUIVALENT_DAYS,
    MAX_HISTORY_DAYS,
    THRESHOLD_PCT,
)
from src.feature_eng.driver_familiarity.kde_utils import compute_lambdas
from src.feature_eng.driver_familiarity.familiarity_features import (
    compute_familiarity_features,
)
from src.data_loader.dedup_temporal import (
    dedup_temporal_duplicates,
    DEFAULT_ADDRESS_KEY,
    CLUSTER_ID_COL,
)


def run_familiarity_pipeline(
    df: pd.DataFrame,
    *,
    deduplicate: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Add adaptive KDE driver familiarity features to *df*.

    Reads all tunable parameters from ``config.py`` — nothing is hardcoded
    here.  ``compute_lambdas`` is called exactly once; the lambdas dict is
    logged and forwarded to ``compute_familiarity_features``.

    Args:
        df:           Input DataFrame.  Must contain the columns declared in
                      ``config.py`` (lat/lon, date, driver, outcome).
        deduplicate:  If True, temporal near-duplicates (same address, same
                      outcome, within 1-minute window) are collapsed to one
                      representative row before the KDE history is built.
                      Features are then written back to every row of the
                      original df — dropped duplicates inherit features from
                      their address-matched representative.  Use this when
                      the raw data contains multiple scans of the same
                      physical stop, to prevent duplicate stops from
                      inflating the weighted familiarity sums.
                      If False (default), the df is used as-is.
        verbose:      If True, log config, dedup summary, group progress,
                      and timing.

    Returns:
        Copy of *df* with all familiarity feature columns appended.
        Row count and index are identical to the input.
    """
    lambdas = compute_lambdas(EQUIVALENT_DAYS, THRESHOLD_PCT)

    if verbose:
        print("=" * 60)
        print("[familiarity_main] Starting driver familiarity pipeline")
        print(f"  EQUIVALENT_DAYS    : {EQUIVALENT_DAYS}")
        print(f"  THRESHOLD_PCT      : {THRESHOLD_PCT}")
        print(f"  lambdas            : { {d: round(l, 6) for d, l in lambdas.items()} }")
        print(f"  DEFAULT_K_NEIGHBORS: {DEFAULT_K_NEIGHBORS}")
        print(f"  BANDWIDTH_CAP_KM   : {BANDWIDTH_CAP_KM}")
        print(f"  MAX_HISTORY_DAYS   : {MAX_HISTORY_DAYS}")
        print(f"  deduplicate        : {deduplicate}")
        print(f"  Input shape        : {df.shape}")
        print("=" * 60)

    t0 = time.perf_counter()

    if deduplicate:
        enriched = _run_with_dedup(df, lambdas=lambdas, verbose=verbose)
    else:
        enriched = compute_familiarity_features(
            df,
            lambdas=lambdas,
            k_neighbors=DEFAULT_K_NEIGHBORS,
            verbose=verbose,
        )

    elapsed = time.perf_counter() - t0

    if verbose:
        fam_cols  = [c for c in enriched.columns if c.startswith("fam_score_")]
        vol_cols  = [c for c in fam_cols if c.endswith("_volume")]
        rate_cols = [c for c in fam_cols if c.endswith("_rate")]

        n_groups = enriched.groupby(
            DRIVER_COLS + [DATE_COL], dropna=False
        ).ngroups

        print("=" * 60)
        print(f"[familiarity_main] Pipeline complete in {elapsed:.2f}s")
        print(f"  (driver, date) groups processed: {n_groups}")
        print(f"  Total stops in output          : {len(enriched)}")
        print(f"  Feature columns added          : {len(fam_cols)}")
        print(f"  Volume columns (no NaN)        : {len(vol_cols)}")
        print(f"  Rate columns (NaN = no history): {len(rate_cols)}")
        if rate_cols:
            nan_rate_pct = enriched[rate_cols].isna().mean().mean() * 100
            print(f"  Avg NaN rate across rate cols  : {nan_rate_pct:.1f}%")
        print("=" * 60)

    return enriched


# ---------------------------------------------------------------------------
# Internal helper: dedup → run → write back
# ---------------------------------------------------------------------------


def _run_with_dedup(
    df: pd.DataFrame,
    *,
    lambdas: dict[int, float],
    verbose: bool,
) -> pd.DataFrame:
    """
    Run the familiarity pipeline on a deduplicated copy of *df*, then write
    the computed features back to every row of the original *df*.

    Steps
    -----
    1. Dedup by DEFAULT_ADDRESS_KEY via dedup_temporal_duplicates with
       return_cluster_id=True.  Every row — kept and dropped — receives a
       unique integer cluster ID.  Rows in the same temporal cluster share
       the same ID.  The dedup'd df also gains a CLUSTER_ID_COL column.

    2. Run compute_familiarity_features on the clean df.

    3. Build a lookup keyed by CLUSTER_ID_COL (one row per cluster).  Index
       it with the cluster IDs of all original rows to assign features in
       one exact, unambiguous join.  Because cluster IDs are 1:1 between
       each kept row and its cluster, dropped rows automatically inherit
       from their correct representative — not just any row with the same
       address, date, and outcome, but the specific kept row that heads
       their temporal cluster.
    """
    # ── Step 1: dedup with cluster labels ────────────────────────────────
    df_dedup, cluster_ids_all = dedup_temporal_duplicates(
        df,
        address_key=list(DEFAULT_ADDRESS_KEY),
        return_cluster_id=True,
    )
    n_kept    = len(df_dedup)
    n_dropped = len(df) - n_kept

    if verbose:
        print(f"[familiarity_main] Dedup: {len(df):,} -> {n_kept:,} rows "
              f"({n_dropped:,} dropped).  Running pipeline on clean df.")

    # ── Step 2: run familiarity on clean df ───────────────────────────────
    # df_dedup contains CLUSTER_ID_COL as a regular column; it is ignored
    # by compute_familiarity_features and passes through to the output.
    df_dedup_enriched = compute_familiarity_features(
        df_dedup,
        lambdas=lambdas,
        k_neighbors=DEFAULT_K_NEIGHBORS,
        verbose=verbose,
    )

    fam_cols = [c for c in df_dedup_enriched.columns if c.startswith("fam_score_")]

    # ── Step 3: single exact write-back via cluster ID ────────────────────
    # lookup has one row per cluster (cluster ID is unique per kept row).
    # Indexing with cluster_ids_all maps every original row to its correct
    # cluster representative — exact for kept rows, and also exact for
    # dropped rows because each dropped row carries the ID of the specific
    # kept row that heads its temporal cluster.
    lookup = df_dedup_enriched.set_index(CLUSTER_ID_COL)[fam_cols]

    result = df.copy()
    result[fam_cols] = lookup.loc[cluster_ids_all.to_numpy()].to_numpy()

    return result
