"""
Orchestration script for the adaptive KDE driver familiarity feature.

Mirrors the structure of existing rolling feature main scripts.  Call
``run_familiarity_pipeline`` to add familiarity features to a DataFrame,
or run the script directly to apply to a data file specified via arguments.

At startup, ``compute_lambdas`` is called **once** using the config values.
The resulting ``lambdas`` dict is logged and then passed to
``compute_familiarity_features`` — threshold_pct is not propagated further.
"""
from __future__ import annotations

import time
import pandas as pd

from src.feature_eng.driver_familiarity.config import (
    BANDWIDTH_CAP_KM,
    DEFAULT_K_NEIGHBORS,
    EQUIVALENT_DAYS,
    MAX_HISTORY_DAYS,
    THRESHOLD_PCT,
)
from src.feature_eng.driver_familiarity.kde_utils import compute_lambdas
from src.feature_eng.driver_familiarity.familiarity_features import (
    compute_familiarity_features,
)


def run_familiarity_pipeline(
    df: pd.DataFrame,
    *,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Add adaptive KDE driver familiarity features to *df*.

    Reads all tunable parameters from ``config.py`` — nothing is hardcoded here.
    ``compute_lambdas`` is called exactly once; the lambdas dict is logged and
    forwarded to ``compute_familiarity_features``.

    Args:
        df:      Input DataFrame.  Must contain the columns declared in
                 ``config.py`` (lat/lon, date, driver, outcome).
        verbose: If True, log config, group progress, and timing.

    Returns:
        Copy of *df* enriched with all familiarity feature columns.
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
        print(f"  Input shape        : {df.shape}")
        print("=" * 60)

    t0 = time.perf_counter()
    result = compute_familiarity_features(
        df,
        lambdas=lambdas,
        k_neighbors=DEFAULT_K_NEIGHBORS,
        verbose=verbose,
    )
    elapsed = time.perf_counter() - t0

    # Compute summary statistics for the log.
    fam_cols = [c for c in result.columns if c.startswith("fam_score_")]
    vol_cols = [c for c in fam_cols if c.endswith("_volume")]
    rate_cols = [c for c in fam_cols if c.endswith("_rate")]

    if verbose:
        n_groups_processed = result.groupby(
            ["terminal_id", "route_id", "event_date"], dropna=False
        ).ngroups

        print("=" * 60)
        print(f"[familiarity_main] Pipeline complete in {elapsed:.2f}s")
        print(f"  (driver, date) groups processed: {n_groups_processed}")
        print(f"  Total stops processed          : {len(result)}")
        print(f"  Feature columns added          : {len(fam_cols)}")
        print(f"  Volume columns (no NaN)        : {len(vol_cols)}")
        print(f"  Rate columns (NaN = no history): {len(rate_cols)}")
        if rate_cols:
            nan_rate_pct = result[rate_cols].isna().mean().mean() * 100
            print(f"  Avg NaN rate across rate cols  : {nan_rate_pct:.1f}%")
        print("=" * 60)

    return result
