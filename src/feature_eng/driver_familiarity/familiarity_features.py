"""
Adaptive KDE driver familiarity feature engineering.

For each (driver, date) group, builds one BallTree on the driver's historical
stop coordinates, then computes weighted familiarity scores for every stop in
that group using exponential time-decay and an adaptive Gaussian kernel.

Feature naming convention:
    fam_score_{equivalent_days}d_{k}nn_volume
    fam_score_{equivalent_days}d_{k}nn_rate

Example:  fam_score_30d_10nn_volume means "30-day equivalent window, 10 nearest
neighbours used to set the adaptive bandwidth".
"""
from __future__ import annotations

import time as _time

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.feature_eng.driver_familiarity.config import (
    BANDWIDTH_CAP_KM,
    DATE_COL,
    DRIVER_COLS,
    EARTH_RADIUS_KM,
    LAT_COL,
    LON_COL,
    MAX_HISTORY_DAYS,
    OUTCOME_COL,
)
from src.feature_eng.driver_familiarity.kde_utils import (
    adaptive_bandwidth,
    gaussian_kernel,
)

def _feature_names(lambdas: dict[int, float], k_neighbors: list[int]) -> list[str]:
    """Return the ordered list of output column names."""
    cols: list[str] = []
    for ed in sorted(lambdas):
        for k in sorted(k_neighbors):
            cols.append(f"fam_score_{ed}d_{k}nn_volume")
            cols.append(f"fam_score_{ed}d_{k}nn_rate")
    return cols


def compute_familiarity_features(
    df: pd.DataFrame,
    lambdas: dict[int, float],
    k_neighbors: list[int],
    *,
    lat_col: str = LAT_COL,
    lon_col: str = LON_COL,
    date_col: str = DATE_COL,
    driver_cols: list[str] = DRIVER_COLS,
    outcome_col: str = OUTCOME_COL,
    max_history_days: int = MAX_HISTORY_DAYS,
    bandwidth_cap_km: float = BANDWIDTH_CAP_KM,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Compute adaptive KDE familiarity features for every row in *df*.

    For each unique (driver, date) group — where driver = (terminal_id, route_id)
    — the function:

      1. Gathers all historical stops by the same driver strictly before
         *date_col* and within *max_history_days* (no leakage).
      2. Builds one BallTree on those historical coordinates (haversine metric,
         radians).  The tree is reused for all stops in the group and for all
         (lambda, k) combinations.
      3. Issues a single batch ``query_radius`` call across all stops in the
         group to find candidate neighbours within *bandwidth_cap_km* (the hard
         spatial cutoff).  This candidate set is reused across all (lambda, k)
         combinations per stop.
      4. For each (equivalent_days, lambda, k) combination computes:
           - adaptive bandwidth from the candidate set distances
           - familiarity_volume = Σ kernel(d_i, bw) × exp(-λ × days_ago_i)
           - familiarity_rate   = Σ kernel × recency_weight × outcome_i
                                  / familiarity_volume

    NaN rate values (zero-history case) are left as NaN for downstream
    imputation by ``_impute_features_from_train`` in ``splits.py``.

    Args:
        df:               Input DataFrame; must contain *lat_col*, *lon_col*,
                          *date_col*, *driver_cols*, and *outcome_col*.
        lambdas:          Dict mapping equivalent_days → λ, produced by
                          ``kde_utils.compute_lambdas``.
        k_neighbors:      List of k values for adaptive bandwidth.
        lat_col:          Latitude column name.
        lon_col:          Longitude column name.
        date_col:         Date column name (date-level grouping; must be
                          castable to ``pd.Timestamp``).
        driver_cols:      Columns that together identify one driver.
        outcome_col:      Binary outcome column (1 = failure, 0 = success).
        max_history_days: Maximum lookback in days for historical stops.
        bandwidth_cap_km: Hard spatial cutoff in kilometres.
        verbose:          Print progress and timing information.

    Returns:
        Copy of *df* with all familiarity feature columns appended.
    """
    bandwidth_cap_rad = bandwidth_cap_km / EARTH_RADIUS_KM

    out = df.copy()

    # Ensure date column is datetime for arithmetic.
    if not pd.api.types.is_datetime64_any_dtype(out[date_col]):
        out[date_col] = pd.to_datetime(out[date_col])

    # Build sorted (equivalent_days, lambda, k) combos in deterministic order.
    lam_k_combos: list[tuple[int, float, int]] = [
        (ed, lam, k)
        for ed, lam in sorted(lambdas.items())
        for k in sorted(k_neighbors)
    ]

    feature_cols = _feature_names(lambdas, k_neighbors)
    for col in feature_cols:
        out[col] = np.nan

    # Group keys: one unique (driver..., date) tuple per group.
    group_keys = driver_cols + [date_col]
    groups = out.groupby(group_keys, sort=False, dropna=False)
    n_groups = groups.ngroups

    t_start = _time.perf_counter()
    if verbose:
        print(f"[familiarity] Starting: {n_groups} (driver, date) groups, "
              f"{len(out)} total stops, "
              f"{len(lam_k_combos)} (lambda, k) combinations.")

    total_stops = 0

    for g_idx, (group_key, group_idx) in enumerate(groups.groups.items()):
        group_rows = out.loc[group_idx]

        # Unpack driver identity and current date.
        # groupby always returns a tuple when grouping on 2+ columns.
        key_tuple: tuple = group_key if isinstance(group_key, tuple) else (group_key,)
        driver_vals = dict(zip(driver_cols, key_tuple[: len(driver_cols)]))
        current_date = key_tuple[len(driver_cols)]

        current_date = pd.Timestamp(current_date)

        # ── Build history mask ──────────────────────────────────────────
        driver_mask = pd.Series(True, index=out.index)
        for col, val in driver_vals.items():
            if val is None or (isinstance(val, float) and np.isnan(val)):
                driver_mask &= out[col].isna()
            else:
                driver_mask &= out[col] == val

        date_cutoff_low = current_date - pd.Timedelta(days=max_history_days)
        history_mask = (
            driver_mask
            & (out[date_col] < current_date)
            & (out[date_col] >= date_cutoff_low)
        )
        history = out.loc[history_mask]

        n_hist = len(history)
        n_group = len(group_rows)
        total_stops += n_group

        # If no history, set volume=0 and leave rate=NaN for every stop.
        if n_hist == 0:
            for ed, lam, k in lam_k_combos:
                vol_col = f"fam_score_{ed}d_{k}nn_volume"
                out.loc[group_idx, vol_col] = 0.0
            # rate columns remain NaN (already initialised above)
            if verbose and (g_idx % 500 == 0 or g_idx == n_groups - 1):
                elapsed = _time.perf_counter() - t_start
                print(f"  [familiarity] group {g_idx + 1}/{n_groups} "
                      f"(no history) — {elapsed:.1f}s elapsed")
            continue

        # ── Build coordinates in radians ────────────────────────────────
        hist_coords_rad = np.deg2rad(
            history[[lat_col, lon_col]].to_numpy(dtype=np.float64)
        )
        hist_outcomes = history[outcome_col].to_numpy(dtype=np.float64)

        # Days elapsed since each historical stop (scalar per history row).
        hist_dates = history[date_col].values  # numpy datetime64
        days_ago = (current_date - pd.DatetimeIndex(hist_dates)).days.to_numpy(
            dtype=np.float64
        )

        # ── Build BallTree once per (driver, date) group ────────────────
        tree = BallTree(hist_coords_rad, metric="haversine")

        # ── Batch query: all stops in this group, radius = cap ──────────
        query_coords_rad = np.deg2rad(
            group_rows[[lat_col, lon_col]].to_numpy(dtype=np.float64)
        )

        # query_radius returns arrays of arrays (one per query point).
        # sort_results=True → distances are sorted ascending per stop.
        candidate_indices, candidate_dists = tree.query_radius(
            query_coords_rad,
            r=bandwidth_cap_rad,
            return_distance=True,
            sort_results=True,
        )

        # ── Per-stop kernel computation ─────────────────────────────────
        group_row_indices = list(group_idx)

        for stop_pos, row_ix in enumerate(group_row_indices):
            cand_idx = candidate_indices[stop_pos]   # indices into history
            cand_dist = candidate_dists[stop_pos]    # radians, sorted asc
            n_cand = len(cand_idx)

            if n_cand == 0:
                # Zero historical stops within cap → volume=0, rate=NaN.
                for ed, lam, k in lam_k_combos:
                    out.at[row_ix, f"fam_score_{ed}d_{k}nn_volume"] = 0.0
                continue

            # Recency weights and outcomes for the candidate set (shared
            # across all (lambda, k) combos for this stop).
            cand_days_ago = days_ago[cand_idx]
            cand_outcomes = hist_outcomes[cand_idx]

            for ed, lam, k in lam_k_combos:
                bw = adaptive_bandwidth(cand_dist, k, bandwidth_cap_rad)
                kernel_vals = gaussian_kernel(cand_dist, bw)
                recency = np.exp(-lam * cand_days_ago)
                weighted = kernel_vals * recency

                volume = float(weighted.sum())
                rate = (
                    float((weighted * cand_outcomes).sum()) / volume
                    if volume > 0
                    else float("nan")
                )

                out.at[row_ix, f"fam_score_{ed}d_{k}nn_volume"] = volume
                out.at[row_ix, f"fam_score_{ed}d_{k}nn_rate"] = rate

        if verbose and (g_idx % 500 == 0 or g_idx == n_groups - 1):
            elapsed = _time.perf_counter() - t_start
            print(f"  [familiarity] group {g_idx + 1}/{n_groups} "
                  f"(hist={n_hist}, stops={n_group}) — {elapsed:.1f}s elapsed")

    if verbose:
        elapsed = _time.perf_counter() - t_start
        print(f"[familiarity] Done: {n_groups} groups, {total_stops} stops, "
              f"{elapsed:.2f}s total.")

    return out
