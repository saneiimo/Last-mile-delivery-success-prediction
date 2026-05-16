"""
.venv/Scripts/python.exe -m src.feature_eng.driver_familiarity.familiarity_features_copy

Instrumented copy of compute_familiarity_features for manual validation.

Every intermediate value is printed so you can follow the computation
step by step and verify the result by hand.  Run directly:

    .venv/Scripts/python.exe -m src.feature_eng.driver_familiarity.familiarity_features_copy

The synthetic dataset at the bottom of this file has:
  - 2 drivers:  (T1, R1) and (T2, R1)
  - 5 dates spanning 2024-01-01 to 2024-01-15
  - Multiple stops per driver per date
  - A mix of outcomes (0 = success, 1 = failure)

Only ONE (equivalent_days, k) combination is used (ed=7, k=2) to keep
the printed output compact enough to follow.  Change LAMBDAS and K below
to explore other settings.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.feature_eng.driver_familiarity.config import EARTH_RADIUS_KM

# ── Settings used in this walkthrough ────────────────────────────────────────

BANDWIDTH_CAP_KM = 25.0
MAX_HISTORY_DAYS = 365
BANDWIDTH_CAP_RAD = BANDWIDTH_CAP_KM / EARTH_RADIUS_KM

# One decay rate: λ such that exp(-λ×7) = 0.05  ->  λ = -ln(0.05)/7
_LAMBDA_7 = -math.log(0.05) / 7  # ≈ 0.4284
LAMBDAS = {7: _LAMBDA_7}  # equivalent_days -> λ
K_LIST = [2]  # k values for adaptive bandwidth

LAT_COL = "gps_latitude"
LON_COL = "gps_longitude"
DATE_COL = "event_date"
DRIVER_COLS = ["terminal_id", "route_id"]
OUTCOME_COL = "ifFailed_dlvry"

SEP = "=" * 72
SEP2 = "-" * 72
SEP3 = "." * 72


# ── Helper: km between two lat/lon points (for human-readable printing) ──────


def _km(lat1, lon1, lat2, lon2):
    r1 = np.deg2rad([lat1, lon1])
    r2 = np.deg2rad([lat2, lon2])
    dlat = r2[0] - r1[0]
    dlon = r2[1] - r1[1]
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(r1[0]) * math.cos(r2[0]) * math.sin(dlon / 2) ** 2
    )
    return EARTH_RADIUS_KM * 2 * math.asin(math.sqrt(a))


# ── Instrumented function ─────────────────────────────────────────────────────


def compute_familiarity_features_copy(
    df: pd.DataFrame,
    lambdas: dict[int, float],
    k_neighbors: list[int],
) -> pd.DataFrame:

    print(SEP)
    print("COMPUTE FAMILIARITY FEATURES — instrumented walkthrough")
    print(SEP)
    print(f"\nConfig:")
    print(f"  BANDWIDTH_CAP_KM  = {BANDWIDTH_CAP_KM} km")
    print(f"  BANDWIDTH_CAP_RAD = {BANDWIDTH_CAP_RAD:.6f} rad")
    print(f"  MAX_HISTORY_DAYS  = {MAX_HISTORY_DAYS}")
    print(f"  lambdas           = { {ed: round(l,6) for ed,l in lambdas.items()} }")
    print(f"  k_neighbors       = {k_neighbors}")
    print(f"\nInput DataFrame ({len(df)} rows):")
    print(df.to_string(index=True))

    # ── Initialise ────────────────────────────────────────────────────────────
    out = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(out[DATE_COL]):
        out[DATE_COL] = pd.to_datetime(out[DATE_COL])

    lam_k_combos = [
        (ed, lam, k) for ed, lam in sorted(lambdas.items()) for k in sorted(k_neighbors)
    ]

    feature_cols = []
    for ed in sorted(lambdas):
        for k in sorted(k_neighbors):
            feature_cols += [
                f"fam_score_{ed}d_{k}nn_volume",
                f"fam_score_{ed}d_{k}nn_rate",
            ]
    for col in feature_cols:
        out[col] = np.nan

    group_keys = DRIVER_COLS + [DATE_COL]
    groups = out.groupby(group_keys, sort=True, dropna=False)

    print(f"\n{SEP}")
    print(f"Found {groups.ngroups} (driver, date) groups to process")
    print(SEP)

    # ── Main loop: one iteration per (driver, date) group ────────────────────
    for g_idx, (group_key, group_idx) in enumerate(groups.groups.items()):

        group_rows = out.loc[group_idx]
        key_tuple = group_key if isinstance(group_key, tuple) else (group_key,)
        driver_vals = dict(zip(DRIVER_COLS, key_tuple[: len(DRIVER_COLS)]))
        current_date = pd.Timestamp(key_tuple[len(DRIVER_COLS)])

        print(f"\n{SEP2}")
        print(
            f"GROUP {g_idx+1}/{groups.ngroups}  |  "
            f"driver={driver_vals}  |  date={current_date.date()}"
        )
        print(SEP2)
        print(f"  Stops in this group ({len(group_rows)}):")
        for ri, row in group_rows.iterrows():
            print(
                f"    row {ri}: lat={row[LAT_COL]:.4f}  lon={row[LON_COL]:.4f}"
                f"  outcome={int(row[OUTCOME_COL])}"
            )

        # ── Build history mask ────────────────────────────────────────────────
        driver_mask = pd.Series(True, index=out.index)
        for col, val in driver_vals.items():
            driver_mask &= out[col] == val

        date_low = current_date - pd.Timedelta(days=MAX_HISTORY_DAYS)
        history_mask = (
            driver_mask & (out[DATE_COL] < current_date) & (out[DATE_COL] >= date_low)
        )
        history = out.loc[history_mask]

        print(
            f"\n  History for this driver strictly before {current_date.date()}"
            f" (within {MAX_HISTORY_DAYS} days):"
        )
        if len(history) == 0:
            print(
                "    -> NONE  (no prior stops)  =>  volume=0, rate=NaN for all combos"
            )
            for ed, lam, k in lam_k_combos:
                out.loc[group_idx, f"fam_score_{ed}d_{k}nn_volume"] = 0.0
            continue

        for ri, row in history.iterrows():
            days_ago_i = (current_date - row[DATE_COL]).days
            print(
                f"    row {ri}: date={row[DATE_COL].date()}  "
                f"lat={row[LAT_COL]:.4f}  lon={row[LON_COL]:.4f}  "
                f"outcome={int(row[OUTCOME_COL])}  "
                f"days_ago={days_ago_i}"
            )

        # ── Build coordinates in radians ──────────────────────────────────────
        hist_coords_rad = np.deg2rad(
            history[[LAT_COL, LON_COL]].to_numpy(dtype=np.float64)
        )
        hist_outcomes = history[OUTCOME_COL].to_numpy(dtype=np.float64)
        hist_dates = history[DATE_COL].values
        days_ago = (current_date - pd.DatetimeIndex(hist_dates)).days.to_numpy(
            dtype=np.float64
        )

        # ── Build BallTree ────────────────────────────────────────────────────
        tree = BallTree(hist_coords_rad, metric="haversine")
        print(
            f"\n  BallTree built on {len(history)} historical stops (haversine metric, radians)"
        )

        # ── Batch spatial query ───────────────────────────────────────────────
        query_coords_rad = np.deg2rad(
            group_rows[[LAT_COL, LON_COL]].to_numpy(dtype=np.float64)
        )
        candidate_indices, candidate_dists = tree.query_radius(
            query_coords_rad,
            r=BANDWIDTH_CAP_RAD,
            return_distance=True,
            sort_results=True,
        )
        print(
            f"  query_radius({BANDWIDTH_CAP_KM} km = {BANDWIDTH_CAP_RAD:.6f} rad)"
            f" fired for all {len(group_rows)} stops in one batch call"
        )

        # ── Per-stop kernel computation ───────────────────────────────────────
        group_row_indices = list(group_idx)

        for stop_pos, row_ix in enumerate(group_row_indices):
            q_row = out.loc[row_ix]
            cand_idx = candidate_indices[stop_pos]
            cand_dist = candidate_dists[stop_pos]  # radians, sorted ascending
            n_cand = len(cand_idx)

            print(f"\n  {SEP3}")
            print(
                f"  STOP  row_ix={row_ix}  |  "
                f"lat={q_row[LAT_COL]:.4f}  lon={q_row[LON_COL]:.4f}  "
                f"outcome={int(q_row[OUTCOME_COL])}"
            )
            print(f"  {SEP3}")
            print(f"  Candidates within {BANDWIDTH_CAP_KM} km cap: {n_cand}")

            if n_cand == 0:
                print("    -> Zero candidates  =>  volume=0, rate=NaN")
                for ed, lam, k in lam_k_combos:
                    out.at[row_ix, f"fam_score_{ed}d_{k}nn_volume"] = 0.0
                continue

            # Print candidate details
            cand_days_ago = days_ago[cand_idx]
            cand_outcomes = hist_outcomes[cand_idx]
            print(
                f"\n  {'rank':<5} {'hist_row':<10} {'dist_km':<10} {'dist_rad':<12}"
                f"{'days_ago':<10} {'outcome':<10}"
            )
            print(f"  {'-'*5} {'-'*10} {'-'*10} {'-'*12}{'-'*10} {'-'*10}")
            for rank, (ci, dist_rad, da, oc) in enumerate(
                zip(cand_idx, cand_dist, cand_days_ago, cand_outcomes)
            ):
                hist_r = history.iloc[ci]
                dist_km = _km(
                    q_row[LAT_COL], q_row[LON_COL], hist_r[LAT_COL], hist_r[LON_COL]
                )
                print(
                    f"  {rank+1:<5} {history.index[ci]:<10} {dist_km:<10.4f}"
                    f" {dist_rad:<12.8f}{da:<10.0f} {int(oc):<10}"
                )

            # ── Per (ed, lambda, k) combination ──────────────────────────────
            for ed, lam, k in lam_k_combos:

                print(f"\n  -- ed={ed}d  lambda={lam:.6f}  k={k} --")

                # Adaptive bandwidth
                if n_cand >= k:
                    bw = float(cand_dist[k - 1])
                    bw_km = bw * EARTH_RADIUS_KM
                    print(
                        f"    n_cand={n_cand} >= k={k}  "
                        f"->  bandwidth = dist to {k}-th nearest = "
                        f"{bw:.8f} rad  ({bw_km:.4f} km)"
                    )
                else:
                    bw = BANDWIDTH_CAP_RAD
                    bw_km = BANDWIDTH_CAP_KM
                    print(
                        f"    n_cand={n_cand} < k={k}  "
                        f"->  bandwidth = cap = "
                        f"{bw:.8f} rad  ({bw_km:.4f} km)"
                    )

                # Kernel, recency, combined weight per candidate
                kernel_vals = np.exp(-0.5 * (cand_dist / bw) ** 2)
                recency = np.exp(-lam * cand_days_ago)
                weighted = kernel_vals * recency

                print(
                    f"\n    {'rank':<5} {'dist_rad':<12} {'kernel':<10}"
                    f" {'days_ago':<10} {'recency':<10} {'weight':<10} {'outcome':<8}"
                )
                print(
                    f"    {'-'*5} {'-'*12} {'-'*10}"
                    f" {'-'*10} {'-'*10} {'-'*10} {'-'*8}"
                )
                for rank, (dr, kv, da, rc, wt, oc) in enumerate(
                    zip(
                        cand_dist,
                        kernel_vals,
                        cand_days_ago,
                        recency,
                        weighted,
                        cand_outcomes,
                    )
                ):
                    print(
                        f"    {rank+1:<5} {dr:<12.8f} {kv:<10.6f}"
                        f" {da:<10.0f} {rc:<10.6f} {wt:<10.6f} {int(oc):<8}"
                    )

                # Volume and rate
                volume = float(weighted.sum())
                weighted_outcome_sum = float((weighted * cand_outcomes).sum())
                rate = weighted_outcome_sum / volume if volume > 0 else float("nan")

                print(
                    f"\n    volume = sum(weight)       = {' + '.join(f'{w:.6f}' for w in weighted)}"
                )
                print(f"           = {volume:.6f}")
                print(f"    rate   = sum(weight*outcome) / volume")
                print(
                    f"           = ({' + '.join(f'{w:.6f}×{int(o)}' for w,o in zip(weighted,cand_outcomes))}) / {volume:.6f}"
                )
                print(f"           = {weighted_outcome_sum:.6f} / {volume:.6f}")
                print(
                    f"           = {rate:.6f}"
                    if not math.isnan(rate)
                    else "           = NaN"
                )

                out.at[row_ix, f"fam_score_{ed}d_{k}nn_volume"] = volume
                out.at[row_ix, f"fam_score_{ed}d_{k}nn_rate"] = rate

    # ── Final output ──────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("FINAL OUTPUT")
    print(SEP)
    display_cols = (
        DRIVER_COLS + [DATE_COL, LAT_COL, LON_COL, OUTCOME_COL] + feature_cols
    )
    print(out[display_cols].to_string(index=True))
    print(f"\n{SEP}")

    return out


# ── Synthetic dataset ─────────────────────────────────────────────────────────
#
# Driver (T1, R1): operates in downtown Toronto area (43.65, -79.38)
# Driver (T2, R1): operates in north Toronto area  (43.73, -79.41)
#                  far enough from T1 to have independent histories
#
# 5 dates:  Jan 1, Jan 3, Jan 6, Jan 10, Jan 15
# Multiple stops per driver per date.
# Outcomes are hand-chosen so the final rate is easy to sanity-check.
#
#   (T1, R1) history that feeds Jan-15 computation:
#     Jan-01: 2 stops, both successes (outcome=0)
#     Jan-03: 2 stops, 1 success + 1 failure
#     Jan-06: 2 stops, both failures (outcome=1)
#     Jan-10: 2 stops, 1 success + 1 failure
#   -> Jan-15 query should see a weighted mix biased toward recent failures.


def _make_synthetic_df() -> pd.DataFrame:
    rows = [
        # ── Driver T1/R1 ──────────────────────────────────────────────────
        # Jan 01 — 2 stops, both successes
        {
            "terminal_id": "T1",
            "route_id": "R1",
            "event_date": "2024-01-01",
            "gps_latitude": 43.6500,
            "gps_longitude": -79.3800,
            "ifFailed_dlvry": 0,
        },
        {
            "terminal_id": "T1",
            "route_id": "R1",
            "event_date": "2024-01-01",
            "gps_latitude": 43.6510,
            "gps_longitude": -79.3810,
            "ifFailed_dlvry": 0,
        },
        # Jan 03 — 2 stops, 1 success + 1 failure
        {
            "terminal_id": "T1",
            "route_id": "R1",
            "event_date": "2024-01-03",
            "gps_latitude": 43.6502,
            "gps_longitude": -79.3802,
            "ifFailed_dlvry": 0,
        },
        {
            "terminal_id": "T1",
            "route_id": "R1",
            "event_date": "2024-01-03",
            "gps_latitude": 43.6508,
            "gps_longitude": -79.3808,
            "ifFailed_dlvry": 1,
        },
        # Jan 06 — 2 stops, both failures
        {
            "terminal_id": "T1",
            "route_id": "R1",
            "event_date": "2024-01-06",
            "gps_latitude": 43.6505,
            "gps_longitude": -79.3805,
            "ifFailed_dlvry": 1,
        },
        {
            "terminal_id": "T1",
            "route_id": "R1",
            "event_date": "2024-01-06",
            "gps_latitude": 43.6512,
            "gps_longitude": -79.3812,
            "ifFailed_dlvry": 1,
        },
        # Jan 10 — 2 stops, 1 success + 1 failure
        {
            "terminal_id": "T1",
            "route_id": "R1",
            "event_date": "2024-01-10",
            "gps_latitude": 43.6503,
            "gps_longitude": -79.3803,
            "ifFailed_dlvry": 0,
        },
        {
            "terminal_id": "T1",
            "route_id": "R1",
            "event_date": "2024-01-10",
            "gps_latitude": 43.6507,
            "gps_longitude": -79.3807,
            "ifFailed_dlvry": 1,
        },
        # Jan 15 — 2 query stops (history = all Jan-01 through Jan-10 above)
        {
            "terminal_id": "T1",
            "route_id": "R1",
            "event_date": "2024-01-15",
            "gps_latitude": 43.6504,
            "gps_longitude": -79.3804,
            "ifFailed_dlvry": 0,
        },
        {
            "terminal_id": "T1",
            "route_id": "R1",
            "event_date": "2024-01-15",
            "gps_latitude": 43.6509,
            "gps_longitude": -79.3809,
            "ifFailed_dlvry": 1,
        },
        # ── Driver T2/R1 ──────────────────────────────────────────────────
        # Jan 01 — 2 stops, no history yet
        {
            "terminal_id": "T2",
            "route_id": "R1",
            "event_date": "2024-01-01",
            "gps_latitude": 43.7300,
            "gps_longitude": -79.4100,
            "ifFailed_dlvry": 1,
        },
        {
            "terminal_id": "T2",
            "route_id": "R1",
            "event_date": "2024-01-01",
            "gps_latitude": 43.7310,
            "gps_longitude": -79.4110,
            "ifFailed_dlvry": 0,
        },
        # Jan 06 — 2 stops (history = Jan-01 above)
        {
            "terminal_id": "T2",
            "route_id": "R1",
            "event_date": "2024-01-06",
            "gps_latitude": 43.7305,
            "gps_longitude": -79.4105,
            "ifFailed_dlvry": 0,
        },
        {
            "terminal_id": "T2",
            "route_id": "R1",
            "event_date": "2024-01-06",
            "gps_latitude": 43.7308,
            "gps_longitude": -79.4108,
            "ifFailed_dlvry": 1,
        },
        # Jan 15 — 2 stops (history = Jan-01 + Jan-06 above)
        {
            "terminal_id": "T2",
            "route_id": "R1",
            "event_date": "2024-01-15",
            "gps_latitude": 43.7302,
            "gps_longitude": -79.4102,
            "ifFailed_dlvry": 0,
        },
        {
            "terminal_id": "T2",
            "route_id": "R1",
            "event_date": "2024-01-15",
            "gps_latitude": 43.7307,
            "gps_longitude": -79.4107,
            "ifFailed_dlvry": 1,
        },
    ]
    df = pd.DataFrame(rows).reset_index(drop=True)
    df["event_date"] = pd.to_datetime(df["event_date"])
    return df


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = _make_synthetic_df()
    result = compute_familiarity_features_copy(df, LAMBDAS, K_LIST)
