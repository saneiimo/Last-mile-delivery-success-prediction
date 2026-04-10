"""
Verify that `add_rolling_fail_rates_copy` (optimized) produces the same
results as the original `add_rolling_fail_rates`.

Loads a sample from the checkpoint data, runs both versions, and asserts
that the output rolling columns are numerically identical.
"""

import time
import pandas as pd
import numpy as np

from src.feature_eng.rolling_features import (
    add_rolling_fail_rates,
    add_rolling_fail_rates_efficient,
    _create_rolling_jobs,
)


def main():
    print("=" * 70)
    print("Loading data ...")
    df_full = pd.read_parquet("data/processed/df_feature_address.parquet")
    print(f"Full dataset: {df_full.shape}")

    # Use a meaningful sample: pick a subset of terminal_ids so groups are intact.
    terminals = df_full["terminal_id"].unique()[:5]
    df = df_full[df_full["terminal_id"].isin(terminals)].copy().reset_index(drop=True)
    print(f"Sample dataset (first 5 terminals): {df.shape}")

    jobs = _create_rolling_jobs()

    # Identify which columns will be created by the rolling function.
    rolling_col_names = set()
    for job in jobs:
        rolling_col_names.add(str(job["tot_deliveries_label"]))
        rolling_col_names.add(str(job["failed_deliveries_label"]))

    # ---------------------------------------------------------------
    # Run original
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Running ORIGINAL add_rolling_fail_rates ...")
    df_orig = df.copy()
    t0 = time.perf_counter()
    df_orig = add_rolling_fail_rates(df_orig, jobs=jobs, agg_func="sum", include_weekends=False)
    t_orig = time.perf_counter() - t0
    print(f"Original took: {t_orig:.2f}s")

    # ---------------------------------------------------------------
    # Run optimized
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Running OPTIMIZED add_rolling_fail_rates_copy ...")
    df_opt = df.copy()
    t0 = time.perf_counter()
    df_opt = add_rolling_fail_rates_efficient(df_opt, jobs=jobs, agg_func="sum", include_weekends=False)
    t_opt = time.perf_counter() - t0
    print(f"Optimized took: {t_opt:.2f}s")

    # ---------------------------------------------------------------
    # Compare results
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Comparing results ...")

    # Both should have the same rolling columns.
    orig_rolling_cols = sorted([c for c in df_orig.columns if c in rolling_col_names])
    opt_rolling_cols = sorted([c for c in df_opt.columns if c in rolling_col_names])

    if orig_rolling_cols != opt_rolling_cols:
        print("FAIL: Column sets differ!")
        print(f"  In original only: {set(orig_rolling_cols) - set(opt_rolling_cols)}")
        print(f"  In optimized only: {set(opt_rolling_cols) - set(orig_rolling_cols)}")
        return

    print(f"Both have {len(orig_rolling_cols)} rolling columns.")

    # Sort both by the same key to align rows.
    sort_key = ["terminal_id", "route_id", "event_datetime", "pin"]
    # Filter to only columns that exist in both
    sort_key = [c for c in sort_key if c in df_orig.columns and c in df_opt.columns]
    df_orig_sorted = df_orig.sort_values(sort_key).reset_index(drop=True)
    df_opt_sorted = df_opt.sort_values(sort_key).reset_index(drop=True)

    all_match = True
    for col in orig_rolling_cols:
        orig_vals = df_orig_sorted[col].values.astype(float)
        opt_vals = df_opt_sorted[col].values.astype(float)

        # Both NaN -> match; otherwise close within tolerance.
        both_nan = np.isnan(orig_vals) & np.isnan(opt_vals)
        either_nan = np.isnan(orig_vals) | np.isnan(opt_vals)
        nan_mismatch = (~both_nan) & either_nan

        if nan_mismatch.sum() > 0:
            print(f"  FAIL {col}: {nan_mismatch.sum()} rows differ in NaN status")
            all_match = False
            continue

        # Compare non-NaN values.
        valid = ~np.isnan(orig_vals)
        if valid.sum() == 0:
            print(f"  OK   {col}: all NaN in both")
            continue

        close = np.allclose(orig_vals[valid], opt_vals[valid], rtol=1e-10, atol=1e-12)
        if not close:
            diff = np.abs(orig_vals[valid] - opt_vals[valid])
            print(f"  FAIL {col}: max diff = {diff.max():.2e}, "
                  f"mean diff = {diff.mean():.2e}, mismatched = {(diff > 1e-10).sum()}")
            all_match = False
        else:
            print(f"  OK   {col}")

    print("\n" + "=" * 70)
    if all_match:
        print("ALL COLUMNS MATCH")
    else:
        print("SOME COLUMNS DIFFER — see details above")

    print(f"\nSpeedup: {t_orig / t_opt:.1f}x  (original: {t_orig:.2f}s, optimized: {t_opt:.2f}s)")


if __name__ == "__main__":
    main()
