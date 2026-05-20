"""
Tests for the familiarity-rate imputation block in
``src/modeling/splits._impute_features_from_train``.

We do NOT test the entire splits pipeline here — only the familiarity-specific
imputation logic.  A minimal synthetic train/val/test split is constructed so
that ``_impute_features_from_train`` can be called directly.

Test inventory
--------------
test_fam_rate_nan_filled_after_imputation
    After calling ``_impute_features_from_train``, no NaN values remain in
    any ``fam_score_*_rate`` column.

test_fam_rate_imputed_with_global_fail_rate
    Without driver-id columns present, imputed values equal the training-set
    global fail rate (P(fail | delivery)) — the scalar fallback path.

test_fam_volume_not_touched
    ``fam_score_*_volume`` columns contain no NaN to begin with and are
    not changed by imputation.

test_non_fam_rate_columns_unaffected
    A regular rolling-rate column that is explicitly in rate_labels still
    follows the existing row-wise-prior imputation path and is not affected
    by the familiarity block.

test_fam_rate_cascade_uses_route_rate
    When ``terminal_id`` / ``route_id`` are present, NaN fam rates are imputed
    with the training-set fail rate for that (terminal_id, route_id) pair.

test_fam_rate_cascade_falls_back_to_terminal
    When the (terminal_id, route_id) pair is unseen in training, imputation
    falls back to the terminal-level training fail rate.

test_fam_rate_cascade_falls_back_to_global
    When neither the route pair nor the terminal appear in training data,
    imputation falls back to the global fail rate.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.modeling.splits import _impute_features_from_train


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_frames(
    n_train: int = 30,
    n_val: int = 10,
    n_test: int = 10,
    *,
    fam_nan_frac_test: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    """
    Build minimal train/val/test DataFrames that satisfy
    ``_impute_features_from_train``'s expectations.

    Included columns:
    - ``ifDelivery``         — delivery flag (DELIVERY_FLAG_COL)
    - ``ifFailed_dlvry``     — failure flag  (FAILED_FLAG_COL)
    - ``fam_score_7d_5nn_volume``  — always 0 or positive, no NaN
    - ``fam_score_7d_5nn_rate``    — NaN where history was absent
    - ``fam_score_30d_10nn_volume``
    - ``fam_score_30d_10nn_rate``

    Returns (train_df, val_df, test_df, expected_global_fail_rate).
    """
    rng = np.random.default_rng(42)

    def _make(n: int, nan_frac: float = 0.0) -> pd.DataFrame:
        n_deliveries = int(n * 0.8)
        delivery = np.zeros(n, dtype=int)
        delivery[:n_deliveries] = 1
        rng.shuffle(delivery)

        n_failed = int(n_deliveries * 0.2)
        failed = np.zeros(n, dtype=int)
        failed_idx = rng.choice(np.where(delivery == 1)[0], n_failed, replace=False)
        failed[failed_idx] = 1

        n_nan = int(n * nan_frac)
        nan_idx = rng.choice(n, n_nan, replace=False)

        volume_7 = rng.uniform(0.1, 5.0, n)
        rate_7 = rng.uniform(0.0, 1.0, n)
        volume_30 = rng.uniform(0.1, 5.0, n)
        rate_30 = rng.uniform(0.0, 1.0, n)

        rate_7[nan_idx] = np.nan
        rate_30[nan_idx] = np.nan
        # Volume stays non-NaN (always 0+ in production).

        return pd.DataFrame({
            "ifDelivery": delivery,
            "ifFailed_dlvry": failed,
            "fam_score_7d_5nn_volume": volume_7,
            "fam_score_7d_5nn_rate": rate_7,
            "fam_score_30d_10nn_volume": volume_30,
            "fam_score_30d_10nn_rate": rate_30,
        })

    train_df = _make(n_train, nan_frac=0.1)
    val_df = _make(n_val, nan_frac=0.3)
    test_df = _make(n_test, nan_frac=fam_nan_frac_test)

    # Compute the expected global fail rate from train_df (same formula as splits.py).
    n_delivered = int(train_df["ifDelivery"].eq(1).sum())
    expected_gfr = float(train_df["ifFailed_dlvry"].eq(1).sum()) / n_delivered

    return train_df, val_df, test_df, expected_gfr


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_fam_rate_nan_filled_after_imputation():
    """No NaN values must remain in any fam_score_*_rate column after imputation."""
    train_df, val_df, test_df, _ = _make_frames()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        train_f, val_f, test_f, _ = _impute_features_from_train(
            train_df=train_df,
            valid_df=val_df,
            test_df=test_df,
            delivery_labels=[],
            failed_labels=[],
            rate_labels=[],
            global_key="global",
        )

    rate_cols = ["fam_score_7d_5nn_rate", "fam_score_30d_10nn_rate"]
    for col in rate_cols:
        assert train_f[col].notna().all(), f"NaN remains in train_f[{col}]"
        assert val_f[col].notna().all(),   f"NaN remains in val_f[{col}]"
        assert test_f[col].notna().all(),  f"NaN remains in test_f[{col}]"


def test_fam_rate_imputed_with_global_fail_rate():
    """Imputed familiarity rate values must equal the training-set global fail rate."""
    train_df, val_df, test_df, expected_gfr = _make_frames(fam_nan_frac_test=1.0)
    # fam_nan_frac_test=1.0 → all test rate values are NaN before imputation.

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, test_f, imputation_values = _impute_features_from_train(
            train_df=train_df,
            valid_df=val_df,
            test_df=test_df,
            delivery_labels=[],
            failed_labels=[],
            rate_labels=[],
            global_key="global",
        )

    rate_cols = ["fam_score_7d_5nn_rate", "fam_score_30d_10nn_rate"]
    for col in rate_cols:
        # All test values were NaN; after imputation they should be global_fail_rate.
        unique_vals = test_f[col].dropna().unique()
        assert len(unique_vals) == 1, (
            f"Expected a single imputed value in {col}, got {unique_vals}"
        )
        assert abs(float(unique_vals[0]) - expected_gfr) < 1e-10, (
            f"{col}: imputed {unique_vals[0]:.6f} ≠ global_fail_rate {expected_gfr:.6f}"
        )
        # imputation_values dict should record it too.
        assert col in imputation_values
        assert abs(imputation_values[col] - expected_gfr) < 1e-10


def test_fam_volume_not_touched():
    """fam_score_*_volume columns contain no NaN and are unchanged by imputation."""
    train_df, val_df, test_df, _ = _make_frames()

    vol_cols = ["fam_score_7d_5nn_volume", "fam_score_30d_10nn_volume"]

    # Record original test values.
    test_vol_before = test_df[vol_cols].copy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, test_f, _ = _impute_features_from_train(
            train_df=train_df,
            valid_df=val_df,
            test_df=test_df,
            delivery_labels=[],
            failed_labels=[],
            rate_labels=[],
            global_key="global",
        )

    for col in vol_cols:
        assert bool(test_f[col].notna().all()), f"Unexpected NaN in volume col {col}"
        # Values must be identical to the originals (no imputation applied).
        pd.testing.assert_series_equal(
            pd.Series(test_f[col].to_numpy()),
            pd.Series(test_vol_before[col].to_numpy()),
            check_names=False,
        )


def test_non_fam_columns_receive_zero_imputation():
    """A delivery-count column (with 'sum') in delivery_labels gets filled with 0."""
    train_df, val_df, test_df, _ = _make_frames()

    # Add a fake rolling delivery count column with some NaN.
    for df in (train_df, val_df, test_df):
        df["deliveries_7d_sum_route"] = np.nan
    train_df.loc[0, "deliveries_7d_sum_route"] = 5.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, test_f, imputation_values = _impute_features_from_train(
            train_df=train_df,
            valid_df=val_df,
            test_df=test_df,
            delivery_labels=["deliveries_7d_sum_route"],
            failed_labels=[],
            rate_labels=[],
            global_key="global",
        )

    assert imputation_values.get("deliveries_7d_sum_route") == 0.0
    assert bool(test_f["deliveries_7d_sum_route"].notna().all())


# ---------------------------------------------------------------------------
# Cascade imputation tests (terminal_id / route_id present)
# ---------------------------------------------------------------------------


def _base_row(terminal_id: int, route_id: int, delivered: int, failed: int) -> dict:
    return {
        "terminal_id": terminal_id,
        "route_id": route_id,
        "ifDelivery": delivered,
        "ifFailed_dlvry": failed,
        "fam_score_7d_5nn_volume": 1.0,
        "fam_score_7d_5nn_rate": np.nan,
    }


def _make_cascade_train() -> pd.DataFrame:
    """
    Training split with controlled per-route fail rates.

    Route (1, 1): 10 deliveries, 0 failures  → raw rate = 0.0
    Route (1, 2): 10 deliveries, 10 failures → raw rate = 1.0
    Terminal (1): 20 deliveries, 10 failures  → raw rate = 0.5
    Global fail rate: 10 / 20 = 0.5

    After Bayesian smoothing (α_route=25, α_terminal=50, gfr=0.5):
      route (1,1): (0  + 25×0.5) / (10 + 25) = 12.5 / 35
      route (1,2): (10 + 25×0.5) / (10 + 25) = 22.5 / 35
      terminal 1:  (10 + 50×0.5) / (20 + 50) = 35   / 70 = 0.5
    """
    rows = (
        [_base_row(1, 1, 1, 0)] * 10   # all succeed
        + [_base_row(1, 2, 1, 1)] * 10  # all fail
    )
    return pd.DataFrame(rows)


# Smoothing parameters matching ALPHA in config (used in expected-value calculations).
_ALPHA_ROUTE = 25.0
_ALPHA_TERMINAL = 50.0
_CASCADE_GFR = 0.5  # 10 failures / 20 deliveries in _make_cascade_train


def test_fam_rate_cascade_uses_route_rate():
    """NaN fam rates are imputed with the Bayesian-smoothed (terminal_id, route_id) rate."""
    train_df = _make_cascade_train()

    # Test rows: all fam rates NaN, one row per route.
    test_df = pd.DataFrame([_base_row(1, 1, 1, 0), _base_row(1, 2, 1, 1)])
    val_df = test_df.copy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, test_f, _ = _impute_features_from_train(
            train_df=train_df,
            valid_df=val_df,
            test_df=test_df,
            delivery_labels=[],
            failed_labels=[],
            rate_labels=[],
            global_key="global",
        )

    col = "fam_score_7d_5nn_rate"
    # Route (1,1): (0 + 25×0.5) / (10 + 25) = 12.5/35
    expected_11 = (0 + _ALPHA_ROUTE * _CASCADE_GFR) / (10 + _ALPHA_ROUTE)
    # Route (1,2): (10 + 25×0.5) / (10 + 25) = 22.5/35
    expected_12 = (10 + _ALPHA_ROUTE * _CASCADE_GFR) / (10 + _ALPHA_ROUTE)

    assert abs(test_f.loc[0, col] - expected_11) < 1e-10, (
        f"Route(1,1): expected {expected_11:.6f}, got {test_f.loc[0, col]}"
    )
    assert abs(test_f.loc[1, col] - expected_12) < 1e-10, (
        f"Route(1,2): expected {expected_12:.6f}, got {test_f.loc[1, col]}"
    )
    # Smoothing must have pulled rates away from raw 0.0 and 1.0.
    assert test_f.loc[0, col] > 0.0, "Smoothing should push 0-failure route above 0.0"
    assert test_f.loc[1, col] < 1.0, "Smoothing should push all-failure route below 1.0"


def test_fam_rate_cascade_falls_back_to_terminal():
    """Route unseen in training → impute with Bayesian-smoothed terminal fail rate."""
    train_df = _make_cascade_train()

    # Test row: terminal=1 but route=999 (unseen combination).
    test_df = pd.DataFrame([_base_row(1, 999, 1, 0)])
    val_df = test_df.copy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, test_f, _ = _impute_features_from_train(
            train_df=train_df,
            valid_df=val_df,
            test_df=test_df,
            delivery_labels=[],
            failed_labels=[],
            rate_labels=[],
            global_key="global",
        )

    # Terminal 1: (10 + 50×0.5) / (20 + 50) = 35/70 = 0.5
    expected = (10 + _ALPHA_TERMINAL * _CASCADE_GFR) / (20 + _ALPHA_TERMINAL)
    assert abs(test_f.loc[0, "fam_score_7d_5nn_rate"] - expected) < 1e-10, (
        f"Expected terminal fallback {expected:.6f}, got {test_f.loc[0, 'fam_score_7d_5nn_rate']}"
    )


def test_fam_rate_cascade_falls_back_to_global():
    """Terminal unseen in training → impute with global training fail rate."""
    train_df = _make_cascade_train()
    # global_fail_rate = 10 / 20 = 0.5

    # Test row: terminal=99 — completely unseen.
    test_df = pd.DataFrame([_base_row(99, 99, 1, 0)])
    val_df = test_df.copy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, test_f, _ = _impute_features_from_train(
            train_df=train_df,
            valid_df=val_df,
            test_df=test_df,
            delivery_labels=[],
            failed_labels=[],
            rate_labels=[],
            global_key="global",
        )

    # Falls all the way back to global fail rate = 0.5
    assert abs(test_f.loc[0, "fam_score_7d_5nn_rate"] - 0.5) < 1e-10, (
        f"Expected global fallback 0.5, got {test_f.loc[0, 'fam_score_7d_5nn_rate']}"
    )
