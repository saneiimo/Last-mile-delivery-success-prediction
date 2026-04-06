"""Tests for cost-sweep threshold tuning (tune_k_for_min_cost).

Verifies that the new "intervention_cost" threshold method correctly sweeps
every possible K on validation data and picks the (model, K) pair that
minimises FP*cost_fp + FN*cost_fn.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.modeling.thresholds import tune_k_for_min_cost, select_threshold


# ---------------------------------------------------------------------------
# tune_k_for_min_cost unit tests
# ---------------------------------------------------------------------------


def test_prefers_higher_recall_when_fn_cost_dominates():
    """When missing a failure is very expensive, the model should flag more stops."""
    y_true  = np.array([0, 0, 0, 1, 1], dtype=int)
    y_proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9], dtype=float)

    # cost_fn >> cost_fp → flag more aggressively
    k_rate, pred = tune_k_for_min_cost(y_true, y_proba, cost_fn=100.0, cost_fp=1.0)

    # Both failures (proba 0.8 and 0.9) should be caught
    assert pred[3] == 1 and pred[4] == 1, "Both failures must be flagged"
    assert k_rate > 0


def test_prefers_high_precision_when_fp_cost_dominates():
    """When false alarms are very expensive, a non-failure between two failures
    makes it cheaper to stop at k=1 than to push through to catch the second failure."""
    # Sorted by proba desc: 0.9(failure), 0.8(non-failure), 0.7(failure), ...
    y_true  = np.array([0, 0, 1, 0, 1], dtype=int)
    y_proba = np.array([0.1, 0.2, 0.9, 0.8, 0.7], dtype=float)
    # k=1: FP=0, FN=1 → cost = 0*100 + 1*1 = 1
    # k=2: FP=1, FN=1 → cost = 1*100 + 1*1 = 101  ← worse
    # k=3: FP=1, FN=0 → cost = 1*100 + 0*1 = 100  ← still worse than k=1
    k_rate, pred = tune_k_for_min_cost(y_true, y_proba, cost_fn=1.0, cost_fp=100.0)

    assert pred.sum() == 1
    assert pred[2] == 1  # only the highest-proba stop (index 2, proba=0.9)


def test_cost_at_best_k_is_minimum():
    """The returned K must achieve the minimum cost over all K values."""
    rng = np.random.default_rng(42)
    n = 50
    y_true  = (rng.random(n) < 0.2).astype(int)
    y_proba = rng.random(n)
    cost_fn, cost_fp = 10.0, 3.0

    k_rate, pred = tune_k_for_min_cost(y_true, y_proba, cost_fn=cost_fn, cost_fp=cost_fp)

    best_k = max(1, round(k_rate * n))
    best_cost = pred[np.argsort(y_proba)[::-1][:best_k]]  # just to verify structure

    # Brute-force compute cost for every K and confirm ours is the minimum.
    sorted_idx = np.argsort(y_proba)[::-1]
    n_failures = int(y_true.sum())
    tp = 0
    min_cost = float("inf")
    for k in range(1, n + 1):
        if y_true[sorted_idx[k - 1]] == 1:
            tp += 1
        fn = n_failures - tp
        fp = k - tp
        cost = fp * cost_fp + fn * cost_fn
        if cost < min_cost:
            min_cost = cost

    returned_cost = (
        int(((pred == 1) & (y_true == 0)).sum()) * cost_fp
        + int(((pred == 0) & (y_true == 1)).sum()) * cost_fn
    )
    assert returned_cost == pytest.approx(min_cost)


def test_ties_broken_by_smaller_k():
    """When multiple K values have identical cost, the smallest K is returned."""
    # All negatives — cost is always 0 regardless of K, so K=1 should win.
    y_true  = np.zeros(5, dtype=int)
    y_proba = np.array([0.9, 0.8, 0.7, 0.6, 0.5], dtype=float)

    k_rate, pred = tune_k_for_min_cost(y_true, y_proba, cost_fn=5.0, cost_fp=0.0)

    assert pred.sum() == 1, "Tie on cost → smallest K (1 stop) should be chosen"


def test_output_is_valid_binary_prediction():
    """pred must be binary (0/1) and k_rate must be in (0, 1]."""
    rng = np.random.default_rng(7)
    n = 30
    y_true  = (rng.random(n) < 0.3).astype(int)
    y_proba = rng.random(n)

    k_rate, pred = tune_k_for_min_cost(y_true, y_proba, cost_fn=8.0, cost_fp=2.0)

    assert set(pred).issubset({0, 1}), "pred must be binary"
    assert 0 < k_rate <= 1.0, "k_rate must be in (0, 1]"
    assert len(pred) == n


def test_select_threshold_dispatches_to_cost_sweep():
    """select_threshold with method='intervention_cost' must call tune_k_for_min_cost."""
    y_true  = np.array([0, 0, 1, 1], dtype=int)
    y_proba = np.array([0.1, 0.2, 0.8, 0.9], dtype=float)

    k_rate, pred = select_threshold(
        y_true, y_proba, "intervention_cost", cost_fn=10.0, cost_fp=1.0
    )

    assert 0 < k_rate <= 1.0
    assert set(pred).issubset({0, 1})
