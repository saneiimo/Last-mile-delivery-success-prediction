"""Tests for model selection in ``evaluate_models``.

Covers both ``selection_criterion="pr_auc"`` (default) and
``selection_criterion="intervention_cost"`` (cost-based).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.modeling.model_pipeline import evaluate_models


def _minimal_store_and_threshold_results():
    """Two models: HighCost predicts all-zero, LowCost gets perfect val predictions."""
    y_val = np.array([0, 0, 1, 1, 0], dtype=int)
    y_test = np.array([0, 1, 0], dtype=int)

    threshold_results = {
        "HighCost": {
            "threshold": 0.99,
            "k_rate": None,
            "method": "min_recall",
            "method_kwargs": {"min_recall_failure": 0.01},
            "val_pred": np.zeros(5, dtype=int),
            "val_proba": np.zeros(5, dtype=float),
        },
        "LowCost": {
            "threshold": 0.5,
            "k_rate": None,
            "method": "min_recall",
            "method_kwargs": {"min_recall_failure": 0.01},
            "val_pred": np.array([0, 0, 1, 1, 0], dtype=int),
            "val_proba": np.full(5, 0.5, dtype=float),
        },
    }

    model_store = {
        "label_col": "y",
        "splits": {"y_val": y_val, "y_test": y_test},
        "models": {
            "HighCost": {"test_proba": np.array([0.1, 0.2, 0.3], dtype=float)},
            "LowCost": {"test_proba": np.array([0.95, 0.9, 0.1], dtype=float)},
        },
    }
    return model_store, threshold_results


def test_intervention_cost_selects_model_with_min_validation_cost():
    model_store, threshold_results = _minimal_store_and_threshold_results()
    out = evaluate_models(
        model_store,
        threshold_results,
        selection_criterion="intervention_cost",
        cost_fn=10.0,
        cost_fp=1.0,
        print_progress=False,
    )
    assert out["selection_criterion"] == "intervention_cost"
    assert out["best_model"] == "LowCost"
    # HighCost predicts all-zero → 2 FN × $10 = $20
    assert out["val_cost_by_model"]["HighCost"] == pytest.approx(20.0)
    # LowCost gets perfect val predictions → $0
    assert out["val_cost_by_model"]["LowCost"] == pytest.approx(0.0)


def test_intervention_cost_tie_breaker_lexicographic():
    model_store, tr = _minimal_store_and_threshold_results()
    tr["ZModel"] = {
        **tr["LowCost"],
        "val_pred": np.array([0, 0, 1, 1, 0], dtype=int),
    }
    tr["AModel"] = {
        **tr["LowCost"],
        "val_pred": np.array([0, 0, 1, 1, 0], dtype=int),
    }
    model_store["models"]["ZModel"] = {"test_proba": np.array([0.5, 0.5, 0.5], dtype=float)}
    model_store["models"]["AModel"] = {"test_proba": np.array([0.5, 0.5, 0.5], dtype=float)}
    del tr["HighCost"]
    del tr["LowCost"]
    out = evaluate_models(
        model_store, tr,
        selection_criterion="intervention_cost",
        cost_fn=10.0, cost_fp=1.0,
        print_progress=False,
    )
    assert out["best_model"] == "AModel"


def test_pr_auc_selects_model_with_max_validation_pr_auc():
    # 4-sample val set so PR-AUC can meaningfully differ between models.
    y_val = np.array([0, 0, 1, 1], dtype=int)
    y_test = np.array([0, 1, 0, 1], dtype=int)
    threshold_results = {
        "LowPrAuc": {
            "threshold": 0.5,
            "k_rate": None,
            "method": "min_recall",
            "method_kwargs": {"min_recall_failure": 0.5},
            # Probas rank a negative above a positive → low PR-AUC.
            "val_pred": np.array([0, 1, 0, 1], dtype=int),
            "val_proba": np.array([0.1, 0.9, 0.2, 0.3], dtype=float),
        },
        "HighPrAuc": {
            "threshold": 0.5,
            "k_rate": None,
            "method": "min_recall",
            "method_kwargs": {"min_recall_failure": 0.5},
            # Probas rank both positives highest → high PR-AUC.
            "val_pred": np.array([0, 0, 1, 1], dtype=int),
            "val_proba": np.array([0.1, 0.2, 0.8, 0.9], dtype=float),
        },
    }
    model_store = {
        "label_col": "y",
        "splits": {"y_val": y_val, "y_test": y_test},
        "models": {
            "LowPrAuc": {
                "test_proba": np.array([0.51, 0.52, 0.49, 0.48], dtype=float),
            },
            "HighPrAuc": {
                "test_proba": np.array([0.1, 0.9, 0.05, 0.95], dtype=float),
            },
        },
    }
    out = evaluate_models(model_store, threshold_results, print_progress=False)
    assert out["selection_criterion"] == "pr_auc"
    assert out["val_cost_by_model"] is None
    assert out["best_model"] == "HighPrAuc"


def test_intervention_cost_without_costs_raises():
    """selection_criterion='intervention_cost' without cost params should fail."""
    model_store, tr = _minimal_store_and_threshold_results()
    with pytest.raises((ValueError, KeyError)):
        evaluate_models(
            model_store, tr,
            selection_criterion="intervention_cost",
            print_progress=False,
        )
