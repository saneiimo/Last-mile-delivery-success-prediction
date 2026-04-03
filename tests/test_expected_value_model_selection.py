"""Tests for expected-value model selection in ``evaluate_models``.

Notebook smoke (optional): after ``train_models`` and
``select_thresholds(..., method=\"expected_value\", cost_fn=..., cost_fp=...)``,
call ``evaluate_models`` and check ``results[\"selection_criterion\"] == \"val_total_cost\"``
and that ``results[\"best_model\"]`` matches the smallest entry in
``results[\"val_total_cost_by_model\"]``.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.modeling.model_pipeline import evaluate_models


def _minimal_store_and_results_expected_value():
    y_val = np.array([0, 0, 1, 1, 0], dtype=int)
    y_test = np.array([0, 1, 0], dtype=int)

    val_pred_high = np.zeros(5, dtype=int)
    val_pred_low = np.array([0, 0, 1, 1, 0], dtype=int)

    threshold_results = {
        "HighCost": {
            "threshold": 0.99,
            "k_rate": None,
            "method": "expected_value",
            "method_kwargs": {"cost_fn": 10.0, "cost_fp": 1.0},
            "val_pred": val_pred_high,
            "val_proba": np.zeros(5, dtype=float),
        },
        "LowCost": {
            "threshold": 0.5,
            "k_rate": None,
            "method": "expected_value",
            "method_kwargs": {"cost_fn": 10.0, "cost_fp": 1.0},
            "val_pred": val_pred_low,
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


def test_expected_value_selects_model_with_min_validation_cost():
    model_store, threshold_results = _minimal_store_and_results_expected_value()
    out = evaluate_models(
        model_store, threshold_results, print_progress=False
    )
    assert out["selection_criterion"] == "val_total_cost"
    assert out["best_model"] == "LowCost"
    assert out["val_total_cost_by_model"]["HighCost"] == pytest.approx(20.0)
    assert out["val_total_cost_by_model"]["LowCost"] == pytest.approx(0.0)


def test_expected_value_tie_breaker_lexicographic():
    model_store, tr = _minimal_store_and_results_expected_value()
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
    out = evaluate_models(model_store, tr, print_progress=False)
    assert out["best_model"] == "AModel"


def test_min_recall_uses_test_pr_auc_for_best_model():
    y_val = np.array([0, 1], dtype=int)
    y_test = np.array([0, 1, 0, 1], dtype=int)
    threshold_results = {
        "LowPrAuc": {
            "threshold": 0.5,
            "k_rate": None,
            "method": "min_recall",
            "method_kwargs": {"min_recall_failure": 0.5},
            "val_pred": np.array([0, 1], dtype=int),
            "val_proba": np.array([0.2, 0.8], dtype=float),
        },
        "HighPrAuc": {
            "threshold": 0.5,
            "k_rate": None,
            "method": "min_recall",
            "method_kwargs": {"min_recall_failure": 0.5},
            "val_pred": np.array([0, 1], dtype=int),
            "val_proba": np.array([0.1, 0.9], dtype=float),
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
    assert out["selection_criterion"] == "test_pr_auc"
    assert out["val_total_cost_by_model"] is None
    assert out["best_model"] == "HighPrAuc"


def test_expected_value_missing_cost_raises():
    model_store, tr = _minimal_store_and_results_expected_value()
    tr["LowCost"]["method_kwargs"] = {}
    with pytest.raises(ValueError, match="cost_fn"):
        evaluate_models(model_store, tr, print_progress=False)


def test_heterogeneous_methods_raises():
    model_store, tr = _minimal_store_and_results_expected_value()
    tr["LowCost"]["method"] = "min_recall"
    with pytest.raises(ValueError, match="homogeneous"):
        evaluate_models(model_store, tr, print_progress=False)
