"""Binary classification metric helpers used by modeling experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
)


def total_intervention_cost(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    *,
    cost_fn: float,
    cost_fp: float,
) -> float:
    """
    Total cost ``FP * cost_fp + FN * cost_fn`` for binary labels.

    Positive prediction (1) means "flagged for intervention". Same convention
    as ``tune_threshold_expected_value`` in ``thresholds.py``.
    """
    y_true_np = np.asarray(y_true)
    y_pred_np = np.asarray(y_pred)
    fp = int(((y_pred_np == 1) & (y_true_np == 0)).sum())
    fn = int(((y_pred_np == 0) & (y_true_np == 1)).sum())
    return fp * cost_fp + fn * cost_fn


def evaluate_binary_classification(
    name: str,
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    *,
    verbose: bool = True,
) -> dict[str, float]:
    # Keep this output schema stable so notebook comparisons stay simple.
    y_true_np = np.asarray(y_true)

    acc = float(accuracy_score(y_true_np, y_pred))
    roc = _safe_roc_auc(y_true_np, y_proba) if y_proba is not None else float("nan")
    pr_auc = _safe_pr_auc(y_true_np, y_proba) if y_proba is not None else float("nan")

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true_np,
        y_pred,
        labels=[0, 1],
        zero_division=0,
    )

    out = {
        "accuracy": acc,
        "roc_auc": roc,
        "pr_auc": pr_auc,
        "precision_1": float(prec[1]),
        "recall_1": float(rec[1]),
        "f1_1": float(f1[1]),
        "precision_0": float(prec[0]),
        "recall_0": float(rec[0]),
        "f1_0": float(f1[0]),
    }

    if verbose:
        print(f"\n=== {name} ===")
        print(f"accuracy: {acc:.4f}")
        if y_proba is not None:
            print(f"roc_auc : {roc:.4f}")
            print(f"pr_auc  : {pr_auc:.4f}")
        print(
            f"class 0 — precision: {prec[0]:.4f}, recall: {rec[0]:.4f}, f1: {f1[0]:.4f}"
        )
        print(
            f"class 1 — precision: {prec[1]:.4f}, recall: {rec[1]:.4f}, f1: {f1[1]:.4f}"
        )
        print(classification_report(y_true_np, y_pred, digits=4, zero_division=0))

    return out


def _safe_roc_auc(y_true: pd.Series | np.ndarray, y_proba: np.ndarray) -> float:
    y_true_np = np.asarray(y_true)
    if np.unique(y_true_np).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true_np, y_proba))


def _safe_pr_auc(y_true: pd.Series | np.ndarray, y_proba: np.ndarray) -> float:
    y_true_np = np.asarray(y_true)
    if np.unique(y_true_np).size < 2:
        return float("nan")
    return float(average_precision_score(y_true_np, y_proba))
