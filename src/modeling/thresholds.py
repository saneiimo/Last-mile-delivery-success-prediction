"""Threshold selection utilities for precision-focused binary classification."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_score, recall_score


def tune_threshold_max_precision_failure(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    min_recall_failure: float = 0.15,
    n_steps: int = 999,
) -> tuple[float, np.ndarray]:
    """
    Choose t so that predicted failure = (proba >= t).

    Maximizes precision for class 1 (failure), subject to recall_1 >= min_recall_failure.
    If no threshold meets the recall floor, falls back to pure precision maximization.
    """
    y_true = np.asarray(y_true)
    # Dense scan over candidate cutoffs to keep behavior reproducible and explicit.
    thresholds = np.linspace(0.001, 0.999, n_steps)

    best_t = 0.5
    best_prec = -1.0
    found = False

    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        rec1 = recall_score(y_true, pred, pos_label=1, zero_division=0)
        if rec1 < min_recall_failure:
            continue

        prec1 = precision_score(y_true, pred, pos_label=1, zero_division=0)
        if prec1 > best_prec:
            best_prec = prec1
            best_t = float(t)
            found = True

    if not found:
        # If recall floor is too strict, keep a deterministic fallback behavior.
        for t in thresholds:
            pred = (y_proba >= t).astype(int)
            prec1 = precision_score(y_true, pred, pos_label=1, zero_division=0)
            if prec1 > best_prec:
                best_prec = prec1
                best_t = float(t)

    pred_best = (y_proba >= best_t).astype(int)
    return best_t, pred_best
