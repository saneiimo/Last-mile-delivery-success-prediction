"""Threshold selection utilities for precision-focused binary classification."""

from __future__ import annotations

import numpy as np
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
    actual_pos = int(y_true.sum())

    # Dense scan over candidate cutoffs to keep behavior reproducible and explicit.
    thresholds = np.linspace(0.001, 0.999, n_steps)

    best_t = 0.5
    best_prec = -1.0
    found = False

    for t in thresholds:
        pred = y_proba >= t
        tp = int((pred & (y_true == 1)).sum())
        pred_pos = int(pred.sum())

        rec1 = tp / actual_pos if actual_pos > 0 else 0.0
        if rec1 < min_recall_failure:
            continue

        prec1 = tp / pred_pos if pred_pos > 0 else 0.0
        if prec1 > best_prec:
            best_prec = prec1
            best_t = float(t)
            found = True

    if not found:
        # Recall floor is too strict — fall back to pure precision maximization.
        for t in thresholds:
            pred = y_proba >= t
            tp = int((pred & (y_true == 1)).sum())
            pred_pos = int(pred.sum())
            prec1 = tp / pred_pos if pred_pos > 0 else 0.0
            if prec1 > best_prec:
                best_prec = prec1
                best_t = float(t)

    pred_best = (y_proba >= best_t).astype(int)
    return best_t, pred_best


def tune_threshold_expected_value(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    cost_fn: float,
    cost_fp: float,
    n_steps: int = 999,
) -> tuple[float, np.ndarray]:
    """
    Choose t that minimises total expected cost = FP * cost_fp + FN * cost_fn.

    Equivalently, this maximises expected value relative to a no-intervention
    baseline. The "no-intervention baseline" means: flag nothing, do nothing.
    Under that baseline, every failure becomes a missed delivery (FN), so:
        total cost = n_failures * cost_fn.

    When you intervene (flag some stops), you trade some of those FN costs for
    FP costs. The "expected value of intervening" is how much cost you save
    relative to doing nothing:
        saved = (FN_baseline - FN_current) * cost_fn  -  FP_current * cost_fp

    Maximizing that saved amount is exactly the same as minimizing:
        FP * cost_fp + FN * cost_fn., where:

    - cost_fn: cost of a missed failure (false negative) — e.g. re-delivery cost
    - cost_fp: cost of a false alarm (false positive) — e.g. unnecessary re-route

    The optimal threshold shifts automatically when costs change, so this is
    suitable for a user-facing cost-input interface without retraining.
    """
    y_true = np.asarray(y_true)
    thresholds = np.linspace(0.001, 0.999, n_steps)

    best_t = 0.5
    best_ec = -np.inf

    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        ev = -(fp * cost_fp + fn * cost_fn)
        if ev > best_ec:
            best_ec = ev
            best_t = float(t)

    pred_best = (y_proba >= best_t).astype(int)
    return best_t, pred_best


def tune_k_for_min_recall(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    min_recall_failure: float = 0.15,
) -> tuple[float, np.ndarray]:
    """
    Answer: "What is the minimum number of stops I need to flag to catch at
    least ``min_recall_failure`` of all failures?"

    Stops are ranked by predicted failure probability (highest first).  The
    function walks down that ranked list and returns the smallest K at which
    cumulative recall reaches the requested floor.

    This is the workload-cost analog of ``tune_threshold_max_precision_failure``:
    both find the same operating point on the precision-recall curve, but this
    one expresses the cutoff as a fraction of total stops (``k_rate``) rather
    than a probability threshold or an absolute headcount.  Returning a rate
    instead of an absolute K makes the decision rule robust to batches of
    different sizes — in deployment, recompute K as
    ``max(1, round(k_rate * N_today))``.

    Parameters
    ----------
    y_true
        Ground-truth binary labels (1 = failure).
    y_proba
        Predicted failure probabilities.
    min_recall_failure
        Minimum fraction of true failures that must be captured.

    Returns
    -------
    k_rate : float
        Fraction of stops to flag (``k / n``).  Scale to any batch size via
        ``max(1, round(k_rate * N))``.
    pred : np.ndarray
        Binary prediction array for the current batch (1 for the top-K stops).
    """
    y_true = np.asarray(y_true)
    n = len(y_proba)
    n_failures = int(y_true.sum())
    sorted_idx = np.argsort(y_proba)[::-1]

    if n_failures == 0:
        return 0.0, np.zeros(n, dtype=int)

    tp = 0
    for k in range(1, n + 1):
        if y_true[sorted_idx[k - 1]] == 1:
            tp += 1
        if tp / n_failures >= min_recall_failure:
            pred = np.zeros(n, dtype=int)
            pred[sorted_idx[:k]] = 1
            return k / n, pred

    # Recall floor unreachable even with all stops flagged — return everything.
    return 1.0, np.ones(n, dtype=int)


def select_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    method: str,
    **kwargs,
) -> tuple[float, np.ndarray]:
    """
    Dispatch to the appropriate threshold selection method.

    Parameters
    ----------
    y_true
        Ground-truth binary labels.
    y_proba
        Predicted probabilities for the positive class.
    method
        One of:

        - ``"min_recall"``     — maximise precision subject to a recall floor.
          kwarg: ``min_recall_failure`` (float, default 0.15).
          Returns a **float** probability threshold.
        - ``"expected_value"`` — minimise expected cost given FP/FN costs.
          kwargs: ``cost_fn`` (float), ``cost_fp`` (float).
          Returns a **float** probability threshold.
        - ``"precision_at_k"`` — find the minimum number of stops to flag to
          reach a recall floor (same kwarg: ``min_recall_failure``).
          Returns a **float** ``k_rate`` (fraction of batch to flag).
          Downstream code must use top-K selection via
          ``max(1, round(k_rate * N))``, not ``proba >= t``.

    Returns
    -------
    tuple[float, np.ndarray]
        ``(decision, pred)`` where ``decision`` is a probability threshold for
        ``"min_recall"``/``"expected_value"``, and a flag-rate (``k / n``) for
        ``"precision_at_k"``.
    """
    if method == "min_recall":
        return tune_threshold_max_precision_failure(y_true, y_proba, **kwargs)
    if method == "expected_value":
        return tune_threshold_expected_value(y_true, y_proba, **kwargs)
    if method == "precision_at_k":
        return tune_k_for_min_recall(y_true, y_proba, **kwargs)
    raise ValueError(
        f"Unknown threshold method {method!r}. "
        "Choose from: 'min_recall', 'expected_value', 'precision_at_k'."
    )
