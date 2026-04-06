"""Threshold selection utilities for precision-focused binary classification.

Threshold tuning determines the **decision boundary** for flagging stops.
Model selection (choosing *which* model to use) is a separate concern handled
by ``evaluate_models`` in ``model_pipeline.py``.
"""

from __future__ import annotations

import numpy as np


def tune_threshold_max_precision_failure(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    min_recall_failure: float = 0.1,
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


def tune_k_for_min_cost(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    cost_fn: float,
    cost_fp: float,
    cost_tp: float = 0.0,
) -> tuple[float, np.ndarray]:
    """
    Find the number of stops to flag that minimises total intervention cost.

    Stops are ranked by predicted failure probability (highest first).  The
    function sweeps K from 1 to N, computing the total cost at every operating
    point on the precision-recall curve:

        cost(K) = FP(K) * cost_fp + FN(K) * cost_fn - TP(K) * cost_tp

    The ``-TP*cost_tp`` term lets callers credit correctly caught failures
    (e.g. a successful intervention saves money).  Ties are broken in favour
    of the smaller K (fewer interventions).

    Like :func:`tune_k_for_min_recall`, the result is expressed as a **rate**
    so that the decision rule is robust to batches of different sizes — in
    deployment recompute K as ``max(1, round(k_rate * N_today))``.

    Parameters
    ----------
    y_true
        Ground-truth binary labels (1 = failure).
    y_proba
        Predicted failure probabilities.
    cost_fn
        Cost of a missed failure (false negative).
    cost_fp
        Cost of a false alarm (false positive).
    cost_tp
        Benefit (credit) of a correctly caught failure (true positive).
        Subtracted from the total cost.  Defaults to ``0.0``.

    Returns
    -------
    k_rate : float
        Fraction of stops to flag (``k* / n``).
    pred : np.ndarray
        Binary prediction array for the current batch.
    """
    y_true = np.asarray(y_true)
    n = len(y_proba)
    n_failures = int(y_true.sum())
    sorted_idx = np.argsort(y_proba)[::-1]

    best_cost = float("inf")
    best_k = 1  # always flag at least one stop

    tp = 0
    for k in range(1, n + 1):
        if y_true[sorted_idx[k - 1]] == 1:
            tp += 1
        fn = n_failures - tp
        fp = k - tp
        cost = fp * cost_fp + fn * cost_fn - tp * cost_tp
        if cost < best_cost:          # strict < preserves smallest k on ties
            best_cost = cost
            best_k = k

    pred = np.zeros(n, dtype=int)
    pred[sorted_idx[:best_k]] = 1
    return best_k / n, pred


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

        - ``"min_recall"``          — maximise precision subject to a recall
          floor.  kwarg: ``min_recall_failure`` (float, default 0.15).
          Returns a **float** probability threshold.
        - ``"precision_at_k"``      — find the minimum number of stops to flag
          to reach a recall floor (same kwarg: ``min_recall_failure``).
          Returns a **float** ``k_rate`` (fraction of batch to flag).
        - ``"intervention_cost"``   — sweep every possible K, return the one
          that minimises ``FP*cost_fp + FN*cost_fn - TP*cost_tp``.
          kwargs: ``cost_fn`` (float), ``cost_fp`` (float), ``cost_tp`` (float, default 0).
          Returns a **float** ``k_rate``.

    Returns
    -------
    tuple[float, np.ndarray]
        ``(decision, pred)`` where ``decision`` is a probability threshold for
        ``"min_recall"``, and a ``k_rate`` for capacity-based methods.
    """
    if method == "min_recall":
        return tune_threshold_max_precision_failure(y_true, y_proba, **kwargs)
    if method == "precision_at_k":
        return tune_k_for_min_recall(y_true, y_proba, **kwargs)
    if method == "intervention_cost":
        return tune_k_for_min_cost(y_true, y_proba, **kwargs)
    raise ValueError(
        f"Unknown threshold method {method!r}. "
        "Choose from: 'min_recall', 'precision_at_k', 'intervention_cost'."
    )
