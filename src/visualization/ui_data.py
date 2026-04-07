"""Post-processing pipeline to prepare model outputs for the intervention UI.

Four stages
-----------
Stage 1  ``build_ui_frame``         — One-time: merge row metadata with per-model
                                      test probabilities.
Stage 2  ``build_filter_options``   — One-time: extract available dates, terminals,
                                      and decision criteria for the UI dropdowns.
Stage 3  ``run_decision``           — Per interaction: apply a decision criteria to
                                      a date/terminal scope and return the flagged
                                      stop table.
Stage 4  ``build_time_chart_data``  — Per stop click: produce the time-sensitivity
                                      chart payload for a single stop.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DECISION_CRITERIA = {
    "pr_auc": {
        "label": "Best Average Performance (Balanced)",
        # Threshold: flag the fewest stops that still meet the recall floor.
        # Model selection: pick the model with the highest validation PR-AUC.
        "threshold_method": "precision_at_k",
        "selection_criterion": "pr_auc",
        "kwargs_schema": [
            {
                "name": "min_recall_failure",
                "label": "Minimum recall (%)",
                "type": "float",
                "default": 0.15,
                "min": 0.01,
                "max": 1.0,
                "help": "Fraction of true failures that must be caught. "
                "Flags the fewest stops that still achieve this recall.",
            },
        ],
    },
    "intervention_cost": {
        "label": "Business Imapct (Cost-Based)",
        # Threshold: sweep every possible K on validation, pick the K that
        # minimises FP*cost_fp + FN*cost_fn - TP*cost_tp — no recall floor needed.
        # Model selection: pick the (model, K) pair with the lowest cost.
        "threshold_method": "intervention_cost",
        "selection_criterion": "intervention_cost",
        "kwargs_schema": [
            {
                "name": "cost_tp",
                "label": "Saving per caught failure ($)",
                "type": "float",
                "default": 6.0,
                "min": 0.0,
                "max": 20.0,
                "help": "Value recovered when a true failure is correctly flagged and actioned (true positive). Subtracted from total cost.",
            },
            {
                "name": "cost_fp",
                "label": "Cost per false alarm ($)",
                "type": "float",
                "default": 3.0,
                "min": 0.0,
                "max": 20.0,
                "help": "Cost incurred when a non-failure stop is flagged (false positive).",
            },
            {
                "name": "cost_fn",
                "label": "Cost per missed failure ($)",
                "type": "float",
                "default": 6.0,
                "min": 0.0,
                "max": 20.0,
                "help": "Cost incurred when a true failure is not flagged (false negative).",
            },
        ],
    },
}

ROW_DISPLAY_COLS = [
    "event_datetime",
    "event_date",
    "terminal_id",
    "route_id",
    "seq_num",
    "pin",
    "postal_code",
    "address_line",
    "municip_nam",
    "gps_latitude",
    "gps_longitude",
    "event_reason_code",
    "event_description",
]


# ---------------------------------------------------------------------------
# Stage 1 — Build the UI-ready frame (run once after train_models)
# ---------------------------------------------------------------------------


def build_ui_frame(
    model_store: dict[str, Any],
    test_df: pd.DataFrame,
    row_display_cols: list[str] = ROW_DISPLAY_COLS,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Merge row metadata with per-model test probabilities.

    Parameters
    ----------
    model_store
        Output of ``train_models``.
    test_df
        The original (un-split) test DataFrame that still contains all
        metadata columns (``test_df`` or ``test_df_f`` from ``split_frames``).
    row_display_cols
        Metadata columns to carry into the UI frame.  Defaults to
        ``ROW_DISPLAY_COLS`` (columns that exist in *test_df* are kept,
        missing ones are silently skipped).
    feature_columns
        Model input feature columns.  If provided they are also included
        so that time-sensitivity analysis can clone a full feature row later.

    Returns
    -------
    pd.DataFrame
        One row per test stop, with metadata + ``y_true`` + per-model
        ``prob__<ModelName>`` columns (+ feature columns when requested).
    """

    keep = [c for c in row_display_cols if c in test_df.columns]

    if feature_columns is not None:
        extra = [c for c in feature_columns if c not in keep and c in test_df.columns]
        keep = keep + extra

    ui = test_df[keep].reset_index(drop=True).copy()
    ui["y_true"] = np.asarray(model_store["splits"]["y_test"])

    for model_name, mdata in model_store["models"].items():
        ui[f"prob__{model_name}"] = mdata["test_proba"]

    if "event_date" in ui.columns:
        ui["event_date"] = pd.to_datetime(ui["event_date"]).dt.date.astype(str)

    return ui


# ---------------------------------------------------------------------------
# Stage 2 — Extract filter options for the UI dropdowns (run once)
# ---------------------------------------------------------------------------


def build_filter_options(ui_frame: pd.DataFrame) -> dict[str, Any]:
    """Return the dropdown/menu options the UI needs.

    Returns
    -------
    dict with keys:

    - ``dates``              : sorted list of date strings.
    - ``terminals_by_date``  : dict mapping each date to a list of terminal IDs
      (``["Global", "T01", "T02", ...]``).
    - ``model_names``        : list of trained model names (derived from
      ``prob__<name>`` columns).
    - ``decision_criteria``  : the ``DECISION_CRITERIA`` dict describing each
      method, its UI label, and the kwargs schema for dynamic form rendering.
    """
    dates = sorted(ui_frame["event_date"].unique().tolist())

    terminals_by_date: dict[str, list[str]] = {}
    for date in dates:
        mask = ui_frame["event_date"] == date
        terms = sorted(ui_frame.loc[mask, "terminal_id"].unique().tolist())
        terminals_by_date[date] = ["Global"] + terms

    model_names = [
        c.removeprefix("prob__") for c in ui_frame.columns if c.startswith("prob__")
    ]

    return {
        "dates": dates,
        "terminals_by_date": terminals_by_date,
        "model_names": model_names,
        "decision_criteria": DECISION_CRITERIA,
    }


# ---------------------------------------------------------------------------
# Stage 3 — Apply a decision criteria to a date/terminal scope
# ---------------------------------------------------------------------------


def run_decision(
    ui_frame: pd.DataFrame,
    model_store: dict[str, Any],
    *,
    date: str,
    terminal: str,
    method: str,
    **method_kwargs,
) -> dict[str, Any]:
    """Apply threshold selection + model evaluation to a scoped subset.

    This calls ``select_thresholds`` and ``evaluate_models`` under the hood
    (both sub-second), then applies the winning model's decision rule to the
    stops matching *date* and *terminal*.

    Parameters
    ----------
    ui_frame
        Output of ``build_ui_frame``.
    model_store
        Output of ``train_models``.
    date
        Selected date string (``"YYYY-MM-DD"``).
    terminal
        Selected terminal ID, or ``"Global"`` for all terminals on that date.
    method
        One of ``"min_recall"``, ``"intervention_cost"``, ``"precision_at_k"``.
        Maps to a threshold method + model selection criterion via
        ``DECISION_CRITERIA``.
    **method_kwargs
        Passed to ``select_thresholds`` (e.g. ``min_recall_failure=0.40``)
        and/or ``evaluate_models`` (e.g. ``cost_fn``, ``cost_fp``).

    Returns
    -------
    dict with keys:

    - ``stops``              : pd.DataFrame — the scoped subset with columns
      ``prob``, ``flagged``, ``y_true``, and all display columns.  Sorted by
      probability descending.
    - ``best_model``         : str — name of the winning model.
    - ``decision_type``      : ``"threshold"`` or ``"k_rate"``.
    - ``decision_value``     : float — probability threshold, or k_rate.
    - ``implied_threshold``  : float — for ``k_rate`` methods, the probability
      of the last flagged stop (useful for chart horizontal line).
    - ``summary``            : dict — precision, recall, n_flagged, n_total,
      n_true_failures for the scoped subset.
    """
    from src.modeling.model_pipeline import select_thresholds, evaluate_models

    # --- Resolve method to threshold_method + selection_criterion ----------
    criteria_info = DECISION_CRITERIA.get(method)
    if criteria_info is None:
        raise ValueError(
            f"Unknown method {method!r}. "
            f"Choose from: {list(DECISION_CRITERIA.keys())}"
        )
    threshold_method = criteria_info["threshold_method"]
    selection_criterion = criteria_info["selection_criterion"]

    # Route kwargs to the right stage based on threshold method.
    # Each method only accepts its own params — forward nothing extra.
    _COST_PARAMS = {"cost_fn", "cost_fp", "cost_tp"}
    _RECALL_PARAMS = {"min_recall_failure"}
    eval_kwargs: dict[str, Any] = {}
    thresh_kwargs: dict[str, Any] = {}
    for k, v in method_kwargs.items():
        if k in _COST_PARAMS:
            thresh_kwargs[k] = v  # cost sweep needs cost params
            eval_kwargs[k] = v  # evaluate_models needs them for the metric
        elif k in _RECALL_PARAMS and threshold_method != "intervention_cost":
            thresh_kwargs[k] = v  # precision_at_k / min_recall accept this

    # --- Scope to date + terminal -----------------------------------------
    mask = ui_frame["event_date"] == date
    if terminal != "Global":
        mask &= ui_frame["terminal_id"] == terminal
    subset = ui_frame.loc[mask].copy()
    n_total = len(subset)

    # --- Threshold selection + model evaluation (on full val/test sets) ----
    threshold_results = select_thresholds(
        model_store, method=threshold_method, print_progress=False, **thresh_kwargs
    )
    eval_results = evaluate_models(
        model_store,
        threshold_results,
        selection_criterion=selection_criterion,
        print_progress=False,
        **eval_kwargs,
    )
    best_model = eval_results["best_model"]
    best_threshold = eval_results["best_threshold"]
    best_k_rate = eval_results["best_k_rate"]

    # --- Apply decision to the scoped subset ------------------------------
    prob_col = f"prob__{best_model}"
    subset["prob"] = subset[prob_col]

    if best_k_rate is not None:
        k = max(1, round(best_k_rate * n_total))
        top_k_idx = subset["prob"].nlargest(k).index
        subset["flagged"] = 0
        subset.loc[top_k_idx, "flagged"] = 1
        decision_type = "k_rate"
        decision_value = best_k_rate
        sorted_probs = np.sort(subset["prob"].values)[::-1]
        implied_threshold = float(sorted_probs[min(k, n_total) - 1])
    else:
        subset["flagged"] = (subset["prob"] >= best_threshold).astype(int)
        decision_type = "threshold"
        decision_value = best_threshold
        implied_threshold = best_threshold

    subset["best_model"] = best_model
    subset = subset.sort_values("prob", ascending=False).reset_index(drop=True)

    # --- Summary stats for the scoped subset ------------------------------
    y_true = subset["y_true"].values
    flagged = subset["flagged"].values
    tp = int(((flagged == 1) & (y_true == 1)).sum())
    fp = int(((flagged == 1) & (y_true == 0)).sum())
    n_flagged = int(flagged.sum())
    n_failures = int(y_true.sum())

    summary = {
        "n_total": n_total,
        "n_flagged": n_flagged,
        "n_true_failures": n_failures,
        "true_positives": tp,
        "false_positives": fp,
        "precision": tp / n_flagged if n_flagged > 0 else 0.0,
        "recall": tp / n_failures if n_failures > 0 else 0.0,
    }

    return {
        "stops": subset,
        "best_model": best_model,
        "decision_type": decision_type,
        "decision_value": decision_value,
        "implied_threshold": implied_threshold,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Stage 4 — Time-sensitivity chart for a single stop
# ---------------------------------------------------------------------------


def build_time_chart_data(
    stop_row: pd.Series,
    model,
    feature_columns: list[str],
    *,
    implied_threshold: float,
    decision_type: str,
    decision_value: float,
    start_time="07:00",
    end_time="20:00",
    freq_minutes: int = 15,
    normalization_stats: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Produce the payload for the time-sensitivity chart.

    Wraps ``catboost_prob_vs_day_and_time`` and enriches the output with
    the decision threshold so the chart can draw a horizontal decision line
    and color the curve accordingly.

    Parameters
    ----------
    stop_row
        A single row (pd.Series) from the ``stops`` DataFrame returned by
        ``run_decision``, including feature columns.
    model
        The fitted model (e.g. ``CatBoostClassifier``).
    feature_columns
        Model input features.
    implied_threshold
        Probability threshold for the decision line (directly from
        ``run_decision``'s ``implied_threshold``).
    decision_type
        ``"threshold"`` or ``"k_rate"`` (for the label on the chart).
    decision_value
        The raw decision value (probability threshold or k_rate).
    start_time, end_time
        Time range for the sweep.
    freq_minutes
        Time resolution.

    Returns
    -------
    dict with keys:

    - ``curves``             : list of dicts (one per time point per day),
      each with ``day_name``, ``day_of_week``, ``minute``, ``proba_failure``,
      and ``above_threshold`` (bool).
    - ``reference``          : dict with the actual/planned delivery marker.
    - ``decision_line``      : float — the horizontal threshold to draw.
    - ``decision_label``     : str — human-readable label for the line.
    """
    from src.modeling.time_sensitivity import catboost_prob_vs_day_and_time

    curves_df, reference = catboost_prob_vs_day_and_time(
        model=model,
        row=stop_row,
        feature_columns=feature_columns,
        start_time=start_time,
        end_time=end_time,
        freq_minutes=freq_minutes,
        normalization_stats=normalization_stats,
    )

    curves_df["above_threshold"] = curves_df["proba_failure"] >= implied_threshold

    if decision_type == "k_rate":
        label = (
            f"Top {decision_value:.1%} of stops (threshold ≈ {implied_threshold:.3f})"
        )
    else:
        label = f"Threshold = {implied_threshold:.3f}"

    # Serialize reference timestamps to ISO strings for JSON compatibility.
    ref_out = dict(reference)
    if "datetime" in ref_out and hasattr(ref_out["datetime"], "isoformat"):
        ref_out["datetime"] = ref_out["datetime"].isoformat()

    # Compute x-axis bounds in minutes for the frontend chart.
    def _time_to_minute(t: Any) -> int:
        import datetime as _dt

        if isinstance(t, _dt.time):
            return t.hour * 60 + t.minute
        if isinstance(t, str):
            h, m = map(int, t.strip().split(":")[:2])
            return h * 60 + m
        return 0

    return {
        "curves": curves_df.to_dict(orient="records"),
        "reference": ref_out,
        "decision_line": implied_threshold,
        "decision_label": label,
        "start_minute": _time_to_minute(start_time),
        "end_minute": _time_to_minute(end_time),
    }
