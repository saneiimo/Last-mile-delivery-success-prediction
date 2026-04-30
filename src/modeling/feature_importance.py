"""Permutation-based feature importance for Stage-1 ``ModelStore`` models.

This module answers: *which input columns matter for ranking positives well?*
It uses **permutation importance** with **average precision** (PR-AUC style)
as the scoring rule, so results are **comparable across** tree boosters,
CatBoost, and sklearn pipelines (unlike raw gain or coefficient scales).

**When to use validation vs test**

- ``split="val"`` — default; matches how thresholds are tuned and avoids
  peeking at the final test set while iterating.
- ``split="test"`` — use once for a final report; interpret as *locked* holdout.

**Cumulative importance curve**

Features are sorted by descending ``importance_mean``. For the cumulative
percentage we use nonnegative weights :math:`w_i = \\max(0, \\mu_i)` where
:math:`\\mu_i` is the mean drop in average precision when feature *i* is
shuffled. Then
:math:`\\text{pct}(k) = 100 \\cdot \\sum_{i \\le k} w_i / \\sum_j w_j`.
Features with :math:`\\mu_i \\le 0` contribute zero weight but still appear in
the table (noise or mildly harmful permutations). If all :math:`\\mu_i \\le 0`,
the curve is degenerate; see :func:`plot_cumulative_importance`.

Example
-------
After :func:`~src.modeling.model_pipeline.train_models`::

    from pathlib import Path

    from src.modeling.model_pipeline import train_models
    from src.modeling.feature_importance import feature_importance_report

    model_store = train_models(
        df=df,
        features=my_features,
        label="ifFailed_dlvry",
        delivery_labels=delivery_labels,
        failed_labels=failed_labels,
        rate_labels=rate_labels,
    )

    df_imp, fig_bars, fig_cum = feature_importance_report(
        model_store,
        model_name="LightGBM",
        split="val",
        n_repeats=10,
        top_n_chart=30,
        random_state=42,
    )

    out = Path("reports")
    out.mkdir(exist_ok=True)
    df_imp.to_csv(out / "feature_importance.csv", index=False)
    fig_bars.savefig(out / "permutation_importance_bars.png", bbox_inches="tight", dpi=150)
    fig_cum.savefig(out / "cumulative_importance.png", bbox_inches="tight", dpi=150)
"""

from __future__ import annotations

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.inspection import permutation_importance

from src.modeling.evaluation import ModelStore

SplitName = Literal["train", "val", "test"]


def _select_inputs_for_model(
    split_data: dict[str, object],
    uses_filled: bool,
    *,
    stage: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Mirror ``model_pipeline._select_inputs_for_model`` (keep logic in sync).

    Duplicated here so this module does not import ``model_pipeline``, which
    pulls the full training stack (e.g. CatBoost) at import time.
    """
    if stage == "train":
        X = split_data["X_train_f"] if uses_filled else split_data["X_train"]
        y = split_data["y_train"]
    elif stage == "val":
        X = split_data["X_val_f"] if uses_filled else split_data["X_val"]
        y = split_data["y_val"]
    elif stage == "test":
        X = split_data["X_test_f"] if uses_filled else split_data["X_test"]
        y = split_data["y_test"]
    else:
        raise ValueError("stage must be one of: train, val, test")
    return X, y


def _xy_for_model_entry(
    model_store: ModelStore,
    model_name: str,
    split: SplitName,
) -> tuple[pd.DataFrame, pd.Series, object]:
    """Return ``(X, y, fitted_estimator)`` for one trained model.

    Uses the same filled-vs-raw feature matrices as training so CatBoost
    (NaN-native) and filled pipelines stay consistent with ``train_models``.
    """
    splits = model_store["splits"]
    models = model_store["models"]
    if model_name not in models:
        known = ", ".join(sorted(models.keys()))
        raise KeyError(f"Unknown model_name {model_name!r}. Choose one of: {known}")

    entry = models[model_name]
    uses_filled: bool = entry["uses_filled"]
    estimator = entry["model"]
    X, y = _select_inputs_for_model(splits, uses_filled, stage=split)
    return X, y, estimator


def permutation_importance_table(
    model_store: ModelStore,
    model_name: str,
    *,
    split: SplitName = "val",
    n_repeats: int = 10,
    random_state: int | None = 42,
    n_jobs: int | None = -1,
    max_samples: int | float | None = None,
) -> pd.DataFrame:
    """Compute permutation importances and return a ranked feature table.

    Each importance value is the **decrease** in ``average_precision`` when that
    column is shuffled (higher ⇒ more useful for the fitted model on this split).

    Parameters
    ----------
    model_store
        Output of :func:`~src.modeling.model_pipeline.train_models`.
    model_name
        Key in ``model_store["models"]`` (e.g. ``\"LightGBM\"``).
    split
        Which split to score on: ``\"train\"``, ``\"val\"``, or ``\"test\"``.
    n_repeats
        Permutations per feature for stable mean/std (cost scales linearly).
    random_state
        RNG seed for shuffles; ``None`` for non-reproducible runs.
    n_jobs
        Parallel jobs for repeats (``-1`` = all cores). Some libraries may not
        parallelize inner predict; this mainly speeds sklearn's repeat loop.
    max_samples
        If set, subsample rows (int count or float fraction) before importance
        for faster approximate results on very large matrices.

    Returns
    -------
    pandas.DataFrame
        Columns: ``rank``, ``feature``, ``importance_mean``, ``importance_std``,
        ``cumulative_importance_pct`` (based on nonnegative weights; see module
        docstring).

    Raises
    ------
    KeyError
        If ``model_name`` is not present in the store.
    """
    X, y, estimator = _xy_for_model_entry(model_store, model_name, split)

    # scoring="average_precision" matches ranking quality for rare positives.
    # Some sklearn versions reject ``max_samples=None``; omit the arg when unset.
    pi_kwargs: dict[str, object] = {
        "scoring": "average_precision",
        "n_repeats": n_repeats,
        "random_state": random_state,
        "n_jobs": n_jobs,
    }
    if max_samples is not None:
        pi_kwargs["max_samples"] = max_samples
    result = permutation_importance(estimator, X, y, **pi_kwargs)

    features = list(X.columns)
    df = pd.DataFrame(
        {
            "feature": features,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    df = df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))

    # Nonnegative weights for interpretable cumulative share (module docstring).
    weights = np.maximum(0.0, df["importance_mean"].to_numpy(dtype=float))
    total_w = float(weights.sum())
    if total_w > 0.0:
        cum = np.cumsum(weights) / total_w * 100.0
    else:
        # No positive contributions: keep zeros (degenerate curve).
        cum = np.zeros(len(df), dtype=float)
    df["cumulative_importance_pct"] = cum

    return df


def plot_importance_bars(
    table: pd.DataFrame,
    *,
    model_name: str,
    split: str,
    top_n: int = 30,
    figsize: tuple[float, float] = (9.0, 8.0),
    accent_color: str = "#4a6fa5",
) -> Figure:
    """Horizontal bar chart of top-N features by ``importance_mean``.

    Minimal styling: light grid on the value axis, no top/right spines.
    """
    plot_df = table.nlargest(top_n, "importance_mean").iloc[::-1]

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("#fbfcfe")
    y_pos = np.arange(len(plot_df))
    means = plot_df["importance_mean"].to_numpy()
    stds = plot_df["importance_std"].to_numpy()

    ax.barh(
        y_pos,
        means,
        xerr=stds,
        color=accent_color,
        alpha=0.84,
        edgecolor="none",
        ecolor="#9aa3ad",
        capsize=1.8,
        error_kw={"elinewidth": 0.9, "capthick": 0.9},
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["feature"].tolist(), fontsize=9, color="#334155")
    ax.set_xlabel("Delta average precision (permutation mean +/- std)", color="#334155")
    ax.set_ylabel("")
    ax.set_title(
        f"Permutation importance - {model_name} ({split})",
        fontsize=12,
        fontweight="medium",
        color="#0f172a",
        pad=10,
    )
    ax.tick_params(axis="x", colors="#475569", labelsize=9)
    ax.tick_params(axis="y", colors="#334155")
    ax.grid(axis="x", linestyle="-", linewidth=0.8, alpha=0.2, color="#64748b")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    fig.tight_layout()
    return fig


def plot_cumulative_importance(
    table: pd.DataFrame,
    *,
    model_name: str,
    thresholds: tuple[float, float] = (80.0, 95.0),
    threshold_colors: tuple[str, str] = ("#e89444", "#c44e4e"),
    line_color: str = "#2e6ba8",
    figsize: tuple[float, float] = (9.0, 5.5),
) -> Figure:
    """Line chart of cumulative nonnegative importance vs feature count.

    ``table`` must be sorted by descending importance (as returned by
    :func:`permutation_importance_table`). The Y axis is
    ``cumulative_importance_pct`` from that table.

    Horizontal reference lines are drawn at ``thresholds`` (default 80%% and
    95%%); vertical dotted lines mark the **smallest** feature count where the
    cumulative curve first reaches or exceeds each threshold (if possible).
    """
    n = len(table)
    x = np.arange(1, n + 1, dtype=float)
    y = table["cumulative_importance_pct"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("#fbfcfe")
    # Reference-style legend lists only the threshold guides (not the main curve).
    ax.plot(
        x,
        y,
        color=line_color,
        linewidth=2.1,
        marker="o",
        markersize=2.9,
        markerfacecolor="white",
        markeredgewidth=0.8,
    )
    ax.set_xlabel("Number of features", color="#334155")
    ax.set_ylabel("Cumulative importance (%)", color="#334155")
    ax.set_title(
        f"Cumulative Feature Importance - {model_name}",
        fontsize=12,
        fontweight="medium",
        color="#0f172a",
        pad=10,
    )
    ax.set_ylim(0.0, 100.0)
    ax.set_xlim(0.5, max(n, 1) + 0.5)
    ax.tick_params(axis="x", colors="#475569", labelsize=9)
    ax.tick_params(axis="y", colors="#475569", labelsize=9)
    ax.grid(True, linestyle="-", linewidth=0.8, alpha=0.2, color="#64748b")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    # Threshold guides: first k where cumulative >= t (per plan / reference image).
    for thresh, color in zip(thresholds, threshold_colors, strict=True):
        ax.axhline(
            thresh, color=color, linestyle="--", linewidth=1.15, label=f"{thresh:.0f}%"
        )
        idx = np.searchsorted(y, thresh, side="left")
        if idx < len(y) and y[idx] >= thresh:
            k = idx + 1
            ax.axvline(k, color=color, linestyle=":", linewidth=1.15, alpha=0.85)

    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def feature_importance_report(
    model_store: ModelStore,
    model_name: str,
    *,
    split: SplitName = "val",
    n_repeats: int = 10,
    random_state: int | None = 42,
    n_jobs: int | None = -1,
    max_samples: int | float | None = None,
    top_n_chart: int = 30,
    bar_figsize: tuple[float, float] = (9.0, 8.0),
    cumulative_figsize: tuple[float, float] = (9.0, 5.5),
) -> tuple[pd.DataFrame, Figure, Figure]:
    """Compute the importance table and both figures (bars + cumulative).

    Parameters
    ----------
    model_store, model_name, split, n_repeats, random_state, n_jobs, max_samples
        Forwarded to :func:`permutation_importance_table`.
    top_n_chart
        Number of features to show on the **bar** chart (full table still returned).
    bar_figsize, cumulative_figsize
        Matplotlib figure sizes for the two plots.

    Returns
    -------
    tuple
        ``(table, fig_bars, fig_cumulative)``
    """
    table = permutation_importance_table(
        model_store,
        model_name,
        split=split,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
        max_samples=max_samples,
    )
    fig_bars = plot_importance_bars(
        table,
        model_name=model_name,
        split=split,
        top_n=min(top_n_chart, len(table)),
        figsize=bar_figsize,
    )
    fig_cum = plot_cumulative_importance(
        table,
        model_name=model_name,
        figsize=cumulative_figsize,
    )
    return table, fig_bars, fig_cum


__all__ = [
    "feature_importance_report",
    "permutation_importance_table",
    "plot_cumulative_importance",
    "plot_importance_bars",
]
