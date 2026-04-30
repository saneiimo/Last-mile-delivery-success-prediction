"""Smoke tests for permutation feature importance (no full train_models run)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _tiny_model_store():
    rng = np.random.default_rng(0)
    n_train, n_val, n_feat = 80, 40, 6
    X_train = pd.DataFrame(
        rng.standard_normal((n_train, n_feat)),
        columns=[f"f{i}" for i in range(n_feat)],
    )
    X_val = pd.DataFrame(
        rng.standard_normal((n_val, n_feat)),
        columns=X_train.columns,
    )
    logits = X_train["f0"] * 0.8 + X_train["f1"] * 0.3 + rng.standard_normal(n_train) * 0.2
    y_train = pd.Series((logits > np.median(logits)).astype(np.int8))
    lv = X_val["f0"] * 0.8 + X_val["f1"] * 0.3 + rng.standard_normal(n_val) * 0.2
    y_val = pd.Series((lv > np.median(lv)).astype(np.int8))

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=0)),
        ]
    )
    clf.fit(X_train, y_train)

    return {
        "splits": {
            "X_train_f": X_train,
            "X_val_f": X_val,
            "X_test_f": X_val.copy(),
            "X_train": X_train,
            "X_val": X_val,
            "X_test": X_val.copy(),
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_val.copy(),
        },
        "models": {
            "LogisticRegression": {
                "uses_filled": True,
                "model": clf,
            }
        },
    }


def test_permutation_importance_table_shape_and_monotone_cumulative():
    from src.modeling.feature_importance import permutation_importance_table

    store = _tiny_model_store()
    df = permutation_importance_table(
        store,
        "LogisticRegression",
        split="val",
        n_repeats=3,
        random_state=0,
        n_jobs=1,
    )
    assert len(df) == 6
    assert list(df.columns) == [
        "rank",
        "feature",
        "importance_mean",
        "importance_std",
        "cumulative_importance_pct",
    ]
    cum = df["cumulative_importance_pct"].to_numpy()
    assert np.all(np.diff(cum) >= -1e-9)
    assert cum[-1] == pytest.approx(100.0) or np.allclose(cum, 0.0)


def test_feature_importance_report_returns_three_handles():
    from src.modeling.feature_importance import feature_importance_report

    store = _tiny_model_store()
    df, fig_bars, fig_cum = feature_importance_report(
        store,
        "LogisticRegression",
        split="val",
        n_repeats=2,
        n_jobs=1,
        top_n_chart=5,
    )
    assert len(df) == 6
    assert fig_bars is not None and fig_cum is not None
