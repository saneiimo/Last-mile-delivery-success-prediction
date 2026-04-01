"""Default model specifications for the baseline training pipeline.

A ModelSpec is a 3-tuple of (name, estimator, uses_filled) where:
- name         : display name used as a dict key throughout the pipeline
- estimator    : unfitted sklearn-compatible classifier
- uses_filled  : if True, the model receives NaN-imputed feature matrices;
                 if False (e.g. CatBoost), it handles NaNs internally
"""

from __future__ import annotations

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ModelSpec = tuple[str, object, bool]


def build_default_model_specs(
    *,
    random_state: int,
    xgb_scale_pos_weight: float,
    use_mild_weights: bool,
) -> list[ModelSpec]:
    """
    Return the default 5-model baseline set.

    Parameters
    ----------
    random_state
        Seed passed to every estimator that accepts one.
    xgb_scale_pos_weight
        Class-imbalance weight for XGBoost (typically ``sqrt(n_neg / n_pos)``).
        Only applied when ``use_mild_weights=True``.
    use_mild_weights
        If True, pass ``scale_pos_weight`` to XGBoost to partially compensate
        for class imbalance without over-correcting.
    """
    xgb_kwargs: dict[str, object] = {}
    if use_mild_weights:
        xgb_kwargs["scale_pos_weight"] = xgb_scale_pos_weight

    return [
        (
            "LightGBM",
            lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                random_state=random_state,
                n_jobs=-1,
            ),
            True,
        ),
        (
            "XGBoost",
            xgb.XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                n_jobs=-1,
                eval_metric="logloss",
                **xgb_kwargs,
            ),
            True,
        ),
        (
            "CatBoost",
            CatBoostClassifier(
                iterations=300,
                learning_rate=0.05,
                depth=6,
                loss_function="Logloss",
                random_seed=random_state,
                verbose=False,
            ),
            False,
        ),
        (
            "LogisticRegression",
            Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000,
                            random_state=random_state,
                            solver="lbfgs",
                        ),
                    ),
                ]
            ),
            True,
        ),
        (
            "DecisionTree",
            DecisionTreeClassifier(max_depth=8, random_state=random_state),
            True,
        ),
    ]
