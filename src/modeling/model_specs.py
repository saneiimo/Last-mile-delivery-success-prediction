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
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.modeling.nn_model import TabularNNClassifier

ModelSpec = tuple[str, object, bool]


def build_default_model_specs(
    *,
    random_state: int,
    xgb_scale_pos_weight: float,
    use_mild_weights: bool,
) -> list[ModelSpec]:
    """
    Return the default baseline model specifications.

    Parameters
    ----------
    random_state
        Seed passed to every estimator that accepts one.
    xgb_scale_pos_weight
        Class-imbalance weight for XGBoost (typically ``sqrt(n_neg / n_pos)``).
        Only applied when ``use_mild_weights=True``.
    use_mild_weights
        Master switch for mild class-imbalance handling.

        Conceptually, imbalanced data can make a model focus too much on the
        majority negative class because negative examples are far more common.
        Turning this flag on tells supported models to care more about positive
        examples, but not as aggressively as a full ``n_neg / n_pos`` reweight.

        When ``True``:
        - XGBoost receives ``scale_pos_weight=xgb_scale_pos_weight``.
        - LightGBM / LogisticRegression / DecisionTree receive
          ``class_weight="balanced"``.
        - CatBoost receives ``auto_class_weights="SqrtBalanced"``.
        - The commented NN example mirrors this same "mild correction" idea via
          ``pos_weight_mode="sqrt"``.

        When ``False``:
        - no extra class weighting is applied;
        - models train with their default loss weighting;
        - the commented NN equivalent would be ``pos_weight_mode="none"``.

    Returns
    -------
    list[ModelSpec]
        List of ``(model_name, model_object, uses_filled)`` tuples.

        The third value, ``uses_filled``, is a preprocessing instruction for
        the pipeline rather than a model hyperparameter:
        - ``True``: pass the imputed/"filled" feature matrix to the model.
        - ``False``: pass the raw matrix and let the model handle missing values.
    """
    # Tuned for imbalanced tabular data (~5% positive rate, 1-2M rows,
    # ~100 features). PR-AUC is the primary metric, so defaults add regularisation
    # (min_child_samples/min_child_weight, L1/L2) and, when ``use_mild_weights``
    # is on, mild class-imbalance correction consistent with the NN wrapper.
    xgb_kwargs: dict[str, object] = {}
    if use_mild_weights:
        xgb_kwargs["scale_pos_weight"] = xgb_scale_pos_weight

    class_weight = "balanced" if use_mild_weights else None

    return [
        (
            "LightGBM",
            lgb.LGBMClassifier(
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=63,
                max_depth=-1,
                min_child_samples=100,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                class_weight=class_weight,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
            True,
        ),
        (
            "XGBoost",
            xgb.XGBClassifier(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=10,
                min_child_weight=10,
                gamma=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=random_state,
                n_jobs=-1,
                eval_metric="aucpr",
                tree_method="hist",
                **xgb_kwargs,
            ),
            True,
        ),
        (
            "CatBoost",
            CatBoostClassifier(
                iterations=500,
                learning_rate=0.05,
                depth=8,
                l2_leaf_reg=3.0,
                auto_class_weights="SqrtBalanced" if use_mild_weights else None,
                loss_function="Logloss",
                eval_metric="PRAUC",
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
                            C=0.5,
                            max_iter=2000,
                            class_weight=class_weight,
                            random_state=random_state,
                            solver="lbfgs",
                        ),
                    ),
                ]
            ),
            True,
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=20,
                min_samples_leaf=100,
                max_features="sqrt",
                bootstrap=True,
                max_samples=0.5,
                class_weight="balanced_subsample" if use_mild_weights else None,
                random_state=random_state,
                n_jobs=-1,
            ),
            True,
        ),
        (
            "ExtraTrees",
            ExtraTreesClassifier(
                n_estimators=300,
                max_depth=20,
                min_samples_leaf=100,
                max_features="sqrt",
                bootstrap=True,
                max_samples=0.5,
                class_weight="balanced_subsample" if use_mild_weights else None,
                random_state=random_state,
                n_jobs=-1,
            ),
            True,
        ),
        (
            "SoftVotingEnsemble",
            VotingClassifier(
                estimators=[
                    (
                        "lgbm",
                        lgb.LGBMClassifier(
                            n_estimators=500,
                            learning_rate=0.05,
                            num_leaves=63,
                            max_depth=-1,
                            min_child_samples=100,
                            subsample=0.8,
                            subsample_freq=1,
                            colsample_bytree=0.8,
                            reg_alpha=0.1,
                            reg_lambda=0.1,
                            class_weight=class_weight,
                            random_state=random_state,
                            n_jobs=-1,
                            verbose=-1,
                        ),
                    ),
                    (
                        "xgb",
                        xgb.XGBClassifier(
                            n_estimators=500,
                            learning_rate=0.05,
                            max_depth=10,
                            min_child_weight=10,
                            gamma=0.1,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_alpha=0.1,
                            reg_lambda=1.0,
                            random_state=random_state,
                            n_jobs=-1,
                            eval_metric="aucpr",
                            tree_method="hist",
                            **xgb_kwargs,
                        ),
                    ),
                    (
                        "cat",
                        CatBoostClassifier(
                            iterations=500,
                            learning_rate=0.05,
                            depth=8,
                            l2_leaf_reg=3.0,
                            auto_class_weights=(
                                "SqrtBalanced" if use_mild_weights else None
                            ),
                            loss_function="Logloss",
                            eval_metric="PRAUC",
                            random_seed=random_state,
                            verbose=False,
                        ),
                    ),
                    (
                        "logreg",
                        Pipeline(
                            steps=[
                                ("scaler", StandardScaler()),
                                (
                                    "clf",
                                    LogisticRegression(
                                        C=0.5,
                                        max_iter=2000,
                                        class_weight=class_weight,
                                        random_state=random_state,
                                        solver="lbfgs",
                                    ),
                                ),
                            ]
                        ),
                    ),
                    (
                        "rf",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=20,
                            min_samples_leaf=100,
                            max_features="sqrt",
                            bootstrap=True,
                            max_samples=0.5,
                            class_weight=(
                                "balanced_subsample" if use_mild_weights else None
                            ),
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                    (
                        "et",
                        ExtraTreesClassifier(
                            n_estimators=300,
                            max_depth=20,
                            min_samples_leaf=100,
                            max_features="sqrt",
                            bootstrap=True,
                            max_samples=0.5,
                            class_weight=(
                                "balanced_subsample" if use_mild_weights else None
                            ),
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ],
                voting="soft",
                weights=None,
                n_jobs=1,
            ),
            True,
        ),
        # (
        #     "DecisionTree",
        #     DecisionTreeClassifier(
        #         max_depth=10,
        #         min_samples_leaf=50,
        #         min_samples_split=100,
        #         class_weight=class_weight,
        #         random_state=random_state,
        #     ),
        #     True,
        # ),
        # (
        #     "NeuralNet",
        #     TabularNNClassifier(
        #         hidden_dim=256,
        #         n_blocks=4,
        #         dropout_rate=0.3,
        #         lr=1e-3,
        #         weight_decay=1e-4,
        #         batch_size=512,
        #         max_epochs=200,
        #         patience=20,
        #         val_fraction=0.15,
        #         pos_weight_mode="sqrt",  # mild positive-class upweighting;
        #                                  # "linear" = stronger full correction,
        #                                  # "none" = no class weighting
        #         random_state=random_state,
        #         device="auto",
        #         verbose=False,
        #     ),
        #     True,  # uses_filled=True — NN must receive imputed data (NaN in tensors propagates)
        # ),
    ]
