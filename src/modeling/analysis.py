"""Post-prediction analysis helpers (prediction frame and TP summaries)."""

from __future__ import annotations
from pyexpat import features

import pandas as pd

ACTUAL_COL = "actual"
PRED_COL = "pred"


def build_prediction_frame(
    *,
    subset_df: pd.DataFrame,
    y_true: pd.Series,
    y_pred: pd.Series | list | tuple,
    y_proba: pd.Series | list | tuple,
    row_id_cols: list[str],
    feature_columns: list[str],
    actual_col: str = ACTUAL_COL,
    pred_col: str = PRED_COL,
) -> pd.DataFrame:
    """
    Build a dataframe with ground truth, predictions, probabilities, id columns,
    and model features for downstream TP/FP analysis.
    `subset_df` is the intended dataframe (we have features, labels, and the rest of
    columns).
    `y_true` is the ground truth prediction.
    `y_proba` is the model prediction probabilities.
    `y_pred` is the model binary prediction.
    """
    y_df = pd.DataFrame(
        {
            actual_col: y_true,
            pred_col: y_pred,
            "prob": y_proba,
        }
    ).reset_index(drop=True)
    x_df = subset_df[row_id_cols + feature_columns].reset_index(drop=True)
    return pd.concat([y_df, x_df], axis=1)


def summarize_by_group(
    df_pred: pd.DataFrame,
    *,
    group_cols: tuple[str, ...] = ("terminal_id", "route_id", "event_date"),
    actual_col: str = ACTUAL_COL,
    pred_col: str = PRED_COL,
    datetime_col: str = "event_datetime",
) -> pd.DataFrame:
    """
    Summarize attempts/failures/true positives by route-terminal-day (or custom groups).
    """
    tmp = df_pred.copy()
    tmp["true_pos"] = (tmp[actual_col].eq(1) & tmp[pred_col].eq(1)).astype(int)
    tmp["false_pos"] = (tmp[actual_col].eq(0) & tmp[pred_col].eq(1)).astype(int)
    # Compute normalized event_date only when requested by grouping keys.
    if "event_date" in group_cols and "event_date" not in tmp.columns:
        tmp["event_date"] = pd.to_datetime(tmp[datetime_col]).dt.normalize()

    out = (
        tmp.groupby(list(group_cols), as_index=False)
        .agg(
            n_attempts=(actual_col, "size"),
            n_failures=(actual_col, lambda x: int(x.sum())),
            n_tp=("true_pos", "sum"),
            n_fp=("false_pos", "sum"),
        )
        .query("n_tp > 0")
    )
    out = out.sort_values(by=["event_date", "n_tp"], ascending=[True, False])
    return out
