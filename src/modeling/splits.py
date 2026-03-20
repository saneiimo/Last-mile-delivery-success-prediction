import pandas as pd
from collections.abc import Sequence

# from src.config.config import TRAIN_VAL_TEST, DATE_COL

TRAIN_VAL_TEST = [0.7, 0.15, 0.15]
DATE_COL = "event_date"


def create_train_test_val(
    df: pd.DataFrame,
    train_val_test_split: Sequence[float] = TRAIN_VAL_TEST,
    date_col: str = DATE_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a dataframe into chronological train/valid/test sets by whole dates.
    """
    train_size, valid_size, test_size = train_val_test_split
    total = train_size + valid_size + test_size
    if abs(total - 1.0) > 1e-9:
        raise ValueError("train_size + valid_size + test_size must equal 1.0")

    tmp = df.copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col])

    unique_dates = pd.Series(sorted(tmp[date_col].dropna().unique()))
    n_dates = len(unique_dates)

    train_end = int(n_dates * train_size)
    valid_end = train_end + int(n_dates * valid_size)

    train_dates = unique_dates.iloc[:train_end]
    valid_dates = unique_dates.iloc[train_end:valid_end]
    test_dates = unique_dates.iloc[valid_end:]

    train_df = tmp[tmp[date_col].isin(train_dates)].copy()
    valid_df = tmp[tmp[date_col].isin(valid_dates)].copy()
    test_df = tmp[tmp[date_col].isin(test_dates)].copy()

    return train_df, valid_df, test_df
