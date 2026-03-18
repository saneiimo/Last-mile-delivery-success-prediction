"""Utilities to load and combine ShipTrack CSV data."""

# If Area Planner ZIP and ShipTrack Postal Code do not match:
# - Area Planner fields (e.g., address/time) represent the intended drop-off location.
# - ShipTrack fields represent the location where the delivery attempt failed.

from pathlib import Path
import pandas as pd
from src.config.paths import FILE_DIR


def load_infohub_data(path: Path | str = FILE_DIR, cache: bool = True) -> pd.DataFrame:
    """
    Load Infohub comma separated .txt data.

    Args:
        path: Optional directory of the .txt file.
        cache: If true, first call reads the CSV and saves data_extract.parquet
            alongside it. Every subsequent call loads from Parquet instantly.

    Returns:
        A DataFrame containing records from the text file.
    """
    cache_path = Path(path).with_suffix(".parquet")

    if cache and cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"--> Loaded InfoHub data from the Parquet file.")
        return df

    df = pd.read_csv(path, low_memory=False)
    print(f"--> Loaded InfoHub data from the CSV file.")

    if cache:
        df_to_save = df.copy()
        obj_cols = df_to_save.select_dtypes(include="object").columns
        df_to_save[obj_cols] = df_to_save[obj_cols].astype(str)
        df_to_save.to_parquet(cache_path, index=False)

    return df


if __name__ == "__main__":
    df_pckg = load_infohub_data()
    print(df_pckg.shape)
    print(df_pckg.head())
