"""Utilities to load address ranges data"""

from pathlib import Path
import pandas as pd
from src.config.paths import ADDRESS_DIR


def load_address_ranges(
    path: Path | str = ADDRESS_DIR, cache: bool = True
) -> pd.DataFrame:
    """
    Load tab separated .txt data of address ranges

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
        print(f"\t\t--> Loaded Address ranges data from the Parquet file.")
        return df

    df = pd.read_csv(path, delimiter="|", low_memory=False)
    print(f"\t\t--> Loaded Address ranges data from the CSV file.")

    if cache:
        df_to_save = df.copy()
        obj_cols = df_to_save.select_dtypes(include="object").columns
        df_to_save[obj_cols] = df_to_save[obj_cols].astype(str)
        df_to_save.to_parquet(cache_path, index=False)
    print(f"✓ Data loading finished successfully!\n")
    return df


if __name__ == "__main__":
    df_pckg = load_address_ranges()
    print(df_pckg.shape)
    print(df_pckg.head())
