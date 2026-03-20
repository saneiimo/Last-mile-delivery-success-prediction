"""Utilities to load and combine ShipTrack CSV data."""

# If Area Planner ZIP and ShipTrack Postal Code do not match:
# - Area Planner fields (e.g., address/time) represent the intended drop-off location.
# - ShipTrack fields represent the location where the delivery attempt failed.

from pathlib import Path
import pandas as pd
from src.config.paths import FILE_DIR


def load_infohub_data(
    path: Path | str = FILE_DIR,
    cache: bool = True,
    num_rows: int | None = None,
) -> pd.DataFrame:
    """
    Load Infohub comma-separated .txt data.

    Args:
        path: Path to the .txt file.
        cache: If True and ``num_rows`` is None, reuse or write a Parquet cache
            next to the source file for faster reloads. Partial loads never
            write the cache (avoids replacing a full extract with a subset).
        num_rows: If set, load only this many data rows after the header
            (for pipeline smoke tests). If None, load the entire file.

    Returns:
        A DataFrame containing records from the text file.

    Note:
        When ``num_rows`` is set, data is always read from the text source with
        ``read_csv(..., nrows=...)``. The Parquet cache is skipped so the full
        cached file is not loaded into memory.
    """
    cache_path = Path(path).with_suffix(".parquet")
    limit_rows = num_rows is not None
    print(" - Loading the data")
    if limit_rows:
        print(
            f"\t\t--> InfoHub load: first {num_rows} data rows only (pipeline check)."
        )
    else:
        print("\t\t--> InfoHub load: full dataset.")

    # Full-file fast path: optional Parquet cache (only when not row-limited).
    if cache and not limit_rows and cache_path.exists():
        df = pd.read_parquet(cache_path)
        print("\t\t--> Loaded InfoHub data from the Parquet file.")
        return df

    # Row-limited or no cache: read from delimited text.
    read_kwargs: dict = {"low_memory": False}
    if limit_rows:
        read_kwargs["nrows"] = num_rows

    df = pd.read_csv(path, **read_kwargs)
    print("✓ Loaded InfoHub data from the text file.\n")
    # Do not persist a partial extract as the canonical Parquet cache.
    if cache and not limit_rows:
        df_to_save = df.copy()
        obj_cols = df_to_save.select_dtypes(include="object").columns
        df_to_save[obj_cols] = df_to_save[obj_cols].astype(str)
        df_to_save.to_parquet(cache_path, index=False)

    return df


if __name__ == "__main__":
    df_pckg = load_infohub_data()
    print(df_pckg.shape)
    print(df_pckg.head())
