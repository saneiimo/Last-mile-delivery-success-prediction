"""Utilities to load and combine ShipTrack CSV data."""

import re
from pathlib import Path

import pandas as pd
from src.config.paths import RAW_DIR

ROUTE_HISTORY_PATTERN = re.compile(r"^RouteHistory_(\d{8})$")

def _discover_routehistory_folders(raw_dir: Path = RAW_DIR) -> list[str]:
    """
    Discover and validate all subfolders in raw_dir.

    Raises:
        ValueError: If any subfolder name does not match RouteHistory_YYYYMMDD.
    """
    subdirs = sorted([p for p in raw_dir.iterdir() if p.is_dir()])

    invalid = [p.name for p in subdirs if not ROUTE_HISTORY_PATTERN.fullmatch(p.name)]
    if invalid:
        raise ValueError(
            "Invalid subfolder name(s) in RAW_DIR. Expected format "
            f"'RouteHistory_YYYYMMDD'. Found: {invalid}"
        )

    return [p.name for p in subdirs]


def load_shiptrack(folders: list[str] | None = None) -> pd.DataFrame:
    """
    Load ShipTrack CSVs from route-history folders and concatenate them.

    Args:
        folders: Optional folder names under RAW_DIR. If None, all subfolders in
            RAW_DIR are discovered and validated against RouteHistory_YYYYMMDD.

    Returns:
        A concatenated DataFrame containing records from all discovered CSV files.
        Adds a leading `date` column populated from each folder's YYYYMMDD suffix.
        Returns an empty DataFrame if no CSV files are found.
    """
    folders = _discover_routehistory_folders() if folders is None else folders
    all_frames = []

    for folder in folders:
        match = ROUTE_HISTORY_PATTERN.fullmatch(folder)
        if not match:
            raise ValueError(
                f"Invalid folder name: {folder}. Expected RouteHistory_YYYYMMDD."
            )

        date_tag = match.group(1)
        folder_path = RAW_DIR / folder

        for csv_file in folder_path.glob("*.csv"):
            df_tmp = pd.read_csv(
                csv_file,
                encoding="ISO-8859-1",
                low_memory=False,
                dtype={"PIN(s)": "string"},
            )
            df_tmp.insert(0, "date", date_tag)
            all_frames.append(df_tmp)

    return pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()


if __name__ == "__main__":
    df_pckg = load_shiptrack()  # auto-discovers all validated subfolders
    print(df_pckg.shape)
    print(df_pckg.head())