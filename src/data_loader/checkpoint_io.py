"""Utilities to save and load data after intermediate processing."""

from src.config.paths import PROCESSED_DIR, PROCESSED_NAME
import pandas as pd
import json
from pathlib import Path


def save_checkpoint(df, path: Path | str = PROCESSED_DIR / PROCESSED_NAME):
    """Save the current DataFrame to a checkpoint file."""
    df.to_parquet(path, index=False)
    print(f"Saved checkpoint to {path}")


def load_checkpoint(path: Path | str = PROCESSED_DIR / PROCESSED_NAME):
    """Load the last saved checkpoint file."""
    df = pd.read_parquet(path)
    print(f"Loaded checkpoint from {path}")
    return df


def _labels_path_from_processed(processed_path: Path, suffix: str) -> Path:
    """Return sidecar JSON path used to store rolling-label metadata."""
    return processed_path.with_suffix(f".{suffix}.json")


def save_labels(
    delivery_labels: list[str],
    failed_labels: list[str],
    rate_labels: list[str],
    suffix: str,
    processed_path: Path = PROCESSED_DIR / PROCESSED_NAME,
) -> None:
    """Save label lists as JSON next to the parquet checkpoint."""
    labels_path = _labels_path_from_processed(processed_path, suffix)
    payload = {
        "delivery_labels": delivery_labels,
        "failed_labels": failed_labels,
        "rate_labels": rate_labels,
    }
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_labels(
    suffix: str,
    processed_path: Path = PROCESSED_DIR / PROCESSED_NAME,
) -> tuple[list[str], list[str], list[str]]:
    """
    Load label lists from sidecar JSON.

    Returns empty lists if the sidecar file does not exist (backward compatible
    with older checkpoints that only saved parquet).
    """
    labels_path = _labels_path_from_processed(processed_path, suffix)
    if not labels_path.is_file():
        return [], [], []

    with open(labels_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    return (
        payload.get("delivery_labels", []),
        payload.get("failed_labels", []),
        payload.get("rate_labels", []),
    )
