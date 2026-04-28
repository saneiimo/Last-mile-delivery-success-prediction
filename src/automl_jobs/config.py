"""Configuration for Azure AutoML notebook-style experiments.

This module centralizes all user-editable settings so the submit script stays
small and predictable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.config.paths import PROCESSED_DIR
from pathlib import Path



DEFAULT_COLS_TO_DROP = [
    "ifFailed",
    "ifDelivery",
    "pin",
    "match_score",
    "name_score",
    "street_num_flagged",
    "street_num_status",
    "address_line",
    "city",
    "province",
    "event_reason_code",
    "event_day_name",
    "pccf_flag",
    "Rep_Pt_Type",
    "DAuid",
    "route_id",
    "terminal_id",
    "full_street_name",
    "street_num_numeric",
    "street_dir",
    "street_typ",
    "street_nam",
    "municip_nam",
    "prov",
    "FSA",
    "postal_code",
]


@dataclass
class AMLJobConfig:
    """Single place for AutoML inputs, infra settings, and limits.
    
    Set include_test_data=False to skip test set evaluation and only
    report validation metrics across trials.
    """



    processed_dir: Path = PROCESSED_DIR

    parquet_file_by_split: dict[str, str] = field(
        default_factory=lambda: {
            "train": "train_df_f.parquet",
            "valid": "valid_df_f.parquet",
            "test": "test_df_f.parquet",
        }
    )
    data_asset_name_by_split: dict[str, str] = field(
        default_factory=lambda: {
            "train": "train-data-mltable",
            "valid": "valid-data-mltable",
            "test": "test-data-mltable",
        }
    )

    cols_to_drop: list[str] = field(default_factory=lambda: list(DEFAULT_COLS_TO_DROP))
    target_column: str = "ifFailed_dlvry"

    experiment_name: str = "last-mile-delivery-automl"
    compute_name: str = "automl-cluster"
    compute_size: str = "Standard_D8ds_v4"
    min_instances: int = 0
    max_instances: int = 4
    idle_time_before_scale_down: int = 120

    timeout_minutes: int = 240
    trial_timeout_minutes: int = 30
    max_trials: int = 20

    primary_metric: str = "average_precision_score_weighted"
    
    include_test_data: bool = True
    """If True, the best AutoML model is evaluated on the held-out test set.
    Both validation and test metrics will appear in Azure ML Studio.
    Set to False to skip test evaluation (e.g. during quick exploratory runs)."""

    aml_outputs_dir: Path = field(default_factory=lambda: PROCESSED_DIR.parent.parent / "AML_outputs")

    def parquet_path_by_split(self) -> dict[str, Path]:
        """Return absolute parquet paths from processed_dir + file names."""
        return {
            split: self.processed_dir / filename
            for split, filename in self.parquet_file_by_split.items()
        }
