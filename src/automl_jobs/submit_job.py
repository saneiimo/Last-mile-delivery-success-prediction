"""Submit Azure AutoML job from local parquet splits.

Usage (from repo root):
    python -m src.automl_jobs.submit_job
"""

from __future__ import annotations

from src.automl_jobs.config import AMLJobConfig
from src.automl_jobs.helpers import (
    build_automl_classification_job,
    build_mltable_folder_from_parquet,
    create_ml_client,
    ensure_aml_compute,
    register_mltable_assets,
)


def run_automl_from_parquets(config: AMLJobConfig) -> dict[str, object]:
    """End-to-end run: parquet -> MLTable -> register -> ensure compute -> submit."""
    ml_client = create_ml_client()
    parquet_path_by_split = config.parquet_path_by_split()

    mltable_dir_by_split = {
        split_name: build_mltable_folder_from_parquet(
            split_name=split_name,
            parquet_path=parquet_path,
            cols_to_drop=config.cols_to_drop,
            output_root=config.processed_dir,
        )
        for split_name, parquet_path in parquet_path_by_split.items()
    }

    asset_path_by_split = register_mltable_assets(
        ml_client=ml_client,
        mltable_dir_by_split=mltable_dir_by_split,
        data_asset_name_by_split=config.data_asset_name_by_split,
    )

    ensure_aml_compute(
        ml_client=ml_client,
        compute_name=config.compute_name,
        size=config.compute_size,
        min_instances=config.min_instances,
        max_instances=config.max_instances,
        idle_time_before_scale_down=config.idle_time_before_scale_down,
    )

    automl_job = build_automl_classification_job(
        train_asset_path=asset_path_by_split["train"],
        valid_asset_path=asset_path_by_split["valid"],
        test_asset_path=asset_path_by_split.get("test"),  # .get() safely returns   None if missing
        compute_name=config.compute_name,
        experiment_name=config.experiment_name,
        target_column_name=config.target_column,
        primary_metric=config.primary_metric,
        timeout_minutes=config.timeout_minutes,
        trial_timeout_minutes=config.trial_timeout_minutes,
        max_trials=config.max_trials,
        include_test_data=config.include_test_data,        # ← pass the toggle
    )

    returned_job = ml_client.jobs.create_or_update(automl_job)
    print(f"Job submitted: {returned_job.name}")
    print(f"Studio URL: {returned_job.studio_url}")

    return {
        "job": returned_job,
        "asset_path_by_split": asset_path_by_split,
        "mltable_dir_by_split": mltable_dir_by_split,
    }


if __name__ == "__main__":
    run_automl_from_parquets(AMLJobConfig())
