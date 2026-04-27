"""Helpers for creating MLTable assets and AutoML jobs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from azure.ai.ml import Input, MLClient
from azure.ai.ml.automl import classification
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import AmlCompute, Data
from azure.core.exceptions import ResourceNotFoundError
from azure.identity import DefaultAzureCredential


def create_ml_client() -> MLClient:
    """Create MLClient from local Azure ML config."""
    return MLClient.from_config(credential=DefaultAzureCredential())


def build_mltable_folder_from_parquet(
    *,
    split_name: str,
    parquet_path: Path,
    cols_to_drop: list[str],
    output_root: Path,
) -> Path:
    """Read parquet, drop columns, and emit an MLTable folder for one split."""
    df = pd.read_parquet(parquet_path)
    cleaned_df = df.drop(columns=cols_to_drop, errors="ignore")

    mltable_dir = output_root / f"mltable_{split_name}"
    mltable_dir.mkdir(parents=True, exist_ok=True)

    parquet_name = parquet_path.name
    out_parquet_path = mltable_dir / parquet_name
    cleaned_df.to_parquet(out_parquet_path, index=False)

    mltable_text = f"""paths:
  - file: ./{parquet_name}
transformations:
  - read_parquet
"""
    (mltable_dir / "MLTable").write_text(mltable_text)
    return mltable_dir


def register_mltable_assets(
    *,
    ml_client: MLClient,
    mltable_dir_by_split: dict[str, Path],
    data_asset_name_by_split: dict[str, str],
) -> dict[str, str]:
    """Register split MLTables and return azureml:<name>:<version> paths."""
    asset_path_by_split: dict[str, str] = {}

    for split_name, mltable_dir in mltable_dir_by_split.items():
        asset_name = data_asset_name_by_split[split_name]
        data_asset = Data(
            path=str(mltable_dir),
            type=AssetTypes.MLTABLE,
            name=asset_name,
            description=f"{split_name} MLTable for AutoML experiment",
        )
        registered = ml_client.data.create_or_update(data_asset)
        asset_path_by_split[split_name] = f"azureml:{registered.name}:{registered.version}"
        print(f"Registered {split_name}: {registered.name}:{registered.version}")

    return asset_path_by_split


def ensure_aml_compute(
    *,
    ml_client: MLClient,
    compute_name: str,
    size: str,
    min_instances: int,
    max_instances: int,
    idle_time_before_scale_down: int,
) -> None:
    """Create compute if missing; otherwise reuse existing compute."""
    try:
        ml_client.compute.get(compute_name)
        print(f"Compute exists: {compute_name}")
        return
    except ResourceNotFoundError:
        pass

    cluster = AmlCompute(
        name=compute_name,
        size=size,
        min_instances=min_instances,
        max_instances=max_instances,
        idle_time_before_scale_down=idle_time_before_scale_down,
    )
    ml_client.compute.begin_create_or_update(cluster).result()
    print(f"Compute created: {compute_name}")


def build_automl_classification_job(
    *,
    train_asset_path: str,
    valid_asset_path: str,
    test_asset_path: str | None = None,   # ← add this
    compute_name: str,
    experiment_name: str,
    target_column_name: str,
    primary_metric: str,
    timeout_minutes: int,
    trial_timeout_minutes: int,
    max_trials: int,
    include_test_data: bool = True,        # ← add this
):
    """Build configured AutoML classification job object.

    Args:
        train_asset_path: azureml:<name>:<version> path for training MLTable.
        valid_asset_path: azureml:<name>:<version> path for validation MLTable.
        test_asset_path: azureml:<name>:<version> path for test MLTable.
            Required when include_test_data=True.
        compute_name: Name of the AML compute cluster to run the job on.
        experiment_name: Display name for the experiment in Azure ML Studio.
        target_column_name: Column to predict.
        primary_metric: Metric to optimise across trials.
        timeout_minutes: Total wall-clock budget for the entire AutoML job.
        trial_timeout_minutes: Per-trial time limit.
        max_trials: Maximum number of model trials to attempt.
        include_test_data: If True (default), pass test_asset_path to AutoML
            so the best model is evaluated on the held-out test set and test
            metrics appear in Studio alongside validation metrics.
            Set to False to skip test evaluation entirely.
    """
    train_data = Input(type=AssetTypes.MLTABLE, path=train_asset_path)
    valid_data = Input(type=AssetTypes.MLTABLE, path=valid_asset_path)

    # Only materialise the test input when the toggle is on
    test_data = (
        Input(type=AssetTypes.MLTABLE, path=test_asset_path)
        if include_test_data and test_asset_path
        else None
    )

    job = classification(
        compute=compute_name,
        experiment_name=experiment_name,
        training_data=train_data,
        validation_data=valid_data,
        test_data=test_data,              # None is safely ignored by the SDK
        target_column_name=target_column_name,
        primary_metric=primary_metric,
        n_cross_validations=None,
        enable_model_explainability=True,
    )

    job.set_training(
        blocked_training_algorithms=[],
        enable_onnx_compatible_models=False,
        enable_dnn_training=False,
    )
    job.set_featurization(mode="auto", blocked_transformers=[])
    job.set_limits(
        timeout_minutes=timeout_minutes,
        trial_timeout_minutes=trial_timeout_minutes,
        max_trials=max_trials,
        enable_early_termination=True,
    )
    return job