"""inspect_automl_results.py — Download and summarize top-N AutoML child runs.

Usage (from repo root):
    python -m src.automl_jobs.inspect_automl_results

The script:
1. Resolves the repo root and output directory from AMLJobConfig — no hardcoding.
2. Lists all scoreable child runs under the parent job, sorted by primary metric.
3. Downloads the top-N runs into AML_outputs/model_<rank>/ (e.g. model_1 = best).
4. For each downloaded run, prints a structured summary:
   - Ensemble composition and weights
   - Pipeline graph
   - Engineered feature names (first 20)
   - Featurization summary (first 5 columns)
   - Global feature importances (top 20)
"""

from __future__ import annotations

import ast
import json
import math
import os
import sys
from pathlib import Path

from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential


# ---------------------------------------------------------------------------
# 1. User inputs — fill these in before running
# ---------------------------------------------------------------------------

# The name of the completed AutoML parent job (printed when you submitted the
# job, also visible in Azure ML Studio under Jobs e.g. "ashy_stick_v79w1szpyt")
PARENT_JOB_NAME: str = "ashy_stick_v79w1szpyt"

# Number of top-ranked child runs to download and summarize
TOP_N: int = 1


# ---------------------------------------------------------------------------
# 2. Resolve repo root dynamically — works regardless of working directory
# ---------------------------------------------------------------------------
def find_repo_root(start: Path) -> Path:
    """Walk up from `start` until a repo marker file is found."""
    markers = {".git", "pyproject.toml", "setup.py", "setup.cfg"}
    current = start.resolve()
    while current != current.parent:
        if any((current / m).exists() for m in markers):
            return current
        current = current.parent
    raise FileNotFoundError(
        "Could not find repo root. Make sure a marker file "
        "(.git, pyproject.toml, etc.) exists in the repo."
    )


repo_root = find_repo_root(Path(__file__))
sys.path.insert(0, str(repo_root))
os.chdir(repo_root)

from src.automl_jobs.config import AMLJobConfig  # noqa: E402 — must come after sys.path update


# ---------------------------------------------------------------------------
# 3. Derived configuration — no edits needed below this line
# ---------------------------------------------------------------------------

# Names of non-trial infrastructure child runs to exclude from ranking
EXCLUDED_SUFFIXES = {"setup", "featurize", "worker_0"}

config = AMLJobConfig()
AML_OUTPUTS: Path = config.aml_outputs_dir


# ---------------------------------------------------------------------------
# 4. Helpers
# ---------------------------------------------------------------------------
def make_ml_client() -> MLClient:
    """Create an authenticated MLClient from the workspace config file."""
    return MLClient.from_config(credential=DefaultAzureCredential())


def is_scoreable(run, parent_job_name: str) -> bool:
    """Return True if the child run has a valid numeric score and is a trial run."""
    # Exclude known infrastructure runs by suffix
    if any(run.name.endswith(f"_{s}") for s in EXCLUDED_SUFFIXES):
        return False
    # Must have a score property that parses to a real number
    score = run.properties.get("score")
    if not score:
        return False
    try:
        return not math.isnan(float(score))
    except (TypeError, ValueError):
        return False


def get_top_runs(ml_client: MLClient, parent_job_name: str, top_n: int) -> list:
    """Fetch, filter, and rank child runs by score descending."""
    print(f"Fetching child runs for parent job: {parent_job_name}")
    children = list(ml_client.jobs.list(parent_job_name=parent_job_name))
    print(f"  Total child runs found: {len(children)}")

    scored = [c for c in children if is_scoreable(c, parent_job_name)]
    scored.sort(key=lambda c: float(c.properties.get("score", 0)), reverse=True)

    print(f"  Scoreable runs: {len(scored)}")
    print(f"\nTop {top_n} runs:")
    for rank, c in enumerate(scored[:top_n], start=1):
        algo  = c.properties.get("run_algorithm", "unknown")
        score = float(c.properties["score"])
        print(f"  #{rank}  {c.name:<40}  algo: {algo:<25}  score: {score:.6f}")

    return scored[:top_n]


def download_run(ml_client: MLClient, run_name: str, dest: Path) -> None:
    """Download all artifacts for a single child run into `dest`."""
    dest.mkdir(parents=True, exist_ok=True)
    print(f"\n  Downloading {run_name} → {dest}")
    ml_client.jobs.download(name=run_name, download_path=str(dest), all=True)
    print(f"  ✅ Download complete")


def print_run_summary(run, dest: Path) -> None:
    """Print a structured summary of a downloaded run's outputs."""
    base     = dest / "artifacts" / "outputs"
    exp_base = dest / "artifacts" / "explanation"

    # --- Ensemble composition (VotingEnsemble) or single model info ---
    print("\n  === ENSEMBLE COMPOSITION ===")
    props = run.properties
    try:
        algorithms = ast.literal_eval(props["ensembled_algorithms"])
        weights    = ast.literal_eval(props["ensemble_weights"])
        run_ids    = ast.literal_eval(props["ensembled_run_ids"])
        for algo, w, rid in zip(algorithms, weights, run_ids):
            print(f"    {rid}: {algo:<25} weight: {w:.3f}")
    except KeyError:
        # Single-model run — not an ensemble
        print(f"    Algorithm:    {props.get('run_algorithm', 'N/A')}")
        print(f"    Preprocessor: {props.get('run_preprocessor', 'N/A')}")

    # --- Pipeline graph: shows data types, transformations, and model node ---
    pipeline_path = base / "pipeline_graph.json"
    if pipeline_path.exists():
        print("\n  === PIPELINE GRAPH ===")
        with open(pipeline_path) as f:
            graph = json.load(f)
        print(json.dumps(graph, indent=2))

    # --- Engineered feature names produced by AutoML featurization ---
    feat_names_path = base / "engineered_feature_names.json"
    if feat_names_path.exists():
        print("\n  === ENGINEERED FEATURES (first 20) ===")
        with open(feat_names_path) as f:
            features = json.load(f)
        print(f"  Total engineered features: {len(features)}")
        for feat in features[:20]:
            print(f"    {feat}")

    # --- Featurization summary: per-column type detection and transformations ---
    feat_summary_path = base / "featurization_summary.json"
    if feat_summary_path.exists():
        print("\n  === FEATURIZATION SUMMARY (first 5 columns) ===")
        with open(feat_summary_path) as f:
            feat_summary = json.load(f)
        for col in feat_summary[:5]:
            print(f"    Column: {col.get('RawFeatureName')}")
            print(f"      Type: {col.get('TypeDetected')}")
            print(f"      Transformations: {col.get('Transformations')}")

    # --- Global feature importances from the model explanation ---
    if exp_base.exists():
        exp_folders = [d for d in exp_base.iterdir() if d.is_dir()]
        if exp_folders:
            exp_dir     = exp_folders[0]
            names_path  = exp_dir / "global_names"  / "0.interpret.json"
            values_path = exp_dir / "global_values" / "0.interpret.json"
            if names_path.exists() and values_path.exists():
                print("\n  === GLOBAL FEATURE IMPORTANCES (top 20) ===")
                with open(names_path)  as f: names  = json.load(f)
                with open(values_path) as f: values = json.load(f)
                pairs = sorted(zip(names, values), key=lambda x: x[1], reverse=True)
                for name, val in pairs[:20]:
                    print(f"    {name:<45} {val:.6f}")


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main() -> None:
    ml_client = make_ml_client()

    # Fetch and rank the top-N scoreable child runs
    top_runs = get_top_runs(ml_client, PARENT_JOB_NAME, TOP_N)

    # Download each run into its own ranked subfolder and print its summary
    for rank, run in enumerate(top_runs, start=1):
        dest = AML_OUTPUTS / f"model_{rank}"
        print(f"\n{'='*60}")
        print(f"  Model #{rank}  |  {run.name}  |  score: {float(run.properties['score']):.6f}")
        print(f"{'='*60}")
        download_run(ml_client, run.name, dest)
        print_run_summary(run, dest)

    print(f"\n✅ All {TOP_N} models downloaded to: {AML_OUTPUTS}")


if __name__ == "__main__":
    main()