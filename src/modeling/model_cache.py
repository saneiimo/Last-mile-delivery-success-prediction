"""Fingerprint-based model caching: save/load fitted model artifacts to skip retraining."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier


def build_cache_signature(
    *,
    model: object,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    features: list[str],
    label_col: str,
    uses_filled: bool,
) -> str:
    """Build a deterministic cache key from model params + training inputs.

    The key is a SHA-256 hex digest derived from the model name, its
    hyperparameters, the feature list, and hashed training data contents.
    Any change to the data, schema, or model config produces a different key.
    """
    model_params = model.get_params() if hasattr(model, "get_params") else {}
    x_hash = pd.util.hash_pandas_object(X_train, index=True).to_numpy(dtype="uint64")
    y_hash = pd.util.hash_pandas_object(y_train, index=True).to_numpy(dtype="uint64")

    x_digest = hashlib.sha256(x_hash.tobytes()).hexdigest()
    y_digest = hashlib.sha256(y_hash.tobytes()).hexdigest()

    payload = {
        "model_name": model_name,
        "model_params": model_params,
        "uses_filled": uses_filled,
        "features": features,
        "label_col": label_col,
        "x_train_digest": x_digest,
        "y_train_digest": y_digest,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_cached_model(
    *,
    model: object,
    model_name: str,
    cache_root: Path,
    signature: str,
) -> object | None:
    """Load a cached model artifact if present; otherwise return ``None``."""
    path = _artifact_path(
        model=model,
        model_name=model_name,
        cache_root=cache_root,
        signature=signature,
    )
    if not path.exists():
        return None

    if isinstance(model, CatBoostClassifier):
        loaded = CatBoostClassifier()
        loaded.load_model(str(path))
        return loaded

    with path.open("rb") as f:
        return pickle.load(f)


def load_cached_model_by_name(
    *,
    model: object,
    model_name: str,
    cache_root: Path,
) -> object | None:
    """Load a cached model artifact by ``<model_name>_<signature>`` filename.

    This is a relaxed lookup mode for cross-environment reuse where the current
    computed signature may differ from the artifact's signature. If multiple
    artifacts match the same model name, the most recently modified one is used.
    """
    safe_name = _sanitize_model_name(model_name)
    ext = ".cbm" if isinstance(model, CatBoostClassifier) else ".pkl"
    candidates = sorted(
        cache_root.glob(f"{safe_name}_*{ext}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return None

    chosen = candidates[0]
    if isinstance(model, CatBoostClassifier):
        loaded = CatBoostClassifier()
        loaded.load_model(str(chosen))
        return loaded

    with chosen.open("rb") as f:
        return pickle.load(f)


def save_cached_model(
    *,
    model: object,
    model_name: str,
    cache_root: Path,
    signature: str,
) -> None:
    """Persist a fitted model artifact to disk."""
    path = _artifact_path(
        model=model,
        model_name=model_name,
        cache_root=cache_root,
        signature=signature,
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(model, CatBoostClassifier):
        model.save_model(str(path))
        return

    with path.open("wb") as f:
        pickle.dump(model, f)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _sanitize_model_name(name: str) -> str:
    """Return a filesystem-safe model name token."""
    return "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in name)


def _artifact_path(
    *,
    model: object,
    model_name: str,
    cache_root: Path,
    signature: str,
) -> Path:
    """Return the model artifact path for the given model/signature."""
    safe_name = _sanitize_model_name(model_name)
    ext = ".cbm" if isinstance(model, CatBoostClassifier) else ".pkl"
    return cache_root / f"{safe_name}_{signature}{ext}"
