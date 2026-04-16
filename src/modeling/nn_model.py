"""Residual MLP classifier for tabular delivery-failure prediction.

Implements a sklearn-compatible wrapper (``TabularNNClassifier``) around a
pre-activation Residual MLP (He v2 / ResNet-for-tabular style).  The wrapper
satisfies the ``ModelSpec`` interface used by ``model_pipeline.py`` and
``model_cache.py`` without requiring any changes to those files:

- ``fit(X, y)``             — accepts DataFrame/ndarray
- ``predict_proba(X)``      — returns ``np.ndarray[N, 2]``
- ``get_params()``          — returns JSON-serializable dict
- ``set_params(**params)``  — sklearn convention
- ``__getstate__``          — serialises PyTorch state_dict via io.BytesIO
- ``__setstate__``          — rebuilds model and loads state_dict
"""

from __future__ import annotations

import io
import time
import warnings
from typing import Literal

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch is required for TabularNNClassifier. "
        "Install it with:\n"
        "  .venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cpu"
    ) from exc

from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Neural network architecture
# ---------------------------------------------------------------------------


class _ResidualBlock(nn.Module):
    """Pre-activation residual block: BN → GELU → Dropout → Linear × 2 + skip."""

    def __init__(self, hidden_dim: int, dropout_rate: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _ResidualMLP(nn.Module):
    """Residual MLP for binary tabular classification.

    Architecture:
        InputBN → Linear(n_features → hidden_dim) →
        ResidualBlock × n_blocks →
        GELU → Dropout → Linear(hidden_dim → 1)
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int,
        n_blocks: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()
        self.input_bn = nn.BatchNorm1d(n_features)
        self.input_proj = nn.Linear(n_features, hidden_dim)
        self.blocks = nn.ModuleList(
            [_ResidualBlock(hidden_dim, dropout_rate) for _ in range(n_blocks)]
        )
        self.head = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_bn(x)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)  # [B, 1]


# ---------------------------------------------------------------------------
# sklearn-compatible wrapper
# ---------------------------------------------------------------------------


class TabularNNClassifier:
    """sklearn-compatible Residual MLP classifier for tabular binary classification.

    Designed to slot into the existing ModelSpec pipeline without modifying
    ``model_pipeline.py`` or ``model_cache.py``.

    Parameters
    ----------
    hidden_dim : int
        Width of all hidden layers.
    n_blocks : int
        Number of residual blocks (effective linear-layer depth = 2 * n_blocks + 2).
    dropout_rate : float
        Dropout probability applied inside each residual block and the head.
    lr : float
        Peak learning rate for AdamW + OneCycleLR scheduler.
    weight_decay : float
        L2 regularisation coefficient for AdamW.
    batch_size : int
        Mini-batch size for training and inference.
    max_epochs : int
        Maximum training epochs (early stopping typically fires much sooner).
    patience : int
        Early-stopping patience measured in epochs (monitors validation PR-AUC).
    val_fraction : float
        Fraction of training data held out (chronologically) for early stopping.
    pos_weight_mode : {"sqrt", "linear", "none"}
        Positive-class weight for ``BCEWithLogitsLoss``:
        - "sqrt"   → ``sqrt(n_neg / n_pos)``  (mild imbalance correction)
        - "linear" → ``n_neg / n_pos``         (full correction)
        - "none"   → 1.0                        (no correction)
    random_state : int | None
        Seed for reproducibility (PyTorch, NumPy).
    device : {"auto", "cpu", "cuda"}
        Compute device.  "auto" selects CUDA if available, else CPU.
    verbose : bool
        If True, print per-epoch training progress.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        n_blocks: int = 4,
        dropout_rate: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        max_epochs: int = 200,
        patience: int = 20,
        val_fraction: float = 0.15,
        pos_weight_mode: Literal["sqrt", "linear", "none"] = "sqrt",
        random_state: int | None = 42,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        verbose: bool = False,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dropout_rate = dropout_rate
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.pos_weight_mode = pos_weight_mode
        self.random_state = random_state
        self.device = device
        self.verbose = verbose

        # Set after fit
        self.model_: _ResidualMLP | None = None
        self.scaler_: StandardScaler | None = None
        self.feature_names_in_: list[str] | None = None
        self.n_features_in_: int | None = None
        self.classes_: np.ndarray = np.array([0, 1])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _set_seeds(self) -> None:
        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            np.random.seed(self.random_state)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.random_state)

    def _to_numpy(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Convert input to float32 numpy array, enforcing column order when possible."""
        if isinstance(X, pd.DataFrame):
            if self.feature_names_in_ is not None:
                missing = set(self.feature_names_in_) - set(X.columns)
                if missing:
                    raise ValueError(f"Missing columns in X: {missing}")
                X = X[self.feature_names_in_]
            return X.to_numpy(dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def _compute_pos_weight(self, y: np.ndarray) -> torch.Tensor:
        n_pos = y.sum()
        n_neg = len(y) - n_pos
        if n_pos == 0:
            return torch.tensor(1.0)
        ratio = n_neg / n_pos
        if self.pos_weight_mode == "sqrt":
            w = float(np.sqrt(ratio))
        elif self.pos_weight_mode == "linear":
            w = float(ratio)
        else:
            w = 1.0
        return torch.tensor(w, dtype=torch.float32)

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y,
        *,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val=None,
    ) -> "TabularNNClassifier":
        """Fit the Residual MLP on training data.

        When ``X_val`` and ``y_val`` are supplied (e.g. by the pipeline), they
        are used directly for early stopping and the internal chronological
        split is skipped.  Otherwise the function chronologically splits off
        ``val_fraction`` of ``X`` for early stopping.  Monitors validation
        PR-AUC and restores best weights before returning.
        """
        self._set_seeds()
        device = self._resolve_device()

        # Store feature metadata
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
        X_arr = self._to_numpy(X)
        y_arr = np.asarray(y, dtype=np.float32)

        self.n_features_in_ = X_arr.shape[1]

        # Prefer caller-supplied val data when available — the pipeline already
        # holds out a clean chronological X_val for threshold selection, and
        # PR-AUC is threshold-agnostic so using it for early stopping is safe.
        if X_val is not None and y_val is not None:
            X_train, y_train = X_arr, y_arr
            X_val_arr = self._to_numpy(X_val)
            y_val_arr = np.asarray(y_val, dtype=np.float32)
        else:
            n_val = max(1, int(len(X_arr) * self.val_fraction))
            n_train = len(X_arr) - n_val
            X_train, X_val_arr = X_arr[:n_train], X_arr[n_train:]
            y_train, y_val_arr = y_arr[:n_train], y_arr[n_train:]

        # Fit StandardScaler on training portion only
        self.scaler_ = StandardScaler()
        X_train_s = self.scaler_.fit_transform(X_train)
        X_val_s = self.scaler_.transform(X_val_arr)

        # Replace NaNs with 0 after scaling (mean-imputation equivalent post-scale)
        X_train_s = np.nan_to_num(X_train_s, nan=0.0)
        X_val_s = np.nan_to_num(X_val_s, nan=0.0)

        # Build model
        self.model_ = _ResidualMLP(
            n_features=int(self.n_features_in_),
            hidden_dim=self.hidden_dim,
            n_blocks=self.n_blocks,
            dropout_rate=self.dropout_rate,
        ).to(device)

        pos_weight = self._compute_pos_weight(y_train).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # DataLoaders
        train_ds = TensorDataset(
            torch.from_numpy(X_train_s),
            torch.from_numpy(y_train).unsqueeze(1),
        )
        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True,
            drop_last=len(train_ds) > self.batch_size,
        )

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.lr,
            epochs=self.max_epochs,
            steps_per_epoch=max(1, len(train_loader)),
            pct_start=0.3,
            anneal_strategy="cos",
        )

        # Validation tensors (kept on device for speed)
        X_val_t = torch.from_numpy(X_val_s).to(device)
        y_val_np = y_val_arr  # kept as numpy for sklearn PR-AUC

        best_prauc = -1.0
        best_state: bytes | None = None
        no_improve = 0

        n_train_rows = len(X_train_s)
        n_val_rows = len(X_val_s)
        n_steps = len(train_loader)
        print(
            f"  [NeuralNet] training on {n_train_rows:,} rows | "
            f"val {n_val_rows:,} rows | "
            f"{n_steps} steps/epoch | "
            f"max {self.max_epochs} epochs (patience={self.patience})"
        )
        fit_start = time.time()

        for epoch in range(self.max_epochs):
            epoch_start = time.time()
            self.model_.train()
            epoch_loss = 0.0
            for Xb, yb in train_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = self.model_(Xb)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                epoch_loss += loss.item()

            # Validation PR-AUC
            self.model_.eval()
            with torch.no_grad():
                val_logits = self.model_(X_val_t).squeeze(1).cpu().numpy()
            val_proba = 1.0 / (1.0 + np.exp(-val_logits))  # sigmoid

            # Guard: skip if val set has only one class
            if len(np.unique(y_val_np)) < 2:
                val_prauc = 0.0
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    val_prauc = average_precision_score(y_val_np, val_proba)

            improved = val_prauc > best_prauc
            if improved:
                best_prauc = val_prauc
                buf = io.BytesIO()
                torch.save(self.model_.state_dict(), buf)
                best_state = buf.getvalue()
                no_improve = 0
            else:
                no_improve += 1

            epoch_secs = time.time() - epoch_start
            elapsed_secs = time.time() - fit_start
            avg_loss = epoch_loss / max(1, n_steps)
            marker = " *" if improved else f"  (no improve {no_improve}/{self.patience})"
            print(
                f"  epoch {epoch + 1:>3}/{self.max_epochs} | "
                f"loss={avg_loss:.4f} | val_prauc={val_prauc:.4f} | "
                f"best={best_prauc:.4f} | "
                f"{epoch_secs:.1f}s/epoch | elapsed={elapsed_secs/60:.1f}min"
                f"{marker}",
                flush=True,
            )

            if self.verbose:
                pass  # verbose=True already covered by the print above

            if no_improve >= self.patience:
                print(
                    f"  [NeuralNet] early stopping at epoch {epoch + 1} | "
                    f"best val_prauc={best_prauc:.4f} | "
                    f"total={elapsed_secs/60:.1f}min"
                )
                break

        # Restore best weights
        if best_state is not None:
            buf = io.BytesIO(best_state)
            self.model_.load_state_dict(torch.load(buf, map_location=device, weights_only=True))

        self.model_.eval()
        return self

    # ------------------------------------------------------------------
    # predict_proba / predict
    # ------------------------------------------------------------------

    def predict_proba(
        self, X: pd.DataFrame | np.ndarray
    ) -> np.ndarray:
        """Return class probabilities as ``np.ndarray[N, 2]``.

        Column 0 = P(negative), Column 1 = P(positive).
        ``[:, 1]`` is the positive-class score consumed by the pipeline.
        """
        if self.model_ is None or self.scaler_ is None:
            raise RuntimeError("Call fit() before predict_proba().")

        device = self._resolve_device()
        X_arr = self._to_numpy(X)
        X_s = self.scaler_.transform(X_arr)
        X_s = np.nan_to_num(X_s, nan=0.0).astype(np.float32)

        self.model_.eval()
        all_proba: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_s), self.batch_size):
                batch = torch.from_numpy(X_s[start : start + self.batch_size]).to(device)
                logits = self.model_(batch).squeeze(1).cpu().numpy()
                all_proba.append(1.0 / (1.0 + np.exp(-logits)))

        pos_proba = np.concatenate(all_proba)
        return np.column_stack([1.0 - pos_proba, pos_proba])

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions at the given probability threshold."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    # ------------------------------------------------------------------
    # sklearn API: get_params / set_params
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> dict:  # noqa: ARG002
        """Return all constructor parameters as a JSON-serialisable dict."""
        return {
            "hidden_dim": self.hidden_dim,
            "n_blocks": self.n_blocks,
            "dropout_rate": self.dropout_rate,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "val_fraction": self.val_fraction,
            "pos_weight_mode": self.pos_weight_mode,
            "random_state": self.random_state,
            "device": self.device,
            "verbose": self.verbose,
        }

    def set_params(self, **params) -> "TabularNNClassifier":
        """Update parameters in-place and return self (sklearn convention)."""
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter '{key}' for TabularNNClassifier.")
            setattr(self, key, value)
        return self

    # ------------------------------------------------------------------
    # Pickle safety (PyTorch state_dict via io.BytesIO)
    # ------------------------------------------------------------------

    def __getstate__(self) -> dict:
        state = {k: v for k, v in self.__dict__.items() if k != "model_"}
        if self.model_ is not None:
            buf = io.BytesIO()
            torch.save(self.model_.state_dict(), buf)
            state["_model_state_bytes"] = buf.getvalue()
            state["_model_hparams"] = {
                "n_features": self.n_features_in_,
                "hidden_dim": self.hidden_dim,
                "n_blocks": self.n_blocks,
                "dropout_rate": self.dropout_rate,
            }
        else:
            state["_model_state_bytes"] = None
            state["_model_hparams"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        model_bytes = state.pop("_model_state_bytes", None)
        model_hparams = state.pop("_model_hparams", None)
        self.__dict__.update(state)
        self.model_ = None
        if model_bytes is not None and model_hparams is not None:
            device = self._resolve_device()
            self.model_ = _ResidualMLP(**model_hparams).to(device)
            buf = io.BytesIO(model_bytes)
            self.model_.load_state_dict(
                torch.load(buf, map_location=device, weights_only=True)
            )
            self.model_.eval()

    def __repr__(self) -> str:
        p = self.get_params()
        args = ", ".join(f"{k}={v!r}" for k, v in p.items())
        return f"TabularNNClassifier({args})"
