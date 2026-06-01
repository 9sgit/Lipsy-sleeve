"""
CNN-based seizure detection: model definition, dataset stub, training loop,
and real-time inference interface.

Designed to consume ``WindowData`` objects produced by ``pipeline.py``.

Each window is a tensor of shape ``(channels, time_steps)`` where
*channels* = n_emg + n_accel (default 1 + 3 = 4) and
*time_steps* = sample_rate * window_duration (default 250 * 6 = 1500).

Usage — inference (real-time):
    from model import SeizurePredictor
    predictor = SeizurePredictor("weights.pt")
    result = predictor.predict(window_data)
    # result: {"probability": 0.87, "prediction": 1}

Usage — training (offline, once data exists):
    from model import Trainer, ModelConfig
    trainer = Trainer(ModelConfig())
    trainer.fit(train_loader, val_loader, epochs=30)
    trainer.save("weights.pt")
"""

import os
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Hyperparameters for the CNN and training loop.

    Attributes:
        in_channels:    Number of input channels (EMG + accel axes).
        time_steps:     Number of time samples per window.
        conv_channels:  Output channels for each conv block.
        kernel_sizes:   Kernel size for each conv block (must match length
                        of conv_channels).
        pool_size:      Max-pool kernel applied after each conv block.
        fc_hidden:      Units in the fully-connected hidden layer.
        dropout:        Dropout probability before the output layer.
        lr:             Adam learning rate.
        weight_decay:   Adam weight decay (L2 regularisation).
        threshold:      Decision boundary for binary prediction.
    """

    in_channels: int = 4
    time_steps: int = 1500

    conv_channels: List[int] = field(default_factory=lambda: [32, 64, 128, 128])
    kernel_sizes: List[int] = field(default_factory=lambda: [7, 5, 3, 3])
    pool_size: int = 2

    fc_hidden: int = 64
    dropout: float = 0.3

    lr: float = 1e-3
    weight_decay: float = 1e-4
    threshold: float = 0.5


# ---------------------------------------------------------------------------
# Dataset Stub
# ---------------------------------------------------------------------------

class SeizureDataset(Dataset):
    """Placeholder dataset for windowed seizure detection data.

    Expected on-disk format (to be implemented once data is collected):

        data_dir/
            windows.npy   — float32 array, shape (N, channels, time_steps)
            labels.npy    — int64   array, shape (N,), values in {0, 1}

    Each row in ``windows.npy`` is one 6-second window with the first
    ``n_emg`` rows being filtered EMG channels and the remaining rows
    being filtered accelerometer axes, matching the layout produced by
    ``pipeline.WindowData``.

    Labels:
        0 — non-seizure
        1 — seizure

    Until real data files exist, ``__len__`` returns 0 and ``__getitem__``
    raises ``IndexError``.
    """

    def __init__(self, data_dir: str, config: Optional[ModelConfig] = None):
        """
        Args:
            data_dir: Path to directory containing windows.npy and labels.npy.
            config:   ModelConfig (used only for shape validation).
        """
        self._config = config or ModelConfig()
        self._windows: Optional[np.ndarray] = None
        self._labels: Optional[np.ndarray] = None
        self._load(data_dir)

    def _load(self, data_dir: str):
        """Attempt to load data arrays from *data_dir*."""
        windows_path = os.path.join(data_dir, "windows.npy")
        labels_path = os.path.join(data_dir, "labels.npy")

        if not (os.path.isfile(windows_path) and os.path.isfile(labels_path)):
            logger.warning(
                "Data files not found in %s. "
                "Dataset is empty — collect data before training.", data_dir
            )
            return

        self._windows = np.load(windows_path).astype(np.float32)
        self._labels = np.load(labels_path).astype(np.int64)

        if self._windows.shape[0] != self._labels.shape[0]:
            raise ValueError(
                f"Window count ({self._windows.shape[0]}) does not match "
                f"label count ({self._labels.shape[0]})"
            )

        logger.info(
            "Loaded %d windows from %s  (shape %s)",
            len(self._labels), data_dir, self._windows.shape
        )

    def __len__(self) -> int:
        if self._windows is None:
            return 0
        return self._windows.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._windows is None:
            raise IndexError("Dataset is empty — no data files loaded.")
        window = torch.from_numpy(self._windows[idx])       # (C, T)
        label = torch.tensor(self._labels[idx], dtype=torch.float32)  # scalar
        return window, label


# ---------------------------------------------------------------------------
# CNN Model
# ---------------------------------------------------------------------------

class _ConvBlock(nn.Module):
    """Conv1d → BatchNorm → ReLU → MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, pool_size: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(pool_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SeizureCNN(nn.Module):
    """1-D Convolutional Neural Network for binary seizure classification.

    Architecture
    ------------
    A stack of ``_ConvBlock`` layers (Conv1d → BN → ReLU → MaxPool) followed
    by global average pooling and a two-layer fully-connected head ending in
    a single sigmoid output.

    The number of blocks, channel widths, and kernel sizes are controlled by
    ``ModelConfig``.

    Default forward shapes (config defaults, batch size B):
        Input:  (B, 4, 1500)
        Block1: (B, 32, 750)
        Block2: (B, 64, 375)
        Block3: (B, 128, 187)
        Block4: (B, 128, 93)
        GAP:    (B, 128)
        FC:     (B, 64) → (B, 1)
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        cfg = config or ModelConfig()

        if len(cfg.conv_channels) != len(cfg.kernel_sizes):
            raise ValueError(
                "conv_channels and kernel_sizes must have the same length"
            )

        # Build convolutional backbone
        layers: List[nn.Module] = []
        in_ch = cfg.in_channels
        for out_ch, ks in zip(cfg.conv_channels, cfg.kernel_sizes):
            layers.append(_ConvBlock(in_ch, out_ch, ks, cfg.pool_size))
            in_ch = out_ch
        self.backbone = nn.Sequential(*layers)

        # Classification head
        self.head = nn.Sequential(
            nn.Linear(in_ch, cfg.fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.fc_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape ``(batch, channels, time_steps)``.

        Returns:
            Tensor of shape ``(batch, 1)`` with sigmoid probabilities.
        """
        x = self.backbone(x)
        x = x.mean(dim=-1)  # global average pooling over time
        x = self.head(x)
        return torch.sigmoid(x)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class Trainer:
    """Manages the training and validation loop for ``SeizureCNN``.

    Instantiate with a ``ModelConfig``, then call ``fit()`` with PyTorch
    ``DataLoader`` instances.  No training will execute until real data
    loaders are supplied.

    Example::

        cfg = ModelConfig(lr=5e-4)
        trainer = Trainer(cfg)

        train_ds = SeizureDataset("data/train", cfg)
        val_ds   = SeizureDataset("data/val",   cfg)

        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        val_loader   = DataLoader(val_ds,   batch_size=32)

        trainer.fit(train_loader, val_loader, epochs=30)
        trainer.save("weights.pt")
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SeizureCNN(self.config).to(self.device)
        self.criterion = nn.BCELoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [], "val_accuracy": [],
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 20,
    ):
        """Run the training loop.

        Args:
            train_loader: DataLoader yielding ``(window, label)`` batches.
            val_loader:   Optional validation DataLoader.
            epochs:       Number of training epochs.
        """
        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch(train_loader)
            self.history["train_loss"].append(train_loss)

            log_msg = f"Epoch {epoch:>3d}/{epochs}  train_loss={train_loss:.4f}"

            if val_loader is not None:
                val_loss, val_acc = self._validate_epoch(val_loader)
                self.history["val_loss"].append(val_loss)
                self.history["val_accuracy"].append(val_acc)
                log_msg += f"  val_loss={val_loss:.4f}  val_acc={val_acc:.3f}"

            logger.info(log_msg)
            print(log_msg)

    def _train_epoch(self, loader: DataLoader) -> float:
        """One pass over the training set. Returns mean loss."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for windows, labels in loader:
            windows = windows.to(self.device)
            labels = labels.to(self.device).unsqueeze(1)

            self.optimizer.zero_grad()
            outputs = self.model(windows)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def _validate_epoch(self, loader: DataLoader) -> Tuple[float, float]:
        """One pass over the validation set. Returns (loss, accuracy)."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for windows, labels in loader:
                windows = windows.to(self.device)
                labels = labels.to(self.device).unsqueeze(1)

                outputs = self.model(windows)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()
                preds = (outputs >= self.config.threshold).float()
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy

    def save(self, path: str):
        """Save model weights and config to *path*."""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "config": self.config,
        }, path)
        logger.info("Model saved to %s", path)

    def load(self, path: str):
        """Load model weights from *path* (must match current config)."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Model loaded from %s", path)


# ---------------------------------------------------------------------------
# Real-Time Inference
# ---------------------------------------------------------------------------

class SeizurePredictor:
    """Real-time inference interface for the seizure detection CNN.

    Accepts a ``pipeline.WindowData`` object (or a raw numpy array) and
    returns a classification dict.  Designed to be called once per window
    from the streaming ``SeizureDetectionPipeline``.

    Integration with ``pipeline.py``::

        from model import SeizurePredictor
        from pipeline import SeizureDetectionPipeline, PipelineConfig

        predictor = SeizurePredictor("weights.pt")

        def on_result(window, result):
            print(result)

        pipeline = SeizureDetectionPipeline(
            config=PipelineConfig(),
            on_result=on_result,
        )
        # In pipeline.py, replace the classify() stub body with:
        #   return predictor.predict(window_data)
    """

    def __init__(self, weights_path: Optional[str] = None, config: Optional[ModelConfig] = None):
        """
        Args:
            weights_path: Path to a saved checkpoint (``.pt`` file).
                          If ``None``, the model is initialised with random
                          weights (useful for integration testing).
            config:       ModelConfig override.  Ignored when loading from a
                          checkpoint that embeds its own config.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if weights_path is not None and os.path.isfile(weights_path):
            checkpoint = torch.load(weights_path, map_location=self.device, weights_only=False)
            self.config = checkpoint.get("config", config or ModelConfig())
            self.model = SeizureCNN(self.config).to(self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            logger.info("Predictor loaded weights from %s", weights_path)
        else:
            self.config = config or ModelConfig()
            self.model = SeizureCNN(self.config).to(self.device)
            if weights_path is not None:
                logger.warning(
                    "Weights file %s not found — using uninitialised model.",
                    weights_path,
                )

        self.model.eval()

    def predict(self, window_data) -> Dict[str, Any]:
        """Run inference on a single window.

        Args:
            window_data: Either a ``pipeline.WindowData`` instance or a numpy
                         array of shape ``(channels, time_steps)``.

        Returns:
            ``{"probability": float, "prediction": 0 or 1}``
        """
        tensor = self._to_tensor(window_data)

        with torch.no_grad():
            prob = self.model(tensor).item()

        return {
            "probability": round(prob, 4),
            "prediction": int(prob >= self.config.threshold),
        }

    def _to_tensor(self, window_data) -> torch.Tensor:
        """Convert a WindowData or numpy array to a batched model input.

        For a ``WindowData`` object the EMG and accelerometer arrays are
        stacked along the channel axis to form shape ``(channels, time_steps)``.
        """
        if hasattr(window_data, "emg") and hasattr(window_data, "accel"):
            combined = np.concatenate([window_data.emg, window_data.accel], axis=0)
        elif isinstance(window_data, np.ndarray):
            combined = window_data
        else:
            raise TypeError(
                f"Expected WindowData or np.ndarray, got {type(window_data)}"
            )

        tensor = torch.from_numpy(combined.astype(np.float32))
        return tensor.unsqueeze(0).to(self.device)  # add batch dim
