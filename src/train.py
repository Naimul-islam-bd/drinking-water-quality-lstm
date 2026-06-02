"""Training loop with early stopping, best-model checkpointing and loss logging."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import config
from src.lstm_model import WaterQualityLSTM


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    """Seed Python, NumPy and PyTorch so a run is reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    batch_size: int = None,
) -> tuple[DataLoader, DataLoader]:
    """Wrap windowed arrays in PyTorch loaders.

    Training batches are shuffled. That is safe here: the chronological split is
    already done, so shuffling only reorders *windows within the training set*,
    not the timeline itself.
    """
    batch_size = batch_size or config.LSTMConfig().batch_size

    def _loader(X, y, shuffle):
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    return _loader(X_train, y_train, True), _loader(X_val, y_val, False)


@dataclass
class TrainHistory:
    """Per-epoch losses plus a pointer to the best epoch."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = -1
    best_val_loss: float = float("inf")

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "epoch": range(1, len(self.train_loss) + 1),
                "train_loss": self.train_loss,
                "val_loss": self.val_loss,
            }
        )


def _run_epoch(model, loader, criterion, device, optimizer=None) -> float:
    """One pass over ``loader``. Trains when an optimizer is given, else evals."""
    is_train = optimizer is not None
    model.train(is_train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(is_train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            loss = criterion(preds, yb)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(xb)
            n += len(xb)
    return total / max(n, 1)


def train_model(
    model: WaterQualityLSTM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: config.LSTMConfig = None,
    device: torch.device = None,
    save_path: Path = None,
    log_path: Path = None,
    verbose: bool = True,
) -> TrainHistory:
    """Train with early stopping on validation loss; checkpoint the best weights.

    Parameters
    ----------
    model : WaterQualityLSTM
    train_loader, val_loader : DataLoader
    cfg : LSTMConfig, optional
    device : torch.device, optional
    save_path : pathlib.Path, optional
        Where to write the best ``state_dict``. Defaults to
        ``models/best_lstm.pt``.
    log_path : pathlib.Path, optional
        Where to write the per-epoch loss CSV. Defaults to
        ``results/training_log.csv``.

    Returns
    -------
    TrainHistory
    """
    cfg = cfg or config.LSTMConfig()
    device = device or get_device()
    save_path = Path(save_path or (config.MODELS_DIR / "best_lstm.pt"))
    log_path = Path(log_path or (config.RESULTS_DIR / "training_log.csv"))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    model.to(device)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    history = TrainHistory()
    epochs_without_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        tr = _run_epoch(model, train_loader, criterion, device, optimizer)
        va = _run_epoch(model, val_loader, criterion, device)
        history.train_loss.append(tr)
        history.val_loss.append(va)

        if va < history.best_val_loss:
            history.best_val_loss = va
            history.best_epoch = epoch
            epochs_without_improve = 0
            torch.save(model.state_dict(), save_path)
        else:
            epochs_without_improve += 1

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"epoch {epoch:3d} | train {tr:.4f} | val {va:.4f}")

        if epochs_without_improve >= cfg.early_stopping_patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} "
                      f"(best epoch {history.best_epoch}).")
            break

    history.to_frame().to_csv(log_path, index=False)

    # Leave the model holding its best weights, not its last ones.
    if save_path.exists():
        model.load_state_dict(torch.load(save_path, map_location=device))

    return history


@torch.no_grad()
def predict(model: WaterQualityLSTM, X: np.ndarray,
            device: torch.device = None) -> np.ndarray:
    """Run the model over ``X`` and return predictions as a NumPy array."""
    device = device or get_device()
    model.to(device).eval()
    xb = torch.from_numpy(X).to(device)
    return model(xb).cpu().numpy()
