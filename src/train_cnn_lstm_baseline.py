"""
CNN-LSTM baseline for RadioML 2016.10a.
Uses the prepared RadioML train/validation split. Test split is not loaded.
"""

from __future__ import annotations
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
DATA_FILE = Path("dataset/radioml_2016_prepared.npz")
MODEL_DIR = Path("models/radioml_2016_baselines")
RESULT_DIR = Path("results/radioml_2016_baselines")
BATCH_SIZE = 64
MAX_EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 12
NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_array(data, names):
    for name in names:
        if name in data.files:
            return data[name]
    raise KeyError(f"Missing {names}; available keys: {list(data.files)}")


class CNNLSTMBaseline(nn.Module):
    """Convolutional feature extractor followed by bidirectional LSTM."""
    def __init__(self, num_classes: int = 11, hidden_size: int = 96, dropout: float = 0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 96, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(96), nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(96, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128), nn.GELU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(
            input_size=128, hidden_size=hidden_size, num_layers=1,
            batch_first=True, bidirectional=True
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, num_classes),
        )

    def forward(self, x):
        features = self.cnn(x)
        sequence = features.transpose(1, 2)
        outputs, _ = self.lstm(sequence)
        return self.classifier(outputs.mean(dim=1))


def make_loader(X, y, indices, shuffle, generator=None):
    ds = TensorDataset(torch.from_numpy(X[indices]), torch.from_numpy(y[indices]))
    return DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS,
        pin_memory=USE_AMP, generator=generator, drop_last=False,
    )


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        yb = yb.to(DEVICE, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits = model(xb)
                loss = criterion(logits, yb)
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
        n = yb.size(0)
        loss_sum += loss.item() * n
        correct += (logits.argmax(1) == yb).sum().item()
        count += n
    return loss_sum / max(count, 1), correct / max(count, 1)


def main():
    seed_everything(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE.resolve())

    data = np.load(DATA_FILE, allow_pickle=False)
    X = load_array(data, ["X"]).astype(np.float32, copy=False)
    y = load_array(data, ["y"]).astype(np.int64, copy=False).reshape(-1)
    train_idx = load_array(data, ["train_indices", "train_idx"]).astype(np.int64)
    val_idx = load_array(data, ["val_indices", "val_idx"]).astype(np.int64)
    class_names = [str(v) for v in load_array(data, ["class_names"]).tolist()]

    if X.ndim != 3 or X.shape[1:] != (2, 128):
        raise ValueError(f"Expected X shape [N,2,128], got {X.shape}")
    if len(X) != len(y) or len(class_names) != 11:
        raise ValueError("Dataset dimensions or class metadata are inconsistent.")
    if len(np.unique(np.concatenate([train_idx, val_idx]))) != len(train_idx) + len(val_idx):
        raise ValueError("Train and validation indices overlap.")
    if not np.isfinite(X).all():
        raise ValueError("Input data contains NaN or infinite values.")

    print("=" * 72)
    print("CNN-LSTM BASELINE - RadioML 2016.10a")
    print("=" * 72)
    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("Train samples:", len(train_idx))
    print("Validation samples:", len(val_idx))
    print("Classes:", class_names)
    print("Test split will not be used.")

    generator = torch.Generator().manual_seed(SEED)
    train_loader = make_loader(X, y, train_idx, True, generator)
    val_loader = make_loader(X, y, val_idx, False)
    model = CNNLSTMBaseline(num_classes=len(class_names)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    checkpoint_path = MODEL_DIR / "cnn_lstm_baseline_radioml2016_best.pth"
    history_path = RESULT_DIR / "cnn_lstm_baseline_radioml2016_history.csv"

    best_acc, best_loss, best_epoch = -1.0, float("inf"), 0
    no_improve, history = 0, []
    start = time.time()
    print("\nTraining started...")
    for epoch in range(1, MAX_EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, scaler)
        va_loss, va_acc = run_epoch(model, val_loader, criterion)
        scheduler.step(va_loss)
        lr = optimizer.param_groups[0]["lr"]
        history.append([epoch, tr_loss, tr_acc, va_loss, va_acc, lr])
        print(
            f"Epoch [{epoch:03d}/{MAX_EPOCHS}] | "
            f"Train Loss {tr_loss:.4f} Acc {tr_acc*100:.2f}% | "
            f"Val Loss {va_loss:.4f} Acc {va_acc*100:.2f}% | LR {lr:.2e}"
        )
        improved = va_acc > best_acc or (
            np.isclose(va_acc, best_acc) and va_loss < best_loss
        )
        if improved:
            best_acc, best_loss, best_epoch = va_acc, va_loss, epoch
            no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(), "epoch": best_epoch,
                "best_val_accuracy": best_acc, "best_val_loss": best_loss,
                "num_classes": len(class_names), "class_names": class_names,
                "seed": SEED, "architecture": "CNN-LSTM-BiLSTM",
                "trainable_parameters": n_params,
            }, checkpoint_path)
            print("  Best CNN-LSTM checkpoint saved.")
        else:
            no_improve += 1
        if no_improve >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "learning_rate"])
        writer.writerows(history)
    elapsed = (time.time() - start) / 60.0
    print("\n" + "=" * 72)
    print("CNN-LSTM TRAINING COMPLETED")
    print("=" * 72)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_acc*100:.2f}%")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Trainable parameters: {n_params:,}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"History: {history_path}")
    print(f"Elapsed time: {elapsed:.2f} minutes")
    print("Test split was not evaluated.")


if __name__ == "__main__":
    main()
