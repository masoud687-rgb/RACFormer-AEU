"""
CNN baseline for RadioML 2016.10a.

Uses the same prepared RadioML split as RACFormer. The test split is not
loaded or evaluated in this training script.

Baseline objective: modulation classification (CrossEntropy only).
RACFormer additionally has an auxiliary SNR-estimation task; this difference
must be disclosed when interpreting the comparison.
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
    raise KeyError(f"Missing keys {names}; available: {list(data.files)}")


class CNNBaseline(nn.Module):
    """Compact 1D CNN. Input: [batch, 2, 128]; output: class logits."""

    def __init__(self, num_classes: int = 11, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def make_loader(X, y, indices, shuffle, generator=None):
    ds = TensorDataset(torch.from_numpy(X[indices]), torch.from_numpy(y[indices]))
    return DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS,
        pin_memory=USE_AMP, generator=generator, drop_last=False
    )


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    count = 0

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
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

        n = yb.size(0)
        loss_sum += loss.item() * n
        correct += (logits.argmax(dim=1) == yb).sum().item()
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
    class_names_arr = load_array(data, ["class_names"])
    class_names = [str(v) for v in class_names_arr.tolist()]

    if X.ndim != 3 or X.shape[1:] != (2, 128):
        raise ValueError(f"Expected X shape [N,2,128], got {X.shape}")
    if len(X) != len(y):
        raise ValueError("X and y lengths do not match.")
    if len(class_names) != 11:
        raise ValueError(f"Expected 11 classes, got {len(class_names)}")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinite values.")
    if len(np.unique(np.concatenate([train_idx, val_idx]))) != len(train_idx) + len(val_idx):
        raise ValueError("Train and validation indices overlap.")

    print("=" * 72)
    print("CNN BASELINE - RadioML 2016.10a")
    print("=" * 72)
    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("Train samples:", len(train_idx))
    print("Validation samples:", len(val_idx))
    print("Classes:", class_names)
    print("Test split will not be used.")

    generator = torch.Generator()
    generator.manual_seed(SEED)
    train_loader = make_loader(X, y, train_idx, True, generator)
    val_loader = make_loader(X, y, val_idx, False)

    model = CNNBaseline(num_classes=len(class_names)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    checkpoint_path = MODEL_DIR / "cnn_baseline_radioml2016_best.pth"
    history_path = RESULT_DIR / "cnn_baseline_radioml2016_history.csv"
    best_acc, best_loss, best_epoch, no_improve = -1.0, float("inf"), 0, 0
    history = []
    start = time.time()

    print("\nTraining started...")
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, scaler
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        history.append([epoch, train_loss, train_acc, val_loss, val_acc, lr])

        print(
            f"Epoch [{epoch:03d}/{MAX_EPOCHS}] | "
            f"Train Loss {train_loss:.4f} Acc {train_acc*100:.2f}% | "
            f"Val Loss {val_loss:.4f} Acc {val_acc*100:.2f}% | LR {lr:.2e}"
        )
        improved = (
            val_acc > best_acc
            or (np.isclose(val_acc, best_acc) and val_loss < best_loss)
        )
        if improved:
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
            no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": best_epoch,
                "best_val_accuracy": best_acc,
                "best_val_loss": best_loss,
                "num_classes": len(class_names),
                "class_names": class_names,
                "seed": SEED,
                "architecture": "CNNBaseline-1D",
                "trainable_parameters": n_params,
            }, checkpoint_path)
            print("  Best CNN checkpoint saved.")
        else:
            no_improve += 1
        if no_improve >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_loss", "train_accuracy",
            "val_loss", "val_accuracy", "learning_rate"
        ])
        writer.writerows(history)

    elapsed = (time.time() - start) / 60.0
    print("\n" + "=" * 72)
    print("CNN BASELINE TRAINING COMPLETED")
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
