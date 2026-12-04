"""
Scaled-input Transformer baseline for RadioML 2016.10a.

Controlled changes:
- Scale I/Q samples by 100 before input projection.
- Initialize positional embeddings with truncated-normal std 0.005.
- Use pre-norm Transformer encoder layers.

Same prepared split, seed, optimizer family, batch size, and early stopping.
The test split is not loaded or evaluated.
"""

from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
BATCH_SIZE = 64
MAX_EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 12
NUM_WORKERS = 0
INPUT_SCALE = 100.0

DATA_PATH = Path("dataset/radioml_2016_prepared.npz")
CHECKPOINT_DIR = Path("models/radioml_2016_baselines")
RESULTS_DIR = Path("results/radioml_2016_baselines")
CHECKPOINT_PATH = CHECKPOINT_DIR / "transformer_scaled_radioml2016_best.pth"
HISTORY_PATH = RESULTS_DIR / "transformer_scaled_radioml2016_history.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_array(npz, candidates, description):
    for key in candidates:
        if key in npz.files:
            return npz[key]
    raise KeyError(f"Could not find {description}. Available keys: {list(npz.files)}")


class ScaledRadioMLTransformer(nn.Module):
    def __init__(self, num_classes, sequence_length=128):
        super().__init__()
        d_model = 128
        self.input_projection = nn.Linear(2, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, sequence_length, d_model))
        nn.init.trunc_normal_(self.position_embedding, std=0.005)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=256, dropout=0.2,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=2, norm=nn.LayerNorm(d_model)
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = x.transpose(1, 2) * INPUT_SCALE
        x = self.input_projection(x)
        x = x + self.position_embedding[:, :x.size(1), :]
        x = self.encoder(x)
        return self.classifier(x.mean(dim=1))


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits = model(xb)
                loss = criterion(logits, yb)
            n = yb.size(0)
            total_loss += loss.item() * n
            total_correct += (logits.argmax(1) == yb).sum().item()
            total_samples += n
    return total_loss / total_samples, total_correct / total_samples


def main():
    set_seed(SEED)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH.resolve()}")

    data = np.load(DATA_PATH, allow_pickle=False)
    X = np.asarray(get_array(data, ["X", "x", "signals"], "signal array"), dtype=np.float32)
    y = np.asarray(get_array(data, ["y", "labels"], "labels"), dtype=np.int64).reshape(-1)
    train_idx = np.asarray(get_array(data, ["train_idx", "train_indices"], "train indices"), dtype=np.int64)
    val_idx = np.asarray(get_array(data, ["val_idx", "val_indices", "validation_idx"], "validation indices"), dtype=np.int64)

    if X.ndim != 3:
        raise ValueError(f"Expected 3D X, got {X.shape}")
    if X.shape[1] != 2 and X.shape[2] == 2:
        X = np.transpose(X, (0, 2, 1))
    if X.shape[1] != 2:
        raise ValueError(f"Expected [N,2,128], got {X.shape}")

    num_classes = int(y.max()) + 1
    X_train = torch.from_numpy(X[train_idx])
    y_train = torch.from_numpy(y[train_idx])
    X_val = torch.from_numpy(X[val_idx])
    y_val = torch.from_numpy(y[val_idx])

    train_loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=USE_AMP
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=USE_AMP
    )
    model = ScaledRadioMLTransformer(
        num_classes=num_classes, sequence_length=X.shape[2]
    ).to(DEVICE)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    best_val_loss, best_val_accuracy, best_epoch = float("inf"), 0.0, 0
    epochs_without_improvement = 0
    history = []

    print("=" * 72)
    print("SCALED-INPUT TRANSFORMER - RadioML 2016.10a")
    print("=" * 72)
    print(f"Device: {DEVICE}")
    print(f"Input scale: {INPUT_SCALE}")
    print(f"Raw input standard deviation: {float(X.std()):.6f}")
    print(f"Scaled input standard deviation: {float(X.std() * INPUT_SCALE):.6f}")
    print(f"Train samples: {len(train_idx):,}")
    print(f"Validation samples: {len(val_idx):,}")
    print(f"Classes: {num_classes}")
    print(f"Trainable parameters: {parameter_count:,}")
    print("Test split: NOT loaded or evaluated")
    print("-" * 72)

    start_time = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        for xb, yb in train_loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            n = yb.size(0)
            total_loss += loss.item() * n
            total_correct += (logits.argmax(1) == yb).sum().item()
            total_samples += n

        train_loss = total_loss / total_samples
        train_accuracy = total_correct / total_samples
        val_loss, val_accuracy = evaluate(model, val_loader, criterion)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "train_accuracy": train_accuracy, "val_loss": val_loss,
            "val_accuracy": val_accuracy, "learning_rate": lr
        })
        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | train_loss={train_loss:.4f} | "
            f"train_acc={train_accuracy * 100:.2f}% | val_loss={val_loss:.4f} | "
            f"val_acc={val_accuracy * 100:.2f}% | lr={lr:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "num_classes": num_classes,
                "sequence_length": X.shape[2],
                "input_scale": INPUT_SCALE,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_val_accuracy": best_val_accuracy,
                "trainable_parameters": parameter_count,
                "seed": SEED,
            }, CHECKPOINT_PATH)
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (patience={PATIENCE}).")
            break

    pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)
    elapsed = (time.time() - start_time) / 60.0
    print("\n" + "=" * 72)
    print("SCALED TRANSFORMER TRAINING COMPLETED")
    print("=" * 72)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_accuracy * 100:.2f}%")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Trainable parameters: {parameter_count:,}")
    print(f"Elapsed time: {elapsed:.2f} minutes")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"History: {HISTORY_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
