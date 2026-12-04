"""
Train RACFormer on the prepared RadioML 2016.10a dataset.

Run from the project root:
    python src/train_racformer_conventional.py

Expected dataset:
    dataset/radioml_2016_prepared.npz

The held-out test split is deliberately not used for training, early stopping,
or checkpoint selection.

SNR handling:
    The model returns 4 + 14*tanh(z) in dB. Its tanh output is mapped to the
    RadioML range [-20, 18] dB during training:
        snr_norm_pred = (snr_prediction_db - 4) / 14
        snr_target_norm = (snr_db + 1) / 19
        snr_prediction_radioml_db = -1 + 19*snr_norm_pred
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

from racformer_model import RACFormer

SEED = 42
DATA_FILE = Path("dataset/radioml_2016_prepared.npz")
MODEL_DIR = Path("models/radioml_2016")
RESULT_DIR = Path("results/radioml_2016")

BATCH_SIZE = 64
MAX_EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
SNR_LOSS_WEIGHT = 0.1
PATIENCE = 12
NUM_WORKERS = 0

MODEL_SNR_CENTER = 4.0
MODEL_SNR_SCALE = 14.0
RADIOML_SNR_MIN = -20.0
RADIOML_SNR_MAX = 18.0
RADIOML_SNR_CENTER = (RADIOML_SNR_MIN + RADIOML_SNR_MAX) / 2.0
RADIOML_SNR_SCALE = (RADIOML_SNR_MAX - RADIOML_SNR_MIN) / 2.0

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_array(data, possible_keys, required=True):
    for key in possible_keys:
        if key in data.files:
            return data[key]
    if required:
        raise KeyError(
            f"Could not find any of {possible_keys}. "
            f"Available NPZ keys: {list(data.files)}"
        )
    return None


def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE.resolve()}\n"
            "Place radioml_2016_prepared.npz in the dataset folder."
        )

    data = np.load(DATA_FILE, allow_pickle=False)
    X = get_array(data, ["X"]).astype(np.float32, copy=False)
    y = get_array(data, ["y"]).astype(np.int64, copy=False).reshape(-1)
    snr = get_array(data, ["snr", "snr_db"]).astype(np.float32, copy=False).reshape(-1)
    train_idx = get_array(data, ["train_indices", "train_idx"]).astype(np.int64)
    val_idx = get_array(data, ["val_indices", "val_idx"]).astype(np.int64)
    test_idx = get_array(data, ["test_indices", "test_idx"]).astype(np.int64)

    class_names_array = get_array(data, ["class_names"], required=False)
    class_names = (
        [str(v) for v in class_names_array.tolist()]
        if class_names_array is not None
        else [str(i) for i in range(int(y.max()) + 1)]
    )

    if X.ndim != 3 or X.shape[1:] != (2, 128):
        raise ValueError(f"Expected X shape [N, 2, 128], got {X.shape}.")
    if len(X) != len(y) or len(y) != len(snr):
        raise ValueError("X, y and SNR arrays have inconsistent lengths.")
    if not np.isfinite(X).all() or not np.isfinite(snr).all():
        raise ValueError("Dataset contains NaN or infinite values.")
    if len(class_names) != 11:
        raise ValueError(f"Expected 11 classes, found {len(class_names)}.")
    if y.min() < 0 or y.max() >= len(class_names):
        raise ValueError("Class labels are outside the expected class index range.")
    if snr.min() < RADIOML_SNR_MIN - 1e-4 or snr.max() > RADIOML_SNR_MAX + 1e-4:
        raise ValueError(
            f"Unexpected SNR range [{snr.min()}, {snr.max()}]; expected [-20, 18] dB."
        )

    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    if len(np.unique(all_idx)) != len(all_idx):
        raise ValueError("Train/validation/test indices overlap.")
    if len(all_idx) != len(X):
        raise ValueError("Split indices do not cover the full dataset.")
    if all_idx.min() < 0 or all_idx.max() >= len(X):
        raise ValueError("A split index is outside the dataset bounds.")

    print(f"Loaded X: {X.shape}")
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"SNR range: {snr.min():.1f} to {snr.max():.1f} dB")
    print(
        f"Split sizes: train={len(train_idx):,}, "
        f"validation={len(val_idx):,}, test={len(test_idx):,}"
    )
    return X, y, snr, train_idx, val_idx, test_idx, class_names


def make_loader(X, y, snr, indices, shuffle, generator=None):
    dataset = TensorDataset(
        torch.from_numpy(X[indices]),
        torch.from_numpy(y[indices]),
        torch.from_numpy(snr[indices]),
    )
    return DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=shuffle,
        num_workers=NUM_WORKERS, pin_memory=USE_AMP,
        generator=generator, drop_last=False
    )


def model_snr_to_radioml_normalized(snr_prediction_db):
    return (snr_prediction_db - MODEL_SNR_CENTER) / MODEL_SNR_SCALE


def normalized_to_radioml_db(snr_normalized):
    return RADIOML_SNR_CENTER + RADIOML_SNR_SCALE * snr_normalized


def run_epoch(model, loader, optimizer, scaler, ce_loss, mse_loss, training):
    model.train(training)
    loss_sum = 0.0
    correct = 0
    count = 0
    snr_abs_error_sum = 0.0

    for xb, yb, snr_db in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        yb = yb.to(DEVICE, non_blocking=True)
        snr_db = snr_db.to(DEVICE, non_blocking=True)
        snr_target_norm = (snr_db - RADIOML_SNR_CENTER) / RADIOML_SNR_SCALE

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits, snr_prediction_db_old_scale = model(xb)
                snr_pred_norm = model_snr_to_radioml_normalized(
                    snr_prediction_db_old_scale
                )
                loss_class = ce_loss(logits, yb)
                loss_snr = mse_loss(snr_pred_norm, snr_target_norm)
                loss = loss_class + SNR_LOSS_WEIGHT * loss_snr

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

        batch_n = yb.size(0)
        loss_sum += loss.item() * batch_n
        correct += (logits.argmax(dim=1) == yb).sum().item()
        count += batch_n

        snr_prediction_radioml_db = normalized_to_radioml_db(snr_pred_norm)
        snr_abs_error_sum += torch.abs(snr_prediction_radioml_db - snr_db).sum().item()

    return (
        loss_sum / max(count, 1),
        correct / max(count, 1),
        snr_abs_error_sum / max(count, 1),
    )


def main():
    seed_everything(SEED)
    print("=" * 72)
    print("RACFormer - RadioML 2016.10a")
    print("=" * 72)
    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("Mixed precision:", USE_AMP)

    X, y, snr, train_idx, val_idx, test_idx, class_names = load_dataset()
    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = make_loader(X, y, snr, train_idx, True, generator)
    val_loader = make_loader(X, y, snr, val_idx, False)

    model = RACFormer(
        num_classes=len(class_names), sequence_length=128, d_model=128,
        num_heads=4, num_layers=2, ff_dim=256, dropout=0.2
    ).to(DEVICE)

    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    checkpoint_path = MODEL_DIR / "racformer_radioml2016_best.pth"
    history_path = RESULT_DIR / "radioml2016_training_history.csv"
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    no_improvement = 0
    history = []
    start_time = time.time()

    print("\nTraining started. Test split will remain untouched.")
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_acc, train_snr_mae = run_epoch(
            model, train_loader, optimizer, scaler, ce_loss, mse_loss, True
        )
        val_loss, val_acc, val_snr_mae = run_epoch(
            model, val_loader, optimizer, scaler, ce_loss, mse_loss, False
        )
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        history.append([
            epoch, train_loss, train_acc, train_snr_mae,
            val_loss, val_acc, val_snr_mae, current_lr
        ])
        print(
            f"Epoch [{epoch:03d}/{MAX_EPOCHS}] | "
            f"Train Loss {train_loss:.4f} Acc {train_acc*100:.2f}% "
            f"SNR-MAE {train_snr_mae:.2f} dB | "
            f"Val Loss {val_loss:.4f} Acc {val_acc*100:.2f}% "
            f"SNR-MAE {val_snr_mae:.2f} dB | LR {current_lr:.2e}"
        )

        improved = (
            val_acc > best_val_accuracy
            or (np.isclose(val_acc, best_val_accuracy) and val_loss < best_val_loss)
        )
        if improved:
            best_val_accuracy = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            no_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": best_epoch,
                "best_val_accuracy": best_val_accuracy,
                "best_val_loss": best_val_loss,
                "class_names": class_names,
                "seed": SEED,
                "architecture": {
                    "sequence_length": 128, "d_model": 128, "num_heads": 4,
                    "num_layers": 2, "ff_dim": 256, "dropout": 0.2
                },
                "snr_mapping": {
                    "model_output_db": "4 + 14*tanh(z)",
                    "radioml_normalized": "(model_output_db - 4)/14",
                    "radioml_db": "-1 + 19*radioml_normalized",
                    "snr_min_db": RADIOML_SNR_MIN,
                    "snr_max_db": RADIOML_SNR_MAX
                }
            }, checkpoint_path)
            print(f"  Best checkpoint saved (epoch {best_epoch}).")
        else:
            no_improvement += 1

        if no_improvement >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_loss", "train_accuracy", "train_snr_mae_db",
            "val_loss", "val_accuracy", "val_snr_mae_db", "learning_rate"
        ])
        writer.writerows(history)

    elapsed_min = (time.time() - start_time) / 60.0
    print("\n" + "=" * 72)
    print("TRAINING COMPLETED")
    print("=" * 72)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_accuracy * 100:.2f}%")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"History: {history_path}")
    print(f"Elapsed time: {elapsed_min:.2f} minutes")
    print("Test split was not evaluated.")


if __name__ == "__main__":
    main()
