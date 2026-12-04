"""
RadioML 2016.10a ablation study for RACFormer.

Run from the repository root:
    python src/train_racformer_ablation.py

The held-out test split is not loaded for model selection or evaluation.
"""

from __future__ import annotations

import csv
import os
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from racformer_model import MultiScaleCNN

SEED = int(os.environ.get("RACFORMER_ABLATION_SEED", "42"))
DATA_FILE = Path("dataset/radioml_2016_prepared.npz")
OUT_DIR = Path("results/radioml_2016_ablation") / f"seed_{SEED}"
CKPT_DIR = Path("models/radioml_2016_ablation") / f"seed_{SEED}"

BATCH_SIZE = 64
MAX_EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
SNR_LOSS_WEIGHT = 0.1
PATIENCE = 12
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
SNR_CENTER = -1.0
SNR_SCALE = 19.0
MODEL_SNR_CENTER = 4.0
MODEL_SNR_SCALE = 14.0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_array(data, names):
    for name in names:
        if name in data.files:
            return data[name]
    raise KeyError(f"Missing {names}; NPZ keys: {list(data.files)}")


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE.resolve()}")
    d = np.load(DATA_FILE, allow_pickle=False)
    X = get_array(d, ["X"]).astype(np.float32, copy=False)
    y = get_array(d, ["y"]).astype(np.int64, copy=False).reshape(-1)
    snr = get_array(d, ["snr", "snr_db"]).astype(np.float32, copy=False).reshape(-1)
    tr = get_array(d, ["train_indices", "train_idx"]).astype(np.int64)
    va = get_array(d, ["val_indices", "val_idx"]).astype(np.int64)
    classes = [str(v) for v in get_array(d, ["class_names"]).tolist()]

    if X.ndim != 3 or X.shape[1:] != (2, 128):
        raise ValueError(f"Expected X [N,2,128], got {X.shape}")
    if not (len(X) == len(y) == len(snr)):
        raise ValueError("X/y/SNR lengths differ.")
    if len(classes) != 11:
        raise ValueError(f"Expected 11 classes, got {len(classes)}")
    if len(set(tr.tolist()) & set(va.tolist())):
        raise ValueError("Train and validation indices overlap.")
    if len(np.unique(np.concatenate([tr, va]))) != len(tr) + len(va):
        raise ValueError("Duplicate train/validation indices.")
    return X, y, snr, tr, va, classes


class SingleScaleCNN(nn.Module):
    """Single k=5 convolutional branch, projected to d_model."""
    def __init__(self, d_model=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )

    def forward(self, x):
        return self.features(x).transpose(1, 2)


class RACFormerAblation(nn.Module):
    """
    Variants:
      full
      no_transformer: replace Transformer with positional residual identity path
      no_quality_head: remove SNR estimator; quality input to gate is zero
      no_fusion_gate: fixed 0.5 local/global averaging
      single_scale: replace parallel k=3/5/7 CNN with one k=5 branch
    """
    def __init__(self, num_classes, variant):
        super().__init__()
        self.variant = variant
        self.sequence_length = 128
        self.d_model = 128

        if variant == "single_scale":
            self.cnn = SingleScaleCNN(128)
        else:
            self.cnn = MultiScaleCNN(in_channels=2, channels=64, d_model=128)

        self.position_embedding = nn.Parameter(torch.zeros(1, 128, 128))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.2,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.transformer_norm = nn.LayerNorm(128)

        self.quality_head = nn.Sequential(
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, 1), nn.Tanh()
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(257, 128), nn.GELU(),
            nn.Linear(128, 128), nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(64, num_classes)
        )

    def forward(self, x):
        local = self.cnn(x)
        if self.variant == "no_transformer":
            global_features = self.transformer_norm(
                local + self.position_embedding
            )
        else:
            global_features = self.transformer(local + self.position_embedding)
            global_features = self.transformer_norm(global_features)

        local_pool = local.mean(dim=1)
        global_pool = global_features.mean(dim=1)

        if self.variant == "no_quality_head":
            snr_norm = torch.zeros(
                x.size(0), 1, device=x.device, dtype=local.dtype
            )
        else:
            quality_input = torch.cat([local_pool, global_pool], dim=1)
            snr_norm = self.quality_head(quality_input)

        quality_seq = snr_norm.unsqueeze(1).expand(-1, 128, -1)
        if self.variant == "no_fusion_gate":
            alpha = torch.full_like(local, 0.5)
        else:
            gate_input = torch.cat(
                [local, global_features, quality_seq], dim=-1
            )
            alpha = self.fusion_gate(gate_input)

        fused = alpha * local + (1.0 - alpha) * global_features
        logits = self.classifier(fused.mean(dim=1))
        snr_prediction_db = MODEL_SNR_CENTER + MODEL_SNR_SCALE * snr_norm
        return logits, snr_prediction_db.squeeze(-1)


def make_loader(X, y, snr, idx, shuffle, generator=None):
    ds = TensorDataset(
        torch.from_numpy(X[idx]),
        torch.from_numpy(y[idx]),
        torch.from_numpy(snr[idx]),
    )
    return DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=shuffle,
        num_workers=NUM_WORKERS, pin_memory=USE_AMP,
        generator=generator, drop_last=False
    )


def run_epoch(model, loader, optimizer, scaler, ce_loss, mse_loss, training):
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0
    snr_abs_error = 0.0

    for xb, yb, snr_db in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        yb = yb.to(DEVICE, non_blocking=True)
        snr_db = snr_db.to(DEVICE, non_blocking=True)
        target_norm = (snr_db - SNR_CENTER) / SNR_SCALE
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits, snr_old_scale = model(xb)
                snr_pred_norm = (snr_old_scale - MODEL_SNR_CENTER) / MODEL_SNR_SCALE
                loss_cls = ce_loss(logits, yb)
                if model.variant == "no_quality_head":
                    loss = loss_cls
                else:
                    loss_snr = mse_loss(snr_pred_norm, target_norm)
                    loss = loss_cls + SNR_LOSS_WEIGHT * loss_snr

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

        n = yb.size(0)
        total_loss += loss.item() * n
        correct += (logits.argmax(1) == yb).sum().item()
        count += n
        pred_db = SNR_CENTER + SNR_SCALE * snr_pred_norm
        snr_abs_error += torch.abs(pred_db - snr_db).sum().item()

    return total_loss / count, correct / count, snr_abs_error / count


def train_variant(name, X, y, snr, train_idx, val_idx, num_classes):
    seed_everything(SEED)
    gen = torch.Generator().manual_seed(SEED)
    train_loader = make_loader(X, y, snr, train_idx, True, gen)
    val_loader = make_loader(X, y, snr, val_idx, False)

    model = RACFormerAblation(num_classes, name).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()

    best_acc = -1.0
    best_loss = float("inf")
    best_epoch = 0
    patience_count = 0
    rows = []
    start = time.time()

    print(f"\n{'='*68}\nTraining variant: {name}\n{'='*68}")
    for epoch in range(1, MAX_EPOCHS + 1):
        tr_loss, tr_acc, tr_snr = run_epoch(
            model, train_loader, optimizer, scaler, ce_loss, mse_loss, True
        )
        va_loss, va_acc, va_snr = run_epoch(
            model, val_loader, optimizer, scaler, ce_loss, mse_loss, False
        )
        scheduler.step(va_loss)
        rows.append([
            epoch, tr_loss, tr_acc, tr_snr, va_loss, va_acc, va_snr,
            optimizer.param_groups[0]["lr"]
        ])
        print(
            f"{name} | Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"train acc {tr_acc*100:.2f}% | val acc {va_acc*100:.2f}% | "
            f"val loss {va_loss:.4f} | SNR-MAE {va_snr:.2f} dB"
        )

        improved = va_acc > best_acc or (
            np.isclose(va_acc, best_acc) and va_loss < best_loss
        )
        if improved:
            best_acc, best_loss, best_epoch = va_acc, va_loss, epoch
            patience_count = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "variant": name,
                "epoch": best_epoch,
                "best_val_accuracy": best_acc,
                "best_val_loss": best_loss,
                "seed": SEED,
                "class_count": num_classes,
            }, CKPT_DIR / f"{name}_best.pth")
        else:
            patience_count += 1
        if patience_count >= PATIENCE:
            print(f"Early stopping {name} at epoch {epoch}.")
            break

    with (OUT_DIR / f"{name}_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "epoch", "train_loss", "train_accuracy", "train_snr_mae_db",
            "val_loss", "val_accuracy", "val_snr_mae_db", "learning_rate"
        ])
        w.writerows(rows)

    elapsed = (time.time() - start) / 60
    return {
        "variant": name,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_acc,
        "best_val_loss": best_loss,
        "elapsed_minutes": elapsed,
        "checkpoint": str(CKPT_DIR / f"{name}_best.pth"),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Mixed precision:", USE_AMP)

    X, y, snr, train_idx, val_idx, class_names = load_data()
    print("Dataset:", X.shape)
    print("Classes:", class_names)
    print(f"Train={len(train_idx):,}; Validation={len(val_idx):,}")
    print("The held-out test split will NOT be used.")

    variants = [
        "full", "no_transformer", "no_quality_head",
        "no_fusion_gate", "single_scale"
    ]
    results = [
        train_variant(name, X, y, snr, train_idx, val_idx, len(class_names))
        for name in variants
    ]

    summary_path = OUT_DIR / "ablation_validation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    metadata = {
        "dataset": "RadioML 2016.10a",
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "snr_loss_weight": SNR_LOSS_WEIGHT,
        "patience": PATIENCE,
        "train_samples": int(len(train_idx)),
        "validation_samples": int(len(val_idx)),
        "test_used": False,
        "variants": variants,
        "notes": {
            "no_transformer": "Transformer encoder replaced by positional residual identity path.",
            "no_quality_head": "SNR estimator removed; quality input to fusion gate fixed to zero; classification loss only.",
            "no_fusion_gate": "Adaptive gate replaced by fixed 0.5 local/global averaging; SNR auxiliary head retained.",
            "single_scale": "Parallel k=3/5/7 branches replaced by a single k=5 convolutional branch.",
        },
    }
    (OUT_DIR / "ablation_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\nABLATION TRAINING FINISHED")
    print("Summary:", summary_path)
    for r in results:
        print(
            f"{r['variant']:18s} | val acc={r['best_val_accuracy']*100:.2f}% "
            f"| epoch={r['best_epoch']} | {r['elapsed_minutes']:.1f} min"
        )
    print("\nNo test-set metrics were computed.")


if __name__ == "__main__":
    main()
