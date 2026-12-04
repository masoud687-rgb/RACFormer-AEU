#!/usr/bin/env python3
"""Train/evaluate RACFormer or CNN-LSTM under held-out-SNR protocols.

Input NPZ arrays: X [N,2,128], y [N], snr [N], optional class_names.
The script creates a deterministic train/validation/test split by SNR.
Held-out test SNR levels are excluded from training and model selection.

Examples:
  python run_unseen_snr_benchmark.py --data dataset/radioml_2016_prepared.npz --model racformer --protocol interleaved --seed 7
  python run_unseen_snr_benchmark.py --data dataset/radioml_2016_prepared.npz --model cnn_lstm --protocol interleaved --seed 7

For the five-seed experiment use seeds 7, 21, 42, 77, and 123. Keep
--split-seed fixed across model comparisons so paired test sets are identical.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from racformer_model import RACFormer
except ModuleNotFoundError:
    import sys
    src_dir = Path(__file__).resolve().parent / "src"
    if src_dir.exists():
        sys.path.insert(0, str(src_dir))
    from racformer_model import RACFormer


class CNNLSTMBaseline(nn.Module):
    def __init__(self, num_classes: int, hidden_size: int = 96, dropout: float = 0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 96, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(96), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(96, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128), nn.GELU(), nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(128, hidden_size, num_layers=1, batch_first=True,
                            bidirectional=True)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2), nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 96), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(96, num_classes),
        )

    def forward(self, x):
        f = self.cnn(x).transpose(1, 2)
        z, _ = self.lstm(f)
        return self.classifier(z.mean(dim=1))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_protocols(snr_levels: np.ndarray):
    levels = np.sort(np.unique(snr_levels.astype(int)))
    if np.array_equal(levels, np.arange(-20, 20, 2)):
        return {
            "interleaved": (levels[::2], levels[1::2]),
            "high_extrapolation": (levels[:13], levels[13:]),
            "low_extrapolation": (levels[7:], levels[:7]),
        }
    if len(levels) < 4:
        raise ValueError(f"Need at least four distinct SNR levels; found {levels.tolist()}")
    mid = max(2, len(levels) // 2)
    return {
        "interleaved": (levels[::2], levels[1::2]),
        "high_extrapolation": (levels[:mid], levels[mid:]),
        "low_extrapolation": (levels[mid:], levels[:mid]),
    }


def make_split(y, snr, class_ids, train_levels, test_levels, val_fraction, split_seed):
    rng = np.random.default_rng(split_seed)
    test_mask = np.isin(snr, test_levels)
    train_domain = np.isin(snr, train_levels)
    if np.any(~(test_mask | train_domain)):
        raise ValueError("Some samples are not assigned to train-domain or test SNR levels")
    test_idx = np.flatnonzero(test_mask)
    train_parts, val_parts = [], []
    for cls in class_ids:
        for level in train_levels:
            cell = np.flatnonzero((y == cls) & (snr == level))
            if len(cell) < 4:
                raise ValueError(f"Too few samples for class={cls}, SNR={level}: {len(cell)}")
            rng.shuffle(cell)
            n_val = max(1, int(round(len(cell) * val_fraction)))
            val_parts.append(cell[:n_val])
            train_parts.append(cell[n_val:])
    train_idx = np.concatenate(train_parts).astype(np.int64)
    val_idx = np.concatenate(val_parts).astype(np.int64)
    test_idx = test_idx.astype(np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    sets = [set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise RuntimeError("Split indices overlap")
    merged = np.concatenate([train_idx, val_idx, test_idx])
    if len(merged) != len(y) or len(np.unique(merged)) != len(y):
        raise RuntimeError("Split does not cover every example exactly once")
    return train_idx, val_idx, test_idx


def load_dataset(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")
    with np.load(path, allow_pickle=False) as d:
        required = {"X", "y", "snr"}
        missing = required.difference(d.files)
        if missing:
            raise KeyError(f"Dataset is missing keys: {sorted(missing)}")
        X = np.asarray(d["X"], dtype=np.float32)
        y = np.asarray(d["y"], dtype=np.int64).reshape(-1)
        snr = np.asarray(d["snr"], dtype=np.float32).reshape(-1)
        names = ([str(x) for x in d["class_names"].tolist()]
                 if "class_names" in d.files else [str(i) for i in range(int(y.max()) + 1)])
    if X.ndim != 3 or X.shape[1:] != (2, 128):
        raise ValueError(f"Expected X shape [N,2,128], received {X.shape}")
    if len(X) != len(y) or len(y) != len(snr):
        raise ValueError("X, y and snr lengths do not match")
    if not np.isfinite(X).all() or not np.isfinite(snr).all():
        raise ValueError("X or snr contains NaN/Inf")
    if not np.allclose(snr, np.round(snr), atol=1e-4):
        raise ValueError("This protocol expects discrete integer SNR values in dB")
    snr = np.round(snr).astype(np.int64)
    classes = np.sort(np.unique(y))
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError(f"Class labels must be contiguous 0..C-1; found {classes.tolist()}")
    if len(names) != len(classes):
        raise ValueError(f"class_names has {len(names)} entries for {len(classes)} classes")
    return X, y, snr, names


def make_loader(X, y, snr, idx, batch_size, shuffle, seed, include_snr=True):
    tensors = [torch.from_numpy(X[idx]), torch.from_numpy(y[idx])]
    if include_snr:
        tensors.append(torch.from_numpy(snr[idx].astype(np.float32)))
    ds = TensorDataset(*tensors)
    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        pin_memory=torch.cuda.is_available(), generator=gen, drop_last=False
    )


def get_logits(model, xb, model_name):
    output = model(xb)
    if model_name == "racformer":
        logits, snr_pred_db = output
        snr_pred_norm = (snr_pred_db - 4.0) / 14.0
        return logits, snr_pred_norm
    return output, None


def run_train_epoch(model, loader, model_name, optimizer, scaler, device, snr_weight):
    model.train()
    loss_sum = 0.0
    correct = 0
    count = 0
    snr_abs = 0.0
    for xb, yb, snr_db in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        snr_db = snr_db.to(device, non_blocking=True)
        target_norm = (snr_db + 1.0) / 19.0
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits, snr_pred_norm = get_logits(model, xb, model_name)
            loss = nn.functional.cross_entropy(logits, yb)
            if model_name == "racformer":
                loss = loss + snr_weight * nn.functional.mse_loss(snr_pred_norm, target_norm)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        n = len(yb)
        loss_sum += float(loss.item()) * n
        correct += int((logits.argmax(1) == yb).sum().item())
        count += n
        if snr_pred_norm is not None:
            pred_db = -1.0 + 19.0 * snr_pred_norm
            snr_abs += float(torch.abs(pred_db - snr_db).sum().item())
    return loss_sum / max(count, 1), correct / max(count, 1), snr_abs / max(count, 1)


@torch.no_grad()
def evaluate(model, loader, model_name, device):
    model.eval()
    loss_sum = 0.0
    count = 0
    ys, preds, snrs = [], [], []
    for batch in loader:
        if len(batch) == 3:
            xb, yb, snr_db = batch
            snrs.append(snr_db.numpy())
        else:
            xb, yb = batch
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits, _ = get_logits(model, xb, model_name)
            loss = nn.functional.cross_entropy(logits, yb)
        n = len(yb)
        loss_sum += float(loss.item()) * n
        count += n
        ys.append(yb.cpu().numpy())
        preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(ys), np.concatenate(preds), (np.concatenate(snrs) if snrs else None), loss_sum / max(count, 1)


def classification_metrics(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    support = cm.sum(axis=1)
    tp = np.diag(cm).astype(np.float64)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    pred_count = cm.sum(axis=0)
    precision = np.divide(tp, pred_count, out=np.zeros_like(tp), where=pred_count > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(np.mean(f1)),
        "macro_recall": float(np.mean(recall)),
        "balanced_accuracy": float(np.mean(recall)),
        "confusion_matrix": cm,
        "precision_per_class": precision,
        "recall_per_class": recall,
        "f1_per_class": f1,
        "support_per_class": support,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", choices=["racformer", "cnn_lstm"], required=True)
    ap.add_argument("--protocol", choices=["interleaved", "high_extrapolation", "low_extrapolation"], required=True)
    ap.add_argument("--out", type=Path, default=Path("results/unseen_snr"))
    ap.add_argument("--seed", type=int, default=42, help="Training seed; paper uses 7, 21, 42, 77, 123")
    ap.add_argument("--split-seed", type=int, default=2026, help="Keep fixed for paired model comparisons")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--snr-loss-weight", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    args = ap.parse_args()

    if not 0.05 <= args.val_fraction <= 0.4:
        raise ValueError("val-fraction must be between 0.05 and 0.40")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, snr, class_names = load_dataset(args.data)
    protocols = get_protocols(np.unique(snr))
    train_levels, test_levels = protocols[args.protocol]
    train_idx, val_idx, test_idx = make_split(
        y, snr, np.unique(y), train_levels, test_levels,
        args.val_fraction, args.split_seed
    )

    out_dir = args.out / args.protocol / args.model / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "split_indices.npz", train_indices=train_idx,
        val_indices=val_idx, test_indices=test_idx,
        train_snr_levels=train_levels, test_snr_levels=test_levels,
        split_seed=np.asarray(args.split_seed)
    )

    print(f"Dataset: {X.shape}; classes={class_names}")
    print(f"Protocol: {args.protocol}; train SNR={train_levels.tolist()}; test SNR={test_levels.tolist()}")
    print(f"Split counts: train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}")
    print(f"Device: {device}; seed={args.seed}; split_seed={args.split_seed}")

    train_loader = make_loader(X, y, snr, train_idx, args.batch_size, True, args.seed, True)
    val_loader = make_loader(X, y, snr, val_idx, args.batch_size, False, args.seed, True)
    test_loader = make_loader(X, y, snr, test_idx, args.batch_size, False, args.seed, True)

    if args.model == "racformer":
        model = RACFormer(
            num_classes=len(class_names), sequence_length=128,
            d_model=128, num_heads=4, num_layers=2, ff_dim=256, dropout=0.2
        ).to(device)
    else:
        model = CNNLSTMBaseline(num_classes=len(class_names)).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc, best_loss, best_epoch, stale = -1.0, float("inf"), 0, 0
    history = []
    start = time.time()
    ckpt_path = out_dir / "best_model.pth"
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_snr_mae = run_train_epoch(
            model, train_loader, args.model, optimizer, scaler, device, args.snr_loss_weight
        )
        yv, pv, sv, val_loss = evaluate(model, val_loader, args.model, device)
        val_m = classification_metrics(yv, pv, len(class_names))
        scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]["lr"]
        history.append([
            epoch, tr_loss, tr_acc, tr_snr_mae, val_loss,
            val_m["accuracy"], val_m["macro_f1"], lr_now
        ])
        print(
            f"Epoch {epoch:03d}/{args.epochs} | train loss={tr_loss:.4f} acc={tr_acc:.4f} "
            f"| val loss={val_loss:.4f} acc={val_m['accuracy']:.4f} "
            f"macro-F1={val_m['macro_f1']:.4f} | lr={lr_now:.2e}"
        )
        improved = (
            val_m["accuracy"] > best_acc
            or (np.isclose(val_m["accuracy"], best_acc) and val_loss < best_loss)
        )
        if improved:
            best_acc, best_loss, best_epoch, stale = val_m["accuracy"], val_loss, epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(), "model": args.model,
                "protocol": args.protocol, "seed": args.seed,
                "split_seed": args.split_seed, "best_epoch": best_epoch,
                "best_val_accuracy": best_acc, "best_val_loss": best_loss,
                "class_names": class_names, "train_snr_levels": train_levels,
                "test_snr_levels": test_levels, "trainable_parameters": n_params
            }, ckpt_path)
        else:
            stale += 1
        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    with (out_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "epoch", "train_loss", "train_accuracy", "train_snr_mae_db",
            "val_loss", "val_accuracy", "val_macro_f1", "learning_rate"
        ])
        w.writerows(history)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    yt, pt, st, test_loss = evaluate(model, test_loader, args.model, device)
    metrics = classification_metrics(yt, pt, len(class_names))

    with (out_dir / "test_summary.json").open("w", encoding="utf-8") as f:
        json.dump({
            "model": args.model, "protocol": args.protocol, "seed": args.seed,
            "split_seed": args.split_seed, "train_snr_levels": train_levels.tolist(),
            "test_snr_levels": test_levels.tolist(), "n_train": len(train_idx),
            "n_validation": len(val_idx), "n_test": len(test_idx),
            "test_loss": test_loss, "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"], "macro_recall": metrics["macro_recall"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "trainable_parameters": n_params, "best_epoch": best_epoch,
            "test_snr_levels_observed": np.unique(st).astype(int).tolist()
        }, f, indent=2)

    np.savez_compressed(
        out_dir / "test_predictions.npz", y_true=yt, y_pred=pt, snr=st
    )
    np.savetxt(
        out_dir / "confusion_matrix.csv", metrics["confusion_matrix"],
        delimiter=",", fmt="%d"
    )

    with (out_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "support", "precision", "recall", "f1"])
        for i, name in enumerate(class_names):
            w.writerow([
                i, name, int(metrics["support_per_class"][i]),
                metrics["precision_per_class"][i], metrics["recall_per_class"][i],
                metrics["f1_per_class"][i]
            ])

    per_snr_rows = []
    for level in np.unique(st):
        mask = st == level
        mm = classification_metrics(yt[mask], pt[mask], len(class_names))
        per_snr_rows.append([
            int(level), int(mask.sum()), mm["accuracy"],
            mm["macro_f1"], mm["macro_recall"]
        ])
    with (out_dir / "per_snr_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["snr_db", "n_samples", "accuracy", "macro_f1", "macro_recall"])
        w.writerows(per_snr_rows)

    amssb_idx = next((
        i for i, name in enumerate(class_names)
        if name.upper().replace("_", "-") == "AM-SSB"
    ), None)
    amssb_sensitivity = None
    if amssb_idx is not None:
        non_ssb_class_ids = [i for i in range(len(class_names)) if i != amssb_idx]
        amssb_sensitivity = {
            "am_ssb_precision": float(metrics["precision_per_class"][amssb_idx]),
            "am_ssb_recall": float(metrics["recall_per_class"][amssb_idx]),
            "am_ssb_f1": float(metrics["f1_per_class"][amssb_idx]),
            "non_am_ssb_predicted_as_am_ssb_rate": float(
                np.mean(pt[yt != amssb_idx] == amssb_idx)
            ),
            "macro_recall_excluding_true_am_ssb_rows": float(
                np.mean(metrics["recall_per_class"][non_ssb_class_ids])
            ),
        }
        with (out_dir / "am_ssb_sensitivity.json").open("w", encoding="utf-8") as f:
            json.dump(amssb_sensitivity, f, indent=2)

    with (out_dir / "protocol_metadata.json").open("w", encoding="utf-8") as f:
        json.dump({
            "protocol": args.protocol,
            "training_snr_levels_db": train_levels.tolist(),
            "validation_snr_domain_db": train_levels.tolist(),
            "test_snr_levels_db": test_levels.tolist(),
            "split_seed": args.split_seed,
            "training_seed": args.seed,
            "source_run_grouping": "not_available_unless_group_id_is_added_to_dataset",
            "test_snr_used_for_training_or_model_selection": False,
            "am_ssb_sensitivity": amssb_sensitivity,
        }, f, indent=2)

    print("\nTEST RESULTS (held-out SNR only)")
    print(
        f"Accuracy={metrics['accuracy']*100:.2f}% | "
        f"Macro-F1={metrics['macro_f1']*100:.2f}% | "
        f"Macro-Recall={metrics['macro_recall']*100:.2f}%"
    )
    print(
        f"Best epoch={best_epoch}; parameters={n_params:,}; "
        f"elapsed={(time.time()-start)/60:.2f} min"
    )
    print(f"Saved results to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
