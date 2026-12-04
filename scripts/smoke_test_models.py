"""Lightweight shape, parameter-count, and backward-pass checks.

Run from the repository root:
    python scripts/smoke_test_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from racformer_model import RACFormer
from train_cnn_baseline import CNNBaseline
from train_cnn_lstm_baseline import CNNLSTMBaseline
from train_scaled_transformer_baseline import ScaledRadioMLTransformer


def main() -> None:
    torch.manual_seed(123)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    x = torch.randn(4, 2, 128)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    models = [
        ("RACFormer", RACFormer(num_classes=11), 384332, True),
        ("CNN", CNNBaseline(num_classes=11), 205963, False),
        ("CNN-LSTM", CNNLSTMBaseline(num_classes=11), 262603, False),
        ("Scaled Transformer", ScaledRadioMLTransformer(num_classes=11), 300171, False),
    ]

    for name, model, expected_params, has_snr_head in models:
        parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if parameter_count != expected_params:
            raise AssertionError(
                f"{name}: expected {expected_params:,} parameters, got {parameter_count:,}"
            )

        model.train()
        output = model(x)
        if has_snr_head:
            logits, snr_prediction = output
            if snr_prediction.shape != (4,):
                raise AssertionError(f"{name}: invalid SNR output shape {snr_prediction.shape}")
        else:
            logits = output

        if logits.shape != (4, 11):
            raise AssertionError(f"{name}: invalid logits shape {logits.shape}")
        if not torch.isfinite(logits).all():
            raise AssertionError(f"{name}: logits contain NaN or Inf")

        loss = F.cross_entropy(logits, y)
        loss.backward()
        if not torch.isfinite(loss):
            raise AssertionError(f"{name}: loss is not finite")

        print(f"PASS: {name:20s} parameters={parameter_count:,} logits={tuple(logits.shape)}")

    print("All model smoke tests passed.")


if __name__ == "__main__":
    main()
