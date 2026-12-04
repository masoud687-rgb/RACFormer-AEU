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
from train_racformer_ablation import RACFormerAblation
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

    # The full ablation variant must be functionally identical to the canonical model.
    base = RACFormer(num_classes=11).eval()
    full_ablation = RACFormerAblation(num_classes=11, variant="full").eval()
    full_ablation.load_state_dict(base.state_dict(), strict=True)
    with torch.no_grad():
        base_logits, base_snr = base(x)
        ablation_logits, ablation_snr = full_ablation(x)
    if not torch.allclose(base_logits, ablation_logits, atol=1e-6, rtol=1e-5):
        raise AssertionError("Full ablation logits differ from canonical RACFormer.")
    if not torch.allclose(base_snr, ablation_snr, atol=1e-6, rtol=1e-5):
        raise AssertionError("Full ablation SNR output differs from canonical RACFormer.")
    print("PASS: Full ablation is numerically equivalent to canonical RACFormer")

    for variant in ["full", "no_transformer", "no_quality_head", "no_fusion_gate", "single_scale"]:
        model = RACFormerAblation(num_classes=11, variant=variant)
        model.train()
        logits, snr_prediction = model(x)
        if logits.shape != (4, 11) or snr_prediction.shape != (4,):
            raise AssertionError(
                f"Ablation {variant}: invalid output shapes "
                f"{tuple(logits.shape)}, {tuple(snr_prediction.shape)}"
            )
        loss = F.cross_entropy(logits, y) + 0.1 * F.mse_loss(
            (snr_prediction - 4.0) / 14.0,
            torch.zeros_like(snr_prediction)
        )
        loss.backward()
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise AssertionError(f"Ablation {variant}: non-finite output or loss")
        print(f"PASS: Ablation variant {variant}")

    print("All model and ablation smoke tests passed.")


if __name__ == "__main__":
    main()
