"""Synthetic unit check for the interleaved held-out-SNR partitioner."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_unseen_snr_benchmark import make_split, get_protocols


def main():
    classes = np.arange(11, dtype=np.int64)
    levels = np.arange(-20, 20, 2, dtype=np.int64)
    # Ten observations per class/SNR cell are sufficient for a deterministic test.
    y = np.repeat(np.repeat(classes, len(levels)), 10)
    snr = np.tile(np.repeat(levels, 10), len(classes))
    protocols = get_protocols(levels)
    train_levels, test_levels = protocols["interleaved"]
    train_idx, val_idx, test_idx = make_split(
        y, snr, classes, train_levels, test_levels,
        val_fraction=0.2, split_seed=2026
    )
    assert len(train_idx) == 880
    assert len(val_idx) == 220
    assert len(test_idx) == 1100
    assert not (set(train_idx) & set(val_idx))
    assert not (set(train_idx) & set(test_idx))
    assert not (set(val_idx) & set(test_idx))
    assert set(np.unique(snr[train_idx])) == set(train_levels.tolist())
    assert set(np.unique(snr[val_idx])) == set(train_levels.tolist())
    assert set(np.unique(snr[test_idx])) == set(test_levels.tolist())
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    assert len(np.unique(all_idx)) == len(y)
    assert len(all_idx) == len(y)
    print("PASS: synthetic interleaved SNR partition")
    print(f"train={len(train_idx)}, validation={len(val_idx)}, test={len(test_idx)}")


if __name__ == "__main__":
    main()
