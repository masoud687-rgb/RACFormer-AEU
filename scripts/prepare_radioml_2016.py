import pickle
from pathlib import Path
import numpy as np
import json
import time

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"

INPUT_FILE = DATA_DIR / "RML2016.10a_dict_optimized.pkl"
OUTPUT_FILE = DATA_DIR / "radioml_2016_prepared.npz"
INFO_FILE = DATA_DIR / "radioml_2016_metadata.json"

SEED = 2026
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-8

print("Loading RadioML 2016.10a...")
start = time.time()

with open(INPUT_FILE, "rb") as f:
    raw_data = pickle.load(f, encoding="latin1")

modulations = sorted(set(key[0] for key in raw_data))
snr_levels = sorted(set(int(key[1]) for key in raw_data))
class_to_id = {name: idx for idx, name in enumerate(modulations)}

print(f"Classes: {len(modulations)}")
print(f"SNR levels: {len(snr_levels)}")

total_samples = sum(len(v) for v in raw_data.values())
X = np.empty((total_samples, 2, 128), dtype=np.float32)
y = np.empty(total_samples, dtype=np.int64)
snr = np.empty(total_samples, dtype=np.int16)

rng = np.random.default_rng(SEED)
train_indices, val_indices, test_indices = [], [], []
cursor = 0

for modulation in modulations:
    for snr_value in snr_levels:
        key = (modulation, snr_value)
        samples = np.asarray(raw_data[key], dtype=np.float32)
        if samples.shape != (1000, 2, 128):
            raise ValueError(f"Invalid shape for {key}: {samples.shape}")
        if not np.isfinite(samples).all():
            raise ValueError(f"Invalid values in {key}")

        n = len(samples)
        indices = np.arange(n)
        rng.shuffle(indices)

        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        local_train = indices[:n_train]
        local_val = indices[n_train:n_train + n_val]
        local_test = indices[n_train + n_val:]

        end = cursor + n
        X[cursor:end] = samples
        y[cursor:end] = class_to_id[modulation]
        snr[cursor:end] = snr_value

        train_indices.extend((cursor + local_train).tolist())
        val_indices.extend((cursor + local_val).tolist())
        test_indices.extend((cursor + local_test).tolist())
        cursor = end

train_indices = np.asarray(train_indices, dtype=np.int64)
val_indices = np.asarray(val_indices, dtype=np.int64)
test_indices = np.asarray(test_indices, dtype=np.int64)

rng.shuffle(train_indices)
rng.shuffle(val_indices)
rng.shuffle(test_indices)

assert len(train_indices) == 154000
assert len(val_indices) == 33000
assert len(test_indices) == 33000
assert len(np.intersect1d(train_indices, val_indices)) == 0
assert len(np.intersect1d(train_indices, test_indices)) == 0
assert len(np.intersect1d(val_indices, test_indices)) == 0
assert len(np.unique(np.concatenate([
    train_indices, val_indices, test_indices
]))) == total_samples

print("\nSaving prepared dataset...")
np.savez_compressed(
    OUTPUT_FILE,
    X=X,
    y=y,
    snr=snr,
    train_indices=train_indices,
    val_indices=val_indices,
    test_indices=test_indices,
    class_names=np.asarray(modulations),
    snr_levels=np.asarray(snr_levels),
    seed=np.asarray(SEED)
)

metadata = {
    "dataset": "RadioML 2016.10a",
    "source_file": INPUT_FILE.name,
    "number_of_samples": int(total_samples),
    "number_of_classes": len(modulations),
    "number_of_snr_levels": len(snr_levels),
    "sample_shape": [2, 128],
    "class_to_id": class_to_id,
    "snr_levels": snr_levels,
    "split": {
        "train": len(train_indices),
        "validation": len(val_indices),
        "test": len(test_indices)
    },
    "seed": SEED,
    "normalization": "No additional normalization applied"
}
with open(INFO_FILE, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4, ensure_ascii=False)

print("\n========== PREPARATION COMPLETE ==========")
print(f"Total samples: {total_samples:,}")
print(f"Train: {len(train_indices):,}")
print(f"Validation: {len(val_indices):,}")
print(f"Test: {len(test_indices):,}")
print(f"Classes: {modulations}")
print(f"X shape: {X.shape}")
print(f"X dtype: {X.dtype}")
print(f"Output: {OUTPUT_FILE}")
print(f"Metadata: {INFO_FILE}")
print(f"Elapsed: {(time.time()-start)/60:.2f} minutes")

print("\nSamples per class in each split:")
for name, class_id in class_to_id.items():
    tr = np.sum(y[train_indices] == class_id)
    va = np.sum(y[val_indices] == class_id)
    te = np.sum(y[test_indices] == class_id)
    print(f"{name:8s}: train={tr:5d}, val={va:5d}, test={te:5d}")
