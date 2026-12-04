# Dataset manifest

## RadioML 2016.10a prepared NPZ

The preparation script expects the original `RML2016.10a_dict_optimized.pkl` in the local `dataset/` directory and writes `radioml_2016_prepared.npz`.

The prepared local NPZ used during the project audit has:

- `X`: [220000, 2, 128], float32
- `y`: [220000], int64
- `snr`: [220000], int16
- `train_indices`: [154000], int64
- `val_indices`: [33000], int64
- `test_indices`: [33000], int64
- `class_names`: 11 names
- `snr_levels`: 20 levels from -20 to +18 dB in 2-dB increments
- preparation seed: 2026

The conventional train/validation/test indices are mutually disjoint and cover all examples exactly once. All 20 SNR levels occur in all three conventional splits.

SHA-256 of the audited local prepared NPZ:

`2dc28c977dcc89288fbe649ca1f42815cdbd8def59faabb454a65e3c28a87de7`

The original dataset and prepared NPZ are not included in the public repository. Obtain the original benchmark data from its legitimate source and follow its applicable terms. The hash is an integrity reference for the locally audited derived file, not a download location.

## Important protocol distinction

The conventional split above includes all SNR values in all three partitions. It is **not** the unseen-SNR test protocol.

The interleaved unseen-SNR protocol is generated separately by `run_unseen_snr_benchmark.py`: even SNR levels are used for training/validation and odd SNR levels are held out for testing. The resulting train/validation/test sizes are 93,500 / 16,500 / 110,000.
