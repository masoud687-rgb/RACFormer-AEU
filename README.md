# RACFormer for Modulation Classification: Multi-Scale Fusion, Ablation, and Unseen-SNR Evaluation

Reproducibility materials accompanying the research manuscript by **Masoud Tavakkoli** and **Nabiollah Shiri**, Islamic Azad University, Shiraz Branch, Iran.

## Research scope

RACFormer combines parallel multi-scale convolutional feature extraction, Transformer-based sequence modeling, a learnable local–global fusion gate, and an auxiliary SNR-estimation objective. CNN, CNN-LSTM, and scaled-input Transformer baselines are used for comparison on RadioML 2016.10a.

## Dataset

RadioML 2016.10a contains 220,000 synthetic observations across 11 modulation classes and 20 SNR levels from -20 dB to +18 dB in 2-dB increments. Each observation contains 128 complex samples represented by I/Q channels.

The original RadioML file and the prepared NPZ are not redistributed here. Obtain the dataset from its legitimate source and follow the applicable terms. See [DATASET_MANIFEST.md](DATASET_MANIFEST.md) for the audited local NPZ dimensions, split integrity checks, and SHA-256.

## Experimental protocols

### Conventional split

The conventional split allocates 700/150/150 observations per class/SNR cell to training, validation, and test, respectively (154,000/33,000/33,000 observations). All SNR levels occur in all three partitions; this is not an unseen-SNR protocol.

### Interleaved unseen-SNR evaluation

Training/validation SNRs are -20, -16, -12, -8, -4, 0, 4, 8, 12, and 16 dB. Held-out test SNRs are -18, -14, -10, -6, -2, 2, 6, 10, 14, and 18 dB. The split seed is 2026; training seeds are 7, 21, 42, 77, and 123. The held-out SNR values are excluded from training, validation, checkpoint selection, and hyperparameter selection.

The supplied five-seed result archive was independently inspected. Recalculated means and sample standard deviations are recorded in [RESULTS_REPRODUCIBILITY_AUDIT.md](RESULTS_REPRODUCIBILITY_AUDIT.md). The CNN-LSTM outperforms RACFormer in each of the five paired runs; the exact two-sided Wilcoxon test gives p=0.0625 for both accuracy and macro-F1.

### Ablation

The ablation variants are full RACFormer, no Transformer, no quality head, no fusion gate, and single-scale convolution. Ablation uses training/validation data only. Values reported in the manuscript are listed in `results/paper_tables/Ablation_Reported_Manuscript_Values.csv`, explicitly marked as pending independent three-seed rerun and verification. Do not describe those results as independently reproduced yet.

## Repository contents

- `src/racformer_model.py`: RACFormer architecture.
- `src/train_racformer_conventional.py`: conventional RACFormer training.
- `src/train_racformer_ablation.py`: component ablation.
- `src/train_cnn_baseline.py`, `src/train_cnn_lstm_baseline.py`, and `src/train_scaled_transformer_baseline.py`: comparison baselines.
- `scripts/prepare_radioml_2016.py`: dataset preparation.
- `scripts/smoke_test_models.py`: parameter-count, output-shape, and backward-pass checks.\n- `scripts/generate_figures.py`: regenerates the paper figures from the tracked CSV tables.
- `scripts/run_ablation_three_seeds.ps1`: three-seed ablation runner.
- `run_unseen_snr_benchmark.py`: unseen-SNR evaluation runner.
- `scripts/run_repeated_interleaved_resume.ps1`: five-seed benchmark runner.
- `results/paper_tables/`: paper tables and confusion matrices.\n- `.github/workflows/model-smoke-test.yml`: compile, smoke-test, and figure-generation CI.
- `RESULTS_REPRODUCIBILITY_AUDIT.md`: archive and dataset audit.

The CI workflow also publishes regenerated figures as a downloadable workflow artifact. The companion reproducibility ZIP contains the three manuscript figures and the larger 97-file five-seed results archive. These larger binary artifacts have not yet been added to the GitHub file tree; use the companion ZIP or a versioned archive until they are deposited in Zenodo.

## Environment

The recorded training environment was Windows 11, Python 3.15.2, PyTorch 2.14.1+cu130, CUDA 13.0, cuDNN 9.24.0, and an NVIDIA GeForce RTX 3060 Laptop GPU. The NVIDIA driver version and a complete dependency lockfile remain to be recorded. The minimal requirements file is not a complete environment lock; install a CUDA-compatible PyTorch build separately using the official PyTorch selector.

## Release status

The public GitHub repository is https://github.com/masoud687-rgb/RACFormer-AEU.

Before journal submission:
- Audit each published source file against the exact experiment implementation used for the manuscript.
- Complete and verify the three-seed ablation rerun.
- Publish the figures and raw per-seed unseen-SNR archive with redistribution rights confirmed.
- Record the complete software environment and NVIDIA driver version.
- Select a software license with both authors' approval.
- Create a versioned release and archive it with Zenodo.
- Add the final repository URL and DOI to the manuscript Data Availability statement.

No Zenodo DOI has been issued yet. The repository is public, but the reproducibility release and submission package remain in progress.

## Citation

`CITATION.cff` provides provisional software citation metadata. Update version and release date when the first stable, versioned release is deposited.
