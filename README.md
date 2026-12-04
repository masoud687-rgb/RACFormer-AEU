# RACFormer for Modulation Classification: Multi-Scale Fusion, Ablation, and Unseen-SNR Evaluation

Reproducibility materials accompanying the research manuscript by **Masoud Tavakkoli** and **Nabiollah Shiri**, Islamic Azad University, Shiraz Branch, Iran.

## Research scope

RACFormer combines parallel multi-scale convolutional feature extraction, Transformer-based sequence modeling, a learnable local–global fusion gate, and an auxiliary SNR-estimation objective. CNN, CNN-LSTM, and scaled-input Transformer baselines are compared on RadioML 2016.10a.

## Dataset

RadioML 2016.10a contains 220,000 synthetic observations across 11 modulation classes and 20 SNR levels from -20 dB to +18 dB in 2-dB increments. Each observation contains 128 complex samples represented by I/Q channels.

The original RadioML file and the prepared NPZ are not redistributed here. Obtain the dataset from its legitimate source and follow the applicable terms. See [DATASET_MANIFEST.md](DATASET_MANIFEST.md) for the audited local NPZ dimensions, split integrity checks, and SHA-256.

## Experimental protocols

### Conventional split

The conventional split allocates 700/150/150 observations per class/SNR cell to training, validation, and test, respectively (154,000/33,000/33,000 observations). All SNR levels occur in all three partitions; this is not an unseen-SNR protocol.

### Interleaved unseen-SNR evaluation

Training/validation SNRs are -20, -16, -12, -8, -4, 0, 4, 8, 12, and 16 dB. Held-out test SNRs are -18, -14, -10, -6, -2, 2, 6, 10, 14, and 18 dB. The split seed is 2026; training seeds are 7, 21, 42, 77, and 123. The held-out SNR values are excluded from training, validation, checkpoint selection, and hyperparameter selection.

The supplied five-seed result archive was independently inspected. Recalculated means and sample standard deviations are recorded in [RESULTS_REPRODUCIBILITY_AUDIT.md](RESULTS_REPRODUCIBILITY_AUDIT.md). CNN-LSTM outperforms RACFormer in each of the five paired runs; the exact two-sided Wilcoxon test gives p=0.0625 for both accuracy and macro-F1.

### Ablation

The ablation variants are full RACFormer, no Transformer, no quality head, no fusion gate, and single-scale convolution. Ablation uses training/validation data only. Values reported in the manuscript are listed in [Ablation_Reported_Manuscript_Values.csv](results/paper_tables/Ablation_Reported_Manuscript_Values.csv), explicitly marked as pending independent three-seed rerun and verification. Do not describe those values as independently reproduced yet.

## Repository contents

- `src/racformer_model.py`: RACFormer architecture.
- `src/train_racformer_conventional.py`: conventional RACFormer training.
- `src/train_racformer_ablation.py`: component ablation.
- `src/train_cnn_baseline.py`, `src/train_cnn_lstm_baseline.py`, and `src/train_scaled_transformer_baseline.py`: comparison baselines.
- `scripts/prepare_radioml_2016.py`: dataset preparation.
- `scripts/smoke_test_models.py`: parameter-count, output-shape, and backward-pass checks for the four main models and five ablation variants.
- `scripts/smoke_test_unseen_snr_split.py`: synthetic test for train/validation/test SNR separation.
- `scripts/generate_figures.py`: regenerates manuscript figures from the tracked CSV tables.
- `scripts/run_ablation_three_seeds.ps1`: three-seed ablation runner, followed automatically by mean/SD aggregation and comparison with manuscript values.\n- `scripts/aggregate_ablation_results.py`: validates and aggregates all five ablation variants across seeds 42, 123, and 2026.
- `run_unseen_snr_benchmark.py`: unseen-SNR evaluation runner.
- `scripts/run_repeated_interleaved_resume.ps1`: five-seed benchmark runner.
- `results/paper_tables/`: paper tables and confusion matrices.
- `results/figures/`: three generated and tracked manuscript figures.
- `RESULTS_REPRODUCIBILITY_AUDIT.md`: audit of the supplied five-seed archive and prepared dataset.
- `.github/workflows/model-smoke-test.yml`: compile, model/split smoke tests, and figure-generation CI.

The larger 97-file per-seed unseen-SNR archive is included in the companion reproducibility ZIP and is intended for permanent archival with the first Zenodo release. It is not yet tracked in GitHub because of its size; aggregate results and paper tables are tracked here.

## Environment

The recorded training environment was Windows 11, Python 3.15.2, PyTorch 2.14.1+cu130, CUDA 13.0, cuDNN 9.24.0, and an NVIDIA GeForce RTX 3060 Laptop GPU. The NVIDIA driver version and a complete dependency lockfile remain to be recorded. The minimal requirements file is not a complete environment lock.

## Verification status

- GitHub Actions passed Python compilation, model forward/backward tests, all five ablation-variant smoke tests, synthetic unseen-SNR split checks, figure generation, and publication of the three PNG figures.
- The five-seed unseen-SNR archive and prepared NPZ have been audited; the exact regenerated unseen-SNR split indices match the archived indices.
- The independent three-seed ablation training run remains pending.
- Exact source-to-experiment provenance, a complete environment lock, and redistribution permissions remain to be finalized.

The public repository is https://github.com/masoud687-rgb/RACFormer-AEU.

## DOI and release

No Zenodo DOI has been issued yet. See [DOI_RELEASE_GUIDE.md](DOI_RELEASE_GUIDE.md) for the archival release procedure. The repository should not be cited as a finalized archival release until the remaining checks are complete.

## Citation

`CITATION.cff` provides provisional development-version metadata. Update the version and release date after the first stable, versioned release is deposited.
