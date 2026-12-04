# RACFormer for Modulation Classification: Multi-Scale Fusion, Ablation, and Unseen-SNR Evaluation

Reproducibility materials accompanying the original research manuscript by **Masoud Tavakkoli** and **Nabiollah Shiri**, Islamic Azad University, Shiraz Branch, Iran.

## Research scope

This project investigates automatic modulation classification (AMC) on RadioML 2016.10a. RACFormer combines parallel multi-scale convolutional feature extraction, Transformer-based sequence modeling, a learnable local–global fusion gate, and an auxiliary SNR-estimation objective. CNN, CNN-LSTM, and scaled-input Transformer baselines are used for comparison.

## Dataset

RadioML 2016.10a contains 220,000 examples across 11 modulation classes and 20 SNR levels from −20 dB to +18 dB in 2-dB increments. Each observation contains 128 complex samples represented by I/Q channels.

**The original RadioML dataset is not redistributed in this repository.** Obtain it from its legitimate source and check the applicable terms before use. Place the source pickle at `dataset/RML2016.10a_dict_optimized.pkl` for dataset preparation. The derived `radioml_2016_prepared.npz` file is also not included.

## Experimental protocols

### Conventional split

The conventional split allocates 700/150/150 observations per class/SNR cell to training, validation, and test, respectively (154,000/33,000/33,000 observations). The conventional model setup uses seed 42, batch size 64, AdamW (learning rate 1e-3, weight decay 1e-4), a maximum of 100 epochs, ReduceLROnPlateau, and early stopping.

### Interleaved unseen-SNR evaluation

Training/validation SNRs are −20, −16, −12, −8, −4, 0, 4, 8, 12, and 16 dB. Held-out test SNRs are −18, −14, −10, −6, −2, 2, 6, 10, 14, and 18 dB. The split seed is 2026; training seeds are 7, 21, 42, 77, and 123. The held-out SNR values are excluded from training, validation, checkpoint selection, and hyperparameter selection.

### Ablation

The ablation variants are the full RACFormer, no Transformer, no quality head, no fusion gate, and single-scale convolution. Ablation uses training/validation data only. **The three-seed ablation summary must be rerun and checked against the manuscript table before the repository is treated as a final reproducibility release.**

## Repository contents

- `src/racformer_model.py`: RACFormer model definition.
- `src/train_racformer_conventional.py`: conventional RACFormer training.
- `src/train_racformer_ablation.py`: seed-aware component ablation.
- `src/train_cnn_baseline.py`, `src/train_cnn_lstm_baseline.py`, and `src/train_scaled_transformer_baseline.py`: comparison baselines.
- `scripts/prepare_radioml_2016.py`: dataset preparation and split generation.
- `scripts/run_ablation_three_seeds.ps1`: three-seed ablation runner.
- `run_unseen_snr_benchmark.py`: interleaved/unseen-SNR evaluation.
- `scripts/run_repeated_interleaved_resume.ps1`: five-seed benchmark runner.
- `results/paper_tables/`: CSV tables and row-normalized confusion matrices.

The plot image files and the larger archived per-seed result bundle from the local reproducibility package have **not** yet been added to this GitHub repository. The current tracked file tree is authoritative.

## Environment

The experiment environment recorded for the project was Windows 11, Python 3.15.2, PyTorch 2.14.1+cu130, CUDA 13.0, cuDNN 9.24.0, and an NVIDIA GeForce RTX 3060 Laptop GPU. The NVIDIA driver version and a complete dependency lockfile remain to be recorded; the minimal requirements file is not a complete installation specification. Install a CUDA-compatible PyTorch build separately using the official PyTorch selector.

## Current release status

The GitHub repository is public. The following tasks remain before journal submission:

- Audit the published source files against the exact scripts used to generate the reported experiments.
- Re-run the three-seed ablation and verify the manuscript's ablation table.
- Add the figure files and archived unseen-SNR per-seed outputs after validating the artifacts and their redistribution rights.
- Add the full dependency lockfile and NVIDIA driver version.
- Select a software license with both authors' approval.
- Create a versioned release and archive it with Zenodo.
- Update the manuscript's Data Availability statement with the final repository URL and DOI once issued.

No Zenodo DOI has been issued yet. Repository URL: https://github.com/masoud687-rgb/RACFormer-AEU.

## Citation

The `CITATION.cff` file provides provisional software citation metadata. Update it with the final bibliographic details and archive DOI when the versioned release is deposited.
