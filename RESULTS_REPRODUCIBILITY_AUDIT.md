# Five-seed unseen-SNR result audit

Audit date: 2026-12-04

## Source archive

The local result archive, `RACFormer_Interleaved_Results(1).zip`, was inspected and extracted for this audit. It contains 97 files: per-seed summaries, training histories, split indices, test predictions, confusion matrices, per-class metrics, per-SNR metrics, protocol metadata, and run logs. The archive contains five completed runs for each model (RACFormer and CNN-LSTM), with training seeds 7, 21, 42, 77, and 123.

The archive has not yet been uploaded to this GitHub repository. The large archive is retained in the companion reproducibility package and should be placed in a versioned archive (preferably Zenodo) after the release files are frozen.

## Protocol checks

For all ten model/seed summaries:
- The number of held-out test observations is 110,000.
- Training/validation SNR values are -20, -16, -12, -8, -4, 0, 4, 8, 12, and 16 dB.
- Held-out test SNR values are -18, -14, -10, -6, -2, 2, 6, 10, 14, and 18 dB.
- The protocol metadata explicitly records that test SNR was not used for training or model selection.
- The split seed is 2026.
- The current split-generation function was rerun on the prepared NPZ; train, validation, and test indices matched the archived arrays exactly for both models across all five seeds.

## Recalculated five-seed aggregates

Aggregates below were recalculated directly from the five archived `test_summary.json` files for each model. Standard deviations use the sample estimator (ddof=1).

| Model | Accuracy mean ± SD (%) | Macro-F1 mean ± SD (%) |
|---|---:|---:|
| RACFormer | 61.2455 ± 0.1865 | 63.0145 ± 0.2634 |
| CNN-LSTM | 62.8256 ± 0.1700 | 64.6192 ± 0.4248 |

The CNN-LSTM accuracy exceeds RACFormer in all five paired seeds. The mean accuracy difference (CNN-LSTM minus RACFormer) is 1.5802 percentage points. The exact two-sided Wilcoxon signed-rank test gives p = 0.0625 for accuracy and p = 0.0625 for macro-F1; neither reaches the 0.05 threshold.

## Per-class and per-SNR checks

The per-class precision, recall, and F1 values in `results/paper_tables/Table_3_Per_Class_Metrics.csv` were recalculated as arithmetic means over the five per-seed class metric files and match the archived means.

The per-SNR accuracies in `Table_2_Per_SNR_Accuracy.csv` were recalculated as arithmetic means over the five per-seed `per_snr_metrics.csv` files. A companion file `Table_2_Per_SNR_Accuracy_with_SD.csv` also records the sample standard deviations.

## Conventional held-out split

The prepared local NPZ was independently checked:
- X shape: [220000, 2, 128], float32.
- 11 modulation classes and 20 SNR levels (-20 to +18 dB in 2-dB increments).
- Train/validation/test sizes: 154,000 / 33,000 / 33,000.
- Split indices are mutually disjoint and cover all 220,000 examples exactly once.
- All SNR levels occur in each of the three conventional splits; this split is not an unseen-SNR protocol.

Local prepared-NPZ SHA-256:
`2dc28c977dcc89288fbe649ca1f42815cdbd8def59faabb454a65e3c28a87de7`

The original and prepared dataset files are not included in this public repository. Users must obtain the benchmark data under its applicable terms and run the preparation script.

## Code smoke tests

The four model implementations were checked on synthetic four-example batches. All produced [4,11] class logits; RACFormer produced a finite [4] auxiliary SNR output. Trainable parameter counts matched the manuscript: RACFormer 384,332; CNN 205,963; CNN-LSTM 262,603; scaled Transformer 300,171. A one-batch backward pass completed for each model and each of the five ablation variants. The interleaved split generator was checked against the full prepared NPZ and produced 93,500/16,500/110,000 train/validation/test samples with the expected disjoint SNR levels. GitHub Actions passed source compilation and the model smoke test.

## Ablation status: not yet independently verified

The manuscript reports three-seed validation results (seeds 42, 123, and 2026): Full RACFormer 60.76 ± 0.10%; no quality head 60.77 ± 0.18%; no fusion gate 60.60 ± 0.18%; single-scale CNN 60.02 ± 0.26%; and no Transformer 59.50 ± 0.51%.

These values are recorded in `Ablation_Reported_Manuscript_Values.csv` as manuscript-reported values only. The three-seed rerun has not completed, so these results must not be described as independently reproduced yet.

## Reproducibility limitations

- The RadioML dataset does not include source-run/capture IDs in the prepared NPZ; independence by source-generation run cannot be established from this file.
- The archived unseen-SNR bundle contains test predictions and metrics, but the current archive inventory does not include every training checkpoint.
- The local execution environment used for the current ablation attempt is CPU-only; the full multi-variant, three-seed ablation is computationally expensive there.

This audit is limited to checks of the supplied local archive and prepared dataset. It does not claim that all model training runs have been independently repeated.
