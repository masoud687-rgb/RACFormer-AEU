# Public release checklist

- [x] Create the public GitHub repository and publish initial source files.
- [x] Add the RACFormer, CNN, CNN-LSTM, and scaled-Transformer implementations.
- [x] Add conventional training, ablation, data preparation, and unseen-SNR runners.
- [x] Publish paper result tables and row-normalized confusion matrices.
- [x] Audit the five-seed unseen-SNR archive and recalculate aggregate/per-class/per-SNR metrics.
- [x] Verify the prepared local NPZ dimensions, split disjointness, coverage, and SNR ranges.
- [x] Smoke-test all four model forward shapes, parameter counts, and a backward pass.
- [ ] Verify every committed source file against the exact experiment scripts used to generate the manuscript results.
- [ ] Complete the three-seed ablation rerun (seeds 42, 123, 2026) and verify Table 3.
- [ ] Add the three figure images and the 97-file per-seed unseen-SNR archive to a permanent public archive.
- [ ] Record the complete package lockfile and NVIDIA driver version.
- [ ] Confirm redistribution rights for the figures and result archive.
- [ ] Select a software license with both authors' approval.
- [ ] Create a versioned GitHub release.
- [ ] Archive the release with Zenodo and obtain a DOI.
- [ ] Update the manuscript Data Availability statement with the public URL and DOI.
