# Reproducing the study

All paths in the launcher scripts (`/workspace/...`) are those of the machine that produced the results; change them for your machine.

## Data
1. Unlabeled OHS scenes: `src/dl_zenodo_v1.py` (Zenodo doi:10.5281/zenodo.5642597).
2. WHU-OHS (labeled): obtain from its authors (Li et al., 2022); `src/inspect_whuohs_v2.py` checks the layout.

## Order of the scripts
1. `src/patch_ohs_v2.py` : cut 256x256 patches, screen (at least 95% valid pixels, non-zero in bands 1, 17 and 32), split by acquisition.
2. `src/stats_ohs_v1.py` : statistics of the unlabeled data.
3. `src/augment_ohs_v2.py` : the augmentation families (also used on the fly by `src/ohs_data_v1.py`); generates stored augmented sets.
4. `src/metrics_ohs_v1.py` : the five fidelity measures (SAM, band means, band correlation, Wasserstein, dispersion).
5. `src/qa_aug_v1.py` : quality check of the augmented samples.
6. `src/ssl_pretrain_v2.py` : masked-reconstruction pretraining. Example (as in `scripts/run_ssl_repeats_v1.sh`):
   ```
   python3 -I src/ssl_pretrain_v2.py --data <unlabeled_dir> --index <index_dir> --out <out_dir> \
     --families spectral --p-aug 0.5 --drop-mode interp --crop 128 --block 16 --mask-ratio 0.75 \
     --epochs 150 --batch 64 --lr 0.001 --base 64 --seed 0
   ```
   Use `--families none` for original-only pretraining.
7. `src/finetune_whuohs_v2.py` : fine-tuning and mIoU scoring (`--init scratch` or the `last.pt` of step 6; `--label-frac 0.1` or `0.01`; `--seed`). 1%-label runs: `scripts/run_ft1p_v1.sh`.
8. Overlap audit between unlabeled scenes and test tiles: `src/scene_footprints_v1.py`, `src/footprint_match_v1.py`, `src/footprint_match_summary_v1.py`, `src/verify_overlap_v1.py`. Thresholds used in the confirmation step (defaults of the script): normalized cross-correlation peak >= 0.40, margin over the second peak >= 0.08, position error <= 8 px (second pass, bands 4-10 at factor 2).
9. `src/size_test_v1.py` : size test used in the analysis of object size.

## Results
`results/ft_results_10pct.csv` (columns: run, val, test, oa, fam, pt, ft) and `results/ft_results_1pct_matched.csv` hold the per-run mIoU values behind the tables of the letter.

## Still to be copied from the machine that produced the results
These scripts were run on that machine and are not part of this snapshot. Copy them into `scripts/` before publishing:
- `/workspace/runs/zs_full/sam_uniform_v2.py` (same-position SAM)
- `/workspace/runs/zs_full/paired_ci_v1.py` (paired confidence intervals)
- `/workspace/runs/zs_full/cov1p_v1.py` (1%-label class coverage)
- `/workspace/runs/zs_full/size_dist_analysis_v1.py` (boundary-distance and region-size analysis)
- `/workspace/runs/zs_full/run_ssl_repeats_v2.sh` (the launcher actually used for the repeated pretraining; `scripts/run_ssl_repeats_v1.sh` is its earlier version)

## Software and hardware
Add: Python and PyTorch versions, GPU model (from the machine that produced the results).
