---
license: cc-by-4.0
task_categories:
- image-segmentation
- feature-extraction
tags:
- hyperspectral
- remote-sensing
- data-augmentation
- self-supervised-learning
- orbita-hyperspectral
size_categories:
- 1K<n<10K
---

# OHS-Aug: augmented unlabeled hyperspectral patches (pilot release)

Augmented 256 x 256 x 32 patches generated from the unlabeled Orbita Hyperspectral (OHS) scenes. Each of five augmentation families is stored as its own file, so the effect of every family can be studied alone. The data is meant for self-supervised pretraining and for studying augmentation of hyperspectral imagery. It has no labels.

**Status: pilot release.** This version holds 500 augmented patches per family, generated from training scenes only. The full set (7,001 source patches per family) is planned.

## Source data
- 25 OHS scenes, 5,056 x 5,056 pixels, 10 m, 32 bands from 466 to 940 nm, stored as uint16 (no-data = 0), QUAC-corrected.
- Patching: 256 x 256, stride 256, at least 95% valid pixels (8,749 patches).
- Split by acquisition: 20 training scenes (7,001 patches) and 5 validation scenes (1,748 patches). Augmented patches come from training scenes only.

## Files
| File | Content |
|---|---|
| `spatial.npy`, `spectral.npy`, `noise.npy`, `mixing.npy`, `combined.npy` | arrays of shape (N, 32, 256, 256), uint16 |
| `aug_meta.csv` | one row per patch: family, index, source scene, patch row and column, mixing partner, seed, parameters, operator SAM (degrees; see note below) |
| `aug_config.json` | generation settings |
| `qa_report.txt` | quality-check report |
| `sam_uniform_v2.csv` | same-position SAM for each family (500 patches; see below) |

Row `k` of `aug_meta.csv` describes patch `k` of every family file. A patch can be regenerated from its seed.

## Augmentation families
| Family | Parameters |
|---|---|
| spatial | rotation by k x 90 degrees, flip, random crop (probability 0.5) of 0.7 to 1.0 of the patch side, resized to 256 x 256 |
| spectral | band dropout with probability 0.1 to 0.3 (dropped bands interpolated from the nearest kept bands), spectral shift of up to 1 band |
| noise | per-band Gaussian noise, standard deviation 0.01 to 0.05 of the band standard deviation |
| mixing | CutMix box covering 0.2 to 0.5 of the patch side, pasted from a patch of a different scene |
| combined | spatial, then spectral, then mixing |

## Fidelity and diversity of each family (pilot of 500 patches)
| Family | SAM, same position (deg) | Pixels changed (%) | Mean shift (%) | Correlation change | Wasserstein W | Diversity gain (%) |
|---|---|---|---|---|---|---|
| spatial | 9.35 | 99.8 | 1.0 | 0.0006 | 0.059 | -0.03 |
| spectral | 6.01 | 99.8 | 6.2 | 0.0023 | 0.098 | -0.16 |
| noise | 1.17 | 100 | 0.0 | 0.0005 | 0.013 | -0.28 |
| mixing | 7.58 | 34.5 | 24.1 | 0.0094 | 1.269 | +4.25 |
| combined | 15.09 | 100 | 27.1 | 0.0098 | 1.272 | +4.53 |

**SAM (same position)** is the mean spectral angle between a source pixel and the pixel at the same position in the augmented patch. Geometric operators therefore include the displacement of pixels (spatial 9.35 degrees reflects moved pixels, not distorted spectra), and unchanged pixels count as 0 degrees. For mixing, 34.5% of the pixels change, by 22.2 degrees on average where the box is pasted (7.58 degrees over all pixels). "Pixels changed" is the share of pixels with an angle above 0.01 degrees. Mean shift is the change of the band means. Correlation change is the mean absolute difference between the band-to-band correlation matrices. W is the mean one-dimensional Wasserstein distance over principal components of a per-patch embedding. Diversity gain is the relative change of the mean pairwise distance of the set.

**Note on `aug_meta.csv`.** The `sam_deg` column was written by each operator while generating the patch: it is the same-position angle for spectral and noise, but 0 by construction for mixing, the bilinear-vs-nearest resampling effect only for spatial, and the spectral step only for combined. The `SAM_deg` column of `table1_real.csv` holds the same operator values. Use the table above or `sam_uniform_v2.csv` for the same-position values.

## Samples
Each row is one source patch (true colour, bands 14/7/2) followed by its version from every family.

[Original and augmented patches](https://huggingface.co/datasets/nishi-02-1985/ohs-aug/blob/main/samples/fig_aug_qual.png)

## Known limits
- Pixel values are stored integers. The file header names a reflectance scale factor of 10,000 and also radiance units, so the physical scale is not confirmed.
- Validation scenes cover only two acquisitions.
- A small share of augmented patches can be close to their source (for example a rotation of a very uniform patch); see `aug_meta.csv` and `qa_report.txt`.
- Mixing partners are not filtered for shadow, water or very bright surfaces, so some pasted boxes are very dark or saturated.
- The fidelity measures are spectral and statistical; they do not measure spatial artefacts such as the border of a pasted box.

## License and attribution
CC BY 4.0. The source scenes are the unlabeled Orbita Hyperspectral (OHS) data released by He et al. (Zenodo, 2021, doi:10.5281/zenodo.5642597; see also He et al., IEEE Transactions on Neural Networks and Learning Systems, 2022, doi:10.1109/TNNLS.2021.3056181). Please cite that work. The labeled WHU-OHS benchmark (Li et al., Int. J. Applied Earth Observation and Geoinformation, 2022, doi:10.1016/j.jag.2022.103022) is not part of this release.
