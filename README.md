# Does the Augmentation Family Matter? Masked-reconstruction pretraining on unlabeled hyperspectral satellite imagery

Code, result tables and manuscript source for the letter of the same title (Nishi Madaan, Renu Dhir, Nonita Sharma).

Five existing data-level augmentation families (spatial, spectral, noise, mixing, combined) are applied one at a time in masked-reconstruction pretraining of a U-Net on 25 unlabeled Orbita Hyperspectral (OHS) scenes. Each family is described by five fidelity measures (SAM, change of band means, change of band correlation, Wasserstein distance, dispersion), and the pretrained networks are fine-tuned on WHU-OHS with 10% and 1% of the labels. No new augmentation technique is claimed.

## Dataset (OHS-Aug)
Augmented, unlabeled patches (pilot sets of 500 patches per family, and the full spectral-family sets) are on Hugging Face:

**https://huggingface.co/datasets/nishi-02-1985/ohs-aug**

Please note: this link works only once the dataset is public (planned: upon acceptance of the letter). See `data/DATASET_CARD.md` for the contents, generation, fidelity measures and limits. The unlabeled source scenes are the OHS data of He et al. (Zenodo, doi:10.5281/zenodo.5642597, CC BY 4.0); the labeled WHU-OHS benchmark (Li et al., 2022) is **not** redistributed here and has to be obtained from its authors.

## Repository layout
```
src/        patching, augmentation, fidelity metrics, SSL pretraining, fine-tuning, overlap audit
scripts/    launchers for the repeated pretraining and the 1%-label fine-tuning runs
results/    per-run test mIoU tables (10% labels; 1% labels, matched seeds)
figures/    figures made from the unlabeled data and the augmented samples
paper/      LaTeX source and PDF of the letter
docs/       how to reproduce (REPRODUCE.md)
data/       dataset card
```

## Quick start
```
pip install -r requirements.txt
```
See `docs/REPRODUCE.md` for the order of the scripts, the exact pretraining and fine-tuning settings, and the scripts that still have to be copied from the machine that produced the results.

## Main settings (from the letter)
Patches 256x256 with at least 95% valid pixels (8,749); split by acquisition into 20 training and 5 validation scenes. U-Net, 7.7 M parameters; 128x128 crops, 75% masked in 16x16 blocks; 150 epochs, batch 64, AdamW, learning rate 1e-3, one-cycle schedule, bfloat16; augmentation on the fly with probability 0.5 per sample (one family per run). Fine-tuning: 150 epochs, batch 16, 256x256 crops, last epoch scored, no model selection.

## Citation
See `CITATION.cff`. A DOI will be added after acceptance.

## License
Code: MIT (see `LICENSE`). Dataset: see the dataset card (source data CC BY 4.0).
