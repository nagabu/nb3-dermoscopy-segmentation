# Evaluating a general-purpose image generation model for zero-shot dermoscopic lesion segmentation

Data and code for the study: **"Evaluating a general-purpose image generation
model for zero-shot dermoscopic lesion segmentation: accuracy,
reproducibility, and failure modes"** (Takashi Nagaoka, Kindai University).
A medRxiv preprint is in preparation; the DOI will be added here after posting.

We evaluated Nano Banana 3 (Google Gemini image generation model,
`gemini-nano-banana-3`) for zero-shot dermoscopic lesion segmentation.
"Zero-shot" is operational: no task-specific training, in-context examples,
or fine-tuning were performed in this study. The provider does not disclose
the model's pretraining corpus; prior exposure to the public datasets used
here therefore cannot be excluded.

## Key results (from the manuscript)

- ISIC 2018, 30 images, two-route user-interface workflow: mean Dice 0.893
  (model-confirmed AI Studio subset, 14 images: 0.923). Errors were biased
  toward under-segmentation (mean precision 0.976, mean recall 0.836).
- API mode, all 30 images x 2 runs: mean Dice 0.877 (run 1) / 0.891 (run 2);
  mean inter-run agreement 0.940 (median 0.966), at least 0.90 in 25/30
  images, with agreement collapse in 2/30 cases.
- PH2 external validation, 30 images x 2 runs: mean Dice 0.893 / 0.897,
  mean inter-run agreement 0.972.
- MedSAM comparison and a frozen box-expansion combination pipeline are
  reported in the manuscript; the combination scored 0.803 on PH2, below
  the generator alone.

## Contents

- `masks/isic_ui30/` — ISIC primary 30 user-interface prediction masks
- `masks/isic_api/` — API masks: `first6/` (initial 6 x 2),
  `phase1_low4/` (lowest-Dice 4 x 2, incl. raw outputs),
  `completion20/` + `completion20_raw/` (remaining 20 x 2),
  `hardcase/` (pre-specified hard case ISIC_0012493 x 2)
- `masks/isic_ui_repeats_low4/` — AI Studio repeats, low-Dice 4 x 5
- `masks/ph2_nb30x2/` — PH2 prediction masks, 30 x 2 (no source images)
- `masks/ph2_union/` — PH2 pixelwise union masks
- `masks/medsam_isic_combo/` — MedSAM ISIC masks by box condition
  (`gtbox`, `nbbox`, `nbbox10`, `nbbox20`, `nbbox30`)
- `scores/` — per-image scores and summary statistics (CSV/JSON)
- `prompts/` — fixed prompts used for generation
- `sampling/` — sampled image ID lists (ISIC 30, PH2 stratified 30)
- `code/` — generation and evaluation scripts (see below)
- `figures/` — manuscript figures (PNG/PDF), captions, and tables
- `MANIFEST.csv` / `MANIFEST.json` — file list with SHA-256 checksums

## Scoring protocol

Predictions were resized to the ground-truth dimensions with Lanczos
interpolation and binarised at a threshold of 127. Dice, precision, recall
(coverage), and predicted-to-ground-truth area ratio were calculated per
image. Reproducibility is the Dice coefficient between two predicted masks
for the same image.

## Reproducing

1. Obtain the source data: ISIC 2018 Task 1 training set (2,594 images)
   from the ISIC Archive, and PH2 from its distributor. Source images and
   reference masks are **not** redistributed here; PH2-derived files are
   shared only to the extent permitted by the PH2 distribution terms.
2. Select the sampled images listed in `sampling/`.
3. Generation scripts in `code/` call the Gemini API; set your own key in
   the `GEMINI_API_KEY` environment variable (no key is included here).
   Note that a stochastic generative model will not reproduce identical
   masks; the masks in this repository are the exact outputs analysed.
4. Score masks against the reference masks with the protocol above;
   `scores/` contains the per-image values reported in the manuscript.
5. `code/make_figures.py` regenerates the manuscript figures from the
   score files.

## Data sources

- ISIC 2018 Task 1 (lesion boundary segmentation), ISIC Archive.
- PH2 database (Mendonça et al.), stratified 30-image sample
  (melanoma 6, atypical nevus 12, common nevus 12); see
  `sampling/ph2_sample30.json` for the selection method.

## License

CC BY 4.0 — see `LICENSE`. Source dataset images/masks are excluded and
remain under their original terms.

## Citation

Please cite the medRxiv preprint (DOI to be added) and this repository
(https://doi.org/10.5281/zenodo.25219942).
