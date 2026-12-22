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

- ISIC 2018, 30 images, AI Studio single generation: mean Dice 0.896
  (median 0.912). Errors were biased toward under-segmentation
  (mean precision 0.976, mean recall 0.841; predicted area smaller than the
  reference in 25/30 cases).
- API mode, all 30 images x 2 runs: case-mean Dice 0.884 (median 0.892);
  mean inter-run agreement 0.940 (median 0.966), with agreement collapse
  (below 0.75) in 2/30 cases.
- PH2 external sample, 30 images x 2 AI Studio runs: mean Dice 0.893 / 0.897,
  mean inter-run agreement 0.972, no collapse.
- MedSAM with reference-mask-derived boxes: Dice 0.942 (ISIC) / 0.946 (PH2).
  With unprocessed generated-mask-derived boxes (no component removal):
  0.856 / 0.800. A frozen 10% box-expansion pipeline scored 0.900 on ISIC
  and 0.803 on PH2, below the generator alone on PH2.

## Mask replacement disclosure (2026-12-17)

Sixteen of the 30 ISIC AI Studio masks were initially generated through an
agent route whose model generation could not be confirmed. On 2026-12-17
those 16 images were regenerated in AI Studio with Nano Banana 3 explicitly
selected and the same fixed prompt, and all reported ISIC values use the
regenerated masks. Pre-replacement values (mixed-route 30: Dice 0.893,
precision 0.976, recall 0.836; model-confirmed 14: Dice 0.923) and the
superseded masks are retained in `masks/isic_ui30_superseded16/` and
`scores/superseded_pre_regen/` for audit. The replacement changed one
exploratory result: the paired difference for the pixelwise union of the
generated mask with the unexpanded MedSAM mask moved from +0.008
(95% CI +0.003 to +0.014, p = 0.00006) before replacement to -0.006
(95% CI -0.038 to +0.013, p = 0.0007) after replacement. The union still
beat the generated model alone in 22 of 30 images; the mean drop was driven
by one image (ISIC_0000029) whose generated mask contains a thin frame-like
component along the image border, expanding the bounding box to the whole
image. Excluding that image in a post hoc analysis, the paired difference
was +0.008 (95% CI +0.003 to +0.014). The four low-scoring cases used for repeated
generation were selected on pre-replacement scores and all four had
model-unconfirmed original masks.

The hard case ISIC_0012493 is an exploratory case selected because
under-segmentation was observed in a low-contrast lesion; it was not
pre-specified and is analysed separately from the primary 30 images. Its
API inter-run agreement was 0.721, below the 0.75 collapse definition, but
as a single exploratory case it is not included in the collapse-rate
estimate.

## Contents

- `masks/isic_ui30/` — ISIC primary 30 AI Studio prediction masks
  (post-replacement; the masks analysed in the manuscript)
- `masks/isic_ui30_superseded16/` — superseded agent-route masks (audit only)
- `masks/isic_api/` — API masks: `first6/` (initial 6 x 2),
  `phase1_low4/` (low-scoring 4 x 2, incl. raw outputs),
  `completion20/` + `completion20_raw/` (remaining 20 x 2),
  `hardcase/` (exploratory hard case ISIC_0012493 x 2)
- `masks/isic_ui_repeats_low4/` — AI Studio repeats, low-scoring 4 x 5
- `masks/ph2_nb30x2/` — PH2 prediction masks, 30 x 2 (no source images)
- `masks/ph2_union/` — PH2 pixelwise union masks
- `masks/medsam_isic_combo/` — MedSAM ISIC masks by box condition
  (`gtbox`, `nbbox`, `nbbox10`, `nbbox20`, `nbbox30`), post-replacement
- `scores/` — per-image scores and summary statistics (CSV/JSON);
  `scores/superseded_pre_regen/` holds pre-replacement score files.
  `scores/medsam_results.json` is retained at top level because it is the
  source of the manuscript's Hugging Face MedSAM port value (Dice 0.736);
  note that its generated-box values derive from the pre-replacement masks
- `prompts/` — fixed prompts used for generation
- `sampling/` — sampled image ID lists (ISIC 30, PH2 stratified 30)
- `code/` — generation and evaluation scripts (see below)
- `figures/` — manuscript Figures 1-4 (PNG/PDF) and captions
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
5. `code/regen_fig_v27.py` and `code/regen_fig_v23.py` regenerate the
   manuscript figures from the stored masks and scores.
   `code/make_figures.py` and `code/combo_extra_analysis.py` are legacy
   pre-replacement analysis scripts; they read
   `scores/superseded_pre_regen/combination_numbers.json` in the original
   layout and are kept for audit, not for reproducing manuscript values.

## Data sources

- ISIC 2018 Task 1 (lesion boundary segmentation), ISIC Archive.
- PH2 database (Mendonça et al.), stratified 30-image sample
  (melanoma 6, atypical nevus 12, common nevus 12); see
  `sampling/ph2_sample30.json` for the selection method.

## License

CC BY 4.0 — see `LICENSE`. Source dataset images/masks are excluded and
remain under their original terms. Figure 2 reproduces ISIC 2018 images
under CC BY-NC 4.0; those images are not covered by the CC BY licence
applied to this repository.

## Citation

Please cite the medRxiv preprint (DOI to be added) and this repository
(concept DOI https://doi.org/10.5281/zenodo.25219941, always resolving to the latest version).
