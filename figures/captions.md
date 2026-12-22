# Figure captions (English)

**Figure 1.** Study design. Thirty ISIC 2018 images were generated once in
AI Studio and twice through the API. Thirty PH2 images were generated twice
in AI Studio. Accuracy, error direction, and reproducibility were measured in
both samples. MedSAM received reference-mask-derived boxes and
generated-mask-derived boxes; the generated-mask-derived box was expanded by
10% under a rule fixed on ISIC and applied unchanged to PH2.

**Figure 2.** ISIC 2018 case examples. Yellow: reference contour. Red:
generated contour. Cyan dashed: second API generation in panels e and f.
Panel a is the highest-Dice case in the sample, panel b the case closest to
the median Dice of 0.912, panel c the lowest-recall case among cases with
precision strictly 1.000 excluding panel d, and panel d the lowest-Dice case
in the sample. Panels e and f are the two cases with inter-run agreement
below 0.75. The contour in panel a shows only the largest connected
component; scoring and box construction used the full mask, including a
thin frame-like component along the image border. Images are from
ISIC 2018 under CC BY-NC 4.0.

**Figure 3.** Precision and recall for 30 ISIC and 30 PH2 cases. Rings mark
group means. The lowest PH2 recall was 0.272.

**Figure 4.** Inter-run agreement Dice between the two API masks for all 30
primary ISIC images, sorted by agreement. Mean agreement was 0.940 and
median 0.966. Two values were below 0.75: 0.572 and 0.742. Groups mark the
staged completion: initial subset (first 6 images), low-scoring cases
(4 cases selected on pre-replacement AI Studio scores), and remaining
cases (20 images).
