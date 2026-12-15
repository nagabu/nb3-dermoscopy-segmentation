# Figure captions (draft, English)

**Figure 1.** Per-case Dice against the reference mask. The ISIC sample was
evaluated through a two-route user-interface workflow: Route A (command-line
agent, n = 16; model generation not independently confirmed) and Route B
(AI Studio with Nano Banana 3 explicitly selected, n = 14). The routes were
applied to disjoint image subsets, so the ISIC mean of 0.893 is a property of
the mixed workflow, not of Nano Banana 3 alone, and the route-specific values
estimate neither a route effect nor a model-generation effect. PH2 run 1
(n = 30, Nano Banana 3 explicitly selected) is shown for external validation;
its mean (0.893) coincides numerically with the ISIC workflow mean, which is
not evidence of equivalent performance. Solid lines: means; dashed lines:
medians.

**Figure 2.** Per-case precision versus recall. Most cases lie above the
precision = recall diagonal, i.e. errors were biased toward omission of
reference lesion area (under-segmentation bias relative to the reference
masks) in both samples. Precision, recall, and related summaries are derived
from the same masks and are not independent lines of evidence. Rings mark
group means. All 60 cases are plotted, including the PH2 case with the
lowest recall (0.272). Route definitions as in Figure 1.

**Figure 3.** Inter-run agreement Dice between the two API dense-segmentation
masks for each of the 30 primary ISIC images, sorted by agreement. The API arm
was completed in stages under the same prompt and configuration: initial
subset (n = 6), Phase 1 low-scoring stratum (n = 4), and completion batch
(n = 20). Mean agreement was 0.940 and median 0.966; agreement was at least
0.90 in 25 of 30 images. Two cases collapsed: ISIC_0013592 (0.572; Dice 0.601
and 0.912, an otherwise unremarkable user-interface case) and ISIC_0000120
(0.742; Dice 0.979 and 0.739). The interim six-image subset alone (mean 0.972,
minimum 0.942) would have missed this lower tail. Agreement compares the two
predictions with each other, not with the reference mask.

**Figure 4.** Repeated AI Studio generation (Nano Banana 3 explicitly
selected, fixed user-interface prompt; five runs per image) for the four
lowest-scoring ISIC cases. Diamonds mark the original single user-interface
values. In every case the five-run mean exceeded the single value, although
the single values lay within or below the five-run ranges. No generation
showed a reproducibility collapse; ISIC_0000120 was the most stable case at a
consistently incomplete level. This arm is separate from the API repeats.

**Figure 5.** Mean Dice (bootstrap 95% CI over images) for generator–MedSAM
combination conditions. Left: ISIC (n = 30), exploratory; the 10% box-expansion
margin was selected on these images, and the nbbox10 paired difference versus
the generator alone (+0.010) had a CI spanning zero, so efficacy was not
established. The unexpanded-box union (0.901) is shown and was not the rule
frozen for PH2. Right: PH2 (n = 30), evaluation of the frozen whole-mask 10%
expansion rule, which scored below Nano Banana 3 run 1 alone (0.803 vs 0.893;
paired difference −0.090). This is a negative evaluation of this specific
frozen rule, not of combination approaches in general. The band-constrained
merge radius is defined from the reference lesion area and is a
reference-dependent exploratory comparator in both panels. Dashed lines mark
the generator-alone mean in each panel.

**Figure 6.** Post hoc audit of derived boxes on PH2 (run 1, n = 30). Each
point is one image: the larger side of the whole-mask tight bounding box as a
fraction of the corresponding image side (horizontal; a statement about one
side length, not box area) against the paired Dice difference between the
frozen nbbox10 condition and Nano Banana 3 run 1 (vertical). In 15 of 30
masks the prediction contained multiple components, and in 8 of 30 the box
exceeded 95% of the image width or height. The largest losses (e.g. IMD328,
IMD050, IMD256) co-occurred with peripheral components and oversized boxes.
This audit is observational: it does not establish that box oversizing caused
the losses, and alternative or contributing explanations were not separated.
Component filtering before box construction was not part of the dated plan
and was not tested.
