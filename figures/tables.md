# Tables (extracted verbatim from medrxiv_draft_v5.md, 2026-12-15)

Note: the ISIC combination conditions are reported in the text (Section 3.7.1) and Figure 3; there is no separate ISIC combination table in draft v5. Table 5 covers the PH2 combination conditions.

| Evaluation | n | Dice, mean (median; range) | Precision, mean | Recall, mean | Area ratio, mean |
|---|---:|---:|---:|---:|---:|
| Both user-interface routes | 30 | 0.893 (0.920; 0.656–0.987) | 0.976 | 0.836 | 0.861 |
| Route A: command-line agent | 16 | 0.867 (0.874; 0.656–0.987) | 0.985 | 0.788 | 0.803 |
| Route B: AI Studio | 14 | 0.923 (0.927; 0.812–0.974) | 0.966 | 0.890 | 0.927 |

**Table 1.** Single-run performance of the two-route workflow in the primary ISIC 2018 sample. Route B is the model-confirmed Nano Banana 3 subset; Route A’s model generation was not independently confirmed. Routes A and B used disjoint image subsets, so the route-specific values are descriptive and estimate neither a route effect nor a model-generation effect.

---

| API evaluation | n | Dice run 1, mean | Dice run 2, mean | Precision, mean (both runs) | Recall, mean (both runs) | Area ratio, mean (both runs) | Agreement Dice, mean (median; range) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All primary images | 30 | 0.877 | 0.891 | 0.962 | 0.827 | 0.867 | 0.940 (0.966; 0.572–0.998) |
| Initial subset (interim) | 6 | 0.876 | 0.891 | 0.949 | 0.842 | 0.900 | 0.972 (0.969; 0.942–0.996) |
| Phase 1 low-scoring stratum | 4 | 0.858 | 0.784 | 0.998 | 0.704 | 0.706 | 0.919 (0.978; 0.742–0.978) |
| Completion batch | 20 | 0.881 | 0.912 | 0.959 | 0.847 | 0.889 | 0.934 (0.965; 0.572–0.998) |

**Table 2a.** API dense-segmentation results for the 30 primary ISIC images, two runs each, completed in stages under the same prompt and configuration (Section 2.4). The initial six and Phase 1 four are strata within the 30; the completion batch is the remaining 20. Agreement is the Dice coefficient between the two predicted masks for the same image.

---

| Image | UI Dice | API run 1 Dice | API run 2 Dice | Two-run API mean | Inter-run agreement Dice |
|---|---:|---:|---:|---:|---:|
| ISIC_0010356 | 0.656 | 0.782 | 0.768 | 0.775 | 0.978 |
| ISIC_0000120 | 0.736 | 0.979 | 0.739 | 0.859 | 0.742 |
| ISIC_0010488 | 0.787 | 0.837 | 0.816 | 0.826 | 0.978 |
| ISIC_0000143 | 0.803 | 0.832 | 0.813 | 0.822 | 0.978 |
| **Mean** | **0.745** | **0.858** | **0.784** | **0.821** | **0.919** |

**Table 2.** Phase 1 API repeats for the four lowest-scoring user-interface cases. The mean inter-run agreement was lowered by the single discordant case, ISIC_0000120. No inferential test was performed for this four-case stress test.

---

| Image | UI single-run Dice | Five AI Studio run Dice values | Mean (SD; range) | Mean within-case agreement |
|---|---:|---|---:|---:|
| ISIC_0010356 | 0.656 | 0.824, 0.742, 0.718, 0.804, 0.743 | 0.766 (0.045; 0.718–0.824) | 0.939 |
| ISIC_0000120 | 0.736 | 0.740, 0.738, 0.756, 0.739, 0.740 | 0.743 (0.007; 0.738–0.756) | 0.987 |
| ISIC_0010488 | 0.787 | 0.817, 0.773, 0.851, 0.819, 0.810 | 0.814 (0.028; 0.773–0.851) | 0.963 |
| ISIC_0000143 | 0.803 | 0.841, 0.852, 0.800, 0.797, 0.819 | 0.822 (0.024; 0.797–0.852) | 0.965 |

**Table 2b.** Repeated AI Studio evaluation (Nano Banana 3 explicitly selected, fixed user-interface prompt) of the four lowest-scoring primary cases, five runs each. Within-case agreement is the mean of the 10 pairwise agreement Dice values per case, reported descriptively. This arm is separate from the API repeats in Table 2.

---

| Implementation | GT-box Dice, mean | NB-box Dice, mean | NB-box n |
|---|---:|---:|---:|
| Hugging Face port | 0.736 | 0.712 | 16 |
| SamPredictor path | 0.919 | 0.861 | 30 |
| Official `MedSAM_Inference.py` path | 0.942 | 0.868 | 30 |

**Table 3.** Implementation-condition dependence of MedSAM reference values obtained with the same official checkpoint; each condition bundles code and preprocessing differences. The Hugging Face port’s NB-box denominator was 16 because only the Route A generated masks existed when that evaluation was performed, so its NB-box mean is not directly comparable with the 30-image means.

---

| Condition | Dice, mean (median) | 95% CI | Paired difference vs Nano Banana 3 run 1 [95% CI] | Wilcoxon p | Higher in |
|---|---:|---|---|---:|---:|
| Nano Banana 3 run 1 | 0.893 (0.945) | 0.841–0.933 | — | — | — |
| Nano Banana 3 run 2 | 0.897 (0.940) | 0.849–0.935 | +0.004 [−0.003, +0.013] | 0.598 | 16/30 |
| MedSAM official, GT-box | 0.946 (0.959) | 0.935–0.956 | +0.053 [+0.015, +0.103] | 0.0076 | 21/30 |
| MedSAM official, NB-box | 0.800 (0.925) | 0.709–0.878 | −0.093 [−0.179, −0.024] | 0.047 | 11/30 |
| MedSAM SamPredictor, GT-box | 0.896 (0.914) | 0.866–0.919 | +0.003 [−0.034, +0.047] | 0.164 | 9/30 |
| MedSAM SamPredictor, NB-box | 0.791 (0.876) | 0.714–0.857 | −0.102 [−0.177, −0.041] | 0.0007 | 5/30 |

**Table 4.** PH2 external-validation results (n = 30). Paired differences are condition minus Nano Banana 3 run 1 within the same image. Combination conditions are shown in Table 5.

---

| PH2 combination condition | Dice, mean (median) | Paired difference vs Nano Banana 3 run 1 [95% CI] | Wilcoxon p | Higher in |
|---|---:|---|---:|---:|
| Official nbbox10 (primary, frozen 10% margin) | 0.803 (0.887) | −0.090 [−0.186, −0.006] | 0.022 | 7/30 |
| union_nbbox10 | 0.806 (0.887) | −0.087 [−0.181, −0.002] | 0.022 | 7/30 |
| Two-run union box (run 1 ∪ run 2 box + 10%) | 0.798 (0.875) | −0.095 [−0.188, −0.009] | 0.016 | 7/30 |
| SamPredictor nbbox10 | 0.796 (0.882) | −0.097 [−0.176, −0.026] | 0.012 | 9/30 |
| Band-constrained merge, r = 0.10 (secondary, reference-dependent) | 0.855 (0.891) | −0.038 [−0.080, +0.006] | 0.033 | 8/30 |

**Table 5.** PH2 combination results (n = 30) under the analysis specified in the dated plan. The 10% margin was selected on ISIC and frozen before PH2 combination outcomes were examined; no parameter was adjusted after these results were seen. The band radius is defined from the reference lesion area.

---
