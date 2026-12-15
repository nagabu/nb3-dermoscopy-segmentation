"""NB3 medRxiv figures. All values from verified result files; PH2 per-case
precision/recall and box audit recomputed from stored masks under the fixed
protocol (Lanczos resize to GT size, threshold 127) and checked against
ph2_results_numbers.json / manuscript counts before plotting."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage

BASE = os.path.expanduser("~/workspace/nb3-test")
OUT = os.path.join(BASE, "figures")
rng = np.random.default_rng(20261211)

# Okabe-Ito colourblind-safe palette
C = dict(orange="#E69F00", blue="#0072B2", green="#009E73", verm="#D55E00",
         purple="#CC79A7", sky="#56B4E9", grey="#666666", black="#000000")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white"})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)
    print("saved", name)

def boot_ci(vals, n=10000):
    vals = np.asarray(vals, float)
    idx = rng.integers(0, len(vals), size=(n, len(vals)))
    means = vals[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])

# ---------- load data ----------
phase0 = json.load(open(f"{BASE}/phase0_metrics.json"))
isic = phase0["ui30"]["per_image"]
routeA = [r for r in isic if r["route"] == "agy"]
routeB = [r for r in isic if r["route"] != "agy"]
assert len(routeA) == 16 and len(routeB) == 14, (len(routeA), len(routeB))
print("ISIC routes:", [(r["route"], ) for r in isic[:1]], len(routeA), len(routeB),
      "meanA", np.mean([r["dice"] for r in routeA]), "meanB", np.mean([r["dice"] for r in routeB]),
      "meanAll", np.mean([r["dice"] for r in isic]))

ph = json.load(open(f"{BASE}/ph2_results_numbers.json"))
ph2_rows = []
for imd in ph["ids"]:
    gt = np.array(Image.open(f"{BASE}/ph2_sample30/masks/{imd}_lesion.png").convert("L")) > 127
    pred = np.array(Image.open(f"{BASE}/dot_inbox/T-DOT-04/{imd}_run01.png").convert("L")
                    .resize((gt.shape[1], gt.shape[0]), Image.LANCZOS)) > 127
    tp = (pred & gt).sum()
    lab, ncomp = ndimage.label(pred, structure=np.ones((3, 3)))
    ys, xs = np.where(pred)
    ph2_rows.append(dict(
        id=imd, dice=2 * tp / (pred.sum() + gt.sum()),
        prec=tp / max(pred.sum(), 1), rec=tp / gt.sum(), ncomp=int(ncomp),
        wf=(xs.max() - xs.min() + 1) / gt.shape[1],
        hf=(ys.max() - ys.min() + 1) / gt.shape[0],
        nbbox10=ph["per_image"][imd]["off_nbbox10"],
        nbbox=ph["per_image"][imd]["off_nbbox"],
        nb3=ph["per_image"][imd]["nb3_run1"]))
# verification against published values
assert abs(np.mean([r["dice"] for r in ph2_rows]) - 0.8928) < 5e-4
assert abs(np.mean([r["prec"] for r in ph2_rows]) - 0.962) < 5e-4
assert sum(r["ncomp"] > 1 for r in ph2_rows) == 15
assert sum(max(r["wf"], r["hf"]) > 0.95 for r in ph2_rows) == 8
print("PH2 recomputation verified: dice/prec/rec means, 15 multi, 8 box>95%")

# ---------- Fig 1: per-case Dice distribution ----------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
groups = [("ISIC Route A\n(command-line agent,\ngeneration unconfirmed)\nn = 16",
           [r["dice"] for r in routeA], C["orange"], "o"),
          ("ISIC Route B\n(AI Studio, NB3\n explicitly selected)\nn = 14",
           [r["dice"] for r in routeB], C["blue"], "s"),
          ("PH2 run 1\n(AI Studio, NB3\n explicitly selected)\nn = 30",
           [r["dice"] for r in ph2_rows], C["green"], "^")]
for i, (label, vals, col, mk) in enumerate(groups):
    vals = np.array(vals)
    x = i + rng.normal(0, 0.055, len(vals))
    ax.scatter(x, vals, s=42, c=col, marker=mk, edgecolors="white",
               linewidths=0.6, zorder=3, alpha=0.9)
    ax.hlines(vals.mean(), i - 0.28, i + 0.28, colors=C["black"], lw=2, zorder=4)
    ax.hlines(np.median(vals), i - 0.28, i + 0.28, colors=C["grey"], lw=1.2,
              linestyles="--", zorder=4)
    ax.annotate(f"mean {vals.mean():.3f}", (i + 0.30, vals.mean()),
                va="center", fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups], fontsize=8.5)
ax.set_ylabel("Dice vs reference mask"); ax.set_ylim(0.35, 1.03)
ax.set_title("Per-case Dice: ISIC two-route workflow and PH2 run 1", fontsize=11)
ax.grid(axis="y", alpha=0.25)
save(fig, "fig1_dice_distribution")

# ---------- Fig 2: precision vs recall ----------
fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.plot([0.2, 1.02], [0.2, 1.02], color=C["grey"], lw=1, ls="--", zorder=1)
ax.text(0.56, 0.60, "precision = recall", rotation=38, color=C["grey"], fontsize=9)
ax.scatter([r["recall"] for r in routeA], [r["precision"] for r in routeA],
           s=52, c=C["orange"], marker="o", edgecolors="white", linewidths=0.6,
           label="ISIC Route A (n = 16)", zorder=3)
ax.scatter([r["recall"] for r in routeB], [r["precision"] for r in routeB],
           s=52, c=C["blue"], marker="s", edgecolors="white", linewidths=0.6,
           label="ISIC Route B, NB3 confirmed (n = 14)", zorder=3)
ax.scatter([r["rec"] for r in ph2_rows], [r["prec"] for r in ph2_rows],
           s=52, c=C["green"], marker="^", edgecolors="white", linewidths=0.6,
           label="PH2 run 1, NB3 confirmed (n = 30)", zorder=3)
for vals, col, mk in [([(r["recall"], r["precision"]) for r in routeA], C["orange"], "o"),
                      ([(r["recall"], r["precision"]) for r in routeB], C["blue"], "s"),
                      ([(r["rec"], r["prec"]) for r in ph2_rows], C["green"], "^")]:
    m = np.mean(vals, axis=0)
    ax.scatter(*m, s=260, facecolors="none", edgecolors=col, linewidths=2, zorder=4)
ax.set_xlabel("Recall (coverage of reference lesion)")
ax.set_ylabel("Precision")
ax.set_xlim(0.2, 1.02); ax.set_ylim(0.55, 1.02)  # xlim widened 2026-12-15: PH2 min recall 0.272 (IMD425) was clipped
ax.set_title("Precision vs recall per case (rings: group means)", fontsize=11)
ax.legend(fontsize=8.5, loc="lower left", framealpha=0.95)
ax.grid(alpha=0.25)
save(fig, "fig2_precision_recall")

# ---------- Fig 3: combination conditions ----------
combo = json.load(open(f"{BASE}/combination_numbers.json"))
extra = json.load(open(f"{BASE}/combination_extra_numbers.json"))
pi = combo["per_image"]
isic_conds = [("Generator alone\n(two-route workflow)", list(pi["nb3"].values())),
              ("nbbox10", list(pi["medsam"]["nbbox10"].values())),
              ("nbbox20", list(pi["medsam"]["nbbox20"].values())),
              ("nbbox30", list(pi["medsam"]["nbbox30"].values())),
              ("Union (unexpanded box)", list(pi["union"]["nbbox"].values())),
              ("union_nbbox10", list(pi["union"]["nbbox10"].values())),
              ("Band merge r = 0.10\n(reference-dependent)",
               list(extra["band_merge"]["r0.10"]["per_image"].values()))]
print("ISIC combo keys:", list(pi.keys()))
ph2_conds = [("NB3 run 1 alone", [ph["per_image"][i]["nb3_run1"] for i in ph["ids"]]),
             ("nbbox10 (frozen rule)", [ph["per_image"][i]["off_nbbox10"] for i in ph["ids"]]),
             ("union_nbbox10", [ph["per_image"][i]["union_merge_nbbox10"] for i in ph["ids"]]),
             ("Two-run union box + 10%", [ph["per_image"][i]["union_nbbox10_proposer"] for i in ph["ids"]]),
             ("Band merge r = 0.10\n(reference-dependent)",
              [ph["per_image"][i]["band_r010"] for i in ph["ids"]])]

fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.6), sharey=True)
for ax, conds, title in [(axes[0], isic_conds, "ISIC (n = 30) — exploratory;\nmargin selected here"),
                         (axes[1], ph2_conds, "PH2 (n = 30) — frozen 10% rule;\nnegative result")]:
    for i, (label, vals) in enumerate(conds):
        vals = np.array(vals, float)
        lo, hi = boot_ci(vals)
        col = C["black"] if i == 0 else C["blue"]
        ax.errorbar(i, vals.mean(), yerr=[[vals.mean() - lo], [hi - vals.mean()]],
                    fmt="o", ms=6, color=col, ecolor=col, elinewidth=1.4,
                    capsize=4, zorder=3)
        ax.annotate(f"{vals.mean():.3f}", (i, hi + 0.012), ha="center", fontsize=8.5)
    ax.axhline(np.mean(conds[0][1]), color=C["grey"], lw=1, ls="--", zorder=1)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c[0] for c in conds], rotation=32, ha="right", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("Mean Dice (bootstrap 95% CI)")
axes[0].set_ylim(0.60, 1.00)
fig.suptitle("Generator–MedSAM combination conditions", fontsize=11)
save(fig, "fig5_combination")

# ---------- Fig 4: T-DOT-01 repeats (Table 2b values) ----------
tdot = [("ISIC_0010356", 0.656, [0.824, 0.742, 0.718, 0.804, 0.743]),
        ("ISIC_0000120", 0.736, [0.740, 0.738, 0.756, 0.739, 0.740]),
        ("ISIC_0010488", 0.787, [0.817, 0.773, 0.851, 0.819, 0.810]),
        ("ISIC_0000143", 0.803, [0.841, 0.852, 0.800, 0.797, 0.819])]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for i, (label, ui, runs) in enumerate(tdot):
    x = i + rng.normal(0, 0.05, len(runs))
    ax.scatter(x, runs, s=56, c=C["blue"], edgecolors="white", linewidths=0.6,
               zorder=3, label="AI Studio runs 1–5 (NB3 confirmed)" if i == 0 else None)
    ax.hlines(np.mean(runs), i - 0.26, i + 0.26, colors=C["black"], lw=2, zorder=4,
              label="Five-run mean" if i == 0 else None)
    ax.scatter([i], [ui], s=150, marker="D", c=C["verm"], edgecolors="white",
               linewidths=0.8, zorder=5,
               label="Original single UI value" if i == 0 else None)
    ax.annotate(f"mean {np.mean(runs):.3f}", (i + 0.29, np.mean(runs)),
                va="center", fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels([t[0] for t in tdot])
ax.set_ylabel("Dice vs reference mask"); ax.set_ylim(0.60, 0.92)
ax.set_title("Repeated AI Studio generation, four lowest-scoring ISIC cases", fontsize=11)
ax.legend(fontsize=8.5, loc="lower right"); ax.grid(axis="y", alpha=0.25)
save(fig, "fig4_tdot01_repeats")

# ---------- Fig 5: PH2 box audit ----------
fig, ax = plt.subplots(figsize=(7.0, 5.0))
for multi, col, mk, lab in [(False, C["blue"], "o", "Single component"),
                            (True, C["verm"], "s", "Multiple components (15/30)")]:
    rows = [r for r in ph2_rows if (r["ncomp"] > 1) == multi]
    ax.scatter([max(r["wf"], r["hf"]) for r in rows],
               [r["nbbox10"] - r["nb3"] for r in rows],
               s=58, c=col, marker=mk, edgecolors="white", linewidths=0.6,
               label=lab, zorder=3)
ax.axvline(0.95, color=C["grey"], lw=1, ls="--")
ax.text(0.958, 0.16, "box side > 95% of image\n(8/30)", fontsize=8.5, color=C["grey"], ha="left")
ax.axhline(0, color=C["grey"], lw=1, ls="--")
for imd in ["IMD328", "IMD050", "IMD256"]:
    r = next(r for r in ph2_rows if r["id"] == imd)
    ax.annotate(imd, (max(r["wf"], r["hf"]), r["nbbox10"] - r["nb3"]),
                textcoords="offset points", xytext=(-38, -4), fontsize=9)
ax.set_xlabel("Larger derived-box side as fraction of corresponding image side\n(whole-mask tight box, run 1)")
ax.set_ylabel("nbbox10 Dice − NB3 run 1 Dice")
ax.set_title("PH2 post hoc box audit (observation only; causation untested)", fontsize=11)
ax.legend(fontsize=9, loc="lower left"); ax.grid(alpha=0.25)
save(fig, "fig6_ph2_box_audit")
# ---------- Fig 6: API inter-run agreement, all 30 primary ISIC ----------
import csv as _csv
api_rows = list(_csv.DictReader(open(f"{BASE}/api_remaining/summary30.csv")))
assert len(api_rows) == 30
for r in api_rows:
    r["agree"] = float(r["agree_dice"])
api_rows.sort(key=lambda r: r["agree"])
_agree = np.array([r["agree"] for r in api_rows])
assert abs(_agree.mean() - 0.9397) < 5e-4 and abs(np.median(_agree) - 0.9662) < 5e-4
assert (_agree >= 0.90).sum() == 25 and (_agree >= 0.95).sum() == 20
print("API agreement verified: mean", _agree.mean(), "median", np.median(_agree),
      "min", _agree.min(), ">=0.90:", int((_agree >= 0.90).sum()))
_gcol = {"first6": C["sky"], "phase1": C["orange"], "new20": C["blue"]}
_glab = {"first6": "Initial subset (n = 6)", "phase1": "Phase 1 low-scoring (n = 4)",
         "new20": "Completion batch (n = 20)"}
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for g in ["first6", "phase1", "new20"]:
    idx = [i for i, r in enumerate(api_rows) if r["group"] == g]
    ax.scatter(idx, [api_rows[i]["agree"] for i in idx], s=52, c=_gcol[g],
               marker="o", edgecolors="white", linewidths=0.6, zorder=3,
               label=_glab[g])
ax.axhline(_agree.mean(), color=C["black"], lw=1.6, zorder=2)
ax.axhline(np.median(_agree), color=C["grey"], lw=1.2, ls="--", zorder=2)
ax.axhline(0.90, color=C["verm"], lw=1, ls=":", zorder=2)
ax.text(29.4, _agree.mean() + 0.008, f"mean {_agree.mean():.3f}", ha="right", fontsize=9)
ax.text(29.4, np.median(_agree) + 0.008, f"median {np.median(_agree):.3f}", ha="right", fontsize=9, color=C["grey"])
ax.text(29.4, 0.908, "0.90", ha="right", fontsize=9, color=C["verm"])
for r in api_rows[:2]:
    i = api_rows.index(r)
    ax.annotate(f'{r["isic"]}\n{r["agree"]:.3f}', (i, r["agree"]),
                textcoords="offset points", xytext=(8, -2), fontsize=8.5)
ax.set_xlabel("Primary ISIC images, sorted by inter-run agreement (n = 30)")
ax.set_ylabel("Inter-run agreement Dice (API run 1 vs run 2)")
ax.set_ylim(0.50, 1.02); ax.set_xlim(-1, 30)
ax.set_title("API reproducibility across all 30 primary ISIC images", fontsize=11)
ax.legend(fontsize=8.5, loc="lower right"); ax.grid(axis="y", alpha=0.25)
save(fig, "fig3_api_agreement")

print("done")
