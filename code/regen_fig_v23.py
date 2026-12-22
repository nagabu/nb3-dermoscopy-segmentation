"""Regenerate manuscript Fig2 (case panel) and Fig3 (precision-recall)
with regenerated Route A masks / new UI30 aggregate. 2026-12-17 v23.

Case selection re-applied to new UI30 (all AI Studio, NB3 confirmed):
 (a) highest Dice, (b) closest to median Dice,
 (c) precision == 1.000 with lowest recall excluding (d),
 (d) lowest Dice, (e)(f) API collapse cases (unchanged).
Old selection was route-restricted (Route B for a-c, Route A for d)
because Route A model generation was unconfirmed; that restriction
no longer applies, hence a/b/c change. See figures_log.md.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage

BASE = os.path.expanduser("~/workspace/nb3-test")
OUT = os.path.join(BASE, "figures")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white"})
C = dict(blue="#0072B2", green="#009E73", grey="#666666")

# ---- new UI30 table ----
old = json.load(open(f"{BASE}/phase0_metrics.json"))["ui30"]["per_image"]
regen = {r["image_id"]: r for r in
         json.load(open(f"{BASE}/route_a_regen/score_summary.json"))["per_image"]}
rows = []
for r in old:
    if r["isic"] in regen:
        g = regen[r["isic"]]
        rows.append(dict(id=r["isic"], dice=g["dice"], prec=g["precision"],
                         rec=g["recall"], src="regen"))
    else:
        rows.append(dict(id=r["isic"], dice=r["dice"], prec=r["precision"],
                         rec=r["recall"], src="routeB"))
assert len(rows) == 30
med = float(np.median([r["dice"] for r in rows]))
print(f"new UI30 mean dice {np.mean([r['dice'] for r in rows]):.4f} median {med:.4f} "
      f"prec {np.mean([r['prec'] for r in rows]):.4f} rec {np.mean([r['rec'] for r in rows]):.4f}")
a = max(rows, key=lambda r: r["dice"])
d = min(rows, key=lambda r: r["dice"])
b = min(rows, key=lambda r: abs(r["dice"] - med))
c = min([r for r in rows if r["prec"] == 1.0 and r["id"] != d["id"]],
        key=lambda r: r["rec"])
print("selected a", a, "\nb", b, "\nc", c, "\nd", d)
assert (a["id"], b["id"], c["id"], d["id"]) == (
    "ISIC_0000029", "ISIC_0013617", "ISIC_0010488", "ISIC_0010356")

def load_mask(path, shape):
    return np.array(Image.open(path).convert("L")
                    .resize((shape[1], shape[0]), Image.LANCZOS)) > 127

def ui_mask_path(row):
    if row["src"] == "regen":
        return f"{BASE}/route_a_regen/{row['id']}_run01.png"
    return f"{BASE}/pred/{row['id']}_pred.png"

def score(pred, gt):
    tp = (pred & gt).sum()
    return (2 * tp / (pred.sum() + gt.sum()), tp / max(pred.sum(), 1),
            tp / gt.sum())

# verify panel masks reproduce recorded scores
for row in [a, b, c, d]:
    gt = np.array(Image.open(f"{BASE}/gt/{row['id']}.png").convert("L")) > 127
    pred = load_mask(ui_mask_path(row), gt.shape)
    dice, prec, rec = score(pred, gt)
    print(row["id"], "recomputed", round(dice, 4), round(prec, 4), round(rec, 4),
          "recorded", round(row["dice"], 4), round(row["prec"], 4), round(row["rec"], 4))
    assert abs(dice - row["dice"]) < 2e-3 and abs(rec - row["rec"]) < 2e-3

panels = [
    ("(a) Highest Dice", a, None),
    ("(b) Near-median Dice", b, None),
    ("(c) Under-segmentation", c, None),
    ("(d) Lowest Dice", d, None),
    ("(e) API collapse", dict(id="ISIC_0013592"), "api"),
    ("(f) API collapse", dict(id="ISIC_0000120"), "api"),
]
api_info = {  # from api_remaining/summary30.csv, unchanged
    "ISIC_0013592": dict(dice=(0.601, 0.912), agree=0.572,
                         r1=f"{BASE}/api_remaining/ISIC_0013592_r1.png",
                         r2=f"{BASE}/api_remaining/ISIC_0013592_r2.png"),
    "ISIC_0000120": dict(dice=(0.979, 0.739), agree=0.742,
                         r1=f"{BASE}/phase1/ISIC_0000120_r1.png",
                         r2=f"{BASE}/phase1/ISIC_0000120_r2.png"),
}

fig, axes = plt.subplots(6, 2, figsize=(7.2, 13.5))
for i, (label, row, kind) in enumerate(panels):
    img = np.array(Image.open(f"{BASE}/images/{row['id']}.jpg").convert("RGB"))
    gt = np.array(Image.open(f"{BASE}/gt/{row['id']}.png").convert("L")) > 127
    axL, axR = axes[i]
    axL.imshow(img); axL.set_axis_off()
    prefix = "Image: " if i == 0 else ""
    axL.set_title(f"{prefix}{label}\n{row['id']}", loc="left", fontsize=10)
    axR.imshow(img); axR.set_axis_off()
    axR.contour(gt, levels=[0.5], colors=["yellow"], linewidths=[2.2])
    if kind == "api":
        info = api_info[row["id"]]
        for key, col, ls in [("r1", "red", "-"), ("r2", "cyan", "--")]:
            m = load_mask(info[key], gt.shape)
            axR.contour(m, levels=[0.5], colors=[col], linewidths=[2.2],
                        linestyles=[ls])
        title = (f"Dice {info['dice'][0]:.3f} / {info['dice'][1]:.3f},\n"
                 f"agreement {info['agree']:.3f}")
    else:
        m = load_mask(ui_mask_path(row), gt.shape)
        # contour of largest component only for display (panel a mask also
        # contains a thin border-frame component, 1.0% of mask pixels;
        # scores above are whole-mask values, unchanged)
        lab, ncomp = ndimage.label(m, structure=np.ones((3, 3)))
        if ncomp > 1:
            sizes = ndimage.sum(m, lab, range(1, ncomp + 1))
            m = lab == (int(np.argmax(sizes)) + 1)
        axR.contour(m, levels=[0.5], colors=["red"], linewidths=[2.2])
        title = (f"Dice {row['dice']:.3f}, precision {row['prec']:.3f},\n"
                 f"recall {row['rec']:.3f}")
    if i == 0:
        title = "Contours: " + title
    axR.set_title(title, loc="left", fontsize=10)

from matplotlib.lines import Line2D
fig.legend(handles=[
    Line2D([0], [0], color="yellow", lw=2.5, label="Reference mask"),
    Line2D([0], [0], color="red", lw=2.5, label="Generated mask / API run 1"),
    Line2D([0], [0], color="cyan", lw=2.5, ls="--", label="API run 2"),
], loc="lower center", ncol=3, frameon=False, fontsize=9.5)
fig.tight_layout(rect=[0, 0.02, 1, 1])
fig.savefig(f"{OUT}/fig1_case_examples.png", dpi=220)
fig.savefig(f"{OUT}/fig1_case_examples.pdf")
plt.close(fig)
print("saved fig1_case_examples (manuscript Fig 2)")

# ---- manuscript Fig 3: precision-recall, new UI30 + PH2 run1 ----
ph = json.load(open(f"{BASE}/ph2_results_numbers.json"))
ph2_rows = []
for imd in ph["ids"]:
    gt = np.array(Image.open(f"{BASE}/ph2_sample30/masks/{imd}_lesion.png").convert("L")) > 127
    pred = load_mask(f"{BASE}/dot_inbox/T-DOT-04/{imd}_run01.png", gt.shape)
    dice, prec, rec = score(pred, gt)
    ph2_rows.append(dict(id=imd, dice=dice, prec=prec, rec=rec))
assert abs(np.mean([r["dice"] for r in ph2_rows]) - 0.8928) < 5e-4
print(f"PH2 verified mean dice {np.mean([r['dice'] for r in ph2_rows]):.4f} "
      f"min recall {min(r['rec'] for r in ph2_rows):.3f}")

fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.plot([0.2, 1.02], [0.2, 1.02], color=C["grey"], lw=1, ls="--", zorder=1)
ax.text(0.56, 0.60, "precision = recall", rotation=38, color=C["grey"], fontsize=9)
ax.scatter([r["rec"] for r in rows], [r["prec"] for r in rows],
           s=52, c=C["blue"], marker="s", edgecolors="white", linewidths=0.6,
           label="ISIC AI Studio (n = 30)", zorder=3)
ax.scatter([r["rec"] for r in ph2_rows], [r["prec"] for r in ph2_rows],
           s=52, c=C["green"], marker="^", edgecolors="white", linewidths=0.6,
           label="PH2 run 1 (n = 30)", zorder=3)
for vals, col in [([(r["rec"], r["prec"]) for r in rows], C["blue"]),
                  ([(r["rec"], r["prec"]) for r in ph2_rows], C["green"])]:
    m = np.mean(vals, axis=0)
    ax.scatter(*m, s=260, facecolors="none", edgecolors=col, linewidths=2, zorder=4)
    print("group mean recall/prec", m)
ax.set_xlabel("Recall (coverage of reference lesion)")
ax.set_ylabel("Precision")
ax.set_xlim(0.2, 1.02); ax.set_ylim(0.55, 1.02)
ax.set_title("Precision vs recall per case (rings: group means)", fontsize=11)
ax.legend(fontsize=8.5, loc="lower left", framealpha=0.95)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_precision_recall.png", dpi=300)
fig.savefig(f"{OUT}/fig2_precision_recall.pdf")
plt.close(fig)
print("saved fig2_precision_recall (manuscript Fig 3)")
