#!/usr/bin/env python3
"""v27 figure fixes: Fig1 route label, Fig2 page-fitting layout, Fig4 legend.
Verbose logging; data assertions before plotting."""
import csv, json, logging, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from PIL import Image
from scipy import ndimage

BASE = os.path.expanduser("~/workspace/nb3-test")
OUT = os.path.join(BASE, "figures")
LOG = os.path.join(OUT, "regen_fig_v27.log")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(LOG, mode="w"), logging.StreamHandler(sys.stdout)])
log = logging.getLogger("figv27")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white"})
C = dict(blue="#0072B2", sky="#56B4E9", orange="#E69F00", verm="#D55E00",
         grey="#666666", black="#000000")

# ---------- Fig 1: study design, AI Studio label explicit ----------
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")
ax.set_title("Study design", fontsize=15, fontweight="bold", pad=12)
boxes = [
    (0.2, 3.1, 2.1, 1.5, "white", "ISIC 2018\n30 images"),
    (3.0, 3.1, 2.1, 1.5, "#ffffe0", "Nano Banana 3\nAI Studio x1 + API x2"),
    (5.8, 3.1, 2.1, 1.5, "#add8e6", "Accuracy\nerror direction\nreproducibility"),
    (0.2, 0.5, 2.1, 1.5, "white", "PH2\n30 images"),
    (3.0, 0.5, 2.1, 1.5, "#ffffe0", "Nano Banana 3\nAI Studio x2"),
    (5.8, 0.5, 2.1, 1.5, "#add8e6", "External\nreplication"),
    (8.4, 1.8, 1.5, 1.6, "#ffe4e1", "MedSAM\nGT box /\nderived box\n+10% expansion"),
]
for x, y, w, h, fc, text in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                facecolor=fc, edgecolor="black", linewidth=1.1))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=10.5)
for (x1, y1), (x2, y2) in [((2.3, 3.85), (3.0, 3.85)), ((5.1, 3.85), (5.8, 3.85)),
                           ((2.3, 1.25), (3.0, 1.25)), ((5.1, 1.25), (5.8, 1.25)),
                           ((7.9, 3.6), (8.4, 2.9)), ((7.9, 1.5), (8.4, 2.3))]:
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                 mutation_scale=14, linewidth=1.1, color="black"))
fig.tight_layout()
fig.savefig(f"{OUT}/fig0_study_design_v27.png", dpi=200)
plt.close(fig)
log.info("saved fig0_study_design_v27")

# ---------- Fig 2: case examples, 3 rows x 4 cols (fits one page) ----------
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
log.info("new UI30 mean %.4f median %.4f prec %.4f rec %.4f",
         np.mean([r["dice"] for r in rows]), med,
         np.mean([r["prec"] for r in rows]), np.mean([r["rec"] for r in rows]))
a = max(rows, key=lambda r: r["dice"])
d = min(rows, key=lambda r: r["dice"])
b = min(rows, key=lambda r: abs(r["dice"] - med))
# panel c: precision strictly 1.000 (exact), lowest recall, excluding d
c = min([r for r in rows if r["prec"] == 1.0 and r["id"] != d["id"]],
        key=lambda r: r["rec"])
near = [r for r in rows if r["prec"] < 1.0 and r["prec"] > 0.999 and r["rec"] < c["rec"]]
log.info("selected a=%s b=%s c=%s d=%s; near-1.000 lower-recall excluded=%s",
         a, b, c, d, near)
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
    return (2 * tp / (pred.sum() + gt.sum()), tp / max(pred.sum(), 1), tp / gt.sum())

for row in [a, b, c, d]:
    gt = np.array(Image.open(f"{BASE}/gt/{row['id']}.png").convert("L")) > 127
    pred = load_mask(ui_mask_path(row), gt.shape)
    dice, prec, rec = score(pred, gt)
    log.info("%s recomputed %.4f %.4f %.4f recorded %.4f %.4f %.4f",
             row["id"], dice, prec, rec, row["dice"], row["prec"], row["rec"])
    assert abs(dice - row["dice"]) < 2e-3 and abs(rec - row["rec"]) < 2e-3

panels = [
    ("(a) Highest Dice", a, None),
    ("(b) Near-median Dice", b, None),
    ("(c) Under-segmentation", c, None),
    ("(d) Lowest Dice", d, None),
    ("(e) API collapse", dict(id="ISIC_0013592"), "api"),
    ("(f) API collapse", dict(id="ISIC_0000120"), "api"),
]
api_info = {
    "ISIC_0013592": dict(dice=(0.601, 0.912), agree=0.572,
                         r1=f"{BASE}/api_remaining/ISIC_0013592_r1.png",
                         r2=f"{BASE}/api_remaining/ISIC_0013592_r2.png"),
    "ISIC_0000120": dict(dice=(0.979, 0.739), agree=0.742,
                         r1=f"{BASE}/phase1/ISIC_0000120_r1.png",
                         r2=f"{BASE}/phase1/ISIC_0000120_r2.png"),
}
fig, axes = plt.subplots(3, 4, figsize=(7.4, 6.4))
for i, (label, row, kind) in enumerate(panels):
    r, col = divmod(i, 2)
    axL, axR = axes[r, col*2], axes[r, col*2+1]
    img = np.array(Image.open(f"{BASE}/images/{row['id']}.jpg").convert("RGB"))
    gt = np.array(Image.open(f"{BASE}/gt/{row['id']}.png").convert("L")) > 127
    axL.imshow(img); axL.set_axis_off()
    axL.set_title(f"{label}\n{row['id']}", loc="left", fontsize=8.5)
    axR.imshow(img); axR.set_axis_off()
    axR.contour(gt, levels=[0.5], colors=["yellow"], linewidths=[1.8])
    if kind == "api":
        info = api_info[row["id"]]
        for key, colr, ls in [("r1", "red", "-"), ("r2", "cyan", "--")]:
            m = load_mask(info[key], gt.shape)
            axR.contour(m, levels=[0.5], colors=[colr], linewidths=[1.8], linestyles=[ls])
        title = f"Dice {info['dice'][0]:.3f} / {info['dice'][1]:.3f}\nagreement {info['agree']:.3f}"
    else:
        m = load_mask(ui_mask_path(row), gt.shape)
        lab, ncomp = ndimage.label(m, structure=np.ones((3, 3)))
        if ncomp > 1:  # largest component contour for display only; scores whole-mask
            sizes = ndimage.sum(m, lab, range(1, ncomp + 1))
            m = lab == (int(np.argmax(sizes)) + 1)
        axR.contour(m, levels=[0.5], colors=["red"], linewidths=[1.8])
        title = f"Dice {row['dice']:.3f}, precision {row['prec']:.3f}\nrecall {row['rec']:.3f}"
    axR.set_title(title, loc="left", fontsize=8.5)
fig.legend(handles=[
    Line2D([0], [0], color="yellow", lw=2.5, label="Reference mask"),
    Line2D([0], [0], color="red", lw=2.5, label="Generated mask / API run 1"),
    Line2D([0], [0], color="cyan", lw=2.5, ls="--", label="API run 2"),
], loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=[0, 0.03, 1, 1])
fig.savefig(f"{OUT}/fig1_case_examples_v27.png", dpi=220)
fig.savefig(f"{OUT}/fig1_case_examples_v27.pdf")
plt.close(fig)
log.info("saved fig1_case_examples_v27 (manuscript Fig 2), figsize 7.4x6.4")

# ---------- Fig 4: API agreement, plain legend + 0.75 collapse line ----------
api_rows = list(csv.DictReader(open(f"{BASE}/api_remaining/summary30.csv")))
assert len(api_rows) == 30
for r in api_rows:
    r["agree"] = float(r["agree_dice"])
api_rows.sort(key=lambda r: r["agree"])
_agree = np.array([r["agree"] for r in api_rows])
assert abs(_agree.mean() - 0.9397) < 5e-4 and abs(np.median(_agree) - 0.9662) < 5e-4
assert (_agree >= 0.90).sum() == 25 and (_agree >= 0.95).sum() == 20
assert (_agree < 0.75).sum() == 2
log.info("API agreement mean %.4f median %.4f min %.4f collapse<0.75 %d",
         _agree.mean(), np.median(_agree), _agree.min(), (_agree < 0.75).sum())
_gcol = {"first6": C["sky"], "phase1": C["orange"], "new20": C["blue"]}
_glab = {"first6": "Initial subset (n = 6)",
         "phase1": "Low-scoring cases (n = 4)",
         "new20": "Remaining cases (n = 20)"}
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for g in ["first6", "phase1", "new20"]:
    idx = [i for i, r in enumerate(api_rows) if r["group"] == g]
    ax.scatter(idx, [api_rows[i]["agree"] for i in idx], s=52, c=_gcol[g],
               marker="o", edgecolors="white", linewidths=0.6, zorder=3, label=_glab[g])
ax.axhline(_agree.mean(), color=C["black"], lw=1.6, zorder=2)
ax.axhline(np.median(_agree), color=C["grey"], lw=1.2, ls="--", zorder=2)
ax.axhline(0.90, color=C["verm"], lw=1, ls=":", zorder=2)
ax.axhline(0.75, color=C["verm"], lw=1.6, ls="-", zorder=2)
ax.text(29.4, _agree.mean() + 0.008, f"mean {_agree.mean():.3f}", ha="right", fontsize=9)
ax.text(29.4, np.median(_agree) + 0.008, f"median {np.median(_agree):.3f}",
        ha="right", fontsize=9, color=C["grey"])
ax.text(29.4, 0.908, "0.90", ha="right", fontsize=9, color=C["verm"])
ax.text(29.4, 0.758, "collapse threshold 0.75", ha="right", fontsize=9, color=C["verm"])
for r in api_rows[:2]:
    i = api_rows.index(r)
    # 0.742 point sits just below the 0.75 line: label below the point
    # so the line does not cross the text
    off = (8, -2) if r["agree"] < 0.6 else (8, -22)
    ax.annotate(f'{r["isic"]}\n{r["agree"]:.3f}', (i, r["agree"]),
                textcoords="offset points", xytext=off, fontsize=8.5)
ax.set_xlabel("Primary ISIC images, sorted by inter-run agreement (n = 30)")
ax.set_ylabel("Inter-run agreement Dice (API run 1 vs run 2)")
ax.set_ylim(0.50, 1.02); ax.set_xlim(-1, 30)
ax.set_title("API reproducibility across all 30 primary ISIC images", fontsize=11)
ax.legend(fontsize=8.5, loc="lower right"); ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_api_agreement_v27.png", dpi=300)
fig.savefig(f"{OUT}/fig3_api_agreement_v27.pdf")
plt.close(fig)
log.info("saved fig3_api_agreement_v27 (manuscript Fig 4)")
log.info("DONE")
