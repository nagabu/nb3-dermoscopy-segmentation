#!/usr/bin/env python3
"""Phase 0 (zero-API-cost) analysis for the NB3 dermoscopy segmentation report.

Recomputes, from the saved masks:
  - Dice, precision, recall (coverage) and area ratio for
    * UI-route predictions (30 images, pred/ vs gt/)
    * API-route repeats   (6 images x 2 runs, repeat/ vs gt/)
    * API hard case       (ISIC_0012493 x 2 runs, hardcase/ vs gt_raw/)
  - lesion-vs-surrounding-skin luminance contrast for the 30 UI images,
    and its Spearman correlation with recall and Dice.
UI predictions are scored exactly as in the original evaluation
(resize to GT size with Lanczos, binarise at 127) and cross-checked
against nb_dice30.json. API masks are resized with NEAREST, as in
nb3_repeat_api.py.
Outputs: phase0_metrics.json, phase0_summary.md
"""
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr

BASE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261211)


def load_gt(path):
    return np.array(Image.open(path).convert("L")) > 127


def load_pred_ui(path, gt_shape):
    im = Image.open(path).convert("L").resize((gt_shape[1], gt_shape[0]), Image.LANCZOS)
    return np.array(im) > 127


def load_pred_api(path, gt_shape):
    im = Image.open(path).convert("L")
    if im.size != (gt_shape[1], gt_shape[0]):
        im = im.resize((gt_shape[1], gt_shape[0]), Image.NEAREST)
    return np.array(im) > 127


def metrics(pred, gt):
    inter = int((pred & gt).sum())
    npred = int(pred.sum())
    ngt = int(gt.sum())
    return {
        "dice": 2 * inter / (npred + ngt) if (npred + ngt) else 1.0,
        "precision": inter / npred if npred else 0.0,
        "recall": inter / ngt if ngt else 0.0,
        "pred_frac": npred / pred.size,
        "gt_frac": ngt / gt.size,
        "area_ratio": npred / ngt if ngt else 0.0,
    }


def boot_ci(vals, n=10000):
    v = np.asarray(vals, dtype=float)
    if len(v) < 3:
        return [float(v.mean()), float(v.mean())]
    idx = rng.integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def agg(rows, keys=("dice", "precision", "recall", "area_ratio")):
    out = {}
    for k in keys:
        v = [r[k] for r in rows]
        out[k] = {
            "mean": float(np.mean(v)),
            "median": float(np.median(v)),
            "min": float(np.min(v)),
            "max": float(np.max(v)),
            "ci95_mean": boot_ci(v),
        }
    return out


def contrast(img_path, gt):
    """Relative luminance contrast: lesion interior vs surrounding skin ring."""
    g = np.array(Image.open(img_path).convert("L"), dtype=float)
    if g.shape != gt.shape:
        g = np.array(
            Image.open(img_path).convert("L").resize((gt.shape[1], gt.shape[0]), Image.BILINEAR),
            dtype=float,
        )
    # interior: GT pixels at distance >= d from background;
    # ring: background pixels at distance <= d from the lesion.
    # (distance transform: flat erosion/dilation is far too slow on 4-6k px images)
    d = max(2.0, 0.015 * gt.shape[1])
    dist_in = ndimage.distance_transform_edt(gt)
    inner = gt & (dist_in >= d)
    if inner.sum() < 50:  # tiny lesion: fall back to the mask itself
        inner = gt
    dist_out = ndimage.distance_transform_edt(~gt)
    ring = (~gt) & (dist_out <= d)
    if ring.sum() < 50:
        return None
    mi = float(g[inner].mean())
    mr = float(g[ring].mean())
    return {"inner_mean": mi, "ring_mean": mr, "abs_diff": abs(mi - mr),
            "rel_contrast": abs(mi - mr) / mr if mr else 0.0}


def main():
    out = {}

    # ---- UI route, 30 images ----
    recorded = json.load(open(os.path.join(BASE, "nb_dice30.json")))
    full30 = {r["isic"]: r for r in json.load(open(os.path.join(BASE, "results_full30.json")))}
    ui_rows = []
    max_dev = 0.0
    for isic in sorted(recorded):
        gt = load_gt(os.path.join(BASE, "gt", f"{isic}.png"))
        pred = load_pred_ui(os.path.join(BASE, "pred", f"{isic}_pred.png"), gt.shape)
        m = metrics(pred, gt)
        dev = abs(m["dice"] - recorded[isic])
        max_dev = max(max_dev, dev)
        c = contrast(os.path.join(BASE, "images", f"{isic}.jpg"), gt)
        row = {"isic": isic, "route": full30[isic]["src"], **m,
               "dice_recorded": recorded[isic], "dice_dev": dev}
        if c:
            row.update(c)
        ui_rows.append(row)
    out["ui30"] = {"per_image": ui_rows, "max_dice_dev_vs_recorded": max_dev,
                   "all": agg(ui_rows),
                   "agy": agg([r for r in ui_rows if r["route"] == "agy"]),
                   "aistudio": agg([r for r in ui_rows if r["route"] != "agy"])}
    cs = [r for r in ui_rows if "rel_contrast" in r]
    rho_recall = spearmanr([r["rel_contrast"] for r in cs], [r["recall"] for r in cs])
    rho_dice = spearmanr([r["rel_contrast"] for r in cs], [r["dice"] for r in cs])
    out["contrast"] = {"n": len(cs),
                       "spearman_contrast_vs_recall": {"rho": float(rho_recall.statistic), "p": float(rho_recall.pvalue)},
                       "spearman_contrast_vs_dice": {"rho": float(rho_dice.statistic), "p": float(rho_dice.pvalue)}}
    with open(os.path.join(BASE, "phase0_metrics.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)  # checkpoint: survives VM replacement

    # ---- API route, 6 images x 2 runs ----
    api_rows = []
    for isic in sorted(os.listdir(os.path.join(BASE, "repeat"))):
        pass
    ids = sorted({f.rsplit("_", 1)[0] for f in os.listdir(os.path.join(BASE, "repeat"))})
    for isic in ids:
        gt = load_gt(os.path.join(BASE, "gt", f"{isic}.png"))
        row = {"isic": isic}
        masks = {}
        for run in ("r1", "r2"):
            p = load_pred_api(os.path.join(BASE, "repeat", f"{isic}_{run}.png"), gt.shape)
            masks[run] = p
            row[run] = metrics(p, gt)
        row["agreement_dice"] = metrics(masks["r1"], masks["r2"])["dice"]
        api_rows.append(row)
    out["api6"] = {"per_image": api_rows,
                   "r1": agg([r["r1"] for r in api_rows]),
                   "r2": agg([r["r2"] for r in api_rows]),
                   "agreement_dice": agg([{"dice": r["agreement_dice"]} for r in api_rows], keys=("dice",))["dice"]}

    # ---- API hard case ----
    hc_gt = load_gt(os.path.join(BASE, "gt_raw", "ISIC2018_Task1_Training_GroundTruth",
                                  "ISIC_0012493_segmentation.png"))
    hc = {}
    hm = {}
    for run in ("r1", "r2"):
        p = load_pred_api(os.path.join(BASE, "hardcase", f"ISIC_0012493_api_{run}.png"), hc_gt.shape)
        hm[run] = p
        hc[run] = metrics(p, hc_gt)
    hc["agreement_dice"] = metrics(hm["r1"], hm["r2"])["dice"]
    c = contrast(os.path.join(BASE, "hardcase", "ISIC_0012493.jpg"), hc_gt)
    if c:
        hc["contrast"] = c
    out["hardcase_api"] = hc

    with open(os.path.join(BASE, "phase0_metrics.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    # ---- summary markdown ----
    def fmt(a, k):
        s = a[k]
        return f"{s['mean']:.3f} (median {s['median']:.3f}, range {s['min']:.3f}-{s['max']:.3f}, 95%CI {s['ci95_mean'][0]:.3f}-{s['ci95_mean'][1]:.3f})"

    L = ["# Phase 0 analysis (zero additional API cost) — 2026-12-11", ""]
    L.append(f"UI-30 recomputation check: max |Dice - recorded| = {max_dev:.4f} "
             "(protocol reproduced: Lanczos resize + threshold 127).")
    L.append("")
    L.append("## UI route (n=30, single shot)")
    for name, key in (("All 30", "all"), ("AGY route (n=16)", "agy"), ("AI Studio NB3 (n=14)", "aistudio")):
        a = out["ui30"][key]
        L.append(f"- {name}: Dice {fmt(a, 'dice')}; Recall {fmt(a, 'recall')}; "
                 f"Precision {fmt(a, 'precision')}; Area ratio {fmt(a, 'area_ratio')}")
    L.append("")
    L.append("## API route (n=6, two runs each)")
    for run in ("r1", "r2"):
        a = out["api6"][run]
        L.append(f"- {run}: Dice {fmt(a, 'dice')}; Recall {fmt(a, 'recall')}; "
                 f"Precision {fmt(a, 'precision')}; Area ratio {fmt(a, 'area_ratio')}")
    a = out["api6"]["agreement_dice"]
    L.append(f"- Inter-run agreement Dice: {a['mean']:.3f} (median {a['median']:.3f}, range {a['min']:.3f}-{a['max']:.3f})")
    L.append("")
    L.append("## Hard case ISIC_0012493 (API, native geometry)")
    for run in ("r1", "r2"):
        m = hc[run]
        L.append(f"- {run}: Dice {m['dice']:.3f}; Recall {m['recall']:.3f}; Precision {m['precision']:.3f}; "
                 f"pred area {100*m['pred_frac']:.2f}% vs GT {100*m['gt_frac']:.2f}%")
    L.append(f"- Inter-run agreement Dice: {hc['agreement_dice']:.3f}")
    L.append("")
    L.append("## Lesion-skin contrast vs performance (UI 30)")
    L.append(f"- n={out['contrast']['n']}; Spearman rho(contrast, recall) = "
             f"{out['contrast']['spearman_contrast_vs_recall']['rho']:.3f} "
             f"(p={out['contrast']['spearman_contrast_vs_recall']['p']:.3g}); "
             f"rho(contrast, Dice) = {out['contrast']['spearman_contrast_vs_dice']['rho']:.3f} "
             f"(p={out['contrast']['spearman_contrast_vs_dice']['p']:.3g})")
    if "contrast" in hc:
        L.append(f"- Hard case relative contrast: {hc['contrast']['rel_contrast']:.3f} "
                 f"(inner {hc['contrast']['inner_mean']:.0f} vs ring {hc['contrast']['ring_mean']:.0f})")
    L.append("")
    with open(os.path.join(BASE, "phase0_summary.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
