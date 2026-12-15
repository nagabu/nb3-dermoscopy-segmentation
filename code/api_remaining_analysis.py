#!/usr/bin/env python3
"""Merge API reproducibility results: first6 + Phase1 4 + new 20 = 30.
All raw masks rescored with fixed protocol (Lanczos to GT, >127) for
uniformity; first-6 original scoring used NEAREST decode, values compared.
Outputs api_remaining/summary30.csv and summary30.json + report md."""
import csv, json, os, sys
import numpy as np
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from nb3_repeat_api import dice, iou  # noqa: E402
from phase1_api import score_png, prec_rec, load_gt  # noqa: E402
from api_remaining import targets  # noqa: E402

OUT = os.path.join(BASE, "api_remaining")
ids, done6, phase1, remaining24, new = targets()

def raw_path(isic, run):
    if isic in done6:
        return os.path.join(BASE, "repeat", f"{isic}_{run}.png")
    if isic in phase1:
        return os.path.join(BASE, "phase1", f"{isic}_{run}_raw.png")
    return os.path.join(OUT, f"{isic}_{run}_raw.png")

def usage_of(isic):
    if isic in done6:
        rec = json.load(open(os.path.join(BASE, "nb3_repeat_api.json")))[isic]
    elif isic in phase1:
        rec = json.load(open(os.path.join(BASE, "phase1", "phase1_results.json")))[isic]
    else:
        p = os.path.join(OUT, f"{isic}_result.json")
        if os.path.exists(p):
            rec = json.load(open(p))
        else:
            rec = json.load(open(os.path.join(OUT, "results.json")))[isic]
    return rec

rows = []
for isic in ids:
    gt = load_gt(isic)
    masks = {r: score_png(raw_path(isic, r), gt.shape) for r in ("r1", "r2")}
    row = {"isic": isic,
           "group": "first6" if isic in done6 else ("phase1" if isic in phase1 else "new20")}
    for r in ("r1", "r2"):
        p, rc = prec_rec(masks[r], gt)
        row[f"dice_{r}"] = round(dice(masks[r], gt), 4)
        row[f"precision_{r}"] = round(p, 4)
        row[f"recall_{r}"] = round(rc, 4)
        row[f"area_ratio_{r}"] = round(float(masks[r].sum() / max(gt.sum(), 1)), 4)
    row["agree_dice"] = round(dice(masks["r1"], masks["r2"]), 4)
    row["agree_iou"] = round(iou(masks["r1"], masks["r2"]), 4)
    row["delta_dice"] = round(abs(row["dice_r1"] - row["dice_r2"]), 4)
    rows.append(row)

# merge new20 results.json
merged = {}
for isic in new:
    p = os.path.join(OUT, f"{isic}_result.json")
    merged[isic] = json.load(open(p)) if os.path.exists(p) else \
        json.load(open(os.path.join(OUT, "results.json")))[isic]
json.dump(merged, open(os.path.join(OUT, "results.json"), "w"), indent=1)

with open(os.path.join(OUT, "summary30.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def stats(sel):
    def agg(key):
        v = np.array([r[key] for r in sel], dtype=float)
        return {"mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4),
                "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
                "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0}
    both_dice = [r["dice_r1"] for r in sel] + [r["dice_r2"] for r in sel]
    return {"n": len(sel), "dice_r1": agg("dice_r1"), "dice_r2": agg("dice_r2"),
            "dice_both_mean": round(float(np.mean(both_dice)), 4),
            "precision_both_mean": round(float(np.mean([r["precision_r1"] for r in sel] + [r["precision_r2"] for r in sel])), 4),
            "recall_both_mean": round(float(np.mean([r["recall_r1"] for r in sel] + [r["recall_r2"] for r in sel])), 4),
            "area_ratio_both_mean": round(float(np.mean([r["area_ratio_r1"] for r in sel] + [r["area_ratio_r2"] for r in sel])), 4),
            "agree_dice": agg("agree_dice"), "agree_iou": agg("agree_iou"),
            "delta_dice": agg("delta_dice")}

summary = {
    "all30": stats(rows),
    "remaining24_new20_plus_phase1": stats([r for r in rows if r["isic"] in remaining24]),
    "new20": stats([r for r in rows if r["group"] == "new20"]),
    "first6_rescored_lanczos": stats([r for r in rows if r["group"] == "first6"]),
    "phase1": stats([r for r in rows if r["group"] == "phase1"]),
    "worst_agreement": sorted(rows, key=lambda r: r["agree_dice"])[:5],
    "largest_delta": sorted(rows, key=lambda r: -r["delta_dice"])[:5],
}
# usage/cost for new calls
tok = {"prompt": 0, "candidates": 0, "thoughts": 0, "total": 0, "calls": 0}
for isic in new:
    rec = merged[isic]
    for r in ("r1", "r2"):
        u = rec.get(f"usage_{r}", {})
        tok["calls"] += 1
        tok["prompt"] += u.get("promptTokenCount", 0)
        tok["candidates"] += u.get("candidatesTokenCount", 0)
        tok["thoughts"] += u.get("thoughtsTokenCount", 0)
        tok["total"] += u.get("totalTokenCount", 0)
summary["new_calls_usage_tokens"] = tok
json.dump(summary, open(os.path.join(OUT, "summary30.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
