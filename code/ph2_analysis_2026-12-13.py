#!/usr/bin/env python3
"""PH2 arm analysis per ph2_arm_design.md sections 3.1/3.2/7.2-7.4.
Inputs: official/predictor/union results.json + masks.tar.gz, Dot NB3 masks
(dot_inbox/T-DOT-04), PH2 GT (ph2_sample30/masks).
Bootstrap percentile 10000, seed 20261211. Wilcoxon signed-rank.
Verbose debug logging; output JSON + print summary."""
import json, sys, time, traceback, tarfile, io, statistics
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import stats
from scipy.ndimage import binary_dilation

BASE = Path.home() / "workspace/nb3-test"
print(f"run_tag=ph2_analysis_2026-12-13 start={time.strftime('%F %T')} python={sys.version.split()[0]} numpy={np.__version__}")
rng = np.random.default_rng(20261211)

def boot_ci(diffs, n=10000):
    d = np.asarray(diffs, float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]

def paired(a, b):
    """a-b paired diff summary."""
    d = np.asarray(a, float) - np.asarray(b, float)
    try:
        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except Exception as e:
        print("wilcoxon failed", e); p = None
    return {"mean_diff": round(float(d.mean()), 4), "ci95": boot_ci(d),
            "wilcoxon_p": (round(p, 4) if p is not None else None),
            "wins": int((d > 0).sum()), "n": len(d)}

def summ(v):
    v = np.asarray(v, float)
    return {"n": len(v), "mean": round(float(v.mean()), 4),
            "median": round(float(np.median(v)), 4),
            "ci95": boot_ci(v), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}

def binm(path, size):
    im = Image.open(path).convert("L")
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im) >= 127

def dice_arr(pr, gt):
    tp = int((pr & gt).sum()); fp = int((pr & ~gt).sum()); fn = int((~pr & gt).sum())
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0

def load_results(d):
    p = BASE / d / "results.json"
    r = json.load(open(p))
    print(d, "run_tag", r.get("run_tag"), "device", r.get("device"),
          "ckpt_sha", str(r.get("checkpoint_sha256"))[:16], "margin", r.get("margin"),
          "conditions", r.get("conditions"), "agg", r.get("aggregate"))
    return r

def load_masks_tar(d, cond):
    """Return {imd: bool array at GT size} from masks.tar.gz masks/<cond>/<imd>.png"""
    tar = BASE / d / "masks.tar.gz"
    out = {}
    with tarfile.open(tar) as tf:
        for m in tf.getmembers():
            parts = m.name.split("/")
            if len(parts) == 3 and parts[1] == cond and parts[2].endswith(".png"):
                imd = parts[2][:-4]
                data = tf.extractfile(m).read()
                im = Image.open(io.BytesIO(data)).convert("L")
                gt_size = Image.open(BASE / f"ph2_sample30/masks/{imd}_lesion.png").size
                if im.size != gt_size:
                    im = im.resize(gt_size, Image.LANCZOS)
                out[imd] = np.asarray(im) >= 127
    print(d, cond, "masks", len(out))
    return out

try:
    off = load_results("ph2_medsam_official_out")
    pred = load_results("ph2_medsam_predictor_out")
    union_r = load_results("ph2_medsam_union_out")
    ids = sorted(off["per_image"].keys())
    assert len(ids) == 30, len(ids)
    # NB3 run1/run2 recomputed
    nb1, nb2, prec, rec, area = {}, {}, {}, {}, {}
    gt_masks, nb1_masks = {}, {}
    for imd in ids:
        g = Image.open(BASE / f"ph2_sample30/masks/{imd}_lesion.png").convert("L")
        gt = np.asarray(g) >= 127; gt_masks[imd] = gt
        for run, store in ((1, nb1), (2, nb2)):
            pr = binm(BASE / f"dot_inbox/T-DOT-04/{imd}_run{run:02d}.png", g.size)
            store[imd] = dice_arr(pr, gt)
            if run == 1:
                nb1_masks[imd] = pr
                tp = int((pr & gt).sum()); fp = int((pr & ~gt).sum()); fn = int((~pr & gt).sum())
                prec[imd] = tp / (tp + fp) if tp + fp else 0
                rec[imd] = tp / (tp + fn) if tp + fn else 0
                area[imd] = float(pr.sum()) / float(gt.sum())
    agree = [dice_arr(nb1_masks[i], binm(BASE / f"dot_inbox/T-DOT-04/{i}_run02.png",
             Image.open(BASE / f"ph2_sample30/masks/{i}_lesion.png").size)) for i in ids]

    def cond_dice(res, cond):
        return {i: res["per_image"][i][f"dice_{cond}"] for i in ids}
    conds = {
        "nb3_run1": nb1, "nb3_run2": nb2,
        "off_gtbox": cond_dice(off, "gtbox"), "off_nbbox": cond_dice(off, "nbbox"),
        "off_nbbox10": cond_dice(off, "nbbox10"),
        "pred_gtbox": cond_dice(pred, "gtbox"), "pred_nbbox": cond_dice(pred, "nbbox"),
        "pred_nbbox10": cond_dice(pred, "nbbox10"),
        "union_nbbox10_proposer": cond_dice(union_r, "nbbox10"),
    }
    # union merge + band merge from official nbbox10 masks
    med_masks = load_masks_tar("ph2_medsam_official_out", "nbbox10")
    assert len(med_masks) == 30
    union_merge, band = {}, {}
    for imd in ids:
        gt = gt_masks[imd]; nb = nb1_masks[imd]; med = med_masks[imd]
        union_merge[imd] = dice_arr(nb | med, gt)
        r = 0.10 * np.sqrt(gt.sum())
        # disk structuring element radius r
        rad = int(np.ceil(r))
        yy, xx = np.ogrid[-rad:rad + 1, -rad:rad + 1]
        se = (xx ** 2 + yy ** 2) <= r ** 2
        dil = binary_dilation(nb, structure=se)
        band[imd] = dice_arr(nb | (med & dil), gt)
    conds["union_merge_nbbox10"] = union_merge
    conds["band_r010"] = band

    out = {"ids": ids, "conditions": {}, "paired_vs_nb3run1": {}, "per_image": {}}
    base = [nb1[i] for i in ids]
    for name, d in conds.items():
        vals = [d[i] for i in ids]
        out["conditions"][name] = summ(vals)
        if name != "nb3_run1":
            out["paired_vs_nb3run1"][name] = paired(vals, base)
        print(name, out["conditions"][name], out["paired_vs_nb3run1"].get(name, ""))
    for i in ids:
        out["per_image"][i] = {name: round(d[i], 4) for name, d in conds.items()}
    # finding (1)
    mp, mr, ma = np.mean(list(prec.values())), np.mean(list(rec.values())), np.mean(list(area.values()))
    under = sum(1 for v in area.values() if v < 1)
    f1 = {"prec_mean": round(float(mp), 4), "rec_mean": round(float(mr), 4),
          "prec_minus_rec": round(float(mp - mr), 4), "area_mean": round(float(ma), 4),
          "area_under1": under,
          "verdict": ("再現" if (mp - mr >= 0.05 and under >= 20 and ma < 1)
                      else "再現せず" if (mr >= mp or ma >= 1) else "方向は一致するが不確定")}
    # finding (3)
    d3 = paired([conds["off_gtbox"][i] for i in ids], [conds["pred_gtbox"][i] for i in ids])
    d3nb = paired([conds["off_nbbox"][i] for i in ids], [conds["pred_nbbox"][i] for i in ids])
    f3 = {"gtbox_off_minus_pred": d3, "nbbox_off_minus_pred": d3nb,
          "verdict": ("再現" if d3["mean_diff"] >= 0.01 and d3["ci95"][0] > 0
                      else "再現せず" if d3["mean_diff"] <= 0 else "方向は一致するが不確定")}
    # finding (4) - preregistered NB-box is nbbox (0% margin)
    g4 = out["paired_vs_nb3run1"]["off_gtbox"]; n4 = out["paired_vs_nb3run1"]["off_nbbox"]
    f4 = {"gtbox_vs_nb3": g4, "nbbox_vs_nb3": n4,
          "verdict": ("再現" if g4["mean_diff"] > 0 and g4["ci95"][0] > 0 and n4["mean_diff"] < 0 and n4["ci95"][1] < 0
                      else "再現せず" if g4["mean_diff"] <= 0 or n4["mean_diff"] >= 0 else "部分的に再現")}
    out["finding1"] = f1; out["finding3"] = f3; out["finding4"] = f4
    out["nb3_agreement"] = summ(agree)
    out["nb3_run1_prec"] = summ(list(prec.values())); out["nb3_run1_rec"] = summ(list(rec.values()))
    out["nb3_run1_area"] = summ(list(area.values()))
    # rescue / harm for nbbox10 (ISIC design sec6 def: rescue = NB3<0.8 & combo>=0.8? check later; report raw transitions)
    # ISIC design sec6: rescue = Dice(nbbox10) > Dice(NB3), harm = <
    resc = [i for i in ids if conds["off_nbbox10"][i] > nb1[i]]
    harm = [i for i in ids if conds["off_nbbox10"][i] < nb1[i]]
    out["nbbox10_rescue"] = {"cases": resc, "n": len(resc),
        "mean_gain": round(float(np.mean([conds["off_nbbox10"][i] - nb1[i] for i in resc])), 4) if resc else None}
    out["nbbox10_harm"] = {"cases": harm, "n": len(harm),
        "mean_change": round(float(np.mean([conds["off_nbbox10"][i] - nb1[i] for i in harm])), 4) if harm else None}
    # confidence signal diagnostics (7.3)
    def box_of(m):
        ys, xs = np.where(m)
        return xs.min(), ys.min(), xs.max(), ys.max()
    def iou_box(a, b):
        x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x1 - x0 + 1) * max(0, y1 - y0 + 1)
        aa = (a[2] - a[0] + 1) * (a[3] - a[1] + 1); bb = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
        return inter / (aa + bb - inter)
    sig = {"model_agreement": [], "box_iou": [], "area_ratio": []}
    for i in ids:
        sig["model_agreement"].append(dice_arr(nb1_masks[i], med_masks[i]))
        sig["box_iou"].append(iou_box(box_of(nb1_masks[i]), box_of(gt_masks[i])))
        sig["area_ratio"].append(area[i])
    diag = {}
    for sname, sv in sig.items():
        diag[sname] = {}
        for tname in ("nb3_run1", "off_nbbox10"):
            tv = [conds[tname][i] for i in ids]
            rho, p = stats.spearmanr(sv, tv)
            diag[sname][tname] = {"rho": round(float(rho), 4), "p": round(float(p), 4)}
    out["confidence_diagnostics"] = diag
    print(json.dumps({"finding1": f1, "finding3": f3, "finding4": f4,
                      "agreement": out["nb3_agreement"], "diag": diag,
                      "rescue": resc, "harm": harm}, ensure_ascii=False, indent=1))
    json.dump(out, open(BASE / "ph2_results_numbers.json", "w"), indent=1, ensure_ascii=False)
    print("DONE wrote ph2_results_numbers.json")
except Exception:
    traceback.print_exc(); sys.exit(1)
