#!/usr/bin/env python3
"""Combination-arm analysis, exactly as pre-registered in
combination_arm_design.md (section 2). Run AFTER the harvest of
run_tag nb3_medsam_combo_2026-12-11 into medsam_combo_out/.

Inputs:
  medsam_combo_out/results.json      (per-image Dice, 5 MedSAM conditions)
  medsam_combo_out/masks.tar.gz      (saved MedSAM masks, masks/<cond>/<isic>.png)
  pkg/nb3_gt_pred.tar.gz             (gt/ and pred/ -- same package the
                                      Colab runs used)
  phase0_metrics.json                (NB3 UI per-image Dice cross-check)
  medsam_official_out_r3/results.json (r3 reproducibility check)

Outputs:
  combination_results.md   (human-readable report, Japanese)
  combination_numbers.json (all numbers)
"""
import json
import os
import tarfile

import numpy as np
from PIL import Image
from scipy.stats import wilcoxon

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "medsam_combo_out")
CONDITIONS = ("gtbox", "nbbox", "nbbox10", "nbbox20", "nbbox30")
NB_CONDITIONS = ("nbbox", "nbbox10", "nbbox20", "nbbox30")
MARGIN_OF = {"nbbox": 0, "nbbox10": 10, "nbbox20": 20, "nbbox30": 30}
SEED = 20261211
N_BOOT = 10_000
TIE_TOL = 0.002


def dice(a, b):
    inter = int((a & b).sum())
    return float(2 * inter / (a.sum() + b.sum())) if (a.sum() + b.sum()) else 1.0


def paired_stats(cond_dice, nb3_dice, ids, rng):
    d = np.array([cond_dice[i] - nb3_dice[i] for i in ids])
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(ids), len(ids))
        boots.append(d[idx].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return {
        "mean": float(np.mean([cond_dice[i] for i in ids])),
        "median": float(np.median([cond_dice[i] for i in ids])),
        "paired_diff_mean": float(d.mean()),
        "paired_diff_ci95": [float(lo), float(hi)],
        "wilcoxon_p": p,
        "wins_vs_nb3": int(sum(1 for i in ids if cond_dice[i] > nb3_dice[i])),
    }


def main():
    res = json.load(open(os.path.join(OUT, "results.json")))
    assert res["run_tag"] == "nb3_medsam_combo_2026-12-11", res["run_tag"]

    # --- local copy of gt/pred (same package the Colab run used) ---
    data = os.path.join(BASE, "combo_data")
    if not os.path.exists(os.path.join(data, "pred")):
        os.makedirs(data, exist_ok=True)
        with tarfile.open(os.path.join(BASE, "pkg", "nb3_gt_pred.tar.gz")) as tf:
            tf.extractall(data)
    # --- extract harvested masks ---
    masks_root = os.path.join(OUT, "masks")
    if not os.path.exists(masks_root):
        with tarfile.open(os.path.join(OUT, "masks.tar.gz")) as tf:
            tf.extractall(OUT)
    assert os.path.exists(masks_root), "masks/ missing after extract"

    ids = sorted(res["per_image"].keys())
    assert len(ids) == 30, len(ids)

    gt_m, nb_m, med_m = {}, {}, {c: {} for c in CONDITIONS}
    for isic in ids:
        gt = np.array(Image.open(os.path.join(data, "gt", f"{isic}.png")).convert("L")) > 127
        nb = np.array(Image.open(os.path.join(data, "pred", f"{isic}_pred.png")).convert("L")
                      .resize((gt.shape[1], gt.shape[0]), Image.LANCZOS)) > 127
        gt_m[isic], nb_m[isic] = gt, nb
        for c in CONDITIONS:
            med_m[c][isic] = np.array(
                Image.open(os.path.join(masks_root, c, f"{isic}.png")).convert("L")) > 127

    nb3_dice = {i: dice(nb_m[i], gt_m[i]) for i in ids}
    med_dice = {c: {i: dice(med_m[c][i], gt_m[i]) for i in ids} for c in CONDITIONS}
    union_dice = {c: {i: dice(nb_m[i] | med_m[c][i], gt_m[i]) for i in ids} for c in CONDITIONS}

    # --- integrity / cross-checks ---
    mask_vs_json = max(
        abs(med_dice[c][i] - res["per_image"][i][f"dice_{c}"])
        for c in CONDITIONS for i in ids)
    phase0 = json.load(open(os.path.join(BASE, "phase0_metrics.json")))
    p0 = {r["isic"]: r["dice"] for r in phase0["ui30"]["per_image"]}
    nb3_vs_phase0 = max(abs(nb3_dice[i] - p0[i]) for i in ids)
    r3 = json.load(open(os.path.join(BASE, "medsam_official_out_r3", "results.json")))
    repro = {
        "gtbox_max_abs_dev_vs_r3": max(
            abs(med_dice["gtbox"][i] - r3["per_image"][i]["dice_gtbox"]) for i in ids),
        "nbbox_max_abs_dev_vs_r3": max(
            abs(med_dice["nbbox"][i] - r3["per_image"][i]["dice_nbbox"]) for i in ids),
    }

    rng = np.random.default_rng(SEED)
    stats = {}
    for c in CONDITIONS:
        stats[c] = paired_stats(med_dice[c], nb3_dice, ids, rng)
    union_stats = {}
    for c in CONDITIONS:
        union_stats[f"union_{c}"] = paired_stats(union_dice[c], nb3_dice, ids, rng)

    # --- margin selection rule (design memo section 3.1) ---
    means = {c: stats[c]["mean"] for c in NB_CONDITIONS}
    best = max(means.values())
    near = [c for c in NB_CONDITIONS if best - means[c] < TIE_TOL]
    selected = min(near, key=lambda c: MARGIN_OF[c])

    numbers = {
        "run_tag": res["run_tag"],
        "checkpoint_sha256": res["checkpoint_sha256"],
        "device": res["device"],
        "n": len(ids),
        "nb3_alone": {"mean": float(np.mean(list(nb3_dice.values()))),
                      "median": float(np.median(list(nb3_dice.values())))},
        "medsam": stats,
        "union": union_stats,
        "checks": {"mask_dice_vs_results_json_max_abs_dev": mask_vs_json,
                   "nb3_dice_vs_phase0_max_abs_dev": nb3_vs_phase0,
                   **repro},
        "margin_selection": {"means": means, "best_mean": best,
                             "within_tie_tol": near, "selected": selected,
                             "selected_margin_pct": MARGIN_OF[selected]},
        "per_image": {"nb3": nb3_dice, "medsam": med_dice, "union": union_dice},
    }
    with open(os.path.join(BASE, "combination_numbers.json"), "w") as f:
        json.dump(numbers, f, indent=1)

    def row(name, s):
        return (f"| {name} | {s['mean']:.4f} | {s['median']:.4f} | "
                f"{s['paired_diff_mean']:+.4f} | [{s['paired_diff_ci95'][0]:+.4f}, "
                f"{s['paired_diff_ci95'][1]:+.4f}] | {s['wilcoxon_p']:.4g} | "
                f"{s['wins_vs_nb3']}/30 |")

    lines = [
        "# NB3 × MedSAM 組み合わせアーム 結果",
        "",
        f"run_tag: {res['run_tag']} / n=30 / checkpoint SHA-256 一致: "
        f"{res['checkpoint_sha256'] == '34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74'}"
        f" / device: {res['device']}",
        "",
        f"NB3 単体（ローカル再計算）: Dice 平均 {numbers['nb3_alone']['mean']:.4f}"
        f"、中央値 {numbers['nb3_alone']['median']:.4f}",
        "",
        "## MedSAM 単独（box 条件別）",
        "",
        "| 条件 | Dice 平均 | 中央値 | 対NB3 ペア差 | bootstrap 95% CI | Wilcoxon p | 勝ち数 |",
        "|---|---|---|---|---|---|---|",
        *[row(c, stats[c]) for c in CONDITIONS],
        "",
        "## union（NB3 ∪ MedSAM）",
        "",
        "| 条件 | Dice 平均 | 中央値 | 対NB3 ペア差 | bootstrap 95% CI | Wilcoxon p | 勝ち数 |",
        "|---|---|---|---|---|---|---|",
        *[row(f"union_{c}", union_stats[f"union_{c}"]) for c in CONDITIONS],
        "",
        "## マージン選択（設計メモ §3.1 の規則）",
        "",
        f"NB-box 系の平均 Dice: " + ", ".join(f"{c} {means[c]:.4f}" for c in NB_CONDITIONS),
        f"最大は {best:.4f}。差が {TIE_TOL} 未満の条件: {', '.join(near)}。"
        f"→ **PH2 確認用に選択されたマージン: {selected}（{MARGIN_OF[selected]}%）**",
        "",
        "## 検証チェック",
        "",
        f"- 保存マスクから再計算した Dice と results.json の最大絶対偏差: {mask_vs_json:.2e}",
        f"- NB3 Dice のローカル再計算と phase0_metrics.json の最大絶対偏差: {nb3_vs_phase0:.2e}",
        f"- r3 との再現性: gtbox 最大絶対偏差 {repro['gtbox_max_abs_dev_vs_r3']:.2e}、"
        f"nbbox 最大絶対偏差 {repro['nbbox_max_abs_dev_vs_r3']:.2e}",
        "",
        "## 位置づけ（設計メモ §3.2）",
        "",
        "マージンは本30枚上で選んだため、ISIC 上の組み合わせ結果は探索的である。"
        "組み合わせ有効性の確定は、選択済みマージンを固定した PH2 アームで行う。",
        "",
    ]
    with open(os.path.join(BASE, "combination_results.md"), "w") as f:
        f.write("\n".join(lines))
    print("selected margin:", selected)
    print("medsam means:", {c: round(stats[c]["mean"], 4) for c in CONDITIONS})
    print("union means:", {c: round(union_stats[f"union_{c}"]["mean"], 4) for c in CONDITIONS})
    print("checks:", numbers["checks"])


if __name__ == "__main__":
    main()
