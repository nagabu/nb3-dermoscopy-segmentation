#!/usr/bin/env python3
"""Extra combination analysis (post-hoc on ISIC, exploratory).

Recomputes everything from the SAVED masks only (no new model runs):
  medsam_combo_out/masks/<cond>/<isic>.png   (MedSAM, 5 conditions)
  combo_data/pred/<isic>_pred.png            (NB3 UI predictions)
  combo_data/gt/<isic>.png                   (GT)

Fixed protocol (identical to phase0 / combo_analysis): predictions are
resized to GT size with Lanczos and binarised at 127; GT is binarised
at 127 at native resolution.

Analyses (pre-specified in the task instruction, 2026-12-11):
  1. Oracle upper bound: per-case max(NB3, MedSAM nbbox10).
  2. Confidence-signal diagnostics (no thresholds fitted):
       (i)   inter-model agreement Dice(NB3, MedSAM nbbox10)
       (ii)  IoU between the NB3 tight box and the GT tight box
       (iii) NB3 area ratio (pred area / GT area)
     each vs the true Dice of NB3 and of nbbox10 (Spearman).
  3. Box-error decomposition of the union_gtbox - union_nbbox10 gap:
     centre displacement vs size (tightness) mismatch, per case.
  4. Band-constrained merge: NB3 | (MedSAM_nbbox10 & dilate(NB3, r)),
     radius = r * sqrt(GT lesion area). r = 0.10 is the PRE-FIXED main
     value (fixed in the task instruction before this analysis ran);
     r = 0.05 / 0.20 are sensitivity analyses only.
  5. Negative controls: intersection NB3 & MedSAM_nbbox10, and the
     3-source majority vote over {NB3, nbbox, nbbox10}.
  6. Rescue / worsen counts for nbbox10 (combination_arm_design.md S6).

Outputs: combination_extra_numbers.json, combination_extra_analysis.md
"""
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr, wilcoxon

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "medsam_combo_out")
DATA = os.path.join(BASE, "combo_data")
SEED = 20261211
N_BOOT = 10_000


def dice(a, b):
    inter = int((a & b).sum())
    return float(2 * inter / (a.sum() + b.sum())) if (a.sum() + b.sum()) else 1.0


def load_pred(path, gt_shape):
    im = Image.open(path).convert("L").resize((gt_shape[1], gt_shape[0]), Image.LANCZOS)
    return np.array(im) > 127


def load_gt(path):
    return np.array(Image.open(path).convert("L")) > 127


def tight_box(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def box_iou(b1, b2):
    """IoU of two inclusive-index boxes (x_min, y_min, x_max, y_max)."""
    x0 = max(b1[0], b2[0]); y0 = max(b1[1], b2[1])
    x1 = min(b1[2], b2[2]); y1 = min(b1[3], b2[3])
    iw = max(0, x1 - x0 + 1); ih = max(0, y1 - y0 + 1)
    inter = iw * ih
    a1 = (b1[2] - b1[0] + 1) * (b1[3] - b1[1] + 1)
    a2 = (b2[2] - b2[0] + 1) * (b2[3] - b2[1] + 1)
    return inter / (a1 + a2 - inter) if (a1 + a2 - inter) else 1.0


def rect_iou_float(r1, r2):
    """IoU of float rectangles (x0, y0, x1, y1), x1/y1 exclusive."""
    x0 = max(r1[0], r2[0]); y0 = max(r1[1], r2[1])
    x1 = min(r1[2], r2[2]); y1 = min(r1[3], r2[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    a1 = (r1[2] - r1[0]) * (r1[3] - r1[1])
    a2 = (r2[2] - r2[0]) * (r2[3] - r2[1])
    return inter / (a1 + a2 - inter) if (a1 + a2 - inter) else 1.0


def to_rect(box):
    return (box[0], box[1], box[2] + 1, box[3] + 1)


def paired_stats(cond, ref, ids, rng):
    d = np.array([cond[i] - ref[i] for i in ids])
    boots = np.array([d[rng.integers(0, len(ids), len(ids))].mean()
                      for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return {"mean": float(np.mean([cond[i] for i in ids])),
            "median": float(np.median([cond[i] for i in ids])),
            "paired_diff_mean": float(d.mean()),
            "paired_diff_ci95": [float(lo), float(hi)],
            "wilcoxon_p": p}


def spear(x, y):
    r = spearmanr(x, y)
    return {"rho": float(r.statistic), "p": float(r.pvalue)}


def main():
    res = json.load(open(os.path.join(OUT, "results.json")))
    ids = sorted(res["per_image"].keys())
    assert len(ids) == 30

    gt_m, nb_m = {}, {}
    med = {c: {} for c in ("gtbox", "nbbox", "nbbox10", "nbbox20", "nbbox30")}
    for isic in ids:
        gt = load_gt(os.path.join(DATA, "gt", f"{isic}.png"))
        gt_m[isic] = gt
        nb_m[isic] = load_pred(os.path.join(DATA, "pred", f"{isic}_pred.png"), gt.shape)
        for c in med:
            med[c][isic] = load_pred(os.path.join(OUT, "masks", c, f"{isic}.png"), gt.shape)

    d_nb3 = {i: dice(nb_m[i], gt_m[i]) for i in ids}
    d_med = {c: {i: dice(med[c][i], gt_m[i]) for i in ids} for c in med}
    d_union = {c: {i: dice(nb_m[i] | med[c][i], gt_m[i]) for i in ids} for c in med}

    # --- integrity cross-check vs combination_numbers.json ---
    prev = json.load(open(os.path.join(BASE, "combination_numbers.json")))
    chk = {
        "nb3_max_abs_dev_vs_combination_numbers": max(
            abs(d_nb3[i] - prev["per_image"]["nb3"][i]) for i in ids),
        "nbbox10_max_abs_dev_vs_combination_numbers": max(
            abs(d_med["nbbox10"][i] - prev["per_image"]["medsam"]["nbbox10"][i]) for i in ids),
        "union_gtbox_mean": float(np.mean(list(d_union["gtbox"].values()))),
        "union_nbbox10_mean": float(np.mean(list(d_union["nbbox10"].values()))),
    }

    rng = np.random.default_rng(SEED)

    # ---- 1. oracle upper bound ----
    d_oracle = {i: max(d_nb3[i], d_med["nbbox10"][i]) for i in ids}
    oracle = paired_stats(d_oracle, d_nb3, ids, rng)
    oracle["n_oracle_picks_medsam"] = int(sum(
        1 for i in ids if d_med["nbbox10"][i] > d_nb3[i]))

    # ---- 2. confidence signals ----
    sig_agree, sig_boxiou, sig_area = {}, {}, {}
    boxinfo = {}
    for i in ids:
        sig_agree[i] = dice(nb_m[i], med["nbbox10"][i])
        nb_box, gt_box = tight_box(nb_m[i]), tight_box(gt_m[i])
        sig_boxiou[i] = box_iou(nb_box, gt_box)
        sig_area[i] = float(nb_m[i].sum() / gt_m[i].sum())
        boxinfo[i] = (nb_box, gt_box)
    signals = {"agreement_nb3_medsam10": sig_agree,
               "box_iou_nb_gt": sig_boxiou,
               "nb3_area_ratio": sig_area}
    corr = {}
    for name, sig in signals.items():
        corr[name] = {
            "vs_dice_nb3": spear([sig[i] for i in ids], [d_nb3[i] for i in ids]),
            "vs_dice_nbbox10": spear([sig[i] for i in ids], [d_med["nbbox10"][i] for i in ids]),
        }

    # ---- 3. box-error decomposition of the union gap ----
    decomp = {}
    for i in ids:
        nb_box, gt_box = boxinfo[i]
        nbr, gtr = to_rect(nb_box), to_rect(gt_box)
        nbw, nbh = nbr[2] - nbr[0], nbr[3] - nbr[1]
        gtw, gth = gtr[2] - gtr[0], gtr[3] - gtr[1]
        nb_c = ((nbr[0] + nbr[2]) / 2, (nbr[1] + nbr[3]) / 2)
        gt_c = ((gtr[0] + gtr[2]) / 2, (gtr[1] + gtr[3]) / 2)
        centre_dist = float(np.hypot(nb_c[0] - gt_c[0], nb_c[1] - gt_c[1])
                            / np.hypot(gtw, gth))
        # counterfactual A: NB box size/shape, but centred on the GT centre
        #   -> remaining IoU loss is size/shape (tightness) only
        a = (gt_c[0] - nbw / 2, gt_c[1] - nbh / 2, gt_c[0] + nbw / 2, gt_c[1] + nbh / 2)
        iou_centred = rect_iou_float(a, gtr)
        # counterfactual B: GT box size, but at the NB centre
        #   -> remaining IoU loss is position only
        b = (nb_c[0] - gtw / 2, nb_c[1] - gth / 2, nb_c[0] + gtw / 2, nb_c[1] + gth / 2)
        iou_sized = rect_iou_float(b, gtr)
        decomp[i] = {
            "union_gap": d_union["gtbox"][i] - d_union["nbbox10"][i],
            "box_iou": sig_boxiou[i],
            "centre_dist_norm": centre_dist,
            "log_area_ratio_box": float(np.log((nbw * nbh) / (gtw * gth))),
            "iou_if_centred": iou_centred,      # size/shape-only counterfactual
            "iou_if_sized": iou_sized,          # position-only counterfactual
            "loss_size": 1.0 - iou_centred,
            "loss_position": 1.0 - iou_sized,
        }
    gaps = [decomp[i]["union_gap"] for i in ids]
    decomp_corr = {
        "gap_vs_centre_dist": spear(gaps, [decomp[i]["centre_dist_norm"] for i in ids]),
        "gap_vs_abs_log_area_ratio": spear(gaps, [abs(decomp[i]["log_area_ratio_box"]) for i in ids]),
        "gap_vs_loss_size": spear(gaps, [decomp[i]["loss_size"] for i in ids]),
        "gap_vs_loss_position": spear(gaps, [decomp[i]["loss_position"] for i in ids]),
    }
    worst = sorted(ids, key=lambda i: -decomp[i]["union_gap"])[:5]

    # ---- 4. band-constrained merge ----
    band = {}
    for r in (0.05, 0.10, 0.20):
        d_band = {}
        for i in ids:
            radius = r * np.sqrt(gt_m[i].sum())
            dilated = ndimage.distance_transform_edt(~nb_m[i]) <= radius
            merged = nb_m[i] | (med["nbbox10"][i] & dilated)
            d_band[i] = dice(merged, gt_m[i])
        band[f"r{r:.2f}"] = {
            "vs_nb3": paired_stats(d_band, d_nb3, ids, rng),
            "vs_nbbox10": paired_stats(d_band, d_med["nbbox10"], ids, rng),
            "per_image": d_band,
        }

    # ---- 5. negative controls ----
    d_inter = {i: dice(nb_m[i] & med["nbbox10"][i], gt_m[i]) for i in ids}
    d_vote = {i: dice((nb_m[i].astype(np.int8) + med["nbbox"][i].astype(np.int8)
                       + med["nbbox10"][i].astype(np.int8)) >= 2, gt_m[i]) for i in ids}
    controls = {"intersection_nb3_nbbox10": paired_stats(d_inter, d_nb3, ids, rng),
                "majority3_nb3_nbbox_nbbox10": paired_stats(d_vote, d_nb3, ids, rng)}

    # ---- 6. rescue / worsen for nbbox10 (design memo S6) ----
    rescued = [i for i in ids if d_med["nbbox10"][i] > d_nb3[i]]
    worsened = [i for i in ids if d_med["nbbox10"][i] < d_nb3[i]]
    tied = [i for i in ids if d_med["nbbox10"][i] == d_nb3[i]]
    fn_rec, fp_add = [], []
    for i in ids:
        missed = gt_m[i] & ~nb_m[i]
        if missed.sum():
            fn_rec.append(float((med["nbbox10"][i] & missed).sum() / missed.sum()))
        fp_add.append(float((med["nbbox10"][i] & ~gt_m[i]).sum() / gt_m[i].sum()))
    rescue = {
        "definition": "rescued: Dice(nbbox10) > Dice(NB3); worsened: Dice(nbbox10) < Dice(NB3)",
        "n_rescued": len(rescued), "rescued_ids": rescued,
        "n_worsened": len(worsened), "worsened_ids": worsened,
        "n_tied": len(tied),
        "mean_gain_rescued": float(np.mean([d_med["nbbox10"][i] - d_nb3[i] for i in rescued])) if rescued else None,
        "mean_loss_worsened": float(np.mean([d_med["nbbox10"][i] - d_nb3[i] for i in worsened])) if worsened else None,
        "fn_recovery_rate_mean": float(np.mean(fn_rec)),
        "fp_added_per_gt_area_mean": float(np.mean(fp_add)),
    }

    numbers = {
        "run_tag": res["run_tag"], "n": len(ids),
        "protocol": "Lanczos resize to GT size, threshold 127 (phase0/combo_analysis identical)",
        "checks": chk,
        "nb3_mean": float(np.mean(list(d_nb3.values()))),
        "nbbox10_mean": float(np.mean(list(d_med["nbbox10"].values()))),
        "oracle_max_nb3_nbbox10": oracle,
        "signals": {"per_image": signals, "spearman": corr},
        "box_decomposition": {"per_image": decomp, "spearman": decomp_corr,
                              "worst5_gap_ids": worst},
        "band_merge": band,
        "negative_controls": controls,
        "rescue_worsen_nbbox10": rescue,
        "per_image": {"nb3": d_nb3, "nbbox10": d_med["nbbox10"],
                      "oracle": d_oracle,
                      "band_r010": band["r0.10"]["per_image"]},
    }
    with open(os.path.join(BASE, "combination_extra_numbers.json"), "w") as f:
        json.dump(numbers, f, indent=1)

    # ---------------- markdown report ----------------
    def s4(x):
        return f"{x:.4f}"

    L = []
    L.append("# NB3 × MedSAM 組み合わせ 追加解析（ISIC 30枚、保存マスクからの再計算）")
    L.append("")
    L.append("新規のモデル実行は行っていない。入力は保存済みマスクのみ"
             "（MedSAM 5条件、NB3 予測、GT）。採点は固定プロトコル"
             "（GT サイズへ Lanczos、127 二値化）で、combination_numbers.json との"
             f"照合では NB3・nbbox10 とも最大絶対偏差 {max(chk['nb3_max_abs_dev_vs_combination_numbers'], chk['nbbox10_max_abs_dev_vs_combination_numbers']):.2e}。"
             "本解析は ISIC 上の探索的解析であり、確定は PH2 で行う。")
    L.append("")
    L.append(f"参照値：NB3 単体 Dice 平均 {s4(numbers['nb3_mean'])}、"
             f"nbbox10 {s4(numbers['nbbox10_mean'])}、"
             f"union_gtbox {s4(chk['union_gtbox_mean'])}、union_nbbox10 {s4(chk['union_nbbox10_mean'])}。")
    L.append("")
    L.append("## 1. oracle 選択の上限（ゲーティングの天井）")
    L.append("")
    o = oracle
    L.append(f"症例ごとに max(NB3, nbbox10) を選ぶ oracle の Dice 平均は **{s4(o['mean'])}**"
             f"（中央値 {s4(o['median'])}）。NB3 単体とのペア差は {o['paired_diff_mean']:+.4f}"
             f"（bootstrap 95% CI [{o['paired_diff_ci95'][0]:+.4f}, {o['paired_diff_ci95'][1]:+.4f}]、"
             f"Wilcoxon p={o['wilcoxon_p']:.4g}）。oracle が MedSAM 側を選ぶのは "
             f"{o['n_oracle_picks_medsam']}/30 例。")
    L.append("この値が、症例ごとのモデル選択（ゲーティング）で到達可能な上限である。"
             "§2 の信頼度シグナルがこの上限にどれだけ近づけるかがゲーティングの実効性を決めるが、"
             "本解析では閾値ルールは作らない。")
    L.append("")
    L.append("## 2. 信頼度シグナルの診断（閾値なし）")
    L.append("")
    L.append("| シグナル | 対 Dice(NB3) Spearman ρ (p) | 対 Dice(nbbox10) Spearman ρ (p) |")
    L.append("|---|---|---|")
    names = {"agreement_nb3_medsam10": "(i) モデル間一致 Dice(NB3, nbbox10)",
             "box_iou_nb_gt": "(ii) NB box と GT box の IoU",
             "nb3_area_ratio": "(iii) NB3 面積比"}
    for k, label in names.items():
        c = corr[k]
        L.append(f"| {label} | {c['vs_dice_nb3']['rho']:+.3f} ({c['vs_dice_nb3']['p']:.3g}) "
                 f"| {c['vs_dice_nbbox10']['rho']:+.3f} ({c['vs_dice_nbbox10']['p']:.3g}) |")
    L.append("")
    L.append("解釈は §7 にまとめる。いずれも診断としての報告であり、選択ルールには変換していない。")
    L.append("")
    L.append("## 3. box 誤差の分解（union_gtbox と union_nbbox10 の差）")
    L.append("")
    L.append(f"union の差は {s4(chk['union_gtbox_mean'])} − {s4(chk['union_nbbox10_mean'])} = "
             f"{chk['union_gtbox_mean'] - chk['union_nbbox10_mean']:+.4f}。"
             "NB box の誤差を、GT box と中心を揃えた反実仮想（サイズ／タイトさのみの損失 loss_size）と、"
             "GT box と同じ大きさで NB box の中心に置いた反実仮想（位置のみの損失 loss_position）に分解した。")
    L.append("")
    dc = decomp_corr
    L.append(f"- 症例ごとの union 差と loss_size の Spearman ρ = {dc['gap_vs_loss_size']['rho']:+.3f}（p={dc['gap_vs_loss_size']['p']:.3g}）")
    L.append(f"- 症例ごとの union 差と loss_position の Spearman ρ = {dc['gap_vs_loss_position']['rho']:+.3f}（p={dc['gap_vs_loss_position']['p']:.3g}）")
    L.append(f"- 参考：中心ずれ（GT box 対角線で正規化）ρ = {dc['gap_vs_centre_dist']['rho']:+.3f}、"
             f"|log box 面積比| ρ = {dc['gap_vs_abs_log_area_ratio']['rho']:+.3f}")
    L.append("")
    L.append("union 差が大きい上位5例：")
    L.append("")
    L.append("| 症例 | union 差 | box IoU | 中心ずれ | log box面積比 | loss_size | loss_position |")
    L.append("|---|---|---|---|---|---|---|")
    for i in worst:
        dd = decomp[i]
        L.append(f"| {i} | {dd['union_gap']:+.4f} | {dd['box_iou']:.3f} | "
                 f"{dd['centre_dist_norm']:.3f} | {dd['log_area_ratio_box']:+.3f} | "
                 f"{dd['loss_size']:.3f} | {dd['loss_position']:.3f} |")
    L.append("")
    L.append("## 4. バンド制約マージ")
    L.append("")
    L.append("マージ定義：NB3 ∪ (MedSAM_nbbox10 ∩ dilate(NB3, r))。膨張半径は "
             "r × sqrt(GT 病変面積) 画素。**r = 0.10 は本解析の実施指示時点で事前固定された主条件**であり、"
             "r = 0.05 / 0.20 は感度分析であって主結果にはしない。")
    L.append("")
    L.append("| r | Dice 平均 | 対 NB3 ペア差 [95% CI] (p) | 対 nbbox10 ペア差 [95% CI] (p) |")
    L.append("|---|---|---|---|")
    for key, tag in (("r0.05", "0.05（感度）"), ("r0.10", "0.10（主）"), ("r0.20", "0.20（感度）")):
        bb = band[key]
        a, b = bb["vs_nb3"], bb["vs_nbbox10"]
        L.append(f"| {tag} | {s4(a['mean'])} | {a['paired_diff_mean']:+.4f} "
                 f"[{a['paired_diff_ci95'][0]:+.4f}, {a['paired_diff_ci95'][1]:+.4f}] ({a['wilcoxon_p']:.3g}) "
                 f"| {b['paired_diff_mean']:+.4f} [{b['paired_diff_ci95'][0]:+.4f}, "
                 f"{b['paired_diff_ci95'][1]:+.4f}] ({b['wilcoxon_p']:.3g}) |")
    L.append("")
    L.append("## 5. 陰性対照")
    L.append("")
    ic, vt = controls["intersection_nb3_nbbox10"], controls["majority3_nb3_nbbox_nbbox10"]
    L.append(f"- intersection（NB3 ∩ nbbox10）：Dice 平均 {s4(ic['mean'])}"
             f"（対 NB3 {ic['paired_diff_mean']:+.4f}）。両モデルの共通部分だけでは過小抽出がさらに進み、"
             "併用の方向が union 側であることの対照になる。")
    L.append(f"- 3源多数決（NB3・nbbox・nbbox10 のうち2つ以上）：Dice 平均 {s4(vt['mean'])}"
             f"（対 NB3 {vt['paired_diff_mean']:+.4f}）。")
    L.append("")
    L.append("## 6. 救済・悪化の集計（設計メモ §6、nbbox10）")
    L.append("")
    L.append(f"- 定義：救済 = Dice(nbbox10) > Dice(NB3)、悪化 = Dice(nbbox10) < Dice(NB3)。")
    L.append(f"- 救済 **{rescue['n_rescued']} 例**（平均改善幅 "
             f"{rescue['mean_gain_rescued']:+.4f}）、悪化 **{rescue['n_worsened']} 例**"
             f"（平均変化 {rescue['mean_loss_worsened']:+.4f}）、同点 {rescue['n_tied']} 例。")
    L.append(f"- 画素レベルでは、NB3 が見落とした GT 画素のうち nbbox10 が回復した割合は"
             f"症例平均 {rescue['fn_recovery_rate_mean']:.3f}。"
             f"一方で nbbox10 が GT 外に追加した画素は GT 面積比で症例平均 "
             f"{rescue['fp_added_per_gt_area_mean']:.3f}。")
    L.append("")
    L.append("## 7. 解釈")
    L.append("")
    L.append("（数値に基づく解釈は combination_extra_numbers.json の値から本文書末尾に追記する。）")
    L.append("")
    with open(os.path.join(BASE, "combination_extra_analysis.md"), "w") as f:
        f.write("\n".join(L))
    print(json.dumps({k: numbers[k] for k in
                      ("checks", "oracle_max_nb3_nbbox10", "band_merge")},
                     indent=1, default=str)[:2000])
    print("corr:", json.dumps(corr, indent=1))
    print("decomp_corr:", json.dumps(decomp_corr, indent=1))
    print("controls:", json.dumps(controls, indent=1))
    print("rescue:", json.dumps(rescue, indent=1))


if __name__ == "__main__":
    main()
