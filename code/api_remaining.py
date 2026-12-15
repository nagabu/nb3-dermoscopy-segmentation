#!/usr/bin/env python3
"""NB3 API reproducibility: remaining images of ISIC-30 (2026-12-15 approved).

Targets: manifest 30 minus first-6 (nb3_repeat_api.json) minus Phase1 4
(phase1/phase1_results.json, same call_api/prompt/settings) = 20 new images
x 2 runs. Phase1 4 are reused, not re-called (no duplication).
Same conditions as existing runs: call_api from nb3_repeat_api.py
(model gemini-nano-banana-3, 2K, high thinking, same prompt).
Scoring: fixed protocol (grayscale max-RGB / alpha-if-cutout -> Lanczos
resize to GT size -> binarize >127), Dice/precision/recall/area ratio,
run-to-run agreement Dice/IoU. Resumable per image; raw PNGs saved;
verbose log appended to api_remaining/run.log. Key only from env.
"""
import argparse, csv, json, os, sys, time, traceback
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from nb3_repeat_api import call_api, dice, iou, MODEL, PROMPT  # noqa: E402
from phase1_api import score_png, prec_rec, load_gt  # noqa: E402

OUT_DIR = os.path.join(BASE, "api_remaining")
OUT_JSON = os.path.join(OUT_DIR, "results.json")
LOG = os.path.join(OUT_DIR, "run.log")
RUN_TAG = "api_remaining_20261215"


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S JST')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def targets():
    with open(os.path.join(BASE, "manifest.csv")) as f:
        ids = [r["isic_id"] for r in csv.DictReader(f)]
    done6 = list(json.load(open(os.path.join(BASE, "nb3_repeat_api.json"))).keys())
    phase1 = list(json.load(open(os.path.join(BASE, "phase1", "phase1_results.json"))).keys())
    remaining24 = [i for i in ids if i not in done6]
    new = [i for i in remaining24 if i not in phase1]
    return ids, done6, phase1, remaining24, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="max new images this invocation")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    ids, done6, phase1, remaining24, new = targets()
    log(f"run_tag={RUN_TAG} model={MODEL} thinking=high imageSize=2K prompt_len={len(PROMPT)}")
    log(f"manifest30={ids}")
    log(f"done_first6={done6}")
    log(f"phase1_reused={phase1}")
    log(f"remaining24={remaining24}")
    log(f"new_to_call={new} n={len(new)} calls={len(new)*2}")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        log("ERROR GEMINI_API_KEY not set")
        return 2
    results = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    todo = [i for i in new if not (i in results and "dice_r1" in results[i] and "dice_r2" in results[i])]
    if args.limit:
        todo = todo[: args.limit]
    log(f"this_invocation_todo={todo} already_done={len(results)}")
    for isic in todo:
        t_img = time.time()
        log(f"START {isic}")
        try:
            gt = load_gt(isic)
            rec = results.get(isic, {"isic": isic})
            masks = {}
            for run in ("r1", "r2"):
                raw = os.path.join(OUT_DIR, f"{isic}_{run}_raw.png")
                if os.path.exists(raw):
                    masks[run] = score_png(raw, gt.shape)
                    log(f"  {isic} {run} rescored from saved raw (no API call)")
                    continue
                t0 = time.time()
                png, usage = call_api(os.path.join(BASE, "images", f"{isic}.jpg"), key)
                with open(raw, "wb") as f:
                    f.write(png)
                masks[run] = score_png(png, gt.shape)
                rec[f"sec_{run}"] = round(time.time() - t0, 1)
                rec[f"usage_{run}"] = usage
                log(f"  {isic} {run} api ok sec={rec[f'sec_{run}']} usage_total={usage.get('totalTokenCount')}")
            for run in ("r1", "r2"):
                Image.fromarray((masks[run].astype(np.uint8)) * 255).save(
                    os.path.join(OUT_DIR, f"{isic}_{run}.png"))
                p, r = prec_rec(masks[run], gt)
                rec[f"dice_{run}"] = round(dice(masks[run], gt), 4)
                rec[f"precision_{run}"] = round(p, 4)
                rec[f"recall_{run}"] = round(r, 4)
                rec[f"area_ratio_{run}"] = round(float(masks[run].sum() / max(gt.sum(), 1)), 4)
            rec["agree_dice"] = round(dice(masks["r1"], masks["r2"]), 4)
            rec["agree_iou"] = round(iou(masks["r1"], masks["r2"]), 4)
            rec["delta_dice"] = round(abs(rec["dice_r1"] - rec["dice_r2"]), 4)
            results[isic] = rec
            json.dump(results, open(OUT_JSON, "w"), indent=1)
            log(f"DONE {isic} dice_r1={rec['dice_r1']} dice_r2={rec['dice_r2']} "
                f"agree={rec['agree_dice']} elapsed={time.time()-t_img:.1f}s progress={len(results)}/{len(new)}")
        except Exception:
            log(f"ERROR {isic}\n{traceback.format_exc()}")
            json.dump(results, open(OUT_JSON, "w"), indent=1)
            return 1
    log(f"INVOCATION_END done={len(results)}/{len(new)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
