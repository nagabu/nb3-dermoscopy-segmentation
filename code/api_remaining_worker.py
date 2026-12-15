#!/usr/bin/env python3
"""Worker for api_remaining: disjoint ids, per-image JSON checkpoint.
Same call_api/prompt/settings and Lanczos scoring as api_remaining.py."""
import json, os, sys, time, traceback
import numpy as np
from PIL import Image
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from nb3_repeat_api import call_api, dice, iou  # noqa: E402
from phase1_api import score_png, prec_rec, load_gt  # noqa: E402
OUT_DIR = os.path.join(BASE, "api_remaining")

def log(worker, msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S UTC')}] w{worker} {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT_DIR, f"run_w{worker}.log"), "a") as f:
        f.write(line + "\n")

def main():
    worker = sys.argv[1]; ids = sys.argv[2:]
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        log(worker, "ERROR no key"); return 2
    log(worker, f"start ids={ids}")
    for isic in ids:
        ckpt = os.path.join(OUT_DIR, f"{isic}_result.json")
        if os.path.exists(ckpt):
            log(worker, f"skip {isic}"); continue
        t_img = time.time(); log(worker, f"START {isic}")
        try:
            gt = load_gt(isic); rec = {"isic": isic}; masks = {}
            for run in ("r1", "r2"):
                raw = os.path.join(OUT_DIR, f"{isic}_{run}_raw.png")
                if os.path.exists(raw):
                    masks[run] = score_png(raw, gt.shape)
                    log(worker, f"  {isic} {run} rescored saved raw"); continue
                t0 = time.time()
                png, usage = call_api(os.path.join(BASE, "images", f"{isic}.jpg"), key)
                with open(raw, "wb") as f: f.write(png)
                masks[run] = score_png(png, gt.shape)
                rec[f"sec_{run}"] = round(time.time() - t0, 1)
                rec[f"usage_{run}"] = usage
                log(worker, f"  {isic} {run} api ok sec={rec[f'sec_{run}']} usage_total={usage.get('totalTokenCount')}")
            for run in ("r1", "r2"):
                Image.fromarray((masks[run].astype(np.uint8)) * 255).save(os.path.join(OUT_DIR, f"{isic}_{run}.png"))
                p, r = prec_rec(masks[run], gt)
                rec[f"dice_{run}"] = round(dice(masks[run], gt), 4)
                rec[f"precision_{run}"] = round(p, 4)
                rec[f"recall_{run}"] = round(r, 4)
                rec[f"area_ratio_{run}"] = round(float(masks[run].sum() / max(gt.sum(), 1)), 4)
            rec["agree_dice"] = round(dice(masks["r1"], masks["r2"]), 4)
            rec["agree_iou"] = round(iou(masks["r1"], masks["r2"]), 4)
            rec["delta_dice"] = round(abs(rec["dice_r1"] - rec["dice_r2"]), 4)
            json.dump(rec, open(ckpt, "w"), indent=1)
            log(worker, f"DONE {isic} dice={rec['dice_r1']}/{rec['dice_r2']} agree={rec['agree_dice']} elapsed={time.time()-t_img:.1f}s")
        except Exception:
            log(worker, f"ERROR {isic}\n{traceback.format_exc()}")
            return 1
    log(worker, "worker end")
    return 0

if __name__ == "__main__":
    sys.exit(main())
