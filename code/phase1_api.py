#!/usr/bin/env python3
"""Phase 1: API dense-segmentation repeats on the 4 lowest-UI-Dice images.

Same API call path, prompt and settings as nb3_repeat_api.py (call_api is
imported from it), 2 runs each on ISIC_0010356, ISIC_0000120, ISIC_0010488,
ISIC_0000143 -- the four lowest single-shot UI Dice cases in the 30-image
set. Purpose: check whether the API route's high inter-run agreement seen
on easy cases (n=6, mean 0.972) holds on hard cases.

Scoring (fixed protocol, same as the UI-30 scoring): the returned PNG is
reduced to a grayscale map (max RGB channel; alpha channel if the response
is a true cutout), resized to GT size with Lanczos, binarized at 127.
Per run: Dice, precision, recall vs GT. Between runs: agreement Dice.

Resumable: raw response PNGs are saved per run; a completed run is
re-scored from its saved PNG instead of re-calling the API. Results are
checkpointed to phase1/phase1_results.json after every image.

Key comes only from the GEMINI_API_KEY environment variable.
"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from nb3_repeat_api import call_api, dice, iou  # noqa: E402

IDS = ["ISIC_0010356", "ISIC_0000120", "ISIC_0010488", "ISIC_0000143"]
OUT_DIR = os.path.join(BASE, "phase1")
OUT_JSON = os.path.join(OUT_DIR, "phase1_results.json")
GT_DIR = os.path.join(BASE, "gt_raw", "ISIC2018_Task1_Training_GroundTruth")


def load_gt(isic):
    return np.array(Image.open(os.path.join(GT_DIR, f"{isic}_segmentation.png")).convert("L")) > 127


def score_png(png_bytes_or_path, gt_shape):
    """Fixed protocol: grayscale -> Lanczos resize to GT size -> >127."""
    if isinstance(png_bytes_or_path, (bytes, bytearray)):
        import io

        img = Image.open(io.BytesIO(png_bytes_or_path))
    else:
        img = Image.open(png_bytes_or_path)
    if img.mode == "RGBA":
        arr = np.array(img)
        alpha = arr[:, :, 3]
        opaque_frac = (alpha > 127).mean()
        if 0.01 < opaque_frac < 0.99:
            gray = Image.fromarray(alpha)
        else:
            gray = Image.fromarray(arr[:, :, :3].max(axis=2).astype(np.uint8))
    else:
        gray = Image.fromarray(np.array(img.convert("RGB")).max(axis=2).astype(np.uint8))
    gray = gray.resize((gt_shape[1], gt_shape[0]), Image.LANCZOS)
    return np.array(gray) > 127


def prec_rec(mask, gt):
    tp = float((mask & gt).sum())
    return tp / max(float(mask.sum()), 1.0), tp / max(float(gt.sum()), 1.0)


def main():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        print("GEMINI_API_KEY is not set", file=sys.stderr)
        return 2
    os.makedirs(OUT_DIR, exist_ok=True)
    results = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    for isic in IDS:
        if isic in results and "dice_r1" in results[isic] and "dice_r2" in results[isic]:
            print("skip", isic, flush=True)
            continue
        gt = load_gt(isic)
        rec = results.get(isic, {"isic": isic})
        masks = {}
        for run in ("r1", "r2"):
            raw_path = os.path.join(OUT_DIR, f"{isic}_{run}_raw.png")
            if os.path.exists(raw_path):
                masks[run] = score_png(raw_path, gt.shape)
                print(isic, run, "rescored from saved raw png", flush=True)
                continue
            t0 = time.time()
            png_bytes, usage = call_api(os.path.join(BASE, "images", f"{isic}.jpg"), key)
            with open(raw_path, "wb") as f:
                f.write(png_bytes)
            masks[run] = score_png(png_bytes, gt.shape)
            rec[f"sec_{run}"] = round(time.time() - t0, 1)
            rec[f"usage_{run}"] = usage
            print(isic, run, "api ok", rec[f"sec_{run}"], "s", flush=True)
        for run in ("r1", "r2"):
            Image.fromarray((masks[run].astype(np.uint8)) * 255).save(
                os.path.join(OUT_DIR, f"{isic}_{run}.png")
            )
            p, r = prec_rec(masks[run], gt)
            rec[f"dice_{run}"] = round(dice(masks[run], gt), 4)
            rec[f"precision_{run}"] = round(p, 4)
            rec[f"recall_{run}"] = round(r, 4)
        rec["agree_dice"] = round(dice(masks["r1"], masks["r2"]), 4)
        rec["agree_iou"] = round(iou(masks["r1"], masks["r2"]), 4)
        results[isic] = rec
        json.dump(results, open(OUT_JSON, "w"), indent=1)
        print(isic, {k: rec[k] for k in ("dice_r1", "dice_r2", "agree_dice")}, flush=True)
    print(f"DONE n={len(results)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
