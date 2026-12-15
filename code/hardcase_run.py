#!/usr/bin/env python3
"""One-off: API dense-segmentation repeat check on Dot's hard case ISIC_0012493.

Same call path, prompt, and scoring as nb3_repeat_api.py (functions imported
from it), 2 runs on the native-resolution image. Adds the under-extraction
diagnostics Dot used: predicted foreground fraction and GT coverage (recall).
Key comes only from the GEMINI_API_KEY environment variable.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from nb3_repeat_api import call_api, decode_mask, dice, iou  # noqa: E402

ISIC = "ISIC_0012493"
IMG = os.path.join(BASE, "hardcase", f"{ISIC}.jpg")
GT_PATH = os.path.join(
    BASE, "gt_raw", "ISIC2018_Task1_Training_GroundTruth", f"{ISIC}_segmentation.png"
)
OUT_DIR = os.path.join(BASE, "hardcase")
OUT_JSON = os.path.join(OUT_DIR, "hardcase_result.json")


def main():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        print("GEMINI_API_KEY is not set", file=sys.stderr)
        return 2
    gt = np.array(Image.open(GT_PATH)) > 127
    gt_frac = float(gt.mean())
    print(f"GT fg frac: {gt_frac:.4f} shape {gt.shape}")

    masks = []
    rec = {"isic": ISIC, "gt_frac": gt_frac}
    for run in (1, 2):
        png, usage = call_api(IMG, key)
        mask = decode_mask(png, gt.shape)
        Image.fromarray((mask.astype(np.uint8)) * 255).save(
            os.path.join(OUT_DIR, f"{ISIC}_api_r{run}.png")
        )
        masks.append(mask)
        rec[f"dice_r{run}"] = dice(mask, gt)
        rec[f"pred_frac_r{run}"] = float(mask.mean())
        rec[f"coverage_r{run}"] = float((mask & gt).sum() / gt.sum())
        rec[f"precision_r{run}"] = float((mask & gt).sum() / max(mask.sum(), 1))
        rec[f"usage_r{run}"] = usage
        print(
            f"r{run}: dice {rec[f'dice_r{run}']:.4f} pred_frac "
            f"{rec[f'pred_frac_r{run}']:.4f} coverage {rec[f'coverage_r{run}']:.4f} "
            f"precision {rec[f'precision_r{run}']:.4f}"
        )
    rec["agree_dice"] = dice(masks[0], masks[1])
    rec["agree_iou"] = iou(masks[0], masks[1])
    print(f"agreement: dice {rec['agree_dice']:.4f} iou {rec['agree_iou']:.4f}")
    with open(OUT_JSON, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
