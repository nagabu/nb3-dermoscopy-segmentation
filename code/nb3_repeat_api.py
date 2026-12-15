#!/usr/bin/env python3
"""Nano Banana 3 API reproducibility check (dense segmentation mode).

Runs the SAME 30 ISIC 2018 Task 1 images twice each through the Gemini API
model `gemini-nano-banana-3` (v1beta, generateContent) using the promptable
dense visual perception mode, then measures:

  * Dice vs ground truth for run 1 and run 2 separately
  * run-to-run agreement: Dice(r1 mask, r2 mask) and IoU(r1, r2)
    -- the reproducibility of the model on identical input + prompt

Why this exists: the 30-image playground/agy measurement (mean Dice 0.893)
says nothing about stability. A segmentation route is only usable if the
same image gives (nearly) the same mask twice.

Request shape (verified 2026-12-11 against Google's Dec 8 GA notes):
  * model `gemini-nano-banana-3`, paid tier only, v1beta generateContent
  * promptable dense visual perception returns pixel-aligned PNG maps;
    the prompt defines the RGB contract (lesion = solid white, background
    = solid black), output is a lossless PNG decoded deterministically
  * Google's evaluation guide runs this at 2K with high thinking effort
    and external search/retrieval disabled -- those are the defaults here
  * output 2K = 1680 tokens = $0.0504/image at $30/1M tokens, so the full
    run (30 images x 2) costs ~$3.10 output + ~$0.30 input, ~$3.50 total,
    well inside the $10 Developer Program credit

Key handling: the API key comes ONLY from the GEMINI_API_KEY environment
variable. It is never written to disk, never logged, never printed.
Pass the key via the Secure Vault flow / env var at run time.

Modes:
  --dry-run   no key, no API calls: validates manifest/images/GT, checks
              the Dice code path by re-scoring the existing pred/ masks
              against nb_dice30.json, prints the cost estimate
  --smoke     1 image x 2 runs through the live API: validates the request
              shape and the mask decoder before burning the full run
  (default)   full run, resumable: per-image checkpoint to
              nb3_repeat_api.json after every image, so a VM restart loses
              at most one image. Re-run to resume; completed ids are skipped.

Usage:
  GEMINI_API_KEY=... python3 nb3_repeat_api.py --smoke
  GEMINI_API_KEY=... python3 nb3_repeat_api.py            # full run
  python3 nb3_repeat_api.py --dry-run
"""
import argparse
import base64
import csv
import json
import os
import sys
import time

import numpy as np
import requests
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "nb3_repeat_api.json")
REPEAT_DIR = os.path.join(BASE, "repeat")
MODEL = "gemini-nano-banana-3"
ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
)

PROMPT = (
    "Generate a pixel-aligned instance segmentation map for the skin lesion "
    "in this dermoscopic image. "
    "Output a lossless PNG with exactly the same width and height as the input image. "
    "Paint the lesion -- the single main pigmented skin lesion -- solid pure white "
    "(255, 255, 255) and everything else solid pure black (0, 0, 0). "
    "Use only pure black and pure white: no text, no borders, no shading, "
    "no gradients, no anti-aliasing. Do not crop, resize or change the framing."
)

# Standard aspect ratios the image API accepts; pick the closest to the input
# so the returned map stays pixel-aligned with the source image.
RATIOS = [(1, 1), (4, 3), (3, 4), (16, 9), (9, 16)]


def aspect_ratio(w, h):
    r = w / h
    return "%d:%d" % min(RATIOS, key=lambda t: abs(t[0] / t[1] - r))


def dice(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    denom = a.sum() + b.sum()
    if denom == 0:
        return 1.0
    return float(2 * (a & b).sum() / denom)


def iou(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    union = (a | b).sum()
    if union == 0:
        return 1.0
    return float((a & b).sum() / union)


def decode_mask(png_bytes, gt_shape):
    """Decode a returned perception PNG into a boolean mask at GT size.

    Handles the two shapes the API can return for a single-lesion request:
      * white-on-black binary map  -> lesion = bright pixels
      * single-colour instance map -> lesion = any non-black pixel
      * RGBA cutout                -> lesion = opaque pixels (fallback if
        the luminance channel carries no signal)
    Resize is NEAREST (binary mask; no threshold artefacts).
    """
    img = Image.open(__import__("io").BytesIO(png_bytes))
    if img.mode == "RGBA":
        arr = np.array(img)
        alpha = arr[:, :, 3]
        lum = arr[:, :, :3].max(axis=2)
        opaque_frac = (alpha > 127).mean()
        # A real cutout has a varying alpha channel: lesion opaque,
        # background transparent. A binary map is opaque everywhere.
        mask = (alpha > 127) if 0.01 < opaque_frac < 0.99 else (lum > 127)
    else:
        arr = np.array(img.convert("RGB"))
        mask = arr.max(axis=2) > 127
    m = Image.fromarray((mask.astype(np.uint8)) * 255)
    m = m.resize((gt_shape[1], gt_shape[0]), Image.NEAREST)
    return np.array(m) > 127


def call_api(image_path, api_key, thinking="high", timeout=300):
    """One dense-segmentation call. Returns (png_bytes, usage_dict)."""
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    img = Image.open(image_path)
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": PROMPT},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ]
            }
        ],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {
                "imageSize": "2K",
                "aspectRatio": aspect_ratio(img.width, img.height),
            },
            "thinkingConfig": {"thinkingLevel": thinking},
        },
        # No tools / grounding: external search must stay off for a
        # perception measurement (per Google's evaluation guide).
    }
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    last_err = None
    for attempt in range(3):
        try:
            r = requests.post(ENDPOINT, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as e:
            last_err = str(e)
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 200:
            data = r.json()
            usage = data.get("usageMetadata", {})
            for cand in data.get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    inline = part.get("inlineData") or part.get("inline_data")
                    if inline and inline.get("data"):
                        return base64.b64decode(inline["data"]), usage
            raise RuntimeError(f"200 response carried no image part: {json.dumps(data)[:500]}")
        last_err = f"HTTP {r.status_code}: {r.text[:500]}"
        if r.status_code in (400, 401, 403):
            # Auth / bad-request will not heal on retry.
            raise RuntimeError(last_err)
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"API call failed after 3 attempts: {last_err}")


def load_ids():
    with open(os.path.join(BASE, "manifest.csv")) as f:
        return [r["isic_id"] for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--id", help="run a single ISIC id (with --smoke or full run)")
    ap.add_argument("--thinking", default="high", choices=["minimal", "medium", "high"])
    args = ap.parse_args()

    ids = load_ids()
    if args.id:
        assert args.id in ids, f"{args.id} not in manifest"
        ids = [args.id]
    if args.smoke and not args.id:
        ids = ids[:1]

    if args.dry_run:
        print(f"manifest: {len(ids)} images")
        ref = json.load(open(os.path.join(BASE, "nb_dice30.json")))
        worst = 0.0
        for isic in ids:
            img = os.path.join(BASE, "images", f"{isic}.jpg")
            gt_p = os.path.join(BASE, "gt", f"{isic}.png")
            pf = os.path.join(BASE, "pred", f"{isic}_pred.png")
            assert os.path.exists(img) and os.path.exists(gt_p), isic
            gt = np.array(Image.open(gt_p).convert("L")) > 127
            if os.path.exists(pf):
                pred = np.array(
                    Image.open(pf).convert("L").resize((gt.shape[1], gt.shape[0]), Image.NEAREST)
                ) > 127
                d = dice(pred, gt)
                worst = max(worst, abs(d - ref[isic]))
        print(f"Dice code path OK: max |recomputed - nb_dice30.json| = {worst:.4f}")
        n_calls = len(ids) * 2
        print(f"cost estimate: {n_calls} calls x 2K output (1680 tok x $30/1M = $0.0504)")
        print(f"  output ~${n_calls * 0.0504:.2f} + input ~${n_calls * 0.005:.2f} = ~${n_calls * 0.0554:.2f} total")
        print("dry-run OK -- no API calls made")
        return

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY is not set. Set it in the environment and re-run.", file=sys.stderr)
        sys.exit(2)

    os.makedirs(REPEAT_DIR, exist_ok=True)
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for isic in ids:
        if isic in results and "dice_r1" in results[isic] and "dice_r2" in results[isic]:
            print("skip", isic, flush=True)
            continue
        gt = np.array(Image.open(os.path.join(BASE, "gt", f"{isic}.png")).convert("L")) > 127
        rec = results.get(isic, {})
        masks = {}
        for run in ("r1", "r2"):
            png_path = os.path.join(REPEAT_DIR, f"{isic}_{run}.png")
            if os.path.exists(png_path):
                masks[run] = np.array(Image.open(png_path).convert("L")) > 127
                # Re-decode from the saved PNG at GT size for scoring.
                masks[run] = np.array(
                    Image.open(png_path).convert("L").resize((gt.shape[1], gt.shape[0]), Image.NEAREST)
                ) > 127
                continue
            t0 = time.time()
            png_bytes, usage = call_api(
                os.path.join(BASE, "images", f"{isic}.jpg"), api_key, thinking=args.thinking
            )
            with open(png_path, "wb") as f:
                f.write(png_bytes)
            masks[run] = decode_mask(png_bytes, gt.shape)
            rec[f"sec_{run}"] = round(time.time() - t0, 1)
            rec[f"usage_{run}"] = usage
            print(isic, run, "api ok", rec[f"sec_{run}"], "s", flush=True)
        rec["dice_r1"] = round(dice(masks["r1"], gt), 4)
        rec["dice_r2"] = round(dice(masks["r2"], gt), 4)
        rec["agree_dice"] = round(dice(masks["r1"], masks["r2"]), 4)
        rec["agree_iou"] = round(iou(masks["r1"], masks["r2"]), 4)
        rec["delta_dice"] = round(abs(rec["dice_r1"] - rec["dice_r2"]), 4)
        results[isic] = rec
        json.dump(results, open(OUT, "w"), indent=1)
        print(isic, rec, flush=True)

    d1 = [v["dice_r1"] for v in results.values()]
    d2 = [v["dice_r2"] for v in results.values()]
    ag = [v["agree_dice"] for v in results.values()]
    print(f"\nDONE n={len(results)}")
    print(f"  Dice r1: mean {np.mean(d1):.4f} median {np.median(d1):.4f}")
    print(f"  Dice r2: mean {np.mean(d2):.4f} median {np.median(d2):.4f}")
    print(f"  run agreement Dice: mean {np.mean(ag):.4f} min {np.min(ag):.4f}")
    worst = sorted(results.items(), key=lambda kv: kv[1]["agree_dice"])[:3]
    print("  worst agreement:", [(k, v["agree_dice"]) for k, v in worst])


if __name__ == "__main__":
    main()
