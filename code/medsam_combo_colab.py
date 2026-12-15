#!/usr/bin/env python3
"""MedSAM combination arm: NB-box margin expansion + mask saving (NB3 report).
run_tag: nb3_medsam_combo_2026-12-11

Design: combination_arm_design.md (pre-registered 2026-12-11 before any
combo result was seen). Derived from medsam_official_colab_r3.py; the
ONLY changes vs r3 are (a) additional box conditions and (b) saving the
predicted masks. Checkpoint acquisition/verification, official
MedSAM_Inference.py-faithful preprocessing, the 30 images, the GT/NB3
mask conventions and the supervisor protocol are identical to r3, so
gtbox / nbbox Dice must reproduce the r3 values (checked in analysis).

Box conditions (box = tight min/max of the source mask, as in r3):
  gtbox    : GT mask box (oracle)
  nbbox    : NB3 mask box, margin 0%
  nbbox10  : NB3 mask box expanded by m=0.10
  nbbox20  : NB3 mask box expanded by m=0.20
  nbbox30  : NB3 mask box expanded by m=0.30
Margin definition (fixed in the design memo): with w = x_max - x_min and
h = y_max - y_min, each side moves outward by m*w (x) or m*h (y):
x_min' = x_min - m*w, x_max' = x_max + m*w, likewise for y; clipped to
[0, W-1] / [0, H-1]. Floats are kept and converted to 1024 coords
exactly as in r3 (box / [W, H, W, H] * 1024).

Runs INSIDE a Colab GPU session under in_session_supervisor.py:
  - SMOKE=1: one image, all five conditions; writes
    /content/out/results.json with smoke_checks.smoke_pass.
    No masks are written in smoke mode.
  - full: all 30 images; per-image rows appended to
    /content/out/partial_results.json after EVERY image; predicted
    masks saved under /content/out/masks/<cond>/<isic>.png and packed
    into /content/out/masks.tar.gz, whose sha256 is published in
    /content/out/manifest.json (shards) after every image so the
    one-shot harvest can pull them incrementally.

Data: /content/nb3_images.tar.gz and /content/nb3_gt_pred.tar.gz
(uploaded by the thin launcher) are extracted to /content/nb3/.
"""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time

RUN_TAG = "nb3_medsam_combo_2026-12-11"
OUT = "/content/out"
DATA = "/content/nb3"
CKPT = "/content/medsam_vit_b.pth"
EXPECTED_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
ZENODO_MD5 = "3bb6db55bd0c9ca30b61248bca72f8d6"
DRIVE_ID = "1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_"

CONDITIONS = ("gtbox", "nbbox", "nbbox10", "nbbox20", "nbbox30")
MARGINS = {"nbbox": 0.0, "nbbox10": 0.10, "nbbox20": 0.20, "nbbox30": 0.30}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def get_checkpoint():
    if os.path.exists(CKPT) and os.path.getsize(CKPT) > 300_000_000:
        return CKPT, "cached", sha256_of(CKPT)
    # 1) HF mirror with published SHA-256
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("Liangzhi-Li/medseg-checkpoint-mirror", "medsam_vit_b.pth")
        s = sha256_of(p)
        if s == EXPECTED_SHA256:
            import shutil
            shutil.copy(p, CKPT)
            return CKPT, "hf_mirror_sha256_verified", s
        print("HF mirror sha mismatch:", s, flush=True)
    except Exception as e:  # noqa: BLE001
        print("HF mirror failed:", e, flush=True)
    # 2) Zenodo API (resolve the file link from the record, no guessed URL)
    try:
        import urllib.request
        with urllib.request.urlopen("https://zenodo.org/api/records/10689643", timeout=60) as r:
            rec = json.load(r)
        link = rec["files"][0]["links"]["self"]
        urllib.request.urlretrieve(link, CKPT)
        if md5_of(CKPT) == ZENODO_MD5:
            return CKPT, "zenodo_md5_verified", sha256_of(CKPT)
        print("Zenodo md5 mismatch", flush=True)
    except Exception as e:  # noqa: BLE001
        print("Zenodo failed:", e, flush=True)
    # 3) Google Drive via gdown
    import gdown
    gdown.download(id=DRIVE_ID, output=CKPT, quiet=False)
    return CKPT, "gdrive_unverified", sha256_of(CKPT)


def ensure_data():
    os.makedirs(DATA, exist_ok=True)
    for t in ("/content/nb3_images.tar.gz", "/content/nb3_gt_pred.tar.gz"):
        if os.path.exists(t):
            with tarfile.open(t) as tf:
                tf.extractall(DATA)


def publish_masks():
    """Pack /content/out/masks into masks.tar.gz and refresh manifest.json."""
    masks_dir = os.path.join(OUT, "masks")
    tar_path = os.path.join(OUT, "masks.tar.gz")
    tmp = tar_path + ".tmp"
    with tarfile.open(tmp, "w:gz") as tf:
        tf.add(masks_dir, arcname="masks")
    os.replace(tmp, tar_path)
    man = {"shards": [{"file": "masks.tar.gz", "sha256": sha256_of(tar_path)}]}
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(man, f)


def main():
    smoke = os.environ.get("SMOKE") == "1"
    os.makedirs(OUT, exist_ok=True)
    ensure_data()
    try:
        import segment_anything  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                               "git+https://github.com/facebookresearch/segment-anything.git"])
    try:
        import skimage  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "scikit-image"])
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from segment_anything import sam_model_registry
    from skimage import io, transform

    # GPU heartbeat (same as r3): keep the device visibly busy during the
    # checkpoint download and model load.
    import threading

    def _heartbeat():
        while True:
            try:
                if torch.cuda.is_available():
                    a = torch.randn(512, 512, device="cuda")
                    _ = a @ a
                    torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(20)

    threading.Thread(target=_heartbeat, daemon=True).start()

    ckpt, ckpt_source, ckpt_sha = get_checkpoint()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=ckpt)
    sam.to(device=device)
    sam.eval()
    print(f"checkpoint source={ckpt_source} sha256={ckpt_sha} device={device}", flush=True)

    def dice(a, b):
        inter = int((a & b).sum())
        return float(2 * inter / (a.sum() + b.sum())) if (a.sum() + b.sum()) else 1.0

    def box_of(mask):
        ys, xs = np.where(mask)
        return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=float)

    def expand_box(box, m, W, H):
        # Design-memo definition: each side moves outward by m * (box
        # width) horizontally and m * (box height) vertically; clipped
        # to the image bounds. m = 0 returns the box unchanged.
        x0, y0, x1, y1 = box
        w = x1 - x0
        h = y1 - y0
        return np.array([
            min(max(x0 - m * w, 0.0), W - 1.0),
            min(max(y0 - m * h, 0.0), H - 1.0),
            min(max(x1 + m * w, 0.0), W - 1.0),
            min(max(y1 + m * h, 0.0), H - 1.0),
        ], dtype=float)

    @torch.no_grad()
    def medsam_inference_official(img_embed, box_1024, H, W):
        # Verbatim structure of medsam_inference() in MedSAM_Inference.py
        # (identical to r3).
        box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=img_embed.device)
        if len(box_torch.shape) == 2:
            box_torch = box_torch[:, None, :]  # (B, 1, 4)
        sparse_embeddings, dense_embeddings = sam.prompt_encoder(
            points=None,
            boxes=box_torch,
            masks=None,
        )
        low_res_logits, _ = sam.mask_decoder(
            image_embeddings=img_embed,
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        low_res_pred = torch.sigmoid(low_res_logits)
        low_res_pred = F.interpolate(
            low_res_pred,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
        low_res_pred = low_res_pred.squeeze().cpu().numpy()
        return (low_res_pred > 0.5).astype(np.uint8)

    def run_one(isic, save_masks):
        gt = np.array(Image.open(os.path.join(DATA, "gt", f"{isic}.png")).convert("L")) > 127
        nb = np.array(Image.open(os.path.join(DATA, "pred", f"{isic}_pred.png")).convert("L")
                      .resize((gt.shape[1], gt.shape[0]), Image.LANCZOS)) > 127
        # --- official MedSAM_Inference.py image loading + preprocessing (as r3) ---
        img_np = io.imread(os.path.join(DATA, "images", f"{isic}.jpg"))
        if len(img_np.shape) == 2:
            img_3c = np.repeat(img_np[:, :, None], 3, axis=-1)
        else:
            img_3c = img_np
        H, W, _ = img_3c.shape
        img_1024 = transform.resize(
            img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
        ).astype(np.uint8)
        img_1024 = (img_1024 - img_1024.min()) / np.clip(
            img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None
        )  # normalize to [0, 1], (H, W, 3)
        img_1024_tensor = (
            torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)
        )
        with torch.no_grad():
            image_embedding = sam.image_encoder(img_1024_tensor)  # (1, 256, 64, 64)
        gt_box = box_of(gt)
        nb_box = box_of(nb)
        boxes = {"gtbox": gt_box}
        for name, m in MARGINS.items():
            boxes[name] = expand_box(nb_box, m, W, H)
        row = {}
        for name in CONDITIONS:
            box_1024 = boxes[name][None, :] / np.array([W, H, W, H]) * 1024
            seg = medsam_inference_official(image_embedding, box_1024, H, W).astype(bool)
            if seg.shape != gt.shape:  # guard only; shapes matched in r3
                seg = np.array(Image.fromarray(seg.astype(np.uint8) * 255)
                               .resize((gt.shape[1], gt.shape[0]), Image.NEAREST)) > 127
            row[f"dice_{name}"] = dice(seg, gt)
            if save_masks:
                d = os.path.join(OUT, "masks", name)
                os.makedirs(d, exist_ok=True)
                Image.fromarray((seg.astype(np.uint8)) * 255).save(
                    os.path.join(d, f"{isic}.png"))
        return row

    ids = sorted(f[:-4] for f in os.listdir(os.path.join(DATA, "gt")) if f.endswith(".png"))
    meta = {"run_tag": RUN_TAG, "checkpoint_source": ckpt_source,
            "checkpoint_sha256": ckpt_sha, "device": device,
            "inference_path": "MedSAM_Inference.py-faithful (identical to r3): skimage "
                              "resize (1024,1024) order=3 + global min-max [0,1] + direct "
                              "image_encoder, sigmoid>0.5 after bilinear upsample to (H,W)",
            "conditions": list(CONDITIONS),
            "margins": MARGINS}

    if smoke:
        row = run_one(ids[0], save_masks=False)
        ok = len(row) == len(CONDITIONS) and all(0.0 <= v <= 1.0 for v in row.values())
        with open(os.path.join(OUT, "results.json"), "w") as f:
            json.dump({**meta, "smoke_checks": {"smoke_pass": bool(ok), "n_images": 1,
                                                "first_image": ids[0], "row": row}}, f, indent=1)
        print("SMOKE", ids[0], row, flush=True)
        return

    partial_path = os.path.join(OUT, "partial_results.json")
    done = {}
    if os.path.exists(partial_path):
        try:
            done = json.load(open(partial_path)).get("per_image", {})
        except Exception:  # noqa: BLE001
            done = {}
    t0 = time.time()
    for isic in ids:
        if isic in done:
            continue
        done[isic] = run_one(isic, save_masks=True)
        with open(partial_path, "w") as f:
            json.dump({**meta, "per_image": done}, f, indent=1)
        publish_masks()
        print(isic, done[isic], f"({time.time()-t0:.0f}s)", flush=True)
    aggregate = {"n": len(done)}
    for name in CONDITIONS:
        v = [row[f"dice_{name}"] for row in done.values()]
        aggregate[f"{name}_mean"] = float(np.mean(v))
        aggregate[f"{name}_median"] = float(np.median(v))
    results = {**meta, "per_image": done, "aggregate": aggregate}
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("DONE", aggregate, flush=True)


if __name__ == "__main__":
    main()
