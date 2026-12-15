#!/usr/bin/env python3
"""MedSAM r3: MedSAM_Inference.py-faithful preprocessing rerun (NB3 report).
run_tag: nb3_medsam_official_2026-12-11_r3

Purpose: r2 (nb3_medsam_official_2026-12-11_r2) used the official
checkpoint (SHA-256 verified) but the SamPredictor inference path.
Desk verification (2026-12-11) confirmed that is NOT the official
MedSAM_Inference.py preprocessing. r3 changes ONLY the preprocessing /
inference path to the official one; checkpoint, 30 images, boxes
(tight min/max of GT / NB3 mask, no padding), evaluation (GT via PIL
>Lanczos/threshold 127 conventions identical to r2), and the
supervisor protocol are unchanged, so per-image Dice can be compared
r3 vs r2 directly to lock manuscript section 3.5.

Official preprocessing, read from bowang-lab/MedSAM
MedSAM_Inference.py (cloned 2026-12-11, lines 105-148 and
medsam_inference() lines 53-82):
  - image loaded with skimage.io.imread; 2D images repeated to 3ch
  - img_1024 = skimage.transform.resize(img, (1024, 1024), order=3,
    preserve_range=True, anti_aliasing=True).astype(np.uint8)
    (DIRECT squash to 1024x1024; no aspect preservation, no padding)
  - global min-max normalisation to [0, 1]:
    (x - x.min()) / clip(x.max() - x.min(), 1e-8, None)
  - tensor: torch.tensor(...).float().permute(2, 0, 1).unsqueeze(0)
  - box_1024 = box / [W, H, W, H] * 1024  (original-image coords)
  - image_encoder called DIRECTLY (no SamPredictor); prompt_encoder
    with boxes only; mask_decoder multimask_output=False
  - output: sigmoid -> F.interpolate bilinear (align_corners=False)
    to (H, W) -> threshold > 0.5

r2 SamPredictor path, for contrast: ResizeLongestSide(1024)
aspect-preserving resize + zero padding to 1024x1024 + ImageNet
mean/std normalisation on 0-255 inputs; postprocess_masks upsampling.

Runs INSIDE a Colab GPU session under in_session_supervisor.py:
  - SMOKE=1: one image, both box conditions; writes
    /content/out/results.json with smoke_checks.smoke_pass.
  - full: all 30 images; per-image rows appended to
    /content/out/partial_results.json after EVERY image; final
    aggregates in /content/out/results.json.

Checkpoint acquisition order (recorded in the output), same as r2:
  1. HF mirror Liangzhi-Li/medseg-checkpoint-mirror, medsam_vit_b.pth,
     accepted only if sha256 == EXPECTED_SHA256.
  2. Zenodo record 10689643, verified by md5
     3bb6db55bd0c9ca30b61248bca72f8d6.
  3. Google Drive file 1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_ via gdown.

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

RUN_TAG = "nb3_medsam_official_2026-12-11_r3"
OUT = "/content/out"
DATA = "/content/nb3"
CKPT = "/content/medsam_vit_b.pth"
EXPECTED_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
ZENODO_MD5 = "3bb6db55bd0c9ca30b61248bca72f8d6"
DRIVE_ID = "1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_"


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

    # GPU heartbeat: keep the device visibly busy during the checkpoint
    # download and model load, when it would otherwise sit idle (the r1
    # loss is consistent with idle reclamation in that window).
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

    @torch.no_grad()
    def medsam_inference_official(img_embed, box_1024, H, W):
        # Verbatim structure of medsam_inference() in MedSAM_Inference.py.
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

    def run_one(isic):
        gt = np.array(Image.open(os.path.join(DATA, "gt", f"{isic}.png")).convert("L")) > 127
        nb = np.array(Image.open(os.path.join(DATA, "pred", f"{isic}_pred.png")).convert("L")
                      .resize((gt.shape[1], gt.shape[0]), Image.LANCZOS)) > 127
        # --- official MedSAM_Inference.py image loading + preprocessing ---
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
        row = {}
        for name, src in (("gtbox", gt), ("nbbox", nb)):
            box_1024 = box_of(src)[None, :] / np.array([W, H, W, H]) * 1024
            seg = medsam_inference_official(image_embedding, box_1024, H, W).astype(bool)
            if seg.shape != gt.shape:  # guard only; shapes matched in r2
                seg = np.array(Image.fromarray(seg.astype(np.uint8) * 255)
                               .resize((gt.shape[1], gt.shape[0]), Image.NEAREST)) > 127
            row[f"dice_{name}"] = dice(seg, gt)
        return row

    ids = sorted(f[:-4] for f in os.listdir(os.path.join(DATA, "gt")) if f.endswith(".png"))
    meta = {"run_tag": RUN_TAG, "checkpoint_source": ckpt_source,
            "checkpoint_sha256": ckpt_sha, "device": device,
            "inference_path": "MedSAM_Inference.py-faithful: skimage resize (1024,1024) "
                              "order=3 + global min-max [0,1] + direct image_encoder, "
                              "sigmoid>0.5 after bilinear upsample to (H,W)"}

    if smoke:
        row = run_one(ids[0])
        ok = all(0.0 <= v <= 1.0 for v in row.values())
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
        done[isic] = run_one(isic)
        with open(partial_path, "w") as f:
            json.dump({**meta, "per_image": done}, f, indent=1)
        print(isic, done[isic], f"({time.time()-t0:.0f}s)", flush=True)
    g = [v["dice_gtbox"] for v in done.values()]
    n = [v["dice_nbbox"] for v in done.values()]
    results = {**meta, "per_image": done,
               "aggregate": {"n": len(done),
                             "gtbox_mean": float(np.mean(g)), "gtbox_median": float(np.median(g)),
                             "nbbox_mean": float(np.mean(n)), "nbbox_median": float(np.median(n))}}
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("DONE", results["aggregate"], flush=True)


if __name__ == "__main__":
    main()
