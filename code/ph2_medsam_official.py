#!/usr/bin/env python3
"""MedSAM on PH2 (external-validation arm): OFFICIAL inference path.
run_tag: ph2_medsam_official_2026-12-11

Design: ph2_arm_design.md section 2.2 (pre-registered 2026-12-11).
Derived from medsam_official_colab_r3.py (MedSAM_Inference.py-faithful
preprocessing) with the mask-saving / manifest publishing of
medsam_combo_colab.py. The ONLY changes vs r3 are the inputs and the
run_tag:
  - data is the PH2 stratified sample of 30 (ph2_sample30.tar.gz:
    images/<IMD>.png + masks/<IMD>_lesion.png, PNG instead of JPG);
  - the NB-box source masks are Dot's PH2 NB3 run-1 predictions,
    supplied separately (see below) instead of the bundled pred/ dir.

Box conditions (ph2_arm_design.md section 2.2):
  gtbox : tight box of the GT mask (oracle, no padding)
  nbbox : tight box of the NB3 run-1 mask (the mask is resized to GT
          size with Lanczos and binarised at 127 first, as in r3)
  nbbox<m> (only when --margin m > 0): the NB-box expanded by the
          margin m. The expansion definition is IDENTICAL to
          combination_arm_design.md: with w = x_max - x_min and
          h = y_max - y_min, each side moves outward by m*w (x) /
          m*h (y), clipped to [0, W-1] / [0, H-1]; floats are kept
          and converted to 1024 coords as in r3. The condition name
          follows the combination arm (m=0.20 -> "nbbox20"). The
          margin is the one frozen on ISIC by the combination arm's
          selection rule; it is NOT tuned on PH2.

NB3 mask input (the masks are delivered by Dot after this script is
written, so they are an optional input):
  Resolution order for the mask directory:
    1. --nb-mask-dir PATH (CLI)
    2. env PH2_NB_MASK_DIR
    3. "nb_mask_dir" in /content/ph2_run_config.json (uploaded by the
       thin launcher when needed)
    4. <data-dir>/nb if that directory exists (the launcher extracts
       ph2_nb_masks.tar.gz there)
  Inside the directory, a mask for image <IMD> is any file whose name
  starts with <IMD> and ends in .png/.jpg/.jpeg (Dot's deliverables
  are named e.g. IMD003_run01.png); .png is preferred.
  If NO NB masks are found at all, only gtbox is run and the results
  record nbbox_status="skipped_no_nb_masks". If masks are missing
  for individual images, those images run gtbox only and are listed
  in nb_missing (nbbox_status="partial_missing").

Other parameters follow the same resolution pattern: --margin
(CLI) > env PH2_NB_MARGIN > config file > 0.0; --data-dir >
PH2_DATA_DIR > /content/ph2; --out > /content/out. The in-session
supervisor invokes this script with no arguments, so under the
supervisor the defaults / config file apply.

Checkpoint: official medsam_vit_b.pth, acquired and SHA-256-verified
in-session exactly as in r3 (HF mirror -> Zenodo -> Drive).

Runs INSIDE a Colab GPU session under in_session_supervisor.py:
  - SMOKE=1: one image, all available conditions; writes
    /content/out/results.json with smoke_checks.smoke_pass.
    No masks are written in smoke mode.
  - full: all 30 images; per-image rows appended to
    /content/out/partial_results.json after EVERY image; predicted
    masks saved under /content/out/masks/<cond>/<IMD>.png and packed
    into /content/out/masks.tar.gz, whose sha256 is published in
    /content/out/manifest.json after every image.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time

RUN_TAG = "ph2_medsam_official_2026-12-11"
CKPT = "/content/medsam_vit_b.pth"
EXPECTED_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
ZENODO_MD5 = "3bb6db55bd0c9ca30b61248bca72f8d6"
DRIVE_ID = "1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_"
CONFIG_PATH = "/content/ph2_run_config.json"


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


def load_config():
    try:
        with open(CONFIG_PATH) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def resolve_params():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--nb-mask-dir", default=None)
    ap.add_argument("--margin", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config()
    data_dir = (a.data_dir or os.environ.get("PH2_DATA_DIR")
                or cfg.get("data_dir") or "/content/ph2")
    out = a.out or cfg.get("out") or "/content/out"
    margin = a.margin
    if margin is None and os.environ.get("PH2_NB_MARGIN"):
        margin = float(os.environ["PH2_NB_MARGIN"])
    if margin is None and cfg.get("margin") is not None:
        margin = float(cfg["margin"])
    if margin is None:
        margin = 0.0
    nb_dir = (a.nb_mask_dir or os.environ.get("PH2_NB_MASK_DIR")
              or cfg.get("nb_mask_dir"))
    if nb_dir is None:
        cand = os.path.join(data_dir, "nb")
        if os.path.isdir(cand):
            nb_dir = cand
    return data_dir, out, nb_dir, margin


def ensure_data(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    t = "/content/ph2_sample30.tar.gz"
    if os.path.exists(t):
        with tarfile.open(t) as tf:
            tf.extractall(data_dir)
    t = "/content/ph2_nb_masks.tar.gz"
    if os.path.exists(t):
        dest = os.path.join(data_dir, "nb")
        os.makedirs(dest, exist_ok=True)
        with tarfile.open(t) as tf:
            tf.extractall(dest)


def find_nb_mask(nb_dir, imd):
    if not nb_dir or not os.path.isdir(nb_dir):
        return None
    cands = []
    for root, _dirs, files in os.walk(nb_dir):
        for f in files:
            if f.startswith(imd) and f.lower().endswith((".png", ".jpg", ".jpeg")):
                cands.append(os.path.join(root, f))
    if not cands:
        return None
    cands.sort(key=lambda p: (not p.lower().endswith(".png"), p))
    return cands[0]


def main():
    data_dir, out, nb_dir, margin = resolve_params()
    smoke = os.environ.get("SMOKE") == "1"
    os.makedirs(out, exist_ok=True)
    ensure_data(data_dir)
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

    # GPU heartbeat (same as r3): keep the device visibly busy during
    # the checkpoint download and model load.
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
        # combination_arm_design.md definition (identical to the
        # combination arm): each side moves outward by m * (box width)
        # horizontally and m * (box height) vertically; clipped to the
        # image bounds. m = 0 returns the box unchanged.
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

    exp_name = f"nbbox{int(round(margin * 100))}" if margin > 0 else None

    def conditions_for(imd):
        conds = ["gtbox"]
        if find_nb_mask(nb_dir, imd) is not None:
            conds.append("nbbox")
            if exp_name:
                conds.append(exp_name)
        return conds

    def run_one(imd, save_masks):
        gt = np.array(Image.open(os.path.join(
            data_dir, "masks", f"{imd}_lesion.png")).convert("L")) > 127
        # --- official MedSAM_Inference.py image loading + preprocessing (as r3) ---
        img_np = io.imread(os.path.join(data_dir, "images", f"{imd}.png"))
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

        def to_img_coords(box):
            # box is in GT-mask coordinates; scale into image
            # coordinates if the two ever differ (they match in PH2).
            if gt.shape == (H, W):
                return box
            sx = W / gt.shape[1]
            sy = H / gt.shape[0]
            return box * np.array([sx, sy, sx, sy])

        boxes = {"gtbox": to_img_coords(box_of(gt))}
        nb_path = find_nb_mask(nb_dir, imd)
        if nb_path is not None:
            nb = np.array(Image.open(nb_path).convert("L")
                          .resize((gt.shape[1], gt.shape[0]), Image.LANCZOS)) > 127
            nb_box = to_img_coords(box_of(nb))
            boxes["nbbox"] = nb_box
            if exp_name:
                boxes[exp_name] = expand_box(nb_box, margin, W, H)
        row = {}
        for name, box in boxes.items():
            box_1024 = box[None, :] / np.array([W, H, W, H]) * 1024
            seg = medsam_inference_official(image_embedding, box_1024, H, W).astype(bool)
            if seg.shape != gt.shape:  # guard only; shapes matched in r3
                seg = np.array(Image.fromarray(seg.astype(np.uint8) * 255)
                               .resize((gt.shape[1], gt.shape[0]), Image.NEAREST)) > 127
            row[f"dice_{name}"] = dice(seg, gt)
            if save_masks:
                d = os.path.join(out, "masks", name)
                os.makedirs(d, exist_ok=True)
                Image.fromarray((seg.astype(np.uint8)) * 255).save(
                    os.path.join(d, f"{imd}.png"))
        if nb_path is None:
            row["nb_missing"] = True
        return row

    def publish_masks():
        """Pack <out>/masks into masks.tar.gz and refresh manifest.json."""
        masks_dir = os.path.join(out, "masks")
        tar_path = os.path.join(out, "masks.tar.gz")
        tmp = tar_path + ".tmp"
        with tarfile.open(tmp, "w:gz") as tf:
            tf.add(masks_dir, arcname="masks")
        os.replace(tmp, tar_path)
        man = {"shards": [{"file": "masks.tar.gz", "sha256": sha256_of(tar_path)}]}
        with open(os.path.join(out, "manifest.json"), "w") as f:
            json.dump(man, f)

    ids = sorted(f[:-4] for f in os.listdir(os.path.join(data_dir, "images"))
                 if f.endswith(".png"))
    nb_found = {imd: find_nb_mask(nb_dir, imd) for imd in ids}
    n_nb = sum(1 for v in nb_found.values() if v is not None)
    if n_nb == 0:
        nb_status = "skipped_no_nb_masks"
    elif n_nb < len(ids):
        nb_status = "partial_missing"
    else:
        nb_status = "ok"
    planned = ["gtbox"] + (["nbbox"] + ([exp_name] if exp_name else [])
                           if n_nb else [])
    meta = {"run_tag": RUN_TAG, "checkpoint_source": ckpt_source,
            "checkpoint_sha256": ckpt_sha, "device": device,
            "inference_path": "MedSAM_Inference.py-faithful (identical to r3): skimage "
                              "resize (1024,1024) order=3 + global min-max [0,1] + direct "
                              "image_encoder, sigmoid>0.5 after bilinear upsample to (H,W)",
            "dataset": "PH2 stratified sample 30 (ph2_arm_design.md)",
            "nb_mask_dir": nb_dir, "nb_masks_found": n_nb,
            "nbbox_status": nb_status, "margin": margin,
            "conditions": planned}

    if smoke:
        row = run_one(ids[0], save_masks=False)
        ok = ("dice_gtbox" in row
              and all(0.0 <= v <= 1.0 for k, v in row.items() if k.startswith("dice_")))
        with open(os.path.join(out, "results.json"), "w") as f:
            json.dump({**meta, "smoke_checks": {"smoke_pass": bool(ok), "n_images": 1,
                                                "first_image": ids[0], "row": row}}, f, indent=1)
        print("SMOKE", ids[0], row, flush=True)
        return

    partial_path = os.path.join(out, "partial_results.json")
    done = {}
    if os.path.exists(partial_path):
        try:
            done = json.load(open(partial_path)).get("per_image", {})
        except Exception:  # noqa: BLE001
            done = {}
    t0 = time.time()
    for imd in ids:
        if imd in done:
            continue
        done[imd] = run_one(imd, save_masks=True)
        with open(partial_path, "w") as f:
            json.dump({**meta, "per_image": done}, f, indent=1)
        publish_masks()
        print(imd, done[imd], f"({time.time()-t0:.0f}s)", flush=True)
    aggregate = {"n": len(done),
                 "nb_missing": sorted(k for k, v in done.items() if v.get("nb_missing"))}
    for name in planned:
        v = [row[f"dice_{name}"] for row in done.values() if f"dice_{name}" in row]
        if v:
            aggregate[f"{name}_n"] = len(v)
            aggregate[f"{name}_mean"] = float(np.mean(v))
            aggregate[f"{name}_median"] = float(np.median(v))
    results = {**meta, "per_image": done, "aggregate": aggregate}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("DONE", aggregate, flush=True)


if __name__ == "__main__":
    main()
