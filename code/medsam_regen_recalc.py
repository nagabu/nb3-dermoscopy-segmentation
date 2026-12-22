#!/usr/bin/env python3
"""MedSAM combination recalculation with regenerated Route A masks (2026-12-17).
Identical conditions/preprocessing to medsam_combo_colab.py; only the 16
regenerated pred masks differ. Runs on naganuc.
"""
import hashlib, json, os, sys, time
import numpy as np

BASE = os.path.expanduser("~/muse-exp/nb3_regen")
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "out")
CKPT = os.path.join(BASE, "medsam_vit_b.pth")
EXPECTED_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
CONDITIONS = ("gtbox", "nbbox", "nbbox10", "nbbox20", "nbbox30")
MARGINS = {"nbbox": 0.0, "nbbox10": 0.10, "nbbox20": 0.20, "nbbox30": 0.30}

def sha256_of(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main():
    os.makedirs(OUT, exist_ok=True)
    sys.path.insert(0, os.path.join(BASE, "medsam_repo"))
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from segment_anything import sam_model_registry
    from skimage import io, transform
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    if not (os.path.exists(CKPT) and sha256_of(CKPT) == EXPECTED_SHA256):
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("Liangzhi-Li/medseg-checkpoint-mirror", "medsam_vit_b.pth")
        s = sha256_of(p)
        print("hf mirror sha", s, flush=True)
        assert s == EXPECTED_SHA256, "checkpoint sha mismatch"
        import shutil; shutil.copy(p, CKPT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=CKPT)
    sam.to(device=device); sam.eval()
    print("device", device, "ckpt sha", sha256_of(CKPT), flush=True)

    def dice(a, b):
        inter = int((a & b).sum())
        return float(2 * inter / (a.sum() + b.sum())) if (a.sum() + b.sum()) else 1.0
    def box_of(mask):
        ys, xs = np.where(mask)
        return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=float)
    def expand_box(box, m, W, H):
        x0, y0, x1, y1 = box; w = x1 - x0; h = y1 - y0
        return np.array([min(max(x0 - m*w, 0.0), W-1.0), min(max(y0 - m*h, 0.0), H-1.0),
                         min(max(x1 + m*w, 0.0), W-1.0), min(max(y1 + m*h, 0.0), H-1.0)], dtype=float)
    @torch.no_grad()
    def infer(img_embed, box_1024, H, W):
        box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=img_embed.device)
        if len(box_torch.shape) == 2:
            box_torch = box_torch[:, None, :]
        sparse, dense = sam.prompt_encoder(points=None, boxes=box_torch, masks=None)
        logits, _ = sam.mask_decoder(image_embeddings=img_embed,
            image_pe=sam.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense, multimask_output=False)
        pred = F.interpolate(torch.sigmoid(logits), size=(H, W), mode="bilinear", align_corners=False)
        return (pred.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

    ids = sorted(f[:-4] for f in os.listdir(os.path.join(DATA, "gt")) if f.endswith(".png"))
    print("n ids", len(ids), ids, flush=True)
    done = {}
    partial = os.path.join(OUT, "partial_results.json")
    if os.path.exists(partial):
        done = json.load(open(partial)).get("per_image", {})
    t0 = time.time()
    for isic in ids:
        if isic in done:
            continue
        gt = np.array(Image.open(os.path.join(DATA, "gt", f"{isic}.png")).convert("L")) > 127
        nb = np.array(Image.open(os.path.join(DATA, "pred", f"{isic}_pred.png")).convert("L")
                      .resize((gt.shape[1], gt.shape[0]), Image.LANCZOS)) > 127
        img_np = io.imread(os.path.join(DATA, "images", f"{isic}.jpg"))
        img_3c = np.repeat(img_np[:, :, None], 3, axis=-1) if len(img_np.shape) == 2 else img_np
        H, W, _ = img_3c.shape
        img_1024 = transform.resize(img_3c, (1024, 1024), order=3, preserve_range=True,
                                    anti_aliasing=True).astype(np.uint8)
        img_1024 = (img_1024 - img_1024.min()) / np.clip(img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None)
        tensor = torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = sam.image_encoder(tensor)
        boxes = {"gtbox": box_of(gt)}
        for name, m in MARGINS.items():
            boxes[name] = expand_box(box_of(nb), m, W, H)
        row = {}
        for name in CONDITIONS:
            box_1024 = boxes[name][None, :] / np.array([W, H, W, H]) * 1024
            seg = infer(emb, box_1024, H, W).astype(bool)
            row[f"dice_{name}"] = dice(seg, gt)
            d = os.path.join(OUT, "masks", name); os.makedirs(d, exist_ok=True)
            Image.fromarray(seg.astype(np.uint8) * 255).save(os.path.join(d, f"{isic}.png"))
        # union of NB mask with unexpanded / expanded MedSAM masks
        for name in ("nbbox", "nbbox10"):
            seg = np.array(Image.open(os.path.join(OUT, "masks", name, f"{isic}.png")).convert("L")) > 127
            row[f"dice_union_{name}"] = dice(seg | nb, gt)
        row["dice_nb"] = dice(nb, gt)
        done[isic] = row
        with open(partial, "w") as f:
            json.dump({"per_image": done}, f, indent=1)
        print(isic, row, f"({time.time()-t0:.0f}s)", flush=True)
    agg = {"n": len(done)}
    for k in done[ids[0]]:
        v = [r[k] for r in done.values()]
        agg[k + "_mean"] = float(np.mean(v)); agg[k + "_median"] = float(np.median(v))
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"run_tag": "nb3_medsam_regen_2026-12-17", "device": device,
                   "checkpoint_sha256": sha256_of(CKPT), "per_image": done, "aggregate": agg}, f, indent=1)
    print("DONE", agg, flush=True)

if __name__ == "__main__":
    main()
