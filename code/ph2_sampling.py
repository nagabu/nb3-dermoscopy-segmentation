#!/usr/bin/env python3
"""PH2 stratified sampling, per ph2_arm_design.md section 1.2 (seed 20261211).

Deterministic, implementation-independent:
- Parse PH2_dataset.txt; Clinical Diagnosis codes: 0=common nevus, 1=atypical nevus, 2=melanoma.
- Within each category, sort IMD ids by SHA-256("20261211:<IMD>") hex ascending; take the first N
  (melanoma 6, atypical 12, common 12).
- Output the union sorted by IMD id to ph2_sample30.json. Run once; do not re-sample.
"""
import hashlib
import json
import os
import sys

SEED = "20261211"
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ph2_raw", "PH2Dataset")
TXT = os.path.join(BASE, "PH2_dataset.txt")
IMG_ROOT = os.path.join(BASE, "PH2 Dataset images")
TARGETS = {2: 6, 1: 12, 0: 12}  # melanoma, atypical, common
NAMES = {0: "common_nevus", 1: "atypical_nevus", 2: "melanoma"}


def parse_annotations(path):
    rows = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "IMD" not in line:
                continue
            parts = [p.strip() for p in line.split("||")]
            # parts: ['', Name, Histological Diagnosis, Clinical Diagnosis, ...]
            if len(parts) < 4 or not parts[1].startswith("IMD"):
                continue
            try:
                diag = int(parts[3])
            except ValueError:
                continue
            rows[parts[1]] = diag
    return rows


def main():
    rows = parse_annotations(TXT)
    assert len(rows) == 200, f"expected 200 annotated images, got {len(rows)}"
    by_cat = {}
    for imd, diag in rows.items():
        by_cat.setdefault(diag, []).append(imd)
    counts = {NAMES[d]: len(v) for d, v in sorted(by_cat.items())}
    print("population:", counts)
    assert len(by_cat[0]) == 80 and len(by_cat[1]) == 80 and len(by_cat[2]) == 40, counts

    sample = []
    detail = {}
    for diag, n in TARGETS.items():
        keyed = sorted(
            by_cat[diag],
            key=lambda imd: hashlib.sha256(f"{SEED}:{imd}".encode()).hexdigest(),
        )
        picked = keyed[:n]
        detail[NAMES[diag]] = picked
        sample.extend(picked)
    sample.sort()

    missing = []
    for imd in sample:
        img = os.path.join(IMG_ROOT, imd, f"{imd}_Dermoscopic_Image", f"{imd}.bmp")
        mask = os.path.join(IMG_ROOT, imd, f"{imd}_lesion", f"{imd}_lesion.bmp")
        if not (os.path.exists(img) and os.path.exists(mask)):
            missing.append(imd)
    out = {
        "seed": SEED,
        "method": "stratified; within category sort by SHA-256('20261211:<IMD>') hex ascending, take first N",
        "targets": {NAMES[d]: n for d, n in TARGETS.items()},
        "population": counts,
        "by_category": detail,
        "sample30": sample,
        "missing_files": missing,
    }
    outpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ph2_sample30.json")
    with open(outpath, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("sample30:", sample)
    print("missing:", missing)
    print("wrote", outpath)
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
