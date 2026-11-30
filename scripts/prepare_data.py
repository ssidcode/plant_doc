"""Build a training cache from the PlantVillage dataset.

Expected input layout (as in github.com/spMohanty/PlantVillage-Dataset):
    <root>/color/<Class>/<img>.JPG
    <root>/segmented/<Class>/<img>_final_masked.jpg   (optional, gives clean leaf masks)

Output: data/plantvillage_<size>.npz with
    X      uint8 (N,S,S,3)  RGB images
    y      int64 (N,)       class index (see pdv.classes.CLASS_NAMES)
    seg    uint8 (N,S,S)    0 = background, 1 = healthy leaf, 2 = lesion   (pseudo-labels)
    split  uint8 (N,)       0 = train, 1 = val, 2 = test

Lesion masks are *pseudo-labels* from colour rules (pdv.cv_utils.lesion_mask_classical).
Images of healthy classes get an empty lesion mask. Powdery-mildew classes use a dedicated rule
(pdv.cv_utils.mildew_mask_classical: pale desaturated coating relative to the leaf's own green) because their
lesions are *lighter* than the leaf, the opposite of necrosis.
The train/val/test split is decided by a hash of the file name, so adding more images later never
moves an existing image between splits. The U-Net trained on these
labels learns a smoother, more consistent version of the rules and also learns
to segment the leaf itself from the background.

usage: python scripts/prepare_data.py --root /path/to/PlantVillage/raw --size 128
"""
import argparse
import hashlib
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pdv.classes import CLASS_NAMES, is_healthy  # noqa: E402
from pdv.cv_utils import (leaf_mask_classical, leaf_mask_from_segmented, lesion_mask_classical,  # noqa: E402
                          mildew_mask_classical)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--per-class", type=int, default=0, help="cap images per class (0 = all)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--samples", default="samples", help="copy a few test images here for the demo")
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    X, Y, SEG, SPLIT = [], [], [], []
    for ci, cname in enumerate(CLASS_NAMES):
        cdir = os.path.join(a.root, "color", cname)
        files = sorted(f for f in os.listdir(cdir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if a.per_class:
            files = files[: a.per_class]
        n = len(files)
        shown = False
        for i, f in enumerate(files):
            img = cv2.imread(os.path.join(cdir, f))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            segf = os.path.join(a.root, "segmented", cname, os.path.splitext(f)[0] + "_final_masked.jpg")
            seg_img = cv2.imread(segf) if os.path.exists(segf) else None
            leaf = (leaf_mask_from_segmented(cv2.cvtColor(seg_img, cv2.COLOR_BGR2RGB))
                    if seg_img is not None else leaf_mask_classical(img))
            if is_healthy(cname):
                lesion = np.zeros_like(leaf)
            elif cname.endswith("Powdery_mildew"):  # white coating needs its own rule
                lesion = mildew_mask_classical(img, leaf)
            else:
                lesion = lesion_mask_classical(img, leaf)
            lab = np.zeros(leaf.shape, np.uint8)
            lab[leaf > 0] = 1
            lab[lesion > 0] = 2
            S = a.size
            X.append(cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA))
            SEG.append(cv2.resize(lab, (S, S), interpolation=cv2.INTER_NEAREST))
            Y.append(ci)
            h = int(hashlib.md5(f.encode()).hexdigest(), 16) % 10
            split = 1 if h == 0 else 2 if h == 1 else 0
            SPLIT.append(split)
            if split == 2 and not shown and a.samples:
                shown = True  # one test image per class for the demo
                os.makedirs(a.samples, exist_ok=True)
                shutil.copy(os.path.join(cdir, f), os.path.join(a.samples, f"{cname}.jpg".replace(" ", "_")))
        print(f"{ci:2d} {cname:55s} {n}")

    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"plantvillage_{a.size}.npz")
    np.savez_compressed(out, X=np.stack(X), y=np.array(Y), seg=np.stack(SEG), split=np.array(SPLIT, np.uint8))
    print("saved", out, len(Y), "images")


if __name__ == "__main__":
    main()
