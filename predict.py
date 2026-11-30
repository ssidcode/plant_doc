"""Command-line inference (no UI).

usage: python predict.py path/to/leaf.jpg [--whole] [--out results/]
Writes <name>_annotated.jpg, <name>_leafN_panel.jpg (crop | lesions | healthy) and <name>_report.md
"""
import argparse
import os

import cv2
import numpy as np

from pdv import cv_utils as cvu
from pdv.pipeline import PlantDoctor, annotate
from pdv.report import to_markdown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--whole", action="store_true", help="treat each image as a single leaf")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    doc = PlantDoctor()
    for path in a.images:
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        s = 512 / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        res = doc.analyse(img, whole_image=a.whole)
        stem = os.path.join(a.out, os.path.splitext(os.path.basename(path))[0])
        cv2.imwrite(stem + "_annotated.jpg", cv2.cvtColor(annotate(img, res), cv2.COLOR_RGB2BGR))
        for i, r in enumerate(res, 1):
            panel = np.hstack([r.crop, cvu.overlay_mask(r.crop, r.lesion_mask), r.healed])
            cv2.imwrite(f"{stem}_leaf{i}_panel.jpg", cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            print(f"{path} leaf {i}: {r.label} ({r.confidence:.0%}), infected {r.lesion_pct:.1f}%")
        open(stem + "_report.md", "w").write(to_markdown(res, os.path.basename(path)))


if __name__ == "__main__":
    main()
