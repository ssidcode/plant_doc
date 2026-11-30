"""Build a field-photo cache from PlantDoc (real photos: cluttered backgrounds, hands, multiple leaves).

PlantDoc folders are mapped to our 38 PlantVillage-style class names; classes that
PlantDoc has but we don't (and vice versa) are skipped.  PlantDoc's own train/test split
is kept: train -> 90 % train / 10 % val, test -> split 2 (an honest *field* test set).

usage: python scripts/prepare_plantdoc.py --root <PlantDoc-Dataset dir> --size 128
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pdv.classes import CLASS_NAMES  # noqa: E402

MAP = {
    "Apple Scab Leaf": "Apple___Apple_scab", "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust", "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot", "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight", "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy", "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight", "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy", "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy", "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot", "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot", "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy", "grape leaf black rot": "Grape___Black_rot",
}

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--size", type=int, default=128)
ap.add_argument("--out", default="data/plantdoc_128.npz")
a = ap.parse_args()
rng = np.random.default_rng(0)
X, Y, SP = [], [], []
for part in ("train", "test"):
    for folder, cname in MAP.items():
        d = os.path.join(a.root, part, folder)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            img = cv2.imread(os.path.join(d, f))
            if img is None:
                continue
            X.append(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (a.size, a.size), interpolation=cv2.INTER_AREA))
            Y.append(CLASS_NAMES.index(cname))
            SP.append(2 if part == "test" else (1 if rng.random() < 0.1 else 0))
np.savez_compressed(a.out, X=np.stack(X), y=np.array(Y), split=np.array(SP, np.uint8))
print("saved", a.out, len(Y), "images; train/val/test =", [(np.array(SP) == k).sum() for k in range(3)])
