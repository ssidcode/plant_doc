"""Download the ImageNet-pretrained MobileNetV3-Large weights (timm, hosted on GitHub releases).

Only needed to RE-TRAIN the classifier; the shipped weights/classifier.pt already contains the fine-tuned model.
usage: python scripts/fetch_pretrained.py
"""
import os
import urllib.request

URL = ("https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/"
       "mobilenetv3_large_100_ra-f55367f5.pth")
dst = os.path.join(os.path.dirname(__file__), "..", "weights", "pretrained", "mobilenetv3_large_100.pth")
os.makedirs(os.path.dirname(dst), exist_ok=True)
urllib.request.urlretrieve(URL, dst)
print("saved", os.path.abspath(dst))
