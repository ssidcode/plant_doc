"""Shared helpers for the training scripts: data loading and GPU/CPU-friendly batch augmentation."""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MEAN = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
STD = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_cache(path):
    d = np.load(path)
    return d["X"], d["y"], d["seg"], d["split"]


def to_tensor(x_uint8):
    """(N,H,W,3) uint8 -> (N,3,H,W) float in [-1, 1]."""
    x = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN) / STD


def augment(x, *masks, color=True):
    """Same random flip / rot90 for image and masks; colour jitter for the image only.

    x: (B,3,H,W) in [-1,1]; masks: (B,H,W) or (B,C,H,W) tensors.
    """
    if torch.rand(1) < 0.5:
        x = x.flip(-1); masks = [m.flip(-1) for m in masks]
    if torch.rand(1) < 0.5:
        x = x.flip(-2); masks = [m.flip(-2) for m in masks]
    k = int(torch.randint(0, 4, (1,)))
    if k:
        x = torch.rot90(x, k, (-2, -1)); masks = [torch.rot90(m, k, (-2, -1)) for m in masks]
    if color:
        B = x.shape[0]
        bright = (torch.rand(B, 1, 1, 1) - 0.5) * 0.3
        contrast = 1 + (torch.rand(B, 1, 1, 1) - 0.5) * 0.4
        chan = 1 + (torch.rand(B, 3, 1, 1) - 0.5) * 0.08  # slight white-balance shift
        mean = x.mean((1, 2, 3), keepdim=True)
        x = ((x - mean) * contrast + mean + bright) * chan
        x = x.clamp(-1, 1)
    return (x, *masks) if masks else x


def random_resized_crop(x, scale=(0.75, 1.0)):
    B, _, H, W = x.shape
    s = float(torch.empty(1).uniform_(*scale))
    h, w = int(H * s), int(W * s)
    i, j = int(torch.randint(0, H - h + 1, (1,))), int(torch.randint(0, W - w + 1, (1,)))
    return F.interpolate(x[:, :, i:i + h, j:j + w], size=(H, W), mode="bilinear", align_corners=False)


class Timer:
    def __init__(self):
        self.t = time.time()

    def __str__(self):
        return f"{time.time() - self.t:6.1f}s"


# ------------------------------------------------------------ field data helpers
def load_plantdoc(path):
    d = np.load(path)
    return d["X"], d["y"], d["split"]


def fixed_composite(X, S, field_bank, leaf_bank, seed=123, p_clean=0.0):
    """Deterministic cluttered version of a clean set (for stable validation / test numbers)."""
    from pdv.augment import composite_batch
    return composite_batch(X, S, np.random.default_rng(seed), field_bank, leaf_bank, p_clean)
