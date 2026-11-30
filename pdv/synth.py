"""Synthetic disease: paint realistic symptoms onto HEALTHY leaves.

This gives the generator unlimited *paired* training data (diseased-looking input, healthy
ground truth) without needing real before/after photos of the same leaf.

Symptom types
  necrosis   brown / dark / tan spots and blotches with a yellow halo (blights, leaf spots, scab, rot)
  transplant real lesions cut from other diseased leaves (PlantVillage pseudo-masks) pasted in
  mildew     semi-transparent white-grey coating that leaves the veins faintly visible
  chlorosis  yellowing / pale mottling (viruses, nutrient stress, early blight halos)
"""
import cv2
import numpy as np


def smooth_noise(S, rng, sigma):
    z = cv2.GaussianBlur(rng.standard_normal((S, S)).astype(np.float32), (0, 0), sigma)
    return (z - z.mean()) / (z.std() + 1e-6)


def blob_mask(S, rng, coverage, sigma):
    z = smooth_noise(S, rng, sigma)
    return (z > np.quantile(z, 1 - coverage)).astype(np.uint8)


def spot_mask(S, rng, n):
    m = np.zeros((S, S), np.uint8)
    for _ in range(n):
        c = (int(rng.integers(0, S)), int(rng.integers(0, S)))
        ax = (int(rng.integers(1, max(2, S // 14))), int(rng.integers(1, max(2, S // 14))))
        cv2.ellipse(m, c, ax, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    return m


def _alpha(mask, blur=3):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), blur / 2)[..., None].clip(0, 1)


NECROTIC = np.array([[110, 70, 40], [70, 45, 30], [150, 120, 75], [90, 90, 55], [45, 40, 35], [130, 85, 50]], np.float32)


def apply_necrosis(img, mask, rng):
    S = img.shape[0]
    col = NECROTIC[rng.integers(len(NECROTIC))] + rng.integers(-15, 15, 3)
    tex = 1 + 0.18 * smooth_noise(S, rng, 1.5)[..., None]
    lesion = np.clip(col[None, None] * tex, 0, 255)
    out = img.astype(np.float32)
    if rng.random() < 0.7:  # yellow halo around the lesion
        halo = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=int(rng.integers(1, 3))) - mask
        out = out * (1 - 0.55 * _alpha(halo)) + np.array([190, 180, 70], np.float32) * 0.55 * _alpha(halo)
    a = _alpha(mask, 2.5) * rng.uniform(0.8, 1.0)
    return np.clip(out * (1 - a) + lesion * a, 0, 255).astype(np.uint8)


def apply_mildew(img, mask, rng):
    S = img.shape[0]
    white = np.array([228, 230, 222], np.float32) + rng.integers(-12, 12, 3)
    a = _alpha(mask, 5) * rng.uniform(0.35, 0.8)
    a = a * (0.75 + 0.25 * smooth_noise(S, rng, 1.0)[..., None].clip(-1, 1))  # powdery speckle
    out = img.astype(np.float32)
    return np.clip(out * (1 - a) + white * a, 0, 255).astype(np.uint8)


def apply_chlorosis(img, mask, rng):
    yellow = np.array([175, 190, 70], np.float32) + rng.integers(-15, 15, 3)
    a = _alpha(mask, 6) * rng.uniform(0.3, 0.7)
    return np.clip(img.astype(np.float32) * (1 - a) + yellow * a, 0, 255).astype(np.uint8)


def apply_transplant(img, leaf, rng, donors):
    """Paste real lesion pixels (colour + shape) from a random diseased donor leaf."""
    dX, dS = donors
    S = img.shape[0]
    for _ in range(5):
        j = rng.integers(len(dX))
        les = (dS[j] == 2).astype(np.uint8)
        if les.sum() > 12:
            break
    else:
        return img, np.zeros((S, S), np.uint8)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), float(rng.integers(0, 360)), float(rng.uniform(0.8, 1.3)))
    M[:, 2] += rng.uniform(-0.3, 0.3, 2) * S
    wl = cv2.warpAffine(les, M, (S, S), flags=cv2.INTER_NEAREST)
    wi = cv2.warpAffine(dX[j], M, (S, S), flags=cv2.INTER_LINEAR)
    wl = wl & (leaf > 0).astype(np.uint8)
    a = _alpha(wl, 2)
    return np.clip(img * (1 - a) + wi * a, 0, 255).astype(np.uint8), wl


def synth_pair(img, leaf, rng, donors):
    """img: healthy (S,S,3) uint8; leaf: (S,S) bool-ish. Returns (corrupted, input_mask, affected_fraction)."""
    S = img.shape[0]
    leaf = (leaf > 0).astype(np.uint8)
    out, affected = img.copy(), np.zeros((S, S), np.uint8)
    for _ in range(int(rng.integers(1, 3))):
        kind = rng.choice(["necrosis", "necrosis", "transplant", "transplant", "mildew", "mildew", "chlorosis"])
        if kind == "necrosis":
            m = spot_mask(S, rng, int(rng.integers(3, 40))) if rng.random() < 0.6 else \
                blob_mask(S, rng, rng.uniform(0.03, 0.25), rng.uniform(4, 9))
            m &= leaf
            out = apply_necrosis(out, m, rng)
        elif kind == "transplant":
            out, m = apply_transplant(out, leaf, rng, donors)
        elif kind == "mildew":
            m = blob_mask(S, rng, rng.uniform(0.1, 0.6), rng.uniform(3, 8)) & leaf
            out = apply_mildew(out, m, rng)
        else:
            m = blob_mask(S, rng, rng.uniform(0.1, 0.5), rng.uniform(5, 12)) & leaf
            out = apply_chlorosis(out, m, rng)
        affected |= m
    r = rng.random()  # the mask the generator sees: exact, loose, or whole leaf (diffuse disease)
    if r < 0.12:
        mask = leaf.copy()
    elif r < 0.35:
        mask = cv2.dilate(affected, np.ones((13, 13), np.uint8)) & leaf
    else:
        k = int(rng.integers(2, 5)) * 2 + 1
        mask = cv2.dilate(affected, np.ones((k, k), np.uint8)) & leaf
    return out, mask, float(affected.sum()) / max(1, int(leaf.sum()))
