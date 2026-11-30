"""Field-photo augmentation: put clean lab leaves into realistic cluttered scenes.

PlantVillage leaves are photographed on a plain grey/black sheet, so a network trained on
them alone learns "plain background => plant", and misreads soil / neighbouring leaves in
field photos. We fix that by using PlantVillage's leaf masks to *paste* each leaf onto
random backgrounds (real field-photo crops, soil, grass), at random scale and rotation,
with distractor leaves behind it. Segmentation labels are warped with the leaf.
"""
import cv2
import numpy as np


def _noise_texture(S, rng, kind):
    """Procedural soil / grass / grey backgrounds."""
    base = {"soil": np.array([95, 70, 50]), "grass": np.array([60, 110, 45]),
            "grey": np.array([150, 150, 150]), "dark": np.array([40, 40, 35])}[kind]
    base = base + rng.integers(-25, 25, 3)
    n = np.zeros((S, S), np.float32)
    for sigma, amp in [(24, 0.5), (8, 0.35), (2, 0.25)]:
        z = cv2.GaussianBlur(rng.standard_normal((S, S)).astype(np.float32), (0, 0), sigma)
        n += amp * z / (z.std() + 1e-6)
    img = base[None, None] * (1 + 0.28 * n[..., None])
    return np.clip(img, 0, 255).astype(np.uint8)


def random_background(S, rng, field_bank):
    r = rng.random()
    if field_bank is not None and len(field_bank) and r < 0.6:
        im = field_bank[rng.integers(len(field_bank))]
        h = im.shape[0]
        c = int(h * rng.uniform(0.3, 0.7))
        y, x = rng.integers(0, h - c + 1, 2)
        bg = cv2.resize(im[y:y + c, x:x + c], (S, S), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            bg = cv2.GaussianBlur(bg, (0, 0), rng.uniform(0.8, 2.5))
        if rng.random() < 0.5:
            bg = bg[:, ::-1]
        return np.ascontiguousarray(bg)
    return _noise_texture(S, rng, rng.choice(["soil", "grass", "grey", "dark", "soil", "grass"]))


def _warp(img, M, S, interp):
    return cv2.warpAffine(img, M, (S, S), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _rand_affine(S, rng, smin=0.55, smax=1.0):
    s = rng.uniform(smin, smax)
    ang = rng.uniform(-35, 35)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, s)
    M[:, 2] += rng.uniform(-1, 1, 2) * S * (1 - s) / 2 + rng.uniform(-0.08, 0.08, 2) * S
    return M


def composite_one(img, lab, rng, field_bank, leaf_bank, p_clean=0.3):
    """img (S,S,3) uint8, lab (S,S) uint8 {0 bg,1 leaf,2 lesion} -> (img', lab')."""
    S = img.shape[0]
    if rng.random() < p_clean:
        return img, lab
    bg = random_background(S, rng, field_bank).copy()
    # distractor leaves behind the main one (labelled background)
    if leaf_bank is not None and rng.random() < 0.5:
        for _ in range(rng.integers(1, 3)):
            j = rng.integers(len(leaf_bank[0]))
            dimg, dmask = leaf_bank[0][j], leaf_bank[1][j]
            M = _rand_affine(S, rng, 0.5, 0.9)
            M[:, 2] += rng.uniform(-0.35, 0.35, 2) * S
            a = cv2.GaussianBlur(_warp(dmask.astype(np.uint8) * 255, M, S, cv2.INTER_NEAREST), (3, 3), 0)[..., None] / 255.0
            bg = (_warp(dimg, M, S, cv2.INTER_LINEAR) * a + bg * (1 - a)).astype(np.uint8)
    M = _rand_affine(S, rng)
    wl = _warp(lab, M, S, cv2.INTER_NEAREST)
    wi = _warp(img, M, S, cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(((wl > 0) * 255).astype(np.uint8), (3, 3), 0)[..., None] / 255.0
    out = (wi * a + bg * (1 - a)).astype(np.uint8)
    if rng.random() < 0.4:  # field cameras are not perfectly sharp
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.4, 1.2))
    return out, wl


def composite_batch(X, S, rng, field_bank=None, leaf_bank=None, p_clean=0.3):
    outs, labs = [], []
    for i in range(len(X)):
        o, l = composite_one(X[i], S[i], rng, field_bank, leaf_bank, p_clean)
        outs.append(o); labs.append(l)
    return np.stack(outs), np.stack(labs)


def make_leaf_bank(X, S, max_n=600, rng=None):
    """Random subset of (image, leaf mask) pairs used as distractors."""
    rng = rng or np.random.default_rng(0)
    idx = rng.choice(len(X), min(max_n, len(X)), replace=False)
    return X[idx], S[idx] > 0
