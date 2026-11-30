"""Classical computer-vision building blocks.

These run without any trained weights, so they serve three purposes:
1. fallback when a model file is missing,
2. pseudo-label generator for training the U-Net segmenter,
3. leaf *detection* (region proposals) on multi-leaf photos.
"""
import cv2
import numpy as np


# ------------------------------------------------------------------ leaf mask
def excess_green(img_rgb: np.ndarray) -> np.ndarray:
    """ExG = 2G - R - B on chromaticity-normalised channels, scaled to 0..255."""
    f = img_rgb.astype(np.float32) + 1e-6
    s = f.sum(2, keepdims=True)
    r, g, b = np.moveaxis(f / s, 2, 0)
    exg = 2 * g - r - b  # range roughly [-1, 2]
    return np.clip((exg + 1) / 3 * 255, 0, 255).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8) * 255
    h, w = m.shape
    flood = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)  # seed is always background
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    return m | cv2.bitwise_not(flood[1:-1, 1:-1])


def fill_small_holes(mask: np.ndarray, max_frac=0.004) -> np.ndarray:
    """Fill only small enclosed holes (JPEG speckle, dark spots); keep real gaps between leaf lobes."""
    m = (mask > 0).astype(np.uint8) * 255
    holes = fill_holes(m) & cv2.bitwise_not(m)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(holes, 8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] <= max_frac * m.size:
            m[lab == i] = 255
    return m


def leaf_mask_classical(img_rgb: np.ndarray, min_frac=0.01) -> np.ndarray:
    """Binary (0/255) mask of plant tissue, robust to lesions inside the leaf."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    exg = cv2.GaussianBlur(excess_green(img_rgb), (5, 5), 0)
    _, green = cv2.threshold(exg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # also accept saturated yellow/brown tissue (diseased parts) next to green tissue
    h, s, v = cv2.split(hsv)
    tissue = ((h >= 8) & (h <= 95) & (s >= 60) & (v >= 40)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    near_green = cv2.dilate(green, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = green | (tissue & near_green)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = fill_holes(m)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    min_area = min_frac * m.size
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 255
    return out


def leaf_mask_from_segmented(seg_rgb: np.ndarray) -> np.ndarray:
    """PlantVillage 'segmented' images have a black background -> leaf mask."""
    g = cv2.cvtColor(seg_rgb, cv2.COLOR_RGB2GRAY)
    m = (g > 18).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = fill_small_holes(m)  # black gaps between lobes are real background, keep them
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        m = np.where(lab == big, 255, 0).astype(np.uint8)
    return m


# --------------------------------------------------------------- lesion mask
def lesion_mask_classical(img_rgb: np.ndarray, leaf: np.ndarray, sensitive: bool = False) -> np.ndarray:
    """Pixels inside the leaf that are not healthy green tissue.

    Rules (OpenCV HSV, H in 0..179):
      * necrotic / browning: orange-brown hue (H < 24, or reddish H > 150) and saturated
      * yellow chlorosis (24 <= H < 31) only when the leaf still has green tissue to compare with
      * dark necrosis: very dark, dark-olive, or dark/grey and not green
      * white fungal growth (powdery mildew): low S, high V
      * colour outlier: far from the leaf's own healthy green in Lab space
      * sensitive=True (used only when the classifier already says "diseased"):
        also dull grey-olive spots with little colour (e.g. apple scab)
    """
    leaf_b = leaf > 0
    if leaf_b.sum() < 50:
        return np.zeros_like(leaf)
    blur = cv2.GaussianBlur(img_rgb, (3, 3), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_RGB2HSV).astype(np.int16)
    lab = cv2.cvtColor(blur, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    greenish = (h >= 31) & (h <= 95)
    brown = (((h < 20) | (h > 150)) & (s > 50)) | ((h < 24) & (s > 50) & (v < 150))
    dark = (v < 35) | ((v < 70) & ~greenish & (s > 40)) | ((v < 100) & (h < 33))
    grey_necrosis = (s < 60) & (v < 140) & ~greenish
    white = (s < 45) & (v > 175)

    healthy_ref = leaf_b & (h >= 35) & (h <= 85) & (s > 60) & (v > 70)
    has_ref = healthy_ref.sum() > max(100, 0.15 * leaf_b.sum())
    yellow = (h >= 24) & (h < 31) & (s > 70) & has_ref
    off_hue = brown | yellow
    if has_ref:
        ref = np.median(lab[healthy_ref], axis=0)
        da = lab[..., 1] - ref[1]  # +ve = redder / browner than healthy
        db = lab[..., 2] - ref[2]
        outlier = (da > 18) | ((da > 10) & (db > 15))
        if sensitive:
            # greyish / olive tissue: low chroma, mid-dark lightness, while healthy tissue is clearly green
            L = lab[..., 0]
            chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
            ref_chroma = np.median(chroma[healthy_ref])
            outlier |= (chroma < min(13, 0.6 * ref_chroma)) & (L > 35) & (L < 110)
    else:
        outlier = np.zeros_like(dark)

    m = (off_hue | dark | grey_necrosis | white | outlier) & leaf_b
    # thin dark leaf edge / shadows are not lesions: erode the leaf slightly
    inner = cv2.erode(leaf, np.ones((5, 5), np.uint8)) > 0
    m = (m & inner).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return m & leaf


# ------------------------------------------------------------ leaf detection
def foreground_mask(img_rgb: np.ndarray, min_frac=0.01) -> np.ndarray:
    """Plant tissue mask for detection = vegetation index  OR  'differs from the background colour'.

    The background colour is estimated from the image border. When the border is
    uniform (table, paper, sky), anything clearly different from it counts as
    foreground, which catches brown, purple or pale diseased leaves that ExG misses.
    """
    veg = leaf_mask_classical(img_rgb, min_frac=min_frac)
    lab = cv2.cvtColor(cv2.GaussianBlur(img_rgb, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    b = max(4, min(img_rgb.shape[:2]) // 40)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    ref = np.median(border, 0)
    spread = np.median(np.linalg.norm(border - ref, axis=1))
    if spread < 8:  # uniform background
        dist = np.linalg.norm(lab - ref, axis=2)
        fg = (dist > max(18, 4 * spread)).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        veg = veg | fg
    return fill_holes(veg)


def detect_leaves(img_rgb: np.ndarray, max_leaves=12, min_frac=0.02, split_touching=True):
    """Region proposals for individual leaves.

    1. foreground mask -> connected components (each a leaf or a clump of touching leaves)
    2. inside each component: distance transform -> strong peaks -> watershed split,
       kept only if every resulting part is still leaf-sized (prevents cutting one
       lobed / compound leaf into pieces)
    Returns a list of dicts {box:(x0,y0,x1,y1), mask, score}.
    """
    H, W = img_rgb.shape[:2]
    fg = foreground_mask(img_rgb, min_frac=min_frac / 2)
    min_area = min_frac * H * W
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    regions = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        comp = (labels == i).astype(np.uint8) * 255
        parts = [comp]
        if split_touching:
            dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
            peaks = (dist > 0.6 * dist.max()).astype(np.uint8)
            k, markers = cv2.connectedComponents(peaks)
            if k > 2:  # more than one peak -> try to split
                markers = markers + 1
                markers[(comp > 0) & (peaks == 0)] = 0
                markers[comp == 0] = 1
                ws = cv2.watershed(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), markers.astype(np.int32))
                cand = [((ws == j) & (comp > 0)).astype(np.uint8) * 255 for j in range(2, k + 1)]
                if all((c > 0).sum() >= min_area for c in cand):
                    parts = cand
        regions += parts
    out = []
    for m in regions:
        x, y, w, h = cv2.boundingRect(m)
        pad = int(0.08 * max(w, h))
        box = (max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad))
        out.append(dict(box=box, mask=m, score=float((m > 0).sum()) / (H * W)))
    out.sort(key=lambda d: -d["score"])
    return out[:max_leaves]


def mildew_mask_classical(img_rgb: np.ndarray, leaf: np.ndarray, rel_s=0.6, dv=1.05) -> np.ndarray:
    """Powdery-mildew coating = pale, desaturated patches on an otherwise saturated green leaf.

    Compared with the leaf's OWN green tissue (so it adapts to lighting and crop):
        saturation  < rel_s * reference saturation   and   brightness > dv * reference brightness
    The leaf is eroded first so the pale rim of the leaf edge is not counted.
    """
    lb = cv2.erode((leaf > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if lb.sum() < 100:
        return np.zeros(leaf.shape, np.uint8)
    hsv = cv2.cvtColor(cv2.GaussianBlur(img_rgb, (5, 5), 0), cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    ref = lb & (h >= 30) & (h <= 95) & (s > np.percentile(s[lb], 50))
    s_ref = np.median(s[ref]) if ref.sum() > 50 else np.median(s[lb])
    v_ref = np.median(v[ref]) if ref.sum() > 50 else np.median(v[lb])
    m = lb & (s < rel_s * s_ref) & (v > dv * v_ref) & (h >= 20) & (h <= 110)
    m = m.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return m & leaf


def drop_dark_components(img_rgb, mask, max_L=110):
    """Remove mask components whose mean CIELAB lightness is below max_L (0..255 scale)."""
    L = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    k, cc = cv2.connectedComponents((mask > 0).astype(np.uint8))
    out = mask.copy()
    for i in range(1, k):
        sel = cc == i
        if L[sel].mean() < max_L:
            out[sel] = 0
    return out


# ------------------------------------------------------- classical "healing"
def heal_classical(img_rgb: np.ndarray, lesion: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    """Fallback generator: Telea inpainting + recolour toward the leaf's healthy green."""
    m = cv2.dilate(lesion, np.ones((5, 5), np.uint8)) & leaf
    if m.sum() == 0:
        return img_rgb.copy()
    out = cv2.inpaint(img_rgb, m, 7, cv2.INPAINT_TELEA)
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
    ref_pixels = (leaf > 0) & (m == 0)
    hue_ref = np.median(hsv[..., 0][ref_pixels]) if ref_pixels.sum() > 50 else 50
    hue_ref = float(np.clip(hue_ref, 38, 70))
    sel = m > 0
    hsv[..., 0][sel] = hue_ref
    hsv[..., 1][sel] = np.clip(hsv[..., 1][sel].astype(int), 90, 230)
    hsv[..., 2][sel] = np.clip(hsv[..., 2][sel].astype(int), 80, 210)
    out2 = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    soft = cv2.GaussianBlur(m.astype(np.float32) / 255, (9, 9), 0)[..., None]
    return (out2 * soft + img_rgb * (1 - soft)).astype(np.uint8)


# ---------------------------------------------------------------- drawing
def overlay_mask(img_rgb, mask, color=(255, 40, 40), alpha=0.5, contour=True):
    out = img_rgb.copy()
    sel = mask > 0
    out[sel] = (out[sel] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    if contour:
        cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, 1)
    return out


def heatmap_overlay(img_rgb, prob, alpha=0.45):
    hm = cv2.applyColorMap((np.clip(prob, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return (img_rgb * (1 - alpha) + hm * alpha).astype(np.uint8)
