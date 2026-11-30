"""End-to-end inference: detect leaves -> classify -> segment lesions -> generate healthy leaf -> guidance.

Every stage has a trained-model path and a classical fallback, so the app runs
even if a weight file is missing (the UI shows which backend was used).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from . import cv_utils as cvu
from .classes import CLASS_NAMES, is_healthy, split_label
from .models import RestoreUNet, SegUNet, build_classifier
from .treatments import get_guidance

# diseases whose symptoms are spread over the whole leaf (mottling, curling, stippling),
# so "% infected area" from a lesion mask understates them
DIFFUSE = {"Tomato_mosaic_virus", "Tomato_Yellow_Leaf_Curl_Virus", "Haunglongbing_(Citrus_greening)",
           "Spider_mites Two-spotted_spider_mite"}
DIFFUSE_NOTE = ("This condition causes diffuse symptoms (mottling / curling / stippling) across the whole leaf, "
                "so the infected-area % understates it. Treat the plant as affected.")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "weights")
torch.set_num_threads(max(1, os.cpu_count() or 1))


def _to_tensor(img_rgb_uint8: np.ndarray, size: int) -> torch.Tensor:
    x = cv2.resize(img_rgb_uint8, (size, size), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(x).permute(2, 0, 1).float()[None] / 255.0
    return (x - 0.5) / 0.5


def _to_uint8(t: torch.Tensor) -> np.ndarray:
    return ((t[0].permute(1, 2, 0).clamp(-1, 1).cpu().numpy() + 1) * 127.5).astype(np.uint8)


@dataclass
class LeafResult:
    box: tuple
    crop: np.ndarray
    leaf_mask: np.ndarray
    lesion_mask: np.ndarray
    lesion_prob: np.ndarray
    healed: np.ndarray
    top_k: list  # [(class_name, prob), ...]
    lesion_pct: float
    guidance: dict
    backends: dict = field(default_factory=dict)
    note: str = ""

    @property
    def label(self):
        return self.top_k[0][0]

    @property
    def confidence(self):
        return self.top_k[0][1]


class PlantDoctor:
    def __init__(self, weights_dir: str = WEIGHTS, size: int = 128, yolo_weights: str | None = None):
        self.size = size
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.clf = self._load(build_classifier(), os.path.join(weights_dir, "classifier.pt"))
        self.seg = self._load(SegUNet(), os.path.join(weights_dir, "segmenter.pt"))
        self.gen = self._load(RestoreUNet(), os.path.join(weights_dir, "generator.pt"))
        self.yolo = None
        self.last_crop_conf = {}
        yw = yolo_weights or os.path.join(weights_dir, "leaf_yolo.pt")
        if os.path.exists(yw):
            try:
                from ultralytics import YOLO  # optional dependency
                self.yolo = YOLO(yw)
            except Exception as e:  # pragma: no cover
                print("YOLO weights found but ultralytics unavailable:", e)

    def _load(self, model, path):
        if not os.path.exists(path):
            return None
        model.load_state_dict(torch.load(path, map_location=self.dev))
        return model.to(self.dev).eval()

    @property
    def status(self):
        return {
            "detector": "YOLOv8 (trained)" if self.yolo else "Vegetation index + watershed (classical)",
            "classifier": "MobileNetV3-Large (ImageNet-pretrained, fine-tuned)" if self.clf else "not available - train it",
            "segmenter": "U-Net (trained)" if self.seg else "Colour rules (classical)",
            "generator": "Restoration GAN, residual U-Net (trained)" if self.gen else "Telea inpainting + recolour (classical)",
        }

    # ------------------------------------------------------------ detection
    def detect(self, img: np.ndarray, whole_image=False, max_leaves=8):
        H, W = img.shape[:2]
        if whole_image:
            return [dict(box=(0, 0, W, H), score=1.0)]
        if self.yolo is not None:
            r = self.yolo.predict(img[..., ::-1], verbose=False, conf=0.25)[0]
            dets = [dict(box=tuple(int(v) for v in b.xyxy[0].tolist()), score=float(b.conf)) for b in r.boxes]
            if dets:
                return dets[:max_leaves]
        dets = cvu.detect_leaves(img, max_leaves=max_leaves)
        # a single dominant leaf (typical close-up photo): analyse the whole frame
        if len(dets) <= 1:
            return [dict(box=(0, 0, W, H), score=1.0)]
        return dets

    # ------------------------------------------------------- classification
    @torch.no_grad()
    def classify(self, crop: np.ndarray, k=3, tta=True):
        """Returns top-k *diseases* as [(class_name, prob)].

        A farmer's crop is often not one of our 38 trained crops (e.g. a bean or cucumber leaf
        with powdery mildew). The crop-specific classes would then split the evidence
        (Squash-mildew 18 %, Cherry-mildew 11 %...) and lose to a single class. So probabilities are
        pooled per DISEASE across crops; the reported class is the best-matching crop for the
        winning disease, and self.last_crop_conf says how well the crop itself matched.
        """
        if self.clf is None:
            return [("unknown", 0.0)]
        x = _to_tensor(crop, self.size).to(self.dev)
        if tta:  # test-time augmentation: average over flips
            x = torch.cat([x, x.flip(-1), x.flip(-2)])
        p = self.clf(x).softmax(1).mean(0).cpu().numpy()
        agg, best = {}, {}
        for i, n in enumerate(CLASS_NAMES):
            d = "healthy" if is_healthy(n) else n.split("___", 1)[1]
            agg[d] = agg.get(d, 0.0) + float(p[i])
            if d not in best or p[i] > p[best[d]]:
                best[d] = i
        order = sorted(agg, key=agg.get, reverse=True)[:k]
        self.last_crop_conf = {d: float(p[best[d]] / max(agg[d], 1e-9)) for d in order}
        return [(CLASS_NAMES[best[d]], agg[d]) for d in order]

    # --------------------------------------------------------- segmentation
    @torch.no_grad()
    def segment(self, crop: np.ndarray):
        """Returns (leaf_mask, lesion_mask, lesion_prob) at crop resolution."""
        h, w = crop.shape[:2]
        if self.seg is not None:
            x = _to_tensor(crop, self.size).to(self.dev)
            x = torch.cat([x, x.flip(-1)])
            p = self.seg(x).softmax(1)
            p = ((p[0] + p[1].flip(-1)) / 2).cpu().numpy()  # (3,S,S)
            p = np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in p])
            leaf = ((p[1] + p[2]) > 0.5).astype(np.uint8) * 255
            leaf = cvu.fill_small_holes(cv2.morphologyEx(leaf, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
            lesion = ((p[2] > 0.5) & (leaf > 0)).astype(np.uint8) * 255
            lesion = self._suppress_background(crop, lesion, p[0] > 0.5)
            return leaf, lesion, p[2] * (leaf > 0)
        leaf = cvu.leaf_mask_classical(crop)
        lesion = cvu.lesion_mask_classical(crop, leaf)
        return leaf, lesion, lesion.astype(np.float32) / 255

    @staticmethod
    def _suppress_background(crop, lesion, bg):
        """Drop 'lesion' pixels that are really background showing through gaps / at the leaf rim:
        they match the background colour (CIELAB distance < 14) or sit on the outermost 2 px of the leaf."""
        if lesion.sum() == 0:
            return lesion
        out = lesion.copy()
        if bg.mean() > 0.05:
            lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
            ref = np.median(lab[bg], axis=0)
            out[np.linalg.norm(lab - ref, axis=2) < 14] = 0
        inner = cv2.erode((~bg).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
        return out & inner

    @staticmethod
    def _healthy_texture(base, healthy, hole, tile=24, seed=0):
        """High-pass texture for the hole, assembled from random healthy tiles of the same leaf."""
        h, w = hole.shape
        hp = base - cv2.GaussianBlur(base, (0, 0), 2.0)
        T = min(tile, h // 4, w // 4)
        out = np.zeros_like(base)
        if T < 6:
            return out
        ok = healthy.astype(np.float32)
        cov = cv2.boxFilter(ok, -1, (T, T), normalize=True, borderType=cv2.BORDER_CONSTANT)   # tile fully healthy?
        ys, xs = np.nonzero(cov[T // 2:h - T // 2, T // 2:w - T // 2] > 0.97)
        if len(ys) < 5:                                               # no clean tiles: matched gaussian grain
            sd = hp[healthy].std(0) if healthy.any() else np.full(3, 2.0)
            return np.random.default_rng(seed).normal(0, 1, base.shape).astype(np.float32) * sd * 0.6 \
                * 0 + out
        rng = np.random.default_rng(seed)
        for y in range(0, h, T):
            for x in range(0, w, T):
                if not hole[y:y + T, x:x + T].any():
                    continue
                j = rng.integers(len(ys))
                sy, sx = ys[j], xs[j]
                t = hp[sy:sy + T, sx:sx + T]
                if rng.random() < 0.5:
                    t = t[:, ::-1]
                if rng.random() < 0.5:
                    t = t[::-1]
                out[y:y + T, x:x + T] = t[:min(T, h - y), :min(T, w - x)]
        return out

    # ----------------------------------------------------------- generation
    @torch.no_grad()
    def heal(self, crop: np.ndarray, lesion: np.ndarray, leaf: np.ndarray, coating: bool = False):
        """Generate the healthy version of the leaf.

        The GAN works at 128 px. To avoid a blurry result at full size we only take its
        *correction* from it:
          coating diseases (mildew): add the up-sampled correction onto the full-res crop, so
              veins and micro-texture that show through the coating are preserved;
          lesions (necrosis, spots): use the generated healthy colour, then re-add leaf
              micro-texture taken from healthy parts of the same leaf (frequency transfer).
        """
        if lesion.sum() == 0:
            return crop.copy()
        k = 13 if coating else 17     # masks under-cover lesion margins; their brown / yellow fringe must be repainted too
        hole = cv2.dilate(lesion, np.ones((k, k), np.uint8)) & leaf
        if self.gen is None:
            return cvu.heal_classical(crop, lesion, leaf)
        h, w = crop.shape[:2]
        S = self.size
        x = _to_tensor(crop, S).to(self.dev)
        m = cv2.resize(hole, (S, S), interpolation=cv2.INTER_NEAREST)
        m = torch.from_numpy((m > 0).astype(np.float32))[None, None].to(self.dev)
        _, comp = self.gen(x, m)
        _, comp = self.gen(comp, m)                      # second pass cleans residual traces
        g128 = (comp - x)[0].permute(1, 2, 0).cpu().numpy() * 127.5   # signed correction, 0..255 scale
        soft = cv2.GaussianBlur(hole.astype(np.float32) / 255, (0, 0), 2.0)[..., None]
        delta = cv2.resize(g128, (w, h), interpolation=cv2.INTER_CUBIC)
        base = crop.astype(np.float32)
        if coating:
            out = base + delta * soft
        else:
            gan = cv2.GaussianBlur(np.clip(base + delta, 0, 255), (0, 0), 2.0)   # GAN: healthy colour at the lesion
            healthy = (leaf > 0) & (cv2.dilate(lesion, np.ones((k, k), np.uint8)) == 0)
            # 1) colour: diffuse the colour of the healthy tissue around the lesion into it. This removes the brown /
            #    yellow tint a blurry 128 px GAN output leaves behind; the GAN supplies shading where no ring exists.
            wgt = cv2.erode(healthy.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
            # multi-scale normalised convolution: small blur near the rim, progressively larger inside big lesions,
            # so even the centre of a large hole gets the colour of the healthy tissue around it
            s0 = max(4.0, 0.03 * max(h, w))
            ring = np.zeros_like(base)
            filled = np.zeros((h, w), bool)
            for sig in (s0, 2 * s0, 4 * s0, 8 * s0):
                num = cv2.GaussianBlur(base * wgt[..., None], (0, 0), sig)
                den = cv2.GaussianBlur(wgt, (0, 0), sig)
                use = (den > 0.12) & ~filled
                ring[use] = num[use] / den[use][:, None]
                filled |= use
            ring[~filled] = gan[~filled]
            colour = 0.88 * ring + 0.12 * gan
            # 2) texture: copy real high-frequency detail (grain, pores) from random healthy tiles of this leaf
            tex = self._healthy_texture(base, healthy, hole)
            healed = np.clip(colour + tex, 0, 255)
            out = base * (1 - soft) + healed * soft
        return np.clip(out, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------ full run
    def analyse(self, img: np.ndarray, whole_image=False, max_leaves=8) -> list[LeafResult]:
        results = []
        for d in self.detect(img, whole_image, max_leaves):
            x0, y0, x1, y1 = d["box"]
            crop = img[y0:y1, x0:x1].copy()
            if crop.shape[0] < 16 or crop.shape[1] < 16:
                continue
            top_k = self.classify(crop)
            leaf, lesion, prob = self.segment(crop)
            if "mask" in d:  # restrict to this leaf's watershed region (drops soil / neighbouring leaves)
                region = cv2.dilate(d["mask"][y0:y1, x0:x1], np.ones((7, 7), np.uint8))
                leaf = leaf & region
                lesion = lesion & leaf
                prob = prob * (leaf > 0)
            label = top_k[0][0]
            seg_note = ""
            leaf_px = max(1, int((leaf > 0).sum()))
            if (not is_healthy(label) and label != "unknown" and top_k[0][1] > 0.4
                    and label.split("___")[-1] not in DIFFUSE
                    and (lesion > 0).sum() < 0.005 * leaf_px):
                # classifier sees disease but the U-Net found (almost) nothing: subtle symptoms
                # (e.g. olive scab spots). Fall back to the colour rules inside the U-Net leaf mask.
                extra = cvu.lesion_mask_classical(crop, leaf, sensitive=True)
                if (extra > 0).sum() > 0:
                    lesion = lesion | extra
                    prob = np.maximum(prob, extra.astype(np.float32) / 255 * 0.6)
                    seg_note = "Subtle symptoms: lesion map refined with colour rules."
            coating = label.endswith("Powdery_mildew")
            if coating and top_k[0][1] > 0.3:
                # white coating: relative-whiteness rule inside the U-Net leaf mask, unioned with the U-Net
                rule = cvu.mildew_mask_classical(crop, leaf)
                lesion = (lesion | rule)
                prob = np.maximum(prob, rule.astype(np.float32) / 255 * 0.8)
                seg_note = "Powdery mildew: white coating segmented from its pale, low-saturation colour."
            if is_healthy(label) and top_k[0][1] > 0.6:
                lesion_for_stats = np.zeros_like(lesion)  # confident healthy -> ignore colour noise
            else:
                lesion_for_stats = lesion
            leaf_area = max(1, int((leaf > 0).sum()))
            pct = 100.0 * (lesion_for_stats > 0).sum() / leaf_area
            healed = self.heal(crop, lesion_for_stats, leaf, coating=coating)
            g = get_guidance(label, pct) if label != "unknown" else {}
            cc = self.last_crop_conf.get("healthy" if is_healthy(label) else label.split("___", 1)[1], 1.0)
            if label != "unknown" and not is_healthy(label) and cc < 0.6:
                seg_note = (seg_note + " " if seg_note else "") + (
                    f"The crop could not be matched confidently (closest trained crop: {split_label(label)[0]}). "
                    "The disease diagnosis is pooled across crops, so the advice still applies.")
            if label.split("___")[-1] in DIFFUSE:
                seg_note = (seg_note + " " if seg_note else "") + DIFFUSE_NOTE
            results.append(LeafResult(d["box"], crop, leaf, lesion_for_stats, prob, healed, top_k, pct, g,
                                      backends=self.status, note=seg_note))
        return results


def annotate(img: np.ndarray, results: list[LeafResult]) -> np.ndarray:
    """Draw boxes, lesion overlays and labels on the full image."""
    out = img.copy()
    for i, r in enumerate(results):
        x0, y0, x1, y1 = r.box
        sub = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = cvu.overlay_mask(sub, r.lesion_mask, (255, 30, 30), 0.45)
        healthy = is_healthy(r.label)
        color = (40, 200, 60) if healthy else (255, 140, 0)
        t = max(2, img.shape[1] // 300)
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), color, t)
        crop_name, disease = split_label(r.label) if r.label != "unknown" else ("?", "?")
        txt = f"#{i + 1} {crop_name}: {disease} {r.confidence:.0%}"
        fs = max(0.4, img.shape[1] / 900)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = max(th + 6, y0)
        tx = max(0, min(x0, img.shape[1] - tw - 6))
        cv2.rectangle(out, (tx, ty - th - 6), (tx + tw + 6, ty), color, -1)
        cv2.putText(out, txt, (tx + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return out
