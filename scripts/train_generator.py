"""Train the "healthy leaf" generator: a pix2pix-style conditional GAN trained on SYNTHETIC disease.

  healthy leaf  --synth_disease-->  (diseased-looking leaf, mask)      <- training input
  generator(diseased, mask)  ->  restored leaf   vs   original healthy leaf (ground truth)

Healthy leaves come from PlantVillage healthy classes plus PlantDoc healthy field photos.
Real lesions from diseased PlantVillage leaves are "transplanted" onto the healthy ones so
the generator sees real lesion colours/shapes, plus procedural necrosis, mildew coating and
yellowing (pdv/synth.py).

Loss = 8*L1(mask) + 1*L1(all) + 2*gradient-L1(mask)  +  0.1*LSGAN(PatchGAN)
The gradient term keeps veins/edges crisp (plain L1 gives blur).

usage: python scripts/train_generator.py --epochs 12
"""
import argparse
import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common import Timer, device, load_cache, load_plantdoc, to_tensor
from pdv.classes import CLASS_NAMES
from pdv.cv_utils import leaf_mask_classical
from pdv.models import PatchDisc, RestoreUNet
from pdv.synth import synth_pair

SOBEL = torch.tensor([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]]).view(1, 1, 3, 3)


def grad(x):
    k = SOBEL.to(x.device)
    c = x.shape[1]
    gx = F.conv2d(x, k.repeat(c, 1, 1, 1), padding=1, groups=c)
    gy = F.conv2d(x, k.transpose(2, 3).repeat(c, 1, 1, 1), padding=1, groups=c)
    return torch.cat([gx, gy], 1)


def geo_aug(img, leaf, rng):
    if rng.random() < 0.5:
        img, leaf = img[:, ::-1], leaf[:, ::-1]
    k = int(rng.integers(0, 4))
    img, leaf = np.rot90(img, k), np.rot90(leaf, k)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-15, 15), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img), np.ascontiguousarray(leaf)


def make_batch(imgs, leaves, rng, donors):
    xs, cs, ms = [], [], []
    for im, lf in zip(imgs, leaves):
        im, lf = geo_aug(im, lf, rng)
        corrupt, mask, _ = synth_pair(im, lf, rng, donors)
        xs.append(im); cs.append(corrupt); ms.append(mask)
    return (to_tensor(np.stack(xs)), to_tensor(np.stack(cs)), torch.from_numpy(np.stack(ms).astype(np.float32))[:, None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", default="data/plantvillage_128.npz")
    ap.add_argument("--pd", default="data/plantdoc_128.npz")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--adv", type=float, default=0.1)
    ap.add_argument("--out", default="weights/generator.pt")
    ap.add_argument("--resume", default="", help="continue from an existing generator checkpoint")
    ap.add_argument("--l1w", type=float, default=8.0, help="weight of the masked-region L1 term")
    a = ap.parse_args()
    dev = device()
    rng = np.random.default_rng(0)

    X, y, S, split = load_cache(a.pv)
    DX, Dy, Dsplit = load_plantdoc(a.pd)
    healthy_cls = np.array([n.endswith("healthy") for n in CLASS_NAMES])
    tr = split == 0
    # healthy training leaves: PlantVillage (exact leaf masks) + PlantDoc (colour-based leaf masks)
    pv_h = tr & healthy_cls[y]
    pd_h = (Dsplit == 0) & healthy_cls[Dy]
    H = np.concatenate([X[pv_h], DX[pd_h]])
    L = np.concatenate([S[pv_h] > 0, np.stack([leaf_mask_classical(im) > 0 for im in DX[pd_h]])])
    # donors of real lesions: diseased PlantVillage training leaves
    dis = tr & ~healthy_cls[y] & ((S == 2).mean((1, 2)) > 0.005)
    donors = (X[dis], S[dis])
    print(f"healthy leaves {len(H)} (PV {pv_h.sum()}, PlantDoc {pd_h.sum()}), lesion donors {len(donors[0])}")

    # fixed held-out synthetic test set (PV healthy test leaves)
    te = (split == 2) & healthy_cls[y]
    trng = np.random.default_rng(99)
    tx, tc, tm = make_batch(X[te][:150], S[te][:150] > 0, trng, donors)

    G, D = RestoreUNet().to(dev), PatchDisc().to(dev)
    if a.resume:
        G.load_state_dict(torch.load(a.resume, map_location=dev))
    og = torch.optim.Adam(G.parameters(), lr=a.lr * 2, betas=(0.5, 0.999))
    od = torch.optim.Adam(D.parameters(), lr=a.lr, betas=(0.5, 0.999))
    sg = torch.optim.lr_scheduler.CosineAnnealingLR(og, a.epochs)
    t = Timer()
    for ep in range(a.epochs):
        G.train(); D.train()
        perm = rng.permutation(len(H))
        st = np.zeros(3); n = 0
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            idx = perm[i:i + a.bs]
            x, c, m = make_batch(H[idx], L[idx], rng, donors)
            x, c, m = x.to(dev), c.to(dev), m.to(dev)
            pred, comp = G(c, m)
            # discriminator: real healthy vs restored composite
            ld = 0.5 * ((D(x, m) - 1) ** 2).mean() + 0.5 * (D(comp.detach(), m) ** 2).mean()
            od.zero_grad(); ld.backward(); od.step()
            # generator
            w = m.expand_as(x)
            l1m = (w * (pred - x).abs()).sum() / (w.sum() + 1)
            l1a = (comp - x).abs().mean()
            gm = F.interpolate(m, size=grad(x).shape[-2:]).expand(-1, 6, -1, -1)
            lgr = (gm * (grad(comp) - grad(x)).abs()).sum() / (gm.sum() + 1)
            adv = ((D(comp, m) - 1) ** 2).mean()
            lg = a.l1w * l1m + l1a + 2 * lgr + a.adv * adv
            og.zero_grad(); lg.backward(); og.step()
            st += [l1m.item(), lgr.item(), ld.item()]; n += 1
        sg.step()
        print(f"ep {ep + 1:3d} L1_mask {st[0] / n:.4f} grad {st[1] / n:.4f} D {st[2] / n:.3f} {t}", flush=True)
        torch.save(G.state_dict(), a.out)

    G.eval()
    with torch.no_grad():
        _, comp = G(tc.to(dev), tm.to(dev))
    def psnr(a_, b_, m):
        w = m.expand_as(a_)
        mse = (w * ((a_ - b_) / 2) ** 2).sum() / (w.sum() + 1e-6)
        return float(10 * torch.log10(1 / mse))
    res = dict(psnr_masked_region_input_vs_healthy=psnr(tc, tx, tm),
               psnr_masked_region_restored_vs_healthy=psnr(comp.cpu(), tx, tm),
               n_test=len(tx), note="synthetic disease on held-out healthy leaves")
    json.dump(res, open(a.out.replace(".pt", "_metrics.json"), "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
