"""Train the U-Net that segments background / healthy leaf / lesion.

Loss = weighted cross-entropy + soft Dice on the lesion channel (Dice helps with
small spots, which cross-entropy alone tends to ignore).

usage: python scripts/train_segmenter.py --epochs 25
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from common import Timer, augment, device, fixed_composite, load_cache, load_plantdoc, to_tensor
from pdv.augment import composite_batch, make_leaf_bank
from pdv.models import SegUNet


def dice_loss(logits, target, cls=2, eps=1.0):
    p = logits.softmax(1)[:, cls]
    t = (target == cls).float()
    inter = (p * t).sum((1, 2))
    return (1 - (2 * inter + eps) / (p.sum((1, 2)) + t.sum((1, 2)) + eps)).mean()


def iou_scores(pred, gt):
    out = {}
    for c, name in [(1, "leaf_incl_lesion"), (2, "lesion")]:
        p = pred >= c if c == 1 else pred == c
        g = gt >= c if c == 1 else gt == c
        inter, union = (p & g).sum(), (p | g).sum()
        out[name] = float(inter / union) if union else 1.0
    return out


def predict(model, X, dev, bs=128):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            outs.append(model(to_tensor(X[i:i + bs]).to(dev)).argmax(1).cpu())
    return torch.cat(outs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/plantvillage_128.npz")
    ap.add_argument("--pd", default="data/plantdoc_128.npz")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="weights/segmenter.pt")
    a = ap.parse_args()

    dev = device()
    X, _, S, split = load_cache(a.data)
    tr, va, te = split == 0, split == 1, split == 2
    DX, _, Dsplit = load_plantdoc(a.pd)
    field_bank = DX[Dsplit == 0]
    leaf_bank = make_leaf_bank(X[tr], S[tr])
    Xtr0, Str0 = X[tr], S[tr]
    Xva_c, Sva_c = fixed_composite(X[va], S[va], field_bank, leaf_bank, seed=1)
    Xte_c, Ste_c = fixed_composite(X[te], S[te], field_bank, leaf_bank, seed=2)
    rng = np.random.default_rng(0)
    model = SegUNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(Xtr0) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    cw = torch.tensor([1.0, 1.0, 3.0]).to(dev)

    best, t = -1, Timer()
    for ep in range(a.epochs):
        model.train()
        Xtr, Sn = composite_batch(Xtr0, Str0, rng, field_bank, leaf_bank, p_clean=0.3)
        Str = torch.from_numpy(Sn).long()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs].numpy()
            xb, sb = augment(to_tensor(Xtr[idx]), Str[idx])
            xb, sb = xb.to(dev), sb.to(dev)
            logits = model(xb)
            loss = F.cross_entropy(logits, sb, weight=cw) + dice_loss(logits, sb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        ious = iou_scores(predict(model, Xva_c, dev), Sva_c)
        score = ious["leaf_incl_lesion"] + ious["lesion"]
        if score > best:
            best = score
            torch.save(model.state_dict(), a.out)
        print(f"ep {ep + 1:3d} loss {tot / len(perm):.3f} val IoU leaf {ious['leaf_incl_lesion']:.3f} "
              f"lesion {ious['lesion']:.3f} {t}", flush=True)

    model.load_state_dict(torch.load(a.out, map_location=dev))
    res = {"cluttered_" + k: v for k, v in iou_scores(predict(model, Xte_c, dev), Ste_c).items()}
    res.update({"clean_" + k: v for k, v in iou_scores(predict(model, X[te], dev), S[te]).items()})
    res["note"] = "IoU measured against colour-rule pseudo-labels, not human annotations"
    json.dump(res, open(a.out.replace(".pt", "_metrics.json"), "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
