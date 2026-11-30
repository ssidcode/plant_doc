"""Fine-tune the disease classifier (ImageNet-pretrained MobileNetV3-Large, 38 classes) for FIELD photos.

Training data   : PlantVillage with ~70 % of leaves pasted onto cluttered backgrounds (pdv/augment.py)
                  + PlantDoc train (real field photos, repeated --field-repeat times per epoch).
Model selection : mean of (PlantVillage cluttered-val, PlantDoc-val) accuracy.
Reported        : PlantVillage clean + cluttered test, and PlantDoc test (the honest number for farmers' photos),
                  plus recall on powdery mildew field photos.

Needs the ImageNet weights first:  python scripts/fetch_pretrained.py
usage: python scripts/train_classifier.py --epochs 8
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

from common import Timer, augment, device, fixed_composite, load_cache, load_plantdoc, random_resized_crop, to_tensor
from pdv.augment import composite_batch, make_leaf_bank
from pdv.classes import CLASS_NAMES
from pdv.models import build_classifier

MILDEW = [i for i, n in enumerate(CLASS_NAMES) if n.endswith("Powdery_mildew")]


def predict(model, X, dev, bs=128):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(to_tensor(X[i:i + bs]).to(dev)).argmax(1).cpu())
    return torch.cat(out).numpy()


def summarize(p, y):
    hv = np.array([n.endswith("healthy") for n in CLASS_NAMES])
    crop = np.array([n.split("___")[0] for n in CLASS_NAMES])
    return dict(top1=float((p == y).mean()), healthy_vs_diseased=float((hv[p] == hv[y]).mean()),
                crop=float((crop[p] == crop[y]).mean()), n=int(len(y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", default="data/plantvillage_128.npz")
    ap.add_argument("--pd", default="data/plantdoc_128.npz")
    ap.add_argument("--pretrained", default="weights/pretrained/mobilenetv3_large_100.pth")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--field-repeat", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop each epoch after N steps")
    ap.add_argument("--out", default="weights/classifier.pt")
    a = ap.parse_args()

    dev = device()
    X, y, S, split = load_cache(a.pv)
    DX, Dy, Dsplit = load_plantdoc(a.pd)
    tr, va, te = split == 0, split == 1, split == 2
    Xtr0, Str0, ytr = X[tr], S[tr], y[tr]
    field_bank = DX[Dsplit == 0]
    leaf_bank = make_leaf_bank(Xtr0, Str0)
    Xva_c, _ = fixed_composite(X[va], S[va], field_bank, leaf_bank, seed=1)
    Xte_c, _ = fixed_composite(X[te], S[te], field_bank, leaf_bank, seed=2)
    Xf, yf = DX[Dsplit == 0], Dy[Dsplit == 0]
    print(f"PlantVillage train {len(Xtr0)} | PlantDoc train {len(Xf)} (x{a.field_repeat})", flush=True)

    pre = a.pretrained if os.path.exists(a.pretrained) else None
    if pre is None:
        print("WARNING: no pretrained weights found (run scripts/fetch_pretrained.py); training from scratch")
    model = build_classifier(pretrained_path=pre).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
    n_per = len(Xtr0) + a.field_repeat * len(Xf)
    steps_per = (n_per + a.bs - 1) // a.bs if not a.max_steps else a.max_steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps_per, pct_start=0.15)
    cnt = np.bincount(np.concatenate([ytr, np.tile(yf, a.field_repeat)]), minlength=len(CLASS_NAMES))
    w = torch.tensor(cnt.mean() / np.maximum(cnt, 1), dtype=torch.float32).clamp(0.3, 3).to(dev)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    rng = np.random.default_rng(0)

    best, t = -1.0, Timer()
    for ep in range(a.epochs):
        model.train()
        Xc, _ = composite_batch(Xtr0, Str0, rng, field_bank, leaf_bank, p_clean=0.3)  # fresh clutter every epoch
        ids = np.concatenate([np.arange(len(Xtr0)), len(Xtr0) + np.tile(np.arange(len(Xf)), a.field_repeat)])
        rng.shuffle(ids)
        tot, seen = 0.0, 0
        for s, i in enumerate(range(0, len(ids), a.bs)):
            if a.max_steps and s >= a.max_steps:
                break
            b = ids[i:i + a.bs]
            pv = b < len(Xtr0)
            xb = np.empty((len(b), *Xtr0.shape[1:]), np.uint8)
            yb = np.empty(len(b), np.int64)
            xb[pv], yb[pv] = Xc[b[pv]], ytr[b[pv]]
            xb[~pv], yb[~pv] = Xf[b[~pv] - len(Xtr0)], yf[b[~pv] - len(Xtr0)]
            x = augment(random_resized_crop(to_tensor(xb), (0.6, 1.0))).to(dev)
            loss = crit(model(x), torch.from_numpy(yb).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(b); seen += len(b)
        a_pv = float((predict(model, Xva_c, dev) == y[va]).mean())
        a_f = float((predict(model, DX[Dsplit == 1], dev) == Dy[Dsplit == 1]).mean())
        score = 0.5 * a_pv + 0.5 * a_f
        if score >= best:
            best = score
            torch.save(model.state_dict(), a.out)
        print(f"ep {ep + 1:2d} loss {tot / max(seen, 1):.3f} val PV(cluttered) {a_pv:.3f} PlantDoc {a_f:.3f} {t}", flush=True)

    model.load_state_dict(torch.load(a.out, map_location=dev))
    m = Dsplit == 2
    pf = predict(model, DX[m], dev)
    res = {"plantvillage_clean": summarize(predict(model, X[te], dev), y[te]),
           "plantvillage_cluttered": summarize(predict(model, Xte_c, dev), y[te]),
           "plantdoc_field_test": summarize(pf, Dy[m])}
    mm = np.isin(Dy[m], MILDEW)
    res["powdery_mildew_field_recall"] = float(np.isin(pf[mm], MILDEW).mean()) if mm.any() else None
    json.dump(res, open(a.out.replace(".pt", "_metrics.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
