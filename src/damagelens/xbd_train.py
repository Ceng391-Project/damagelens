"""xBD 5-class building damage at full resolution (#10).

  damagelens-xbd prep                                    parquet -> data/xbd_full (PNG bytes unchanged)
  damagelens-xbd train --name xbd_full_focal --res full --loss focal
  damagelens-xbd eval  --model runs/xbd_full_focal/model.pt

--res full: random 512 px crops of the 1024 px scenes (~0.5 m/px, close to KATE-CD)
--res half: whole scene box-downsampled to 512 px (~1 m/px), the setup of experiments/multi-hazard/xbd_train.py
Every model is scored on the full-resolution masks: half-resolution logits are upsampled 2x first.
"""
import argparse
import json
import time
from collections import defaultdict

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import RUNS_DIR
from .augment import flip_rotate
from .data.xbd import CLASSES, FULL_ROOT, HAZARD, full_split, prep_full, read_full
from .metrics import xview2_scores
from .models import build_unet, load_model, normalize, save_model
from .models.unet import device

IGNORE = 255  # un-classified building


def half(x: np.ndarray, y: np.ndarray):
    # same as PIL BOX (x) and NEAREST (y) at exactly 2x: 2x2 mean, and the lower-right pixel of each 2x2 block
    h, w = y.shape
    x = (x.reshape(h // 2, 2, w // 2, 2, 6).mean((1, 3)) + 0.5).astype(np.uint8)
    return x, y[1::2, 1::2]


class XBD(Dataset):
    def __init__(self, recs, res="full", crop=512, train=True, root=FULL_ROOT):
        self.recs, self.res, self.crop, self.train, self.root = recs, res, crop, train, root

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        x, y = read_full(self.recs[i], self.root)
        if self.train:
            if self.res == "half":
                x, y = half(x, y)
            elif self.crop and y.shape[0] > self.crop:
                # torch RNG, not numpy: torch seeds every DataLoader worker differently
                a, b = (int(v) for v in torch.randint(0, y.shape[0] - self.crop + 1, (2,)))
                x, y = x[a:a + self.crop, b:b + self.crop], y[a:a + self.crop, b:b + self.crop]
        elif self.res == "half":
            x = half(x, y)[0]  # input at half resolution, target stays at full resolution
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y)), i


def class_weights(recs, res, n=200, seed=0):
    rng = np.random.default_rng(seed)
    freq = np.ones(5)
    for i in rng.choice(len(recs), min(n, len(recs)), replace=False):
        y = read_full(recs[i])[1]
        y = y[1::2, 1::2] if res == "half" else y
        freq += np.bincount(y.ravel(), minlength=256)[:5]
    w = 1 / np.sqrt(freq / freq.sum())
    return freq / freq.sum(), w / w.mean()


def autocast(dev):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)


@torch.no_grad()
def predict_classes(model, x: torch.Tensor, res: str, out_hw, dev) -> torch.Tensor:
    with autocast(dev):
        logits = model(normalize(x.to(dev)))
    logits = logits.float()
    if res == "half" or logits.shape[-2:] != tuple(out_hw):
        logits = F.interpolate(logits, size=tuple(out_hw), mode="bilinear", align_corners=False)
    return logits.argmax(1)


def confusion(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    k = gt < 5
    return np.bincount(gt[k].astype(np.int64) * 5 + pred[k], minlength=25).reshape(5, 5)


def score(model, recs, res, dev, batch=4, workers=8, per_event=False):
    model.eval()
    loader = DataLoader(XBD(recs, res, train=False), batch_size=batch, num_workers=workers)
    cm = np.zeros((5, 5), np.int64); ev = defaultdict(lambda: np.zeros((5, 5), np.int64))
    for x, y, idx in loader:
        p = predict_classes(model, x, res, y.shape[-2:], dev).cpu().numpy(); y = y.numpy()
        for j, i in enumerate(idx.tolist()):
            c = confusion(p[j], y[j]); cm += c
            if per_event:
                ev[recs[i]["event"]] += c
    out = xview2_scores(cm) | dict(confusion=cm.tolist())
    if per_event:
        hz = defaultdict(lambda: np.zeros((5, 5), np.int64))
        for e, c in ev.items():
            hz[HAZARD.get(e, "other")] += c
        out["per_event"] = {e: xview2_scores(c) for e, c in sorted(ev.items())}
        out["per_hazard"] = {h: xview2_scores(c) for h, c in sorted(hz.items())}
    return out


def train(name, res="full", loss="focal", epochs=12, batch=8, lr=3e-4, max_lr=1e-3, gamma=2.0, crop=512,
          workers=8, seed=0, limit=None, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = device()
    tr, va = full_split("train"), full_split("val")
    if limit:  # quick smoke runs
        tr, va = tr[:limit], va[:max(limit // 4, 2)]
    freq, w = class_weights(tr, res, seed=seed)
    log(dict(n_train=len(tr), n_val=len(va), pixel_freq=freq.round(4).tolist(), ce_weights=w.round(2).tolist()))
    model = build_unet(5).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(XBD(tr, res, crop), batch_size=batch, shuffle=True, num_workers=workers, drop_last=True,
                        persistent_workers=workers > 0, pin_memory=dev == "cuda")
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr, total_steps=epochs * len(loader))
    dice = smp.losses.DiceLoss("multiclass", classes=[1, 2, 3, 4], ignore_index=IGNORE)
    if loss == "focal":
        # no class weights: the (1 - p)^gamma term already down-weights the easy background / no-damage pixels
        focal = smp.losses.FocalLoss("multiclass", gamma=gamma, ignore_index=IGNORE)
        crit = lambda out, y: focal(out, y) + dice(out, y)  # noqa: E731
    else:
        wt = torch.tensor(w, dtype=torch.float32, device=dev)
        crit = lambda out, y: F.cross_entropy(out, y, weight=wt, ignore_index=IGNORE) + dice(out, y)  # noqa: E731
    hist, best, state, t0 = [], -1.0, None, time.time()
    for ep in range(epochs):
        model.train(); tot = 0.0
        for x, y, _ in loader:
            x = normalize(x.to(dev, non_blocking=True)); y = y.to(dev, non_blocking=True).long()
            x, y = flip_rotate(x, y)
            with autocast(dev):
                out = model(x)
            lv = crit(out.float(), y)
            opt.zero_grad(); lv.backward(); opt.step(); sched.step(); tot += float(lv.detach())
        v = score(model, va, res, dev, workers=workers)
        hist.append(dict(epoch=ep, loss=tot / len(loader), val_xview2=v["xview2"], val_loc_f1=v["loc_f1"], val_dmg_f1=v["dmg_f1"],
                         val_dmg_f1_per_class=v["dmg_f1_per_class"], min=round((time.time() - t0) / 60, 1)))
        log(hist[-1])
        if v["xview2"] > best:
            best, state = v["xview2"], {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    meta = dict(arch="unet", classes=5, encoder="resnet18", task="xbd5", res=res, loss=loss, gamma=gamma, crop=crop,
                epochs=epochs, seed=seed, n_train=len(tr), val_xview2=best, ce_weights=w.tolist(), hist=hist)
    out = RUNS_DIR / name / "model.pt"
    save_model(model, out, **meta)
    return model, meta, out


def main(argv=None):
    ap = argparse.ArgumentParser(description="xBD 5-class damage segmentation at full or half resolution")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep", help="unpack data/xbd/*.parquet into data/xbd_full")
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--res", choices=["full", "half"], default="full")
    t.add_argument("--loss", choices=["focal", "ce"], default="focal", help="focal + dice, or class-weighted cross-entropy + dice")
    t.add_argument("--gamma", type=float, default=2.0)
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--limit", type=int, help="use only the first N training scenes (smoke test)")
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--split", choices=["val", "test"], default="test")
    e.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        idx = prep_full()
        print(json.dumps({s: sum(r["split"] == s for r in idx) for s in ("train", "tier3", "hold", "test")}))
        return
    if a.cmd == "train":
        model, meta, out = train(a.name, a.res, a.loss, a.epochs, a.batch, gamma=a.gamma, workers=a.workers, seed=a.seed, limit=a.limit,
                                 log=lambda d: print(d, flush=True))
        test = score(model, full_split("test")[: a.limit] if a.limit else full_split("test"), a.res, device(), workers=a.workers, per_event=True)
        json.dump(test, open(out.parent / "test.json", "w"), indent=1)
        print(json.dumps(dict(name=a.name, val_xview2=meta["val_xview2"], test={k: test[k] for k in ("xview2", "loc_f1", "dmg_f1", "dmg_f1_per_class")}), indent=1))
        return
    model, meta = load_model(a.model)
    res = score(model, full_split(a.split), meta.get("res", "full"), device(), workers=a.workers, per_event=True)
    print(json.dumps({k: res[k] for k in ("xview2", "loc_f1", "dmg_f1", "dmg_f1_per_class", "per_hazard")}, indent=1))


__all__ = ["CLASSES", "XBD", "train", "score", "main"]

if __name__ == "__main__":
    main()
