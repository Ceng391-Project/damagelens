"""Fine-tune a KATE-CD binary U-Net on raw Maxar labels and compare before/after on a held-out split."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from . import REPO_ROOT, RUNS_DIR
from .augment import flip_rotate, misregister, photometric
from .label.dataset import load_labeled, read_annotation, split_labeled
from .metrics import best_threshold, binary_building_scores, binary_scores
from .models import load_model, normalize, predict, save_model
from .models.unet import device


def evaluate_pairs(model, pairs, thr: float, area_dir: Path) -> dict:
    pre = np.stack([p.pre for p in pairs])
    post = np.stack([p.post for p in pairs])
    gt = np.stack([p.mask for p in pairs])
    prob = predict(model, pre, post)
    pred = prob > thr
    px_scores = {k: float(v) for k, v in binary_scores(pred, gt).items()}
    tp = fp = fn = tn = 0
    for i, pair in enumerate(pairs):
        ann = read_annotation(area_dir, pair.meta["tile"])
        bs = binary_building_scores(pred[i], ann.get("polygons", []), size=pred[i].shape[0])
        tp += bs["tp"]; fp += bs["fp"]; fn += bs["fn"]; tn += bs["tn"]
    bp = tp / max(tp + fp, 1)
    br = tp / max(tp + fn, 1)
    bldg = dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=bp, recall=br, f1=2 * bp * br / max(bp + br, 1e-9))
    return dict(
        thr=float(thr),
        damaged_pixel_frac=float(pred.mean()),
        gt_pixel_frac=float(gt.mean()),
        pixel=px_scores,
        building=bldg,
    )


def finetune(
    base_model_path: Path,
    train_pairs,
    test_pairs,
    area_dir: Path,
    epochs: int = 20,
    batch: int = 4,
    lr: float = 1e-4,
    shift_px: int = 8,
    colour_aug: bool = True,
    shadow_aug: bool = True,
    pos_weight: float = 5.0,
    seed: int = 0,
    log=print,
):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = device()
    model, meta = load_model(base_model_path)
    base_thr = float(meta.get("thr", 0.5))
    before = evaluate_pairs(model, test_pairs, base_thr, area_dir)

    xtr = torch.from_numpy(np.stack([np.concatenate([p.pre, p.post], -1) for p in train_pairs]))
    ytr = torch.from_numpy(np.stack([p.mask for p in train_pairs]))[:, None]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    dice = smp.losses.DiceLoss("binary")

    tpre = np.stack([p.pre for p in train_pairs])
    tpost = np.stack([p.post for p in train_pairs])
    ty = np.stack([p.mask for p in train_pairs])

    hist, t0 = [], time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        last_loss = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            x, y = xtr[idx].to(dev), ytr[idx].to(dev).float()
            if colour_aug or shadow_aug:
                x = photometric(x, colour_aug, shadow_aug)
            x = normalize(x)
            x, y = flip_rotate(x, y)
            x = misregister(x, shift_px)
            out = model(x)
            loss = F.binary_cross_entropy_with_logits(out, y, pos_weight=torch.tensor(pos_weight, device=dev)) + dice(out, y)
            opt.zero_grad(); loss.backward(); opt.step()
            last_loss = float(loss.detach())
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0 or ep == epochs - 1:
            row = dict(epoch=ep, loss=round(last_loss, 4), sec=round(time.time() - t0))
            hist.append(row); log(row)

    # choose threshold on the fine-tune train split (never on the held-out test split)
    ft_thr, ft_train_f1 = best_threshold(predict(model, tpre, tpost), ty)
    after = evaluate_pairs(model, test_pairs, ft_thr, area_dir)
    after_base_thr = evaluate_pairs(model, test_pairs, base_thr, area_dir)
    return model, dict(
        base_model=str(base_model_path),
        base_thr=base_thr,
        ft_thr=float(ft_thr),
        ft_train_f1=float(ft_train_f1),
        train_tiles=[p.meta["tile"] for p in train_pairs],
        test_tiles=[p.meta["tile"] for p in test_pairs],
        before=before,
        after=after,
        after_at_base_thr=after_base_thr,
        hist=hist,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fine-tune a KATE-CD U-Net on raw Maxar labels")
    ap.add_argument("--base-model", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--area", default="antakya-center")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--shift-px", type=int, default=8)
    ap.add_argument("--colour-aug", action="store_true")
    ap.add_argument("--shadow-aug", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    area_dir = REPO_ROOT / "labels" / a.area
    pairs = load_labeled(a.area, binary=True)
    train_pairs, test_pairs = split_labeled(pairs, train_frac=a.train_frac, seed=a.seed)
    print(f"Loaded {len(pairs)} done tiles from {a.area}: train={len(train_pairs)}, test={len(test_pairs)}")

    model, report = finetune(
        a.base_model,
        train_pairs,
        test_pairs,
        area_dir,
        epochs=a.epochs,
        batch=a.batch,
        lr=a.lr,
        shift_px=a.shift_px,
        colour_aug=a.colour_aug,
        shadow_aug=a.shadow_aug,
        seed=a.seed,
    )
    out_dir = RUNS_DIR / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_model(
        model,
        out_dir / "model.pt",
        classes=1,
        encoder="resnet18",
        thr=report["ft_thr"],
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        report=report,
    )
    (out_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
