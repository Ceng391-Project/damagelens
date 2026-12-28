import numpy as np
from scipy import ndimage


def binary_scores(pred, gt, valid=None) -> dict:
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    if valid is not None:
        v = np.asarray(valid, bool); pred, gt = pred[v], gt[v]
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9), iou=tp / max(tp + fp + fn, 1))


THRESHOLDS = tuple(round(0.1 * k, 1) for k in range(1, 10))


def best_threshold(prob, gt, grid=THRESHOLDS) -> tuple[float, float]:
    f = {float(t): binary_scores(prob > t, gt)["f1"] for t in grid}
    t = max(f, key=f.get)
    return t, f[t]


def xview2_scores(cm: np.ndarray) -> dict:
    # cm rows = truth, cols = prediction; damage F1 is the harmonic mean over the 4 damage classes (xView2 definition)
    tp = cm[1:, 1:].sum(); loc = 2 * tp / max(2 * tp + cm[0, 1:].sum() + cm[1:, 0].sum(), 1)
    f1 = []
    for c in range(1, 5):
        t = cm[c, c]
        f1.append(2 * t / (2 * t + (cm[1:, c].sum() - t) + (cm[c, 1:].sum() - t)) if cm[c, 1:].sum() > 0 else np.nan)
    v = [f for f in f1 if not np.isnan(f)]
    dmg = len(v) / sum(1 / max(f, 1e-6) for f in v) if v else float("nan")
    return dict(loc_f1=float(loc), dmg_f1=float(dmg), xview2=float(0.3 * loc + 0.7 * dmg),
                dmg_f1_per_class=[None if np.isnan(f) else float(f) for f in f1])


def building_confusion(gt: np.ndarray, pred: np.ndarray, min_cover: float = 0.2) -> np.ndarray:
    # column 0 = "missed": less than min_cover of the building was predicted as any building class
    out = np.zeros((5, 5), np.int64)
    lab, n = ndimage.label((gt >= 1) & (gt <= 4))
    for c in range(1, n + 1):
        reg = lab == c
        g = np.bincount(gt[reg], minlength=5)[1:5].argmax() + 1
        p = pred[reg]; p = p[(p > 0) & (p < 5)]
        q = np.bincount(p, minlength=5)[1:5].argmax() + 1 if len(p) > min_cover * reg.sum() else 0
        out[g, q] += 1
    return out


def binary_building_scores(pred_mask: np.ndarray, polygons: list[dict], size: int | None = None, min_cover: float = 0.2) -> dict:
    """Building-level binary scores: damaged/destroyed polygons are positive, intact are negative."""
    from PIL import Image, ImageDraw
    pred = np.asarray(pred_mask, bool)
    h, w = pred.shape if size is None else (size, size)
    tp = fp = fn = tn = 0
    for poly in polygons:
        pts = poly.get("points", [])
        if len(pts) < 3:
            continue
        img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(img).polygon([tuple(pt) for pt in pts], fill=1)
        reg = np.array(img, bool)
        area = int(reg.sum())
        if area == 0:
            continue
        pred_pos = (int(pred[reg].sum()) / area) >= min_cover
        gt_pos = poly.get("cls") in ("damaged", "destroyed")
        if gt_pos and pred_pos:
            tp += 1
        elif not gt_pos and pred_pos:
            fp += 1
        elif gt_pos and not pred_pos:
            fn += 1
        else:
            tn += 1
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9))
