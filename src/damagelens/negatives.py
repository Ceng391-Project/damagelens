import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score

from . import REPO_ROOT
from .label.dataset import load_labeled, rasterize, read_annotation
from .mask import MaskParams, missing_mask, unusable
from .metrics import THRESHOLDS
from .models import load_model, predict

# whole cities per split, so no training scene is ever used to measure false alarms
AREAS = {"train": ("gaziantep-west", "kilis-center"), "test": ("sanliurfa-center", "adana-east")}
MIN_REGION_M2 = 50.0
MIN_COVER = 0.2  # same share as metrics.building_confusion
CLASSES = ("intact", "damaged", "destroyed")
RATES = (0.001, 0.0025, 0.005, 0.01, 0.02)  # false-alarm pixel rates at which models are compared


def load_negatives(areas, root: Path = REPO_ROOT / "labels"):
    # only tiles a person marked "done" count; one damage polygon means the tile is not a negative
    out = []
    for name in areas:
        pairs = load_labeled(name, root)
        bad = [p.meta["tile"] for p in pairs if p.mask.any()]
        if bad:
            raise ValueError(f"{name}: tiles with damage polygons cannot be negatives: {bad}")
        out += pairs
    return out


def training_negatives(areas, root: Path = REPO_ROOT / "labels"):
    held_out = sorted(set(areas) & set(AREAS["test"]))
    if held_out:
        raise ValueError(f"held-out false-alarm areas cannot be used for training: {held_out}")
    return load_negatives(areas, root)


def valid_pixels(pre: np.ndarray, post: np.ndarray, mask: MaskParams | None = None) -> np.ndarray:
    return ~(missing_mask(pre) | missing_mask(post)) if mask is None else ~unusable(pre, post, mask)


def false_alarm_scores(pred, valid, gsd: float = 0.5) -> dict:
    # every predicted pixel on an undamaged tile is a false alarm; regions smaller than MIN_REGION_M2 are not counted as buildings
    pred, valid = np.asarray(pred, bool), np.asarray(valid, bool)
    pred = pred & valid
    km2 = valid.sum() * gsd ** 2 / 1e6
    regions = []
    for p in pred:
        lab, n = ndimage.label(p)
        regions.append(int((np.bincount(lab.ravel(), minlength=n + 1)[1:] * gsd ** 2 >= MIN_REGION_M2).sum()))
    return dict(tiles=len(pred), km2=float(km2), pixel_rate=float(pred.sum() / max(valid.sum(), 1)),
                regions_per_km2=float(sum(regions) / max(km2, 1e-9)), tiles_with_region=float(np.mean([r > 0 for r in regions])))


def building_flags(preds: dict, annotations: dict, min_cover: float = MIN_COVER) -> dict:
    # share of hand-labelled buildings flagged as damaged: a false alarm for "intact", a detection for the other two
    hit = {c: [] for c in CLASSES}
    for tile, pred in preds.items():
        for poly in annotations[tile]["polygons"]:
            m = rasterize([poly], pred.shape[0]) > 0
            if m.any():
                hit[poly["cls"]].append(bool(pred[m].mean() >= min_cover))
    return {c: dict(buildings=len(v), flagged=float(np.mean(v)) if v else None) for c, v in hit.items()}


def building_scores(probs: dict, annotations: dict, min_cover: float = MIN_COVER) -> dict:
    # a building is flagged at thr exactly when its score is above thr: the score is its k-th highest pixel, k = min_cover of its area
    out = {c: [] for c in CLASSES}
    for tile, prob in probs.items():
        for poly in annotations[tile]["polygons"]:
            v = np.sort(prob[rasterize([poly], prob.shape[0]) > 0])
            if len(v):
                out[poly["cls"]].append(float(v[-max(math.ceil(min_cover * len(v) - 1e-9), 1)]))
    return {c: np.array(v) for c, v in out.items()}


def equal_false_alarm(undamaged: np.ndarray, scores: dict, rates=RATES) -> dict:
    # models differ in how much they flag at their own threshold, so compare detections at the same false-alarm pixel rate;
    # these thresholds come from the test areas: they describe the trade-off and are not operating points
    out = {}
    for rate in rates:
        thr = float(np.quantile(undamaged, 1 - rate))
        out[str(rate)] = dict(thr=thr, **{c: float((v > thr).mean()) if len(v) else None for c, v in scores.items()})
    return out


def seed_summary(runs: dict) -> dict:
    # mean and sample std over runs that only differ in their _s<seed> suffix
    def leaves(d, path=()):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from leaves(v, (*path, k))
            elif isinstance(v, (int, float)):
                yield (*path, k), v
    groups = {}
    for name, res in runs.items():
        groups.setdefault(re.sub(r"_s\d+$", "", name), []).append(dict(leaves(res)))
    out = {}
    for name, rows in groups.items():
        if len(rows) > 1:
            out[name] = dict(seeds=len(rows), **{"/".join(k): [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1))]
                                                 for k in rows[0] if all(k in r for r in rows)})
    return out


def predict_pairs(model, pairs) -> np.ndarray:
    return np.stack([predict(model, p.pre, p.post) for p in pairs])


def evaluate_false_alarms(model, thr: float, areas=AREAS["test"], buildings: str | None = None,
                          root: Path = REPO_ROOT / "labels", mask: MaskParams | None = None) -> dict:
    out = dict(thr=float(thr), areas={}); undamaged = []
    for name in areas:
        pairs = load_negatives([name], root)
        if not pairs:
            raise ValueError(f"{name}: no reviewed tiles; run damagelens-label serve {name}")
        gsd = json.load(open(root / name / "manifest.json"))["gsd"]
        prob = predict_pairs(model, pairs); valid = np.stack([valid_pixels(p.pre, p.post, mask) for p in pairs])
        undamaged.append(prob[valid])
        out["areas"][name] = false_alarm_scores(prob > thr, valid, gsd) | dict(
            pixel_rate_by_thr={str(t): false_alarm_scores(prob > t, valid, gsd)["pixel_rate"] for t in THRESHOLDS})
    if buildings:
        pairs = load_labeled(buildings, root); ids = [p.meta["tile"] for p in pairs]
        prob = predict_pairs(model, pairs); ann = {i: read_annotation(root / buildings, i) for i in ids}
        out["buildings"] = dict(area=buildings, tiles=len(ids), **building_flags(dict(zip(ids, prob > thr, strict=True)), ann))
        s = building_scores(dict(zip(ids, prob, strict=True)), ann)
        if len(s["intact"]) and len(s["destroyed"]):
            out["buildings"]["auc_destroyed_vs_intact"] = float(roc_auc_score([0] * len(s["intact"]) + [1] * len(s["destroyed"]), np.concatenate([s["intact"], s["destroyed"]])))
        out["equal_false_alarm"] = equal_false_alarm(np.concatenate(undamaged), s)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="False-alarm rate of a model on reviewed undamaged Maxar tiles")
    ap.add_argument("--model", type=Path, nargs="+", required=True)
    ap.add_argument("--areas", nargs="+", default=list(AREAS["test"]))
    ap.add_argument("--buildings", help="labelled area whose intact and damaged buildings are scored too, e.g. antakya-center")
    ap.add_argument("--snow-mask", type=Path, help="calibration JSON from damagelens-mask calibrate; leaves snow/cloud pixels out")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    mask = MaskParams(**json.load(open(a.snow_mask))["chosen"]) if a.snow_mask else None
    res = {"runs": {}}
    for path in a.model:
        model, meta = load_model(path)
        res["runs"][path.parent.name] = dict(kate_test_f1=meta.get("test", {}).get("f1"), train_args=meta.get("args"),
                                             **evaluate_false_alarms(model, meta.get("thr", 0.5), a.areas, a.buildings, mask=mask))
    res["mean_std"] = seed_summary(res["runs"])
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
