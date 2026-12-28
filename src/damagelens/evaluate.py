import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from .align import apply_shift, register_orb, register_phase
from .baselines import BASELINES
from .data import load_kate
from .mask import MaskParams, unusable
from .metrics import binary_scores, best_threshold
from .models import load_model, predict


def misregister_pre(pairs, px: float):
    return [apply_shift(p.pre, np.array([px, 0.6 * px])) for p in pairs]


def load_eval_pairs(split="test", area=None):
    # area: a hand-labelled raw Maxar area under labels/ (e.g. "antakya-center"); only tiles marked done are used
    if area:
        from .label import load_labeled
        return load_labeled(area)
    return load_kate(split)


def evaluate_model(path, split="test", shifts=(0,), register=None, mask: MaskParams | None = None, area=None):
    # register: None, "phase", "phase_hann" or "orb" (True means "phase")
    # with mask, snow/cloud pixels of the post image are left out of the scores instead of counting as "no damage"
    register = "phase" if register is True else register
    model, meta = load_model(path)
    thr = meta.get("thr", 0.5)
    data = load_eval_pairs(split, area); gt = np.stack([p.mask for p in data]); post = np.stack([p.post for p in data])
    valid = None if mask is None else ~np.stack([unusable(p.pre, p.post, mask) for p in data])
    out = {}
    for px in shifts:
        pre = misregister_pre(data, px) if px else [p.pre for p in data]
        if register:
            reg = {"orb": register_orb, "phase": register_phase,
                   "phase_hann": lambda ref, mov: register_phase(ref, mov, window=True)}[register]
            pre = [reg(b, a)[0] for a, b in zip(pre, post, strict=False)]
        prob = predict(model, np.stack(pre), post)
        keep = np.ones(gt.shape, bool) if valid is None else valid
        # ap is threshold-free: on raw Maxar the KATE-CD threshold is badly calibrated (domain gap), ap still ranks the models
        out[px] = {k: float(v) for k, v in binary_scores(prob > thr, gt, valid).items()} | {"ap": float(average_precision_score(gt[keep] > 0, prob[keep]))}
        if valid is not None:
            out[px] |= dict(masked_frac=float(1 - valid.mean()), damage_masked_frac=float((~valid & (gt > 0)).sum() / max((gt > 0).sum(), 1)))
    return out


def evaluate_baselines(names=tuple(BASELINES), split="test"):
    val, test = load_kate("validation"), load_kate(split)
    out = {}
    for n in names:
        fn = BASELINES[n]
        def score(d, fn=fn):
            return np.stack([fn(p.pre, p.post) for p in d])
        sv, st = score(val), score(test)
        lo, hi = np.percentile(sv, [50, 99.5])
        thr, _ = best_threshold(sv, np.stack([p.mask for p in val]), grid=np.linspace(lo, hi, 15))
        out[n] = {k: float(v) for k, v in binary_scores(st > thr, np.stack([p.mask for p in test])).items()} | {"thr": float(thr)}
    return out


def aggregate_scores(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    if not runs:
        return {}
    keys = sorted(set().union(*(r.keys() for r in runs)))
    summary = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in runs if k in r], dtype=float)
        summary[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(vals.min()),
            "max": float(vals.max()),
            "n": int(len(vals)),
        }
    return summary


def summarize_runs(paths: list[Path], split="test", shifts=(0,), register=None, mask: MaskParams | None = None, area=None) -> dict:
    per_run = {}
    by_shift: dict[float, list[dict[str, float]]] = {}
    for p in paths:
        res = evaluate_model(p, split=split, shifts=shifts, register=register, mask=mask, area=area)
        per_run[str(p)] = res
        for px, scores in res.items():
            by_shift.setdefault(px, []).append(scores)
    return {
        "runs": per_run,
        "summary": {px: aggregate_scores(items) for px, items in by_shift.items()},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate a model and/or the classical baselines on KATE-CD or a labelled raw Maxar area")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--models", type=Path, nargs="+", help="checkpoints of several seeds; reports mean and sample std")
    ap.add_argument("--baselines", nargs="*", default=None, help=f"subset of {list(BASELINES)}; empty = all")
    ap.add_argument("--shifts", type=float, nargs="*", default=[0])
    ap.add_argument("--area", help="evaluate on a hand-labelled raw Maxar area under labels/ instead of KATE-CD test, e.g. antakya-center")
    ap.add_argument("--register", nargs="?", const="phase", choices=["phase", "phase_hann", "orb"], help="register pre onto post before inference (default: phase)")
    ap.add_argument("--snow-mask", type=Path, help="calibration JSON from damagelens-mask calibrate; leaves snow/cloud pixels out of the model scores")
    a = ap.parse_args(argv)
    params = MaskParams(**json.load(open(a.snow_mask))["chosen"]) if a.snow_mask else None
    res = {}
    if a.model:
        res["model"] = evaluate_model(a.model, shifts=a.shifts, register=a.register, mask=params, area=a.area)
    if a.models:
        res["multiseed"] = summarize_runs(a.models, shifts=a.shifts, register=a.register, mask=params, area=a.area)
    if a.baselines is not None:
        res["baselines"] = evaluate_baselines(tuple(a.baselines) or tuple(BASELINES))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
