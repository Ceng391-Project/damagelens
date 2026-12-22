import argparse
import json
from pathlib import Path

import numpy as np

from .align import apply_shift, register_orb, register_phase
from .baselines import BASELINES
from .data import load_kate
from .metrics import binary_scores, best_threshold
from .models import load_model, predict


def misregister_pre(pairs, px: float):
    return [apply_shift(p.pre, np.array([px, 0.6 * px])) for p in pairs]


def evaluate_model(path, split="test", shifts=(0,), register=None):
    # register: None, "phase", "phase_hann" or "orb" (True means "phase")
    register = "phase" if register is True else register
    model, meta = load_model(path)
    thr = meta.get("thr", 0.5)
    data = load_kate(split); gt = np.stack([p.mask for p in data]); post = np.stack([p.post for p in data])
    out = {}
    for px in shifts:
        pre = misregister_pre(data, px) if px else [p.pre for p in data]
        if register:
            reg = {"orb": register_orb, "phase": register_phase,
                   "phase_hann": lambda ref, mov: register_phase(ref, mov, window=True)}[register]
            pre = [reg(b, a)[0] for a, b in zip(pre, post, strict=False)]
        out[px] = {k: float(v) for k, v in binary_scores(predict(model, np.stack(pre), post) > thr, gt).items()}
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
    """Compute mean, std (population, safe for n=1), min and max per metric across runs."""
    if not runs:
        return {}
    keys = sorted(set().union(*(r.keys() for r in runs)))
    summary = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in runs if k in r], dtype=float)
        summary[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=0)),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "n": int(len(vals)),
        }
    return summary


def summarize_runs(paths: list[Path], split="test", shifts=(0,), register=None) -> dict:
    """Evaluate multiple seed checkpoints (or read their metrics) and report mean ± std."""
    per_run = {}
    by_shift: dict[float, list[dict[str, float]]] = {}
    for p in paths:
        res = evaluate_model(p, split=split, shifts=shifts, register=register)
        per_run[str(p)] = res
        for px, scores in res.items():
            by_shift.setdefault(px, []).append(scores)
    return {
        "runs": per_run,
        "summary": {px: aggregate_scores(items) for px, items in by_shift.items()},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate a model and/or the classical baselines on KATE-CD")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--models", type=Path, nargs="+", help="multiple seed checkpoints to aggregate (mean ± std)")
    ap.add_argument("--baselines", nargs="*", default=None, help=f"subset of {list(BASELINES)}; empty = all")
    ap.add_argument("--shifts", type=float, nargs="*", default=[0])
    ap.add_argument("--register", nargs="?", const="phase", choices=["phase", "phase_hann", "orb"], help="register pre onto post before inference (default: phase)")
    a = ap.parse_args(argv)
    res = {}
    if a.model:
        res["model"] = evaluate_model(a.model, shifts=a.shifts, register=a.register)
    if a.models:
        res["multiseed"] = summarize_runs(a.models, shifts=a.shifts, register=a.register)
    if a.baselines is not None:
        res["baselines"] = evaluate_baselines(tuple(a.baselines) or tuple(BASELINES))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
