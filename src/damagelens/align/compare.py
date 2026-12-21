"""Compare phase correlation with ORB + RANSAC registration (#5).

Two settings:
- KATE-CD with an added, known misregistration (shift and optionally rotation). KATE-CD pairs are themselves not
  perfectly co-registered, so the reference is each method's own estimate on the untouched pair: a method is correct
  when its estimate moves exactly with the added transform (consistency error). The untouched offsets are reported too.
- Raw Maxar tile pairs (no ground truth): success rate, size of the estimated shift, agreement between the methods
  and how much each one raises the correlation of the image gradients.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.filters import sobel
from skimage.transform import AffineTransform, EuclideanTransform, warp

from .. import DATA_DIR, REPO_ROOT, RUNS_DIR
from .features import estimate_orb
from .phase import estimate_shift

METHODS = ("phase", "phase_hann", "orb")  # phase = current pipeline (no window)
MAX_SHIFT = 40.0  # same rejection rule as register_phase
MARGIN = 48       # border ignored when scoring, warping fills it with edge pixels


def estimate(method: str, reference: np.ndarray, moving: np.ndarray):
    # returns (transform mapping moving (x, y) onto reference (x, y) or None, seconds)
    t = time.perf_counter()
    if method in ("phase", "phase_hann"):
        dy, dx = estimate_shift(reference, moving, window=method == "phase_hann")
        model = None if np.hypot(dy, dx) > MAX_SHIFT else AffineTransform(translation=(dx, dy))
    elif method == "orb":
        model, _ = estimate_orb(reference, moving)
    else:
        raise ValueError(method)
    return model, time.perf_counter() - t


def grid(shape, step=32, margin=MARGIN):
    h, w = shape[:2]
    ys, xs = np.mgrid[margin:h - margin:step, margin:w - margin:step]
    return np.c_[xs.ravel(), ys.ravel()].astype(float)


def displacement_error(model, truth, shape) -> float:
    # mean distance between where the two transforms send the same points
    p = grid(shape)
    return float(np.linalg.norm(model(p) - truth(p), axis=1).mean())


def gradient_ncc(a: np.ndarray, b: np.ndarray, margin=MARGIN) -> float:
    ga, gb = (sobel(rgb2gray(x))[margin:-margin, margin:-margin].ravel() for x in (a, b))
    ga, gb = ga - ga.mean(), gb - gb.mean()
    return float((ga * gb).sum() / (np.linalg.norm(ga) * np.linalg.norm(gb) + 1e-12))


def apply(model, moving, shape):
    return warp(moving, model.inverse, output_shape=shape[:2], order=1, mode="edge", preserve_range=True).astype(moving.dtype)


def misalign(img: np.ndarray, shift_px: float, rot_deg: float, rng) -> tuple[np.ndarray, AffineTransform]:
    # moves the image by shift_px in a random direction and rotates it about the centre;
    # returns the moved image and the true transform from moved back to original coordinates
    h, w = img.shape[:2]; a = rng.uniform(0, 2 * np.pi)
    c = np.array([w / 2, h / 2])
    fwd = (EuclideanTransform(translation=-c) + EuclideanTransform(rotation=np.deg2rad(rot_deg))
           + EuclideanTransform(translation=c + shift_px * np.array([np.cos(a), np.sin(a)])))
    moved = warp(img, fwd.inverse, order=1, mode="edge", preserve_range=True).astype(img.dtype)
    return moved, AffineTransform(matrix=np.linalg.inv(fwd.params))


KATE_CONDITIONS = [(s, 0.0) for s in (2, 4, 8, 16, 24, 32)] + [(8, r) for r in (1.0, 2.0, 4.0)]


def run_kate(split="test", conditions=KATE_CONDITIONS, ok_px=1.0, seed=0):
    from ..data import load_kate
    data = load_kate(split); rows = []
    base = {m: [estimate(m, p.post, p.pre)[0] for p in data] for m in METHODS}  # estimate on the untouched pair
    centre = np.array([[data[0].post.shape[1] / 2, data[0].post.shape[0] / 2]])
    offsets = {m: [None if t is None else (t(centre) - centre)[0].tolist() for t in base[m]] for m in METHODS}  # (dx, dy) px
    for shift_px, rot in conditions:
        rng = np.random.default_rng(seed)
        for i, p in enumerate(data):
            moving, truth = misalign(p.pre, shift_px, rot, rng)
            for m in METHODS:
                model, sec = estimate(m, p.post, moving)
                ok = model is not None and base[m][i] is not None
                err = displacement_error(model, truth + base[m][i], p.post.shape) if ok else None
                rows.append(dict(shift_px=shift_px, rot_deg=rot, index=p.meta["index"], method=m, ok=ok,
                                 error_px=err, seconds=sec))
    summary = []
    for shift_px, rot in conditions:
        for m in METHODS:
            r = [x for x in rows if x["shift_px"] == shift_px and x["rot_deg"] == rot and x["method"] == m]
            e = np.array([x["error_px"] for x in r if x["ok"]])
            summary.append(dict(shift_px=shift_px, rot_deg=rot, method=m, n=len(r), failed=sum(not x["ok"] for x in r) / len(r),
                                median_error_px=float(np.median(e)) if len(e) else None,
                                within_1px=sum(x["ok"] and x["error_px"] <= ok_px for x in r) / len(r),
                                ms=1000 * float(np.mean([x["seconds"] for x in r]))))
    def describe(o):
        found = [v for v in o if v is not None]; size = [float(np.hypot(*v)) for v in found]
        # a peak exactly on an axis (dx = 0 or dy = 0) while the other component is not zero
        on_axis = [min(abs(v[0]), abs(v[1])) < 1e-6 < max(abs(v[0]), abs(v[1])) for v in found]
        return dict(failed=1 - len(found) / len(o), median_px=float(np.median(size)), max_px=float(np.max(size)),
                    over_4px=sum(x > 4 for x in size) / len(o), on_axis=sum(on_axis) / len(o))
    inherent = {m: describe(offsets[m]) for m in METHODS}
    return dict(split=split, n_tiles=len(data), offsets=offsets, inherent=inherent, rows=rows, summary=summary)


def raw_area(name: str, labels=REPO_ROOT / "labels", cache=DATA_DIR / "maxar_tr" / "raw"):
    # unregistered pre/post mosaics of a labelling area (the tiles in labels/*/tiles are already phase-registered)
    from ..data.maxar import items_near, load_index, mosaic
    m = json.load(open(labels / name / "manifest.json")); out = {}
    cache.mkdir(parents=True, exist_ok=True)
    for tag, date in (("pre", m["pre_date"]), ("post", m["post_date"])):
        f = cache / f"{name}_{tag}.png"
        if not f.exists():
            pre_d, post_d = items_near(load_index(), m["lon"], m["lat"])
            items = (pre_d if tag == "pre" else post_d)[date]
            Image.fromarray(mosaic(items, m["lon"], m["lat"], m["side_m"], m["gsd"], m["crs"])).save(f)
        out[tag] = np.array(Image.open(f).convert("RGB"))
    return m, out["pre"], out["post"]


def run_maxar(names, snow_max=0.5):
    rows = []
    for name in names:
        m, pre, post = raw_area(name); k = m["tile"]
        for t in m["tiles"]:
            r, c = t["row"], t["col"]
            a, b = pre[r:r + k, c:c + k], post[r:r + k, c:c + k]
            if (a.sum(-1) == 0).mean() > 0.05 or (b.sum(-1) == 0).mean() > 0.05 or t["snow_cloud"] > snow_max:
                rows.append(dict(area=name, id=t["id"], skipped=True)); continue
            row = dict(area=name, id=t["id"], skipped=False, snow_cloud=t["snow_cloud"], ncc_before=gradient_ncc(b, a))
            models = {}
            for meth in METHODS:
                model, sec = estimate(meth, b, a); models[meth] = model
                row[meth] = dict(ok=model is not None, seconds=sec)
                if model is not None:
                    centre = np.array([[k / 2, k / 2]])
                    row[meth] |= dict(shift_px=float(np.linalg.norm(model(centre) - centre)),
                                      ncc_after=gradient_ncc(b, apply(model, a, b.shape)))
            if models["phase"] is not None and models["phase_hann"] is not None:
                row["agreement_px"] = displacement_error(models["phase"], models["phase_hann"], b.shape)
            rows.append(row)
    used = [r for r in rows if not r["skipped"]]
    med = lambda v: float(np.median(v)) if len(v) else None
    summary = dict(n_tiles=len(rows), n_used=len(used), ncc_before=med([r["ncc_before"] for r in used]))
    for meth in METHODS:
        ok = [r for r in used if r[meth]["ok"]]
        summary[meth] = dict(failed=1 - len(ok) / len(used), median_shift_px=med([r[meth]["shift_px"] for r in ok]),
                             median_ncc_after=med([r[meth]["ncc_after"] for r in ok]),
                             improved=float(np.mean([r[meth]["ncc_after"] > r["ncc_before"] for r in ok])) if ok else None,
                             ms=1000 * float(np.mean([r[meth]["seconds"] for r in used])))
    both = [r for r in used if "agreement_px" in r]
    summary["both_ok"] = len(both)
    summary["agree_within_2px"] = float(np.mean([r["agreement_px"] <= 2 for r in both])) if both else None
    summary["median_agreement_px"] = med([r["agreement_px"] for r in both])
    # share of tiles where the windowed estimate gives the higher gradient correlation
    summary["hann_better"] = float(np.mean([r["phase_hann"]["ncc_after"] > r["phase"]["ncc_after"] for r in both])) if both else None
    return dict(areas=list(names), rows=rows, summary=summary)


def run_tiepoints(names, min_points=3):
    # residual misregistration against hand-marked tie points (labels/<area>/tiepoints/*.json, see damagelens.align.tiepoints)
    from .tiepoints import residual, tiepoint_dir
    rows = []
    for name in names:
        files = sorted(tiepoint_dir(name).glob("*.json"))
        if not files:
            continue
        m, pre, post = raw_area(name); k = m["tile"]
        for f in files:
            rec = json.load(open(f))
            if rec.get("status") == "unusable" or len(rec["points"]) < min_points:
                continue
            r, c = rec["row"], rec["col"]; a, b = pre[r:r + k, c:c + k], post[r:r + k, c:c + k]
            p0 = np.array([p["pre"] for p in rec["points"]]); p1 = np.array([p["post"] for p in rec["points"]])
            # best possible single translation (median of the clicked offsets): the floor for any translation-only method
            best = AffineTransform(translation=np.median(p1 - p0, axis=0))
            # median over the points of a tile, so one badly placed click does not dominate
            row = dict(area=name, tile=rec["tile"], n_points=len(p0), none=float(np.median(residual(None, p0, p1))),
                       best_translation=float(np.median(residual(best, p0, p1))))
            for meth in METHODS:
                model, _ = estimate(meth, b, a)
                row[meth] = None if model is None else float(np.median(residual(model, p0, p1)))
            rows.append(row | dict(_pts=(p0, p1)))
    # one constant shift per scene, taken from the clicked offsets of the *other* tiles of that area (leave-one-out)
    for row in rows:
        others = [r["_pts"] for r in rows if r["area"] == row["area"] and r is not row]
        if others:
            shift = np.median(np.concatenate([q1 - q0 for q0, q1 in others]), axis=0)
            row["scene_shift"] = float(np.median(residual(AffineTransform(translation=shift), *row["_pts"])))
        else:
            row["scene_shift"] = None
        row["offset_px"] = np.median(row["_pts"][1] - row["_pts"][0], axis=0).tolist()
    for row in rows:
        del row["_pts"]
    summary = {}
    for key in ("none", "best_translation", "scene_shift") + METHODS:
        v = [r[key] for r in rows if r[key] is not None]
        summary[key] = dict(failed=1 - len(v) / len(rows) if rows else None, median_px=float(np.median(v)) if v else None,
                            within_2px=sum(x <= 2 for x in v) / len(rows) if rows else None)
    return dict(areas=list(names), n_tiles=len(rows), n_points=sum(r["n_points"] for r in rows), rows=rows, summary=summary)


def markdown(kate=None, maxar=None, ties=None) -> str:
    out = []
    if kate:
        out += [f"### KATE-CD {kate['split']} ({kate['n_tiles']} tiles), synthetic misregistration", "",
                "Offset already present in the untouched pairs (estimated at the tile centre):", "",
                "| method | failed | median offset (px) | max (px) | tiles over 4 px | peak on an axis |", "|---|---|---|---|---|---|"]
        out += [f"| {m} | {x['failed']:.0%} | {x['median_px']:.1f} | {x['max_px']:.1f} | {x['over_4px']:.0%} | {x['on_axis']:.0%} |"
                for m, x in kate["inherent"].items()]
        out += ["", "Consistency with an added misregistration (failed = no estimate on the shifted or the untouched pair):", "",
                "| shift (px) | rotation (°) | method | failed | median error (px) | error ≤ 1 px | ms / tile |", "|---|---|---|---|---|---|---|"]
        for s in kate["summary"]:
            med = "–" if s["median_error_px"] is None else f"{s['median_error_px']:.2f}"
            out.append(f"| {s['shift_px']} | {s['rot_deg']:g} | {s['method']} | {s['failed']:.0%} | {med} | {s['within_1px']:.0%} | {s['ms']:.0f} |")
        out.append("")
    if maxar:
        s = maxar["summary"]
        out += [f"### Raw Maxar ({', '.join(maxar['areas'])}): {s['n_used']} of {s['n_tiles']} tiles used", "",
                f"Median gradient correlation before alignment: {s['ncc_before']:.3f}", "",
                "| method | failed | median shift (px) | median gradient corr. after | tiles improved | ms / tile |", "|---|---|---|---|---|---|"]
        for m in METHODS:
            x = s[m]; f = lambda v, fmt: "–" if v is None else format(v, fmt)
            out.append(f"| {m} | {x['failed']:.0%} | {f(x['median_shift_px'], '.1f')} | {f(x['median_ncc_after'], '.3f')} | {f(x['improved'], '.0%')} | {x['ms']:.0f} |")
        if s["both_ok"]:
            out += ["", f"phase and phase_hann both succeeded on {s['both_ok']} tiles; they agree within 2 px on {s['agree_within_2px']:.0%} "
                    f"(median difference {s['median_agreement_px']:.1f} px); phase_hann gives the higher gradient correlation on {s['hann_better']:.0%}."]
        out.append("")
    if ties:
        out += [f"### Hand-marked tie points: {ties['n_points']} points on {ties['n_tiles']} raw Maxar tiles", "",
                "Residual = median over a tile's points of the distance (px) between the aligned pre point and the clicked post point.", "",
                "| alignment | failed | median residual (px) | tiles within 2 px |", "|---|---|---|---|"]
        for key, x in ties["summary"].items():
            if x["median_px"] is None and x["failed"] is None:
                continue
            med = "–" if x["median_px"] is None else f"{x['median_px']:.1f}"
            out.append(f"| {key} | {x['failed']:.0%} | {med} | {x['within_2px']:.0%} |")
        out.append("")
    return "\n".join(out)


def figure(kate, maxar, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    colours = {"phase": "tab:grey", "phase_hann": "tab:blue", "orb": "tab:orange"}
    if kate:
        pure = [s for s in kate["summary"] if s["rot_deg"] == 0]
        for m in METHODS:
            r = [s for s in pure if s["method"] == m]
            ax[0].plot([s["shift_px"] for s in r], [100 * s["within_1px"] for s in r], "o-", c=colours[m], label=m)
        rot = [s for s in kate["summary"] if s["shift_px"] == 8]
        for k, m in enumerate(METHODS):
            r = sorted((s for s in rot if s["method"] == m), key=lambda s: s["rot_deg"])
            ax[1].bar(np.arange(len(r)) + 0.27 * (k - 1), [100 * s["within_1px"] for s in r], 0.27, color=colours[m], label=m)
            ax[1].set_xticks(np.arange(len(r)), [f"{s['rot_deg']:g}°" for s in r])
        ax[0].set(xlabel="synthetic shift (px)", ylabel="tiles registered within 1 px (%)", title=f"KATE-CD {kate['split']}: shift only", ylim=(0, 105))
        ax[1].set(xlabel="rotation (8 px shift)", ylabel="tiles registered within 1 px (%)", title="KATE-CD: shift + rotation", ylim=(0, 105))
        ax[0].legend(); ax[1].legend()
    if maxar:
        both = [r for r in maxar["rows"] if "agreement_px" in r]
        ax[2].scatter([r["phase"]["ncc_after"] - r["ncc_before"] for r in both], [r["phase_hann"]["ncc_after"] - r["ncc_before"] for r in both], s=14)
        lim = [min(ax[2].get_xlim()[0], ax[2].get_ylim()[0]), max(ax[2].get_xlim()[1], ax[2].get_ylim()[1])]
        ax[2].plot(lim, lim, "k--", lw=0.8); ax[2].axhline(0, c="grey", lw=0.5); ax[2].axvline(0, c="grey", lw=0.5)
        ax[2].set(xlabel="gain in gradient correlation, phase", ylabel="gain, phase + Hann window", title=f"raw Maxar tiles (n={len(both)}; ORB failed on all)" if maxar["summary"]["orb"]["failed"] == 1 else f"raw Maxar tiles (n={len(both)})")
    plt.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True); plt.savefig(path, dpi=90); plt.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare phase correlation with ORB + RANSAC registration")
    ap.add_argument("--kate", nargs="?", const="test", default=None, metavar="SPLIT", help="synthetic misregistration on a KATE-CD split")
    ap.add_argument("--maxar", nargs="*", default=None, metavar="AREA", help="raw Maxar labelling areas, e.g. kahramanmaras-center")
    ap.add_argument("--tiepoints", nargs="*", default=None, metavar="AREA", help="score against hand-marked tie points")
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "align_compare")
    ap.add_argument("--from-json", nargs="*", type=Path, default=None, help="re-use kate.json / maxar.json instead of running")
    ap.add_argument("--figure", type=Path, help="also save the comparison figure here")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.from_json is not None:
        loaded = {f.stem: json.load(open(f)) for f in a.from_json}
        kate, maxar, ties = loaded.get("kate"), loaded.get("maxar"), loaded.get("tiepoints")
    else:
        kate = run_kate(a.kate) if a.kate else None
        maxar = run_maxar(a.maxar or ["kahramanmaras-center", "antakya-center"]) if a.maxar is not None else None
        ties = run_tiepoints(a.tiepoints or ["kahramanmaras-center", "antakya-center"]) if a.tiepoints is not None else None
    if a.figure:
        figure(kate, maxar, a.figure)
    for name, res in (("kate", kate), ("maxar", maxar), ("tiepoints", ties)):
        if res:
            json.dump(res, open(a.out / f"{name}.json", "w"), indent=1)
    md = markdown(kate, maxar, ties); (a.out / "summary.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(errors="replace"); print(md)


if __name__ == "__main__":
    main()
