import itertools
import json
from datetime import datetime, UTC
from pathlib import Path

import numpy as np
from scipy import ndimage

from .. import DATA_DIR
from ..metrics import binary_scores
from . import MaskParams, features, missing_mask, unusable
from .reference import VALUE, load_reference, pooled, score

PROTOTYPE = MaskParams(bright=190, grey=30, smooth=0.04, min_area=400, grow=3)  # hand-set before the reference set existed
GRID = dict(bright=(150, 170, 190, 210), grey=(20, 30, 45), smooth=(0.02, 0.04, 0.08), min_area=(100, 400, 1600), grow=(0, 3, 6))
# reaches past every edge of GRID that the calibration picked; only used on the tune side (grid_check)
WIDE_GRID = dict(bright=(90, 110, 130, 150, 170), grey=(10, 15, 20, 30), smooth=(0.04, 0.08, 0.16), min_area=(400, 1600, 6400), grow=(0, 3))


def old_rule(rgb: np.ndarray) -> np.ndarray:
    # damagelens.data.maxar.snow_cloud_fraction, per pixel
    return (rgb.min(-1) > 190) & (rgb.max(-1) - rgb.min(-1) < 30)


def sweep(lo, spread, std, grid=GRID):
    # same masks as mask_from_features for every grid point, sharing the closing, labelling and distance transform
    for b, g, s in itertools.product(grid["bright"], grid["grey"], grid["smooth"]):
        m0 = ndimage.binary_closing((lo > b) & (spread < g) & (std < s), iterations=2, border_value=1)
        lab, n = ndimage.label(m0); sizes = np.bincount(lab.ravel(), minlength=n + 1)
        for a in grid["min_area"]:
            m = m0
            if a > 1 and n:
                keep = sizes >= a; keep[0] = False; m = keep[lab]
            dist = ndimage.distance_transform_cdt(~m, metric="taxicab") if m.any() else None
            for k in grid["grow"]:
                yield MaskParams(b, g, s, a, k), m if not k or dist is None else dist <= k


def kate_damage_masked(kate, p: MaskParams) -> dict:
    hidden = dmg = masked = 0
    for pair in kate:
        m = unusable(pair.pre, pair.post, p); d = pair.mask > 0
        hidden += int((m & d).sum()); dmg += int(d.sum()); masked += int(m.sum())
    return dict(damage_masked=hidden / max(dmg, 1), masked=masked / (len(kate) * kate[0].mask.size))


def reference_scores(tiles, predict) -> dict:
    rows = {t["id"]: score(predict(t), t["labels"]) for t in tiles}
    by_kind = {k: pooled([rows[t["id"]] for t in tiles if t["kind"] == k]) for k in sorted({t["kind"] for t in tiles})}
    return dict(pooled=pooled(list(rows.values())), by_kind=by_kind, per_tile=rows)


def run_trials(tune, kate, grid=GRID) -> list[dict]:
    acc = {}
    for pair in kate:
        miss = missing_mask(pair.post) | missing_mask(pair.pre); d = pair.mask > 0
        for p, m in sweep(*features(pair.post), grid):
            m = m | miss; a = acc.setdefault(p, dict(hidden=0, masked=0, rows=[]))
            a["hidden"] += int((m & d).sum()); a["masked"] += int(m.sum())
    n_dmg = sum(int((pair.mask > 0).sum()) for pair in kate); n_px = len(kate) * kate[0].mask.size
    for t in tune:
        for p, m in sweep(*features(t["post"]), grid):
            acc[p]["rows"].append(score(m | missing_mask(t["post"]), t["labels"]))
    return [dict(params=p.to_dict(), tune=pooled(a["rows"]), kate_val=dict(damage_masked=a["hidden"] / max(n_dmg, 1), masked=a["masked"] / n_px))
            for p, a in acc.items()]


def pick(trials, max_damage_masked):
    ok = [t for t in trials if t["kate_val"]["damage_masked"] <= max_damage_masked]
    if not ok:
        raise SystemExit(f"no parameter set hides at most {max_damage_masked:.1%} of the KATE-CD validation damage pixels")
    return max(ok, key=lambda t: (round(t["tune"]["f1"], 4), -t["tune"]["bright_masked"])), ok


def grid_check(params_path: Path, max_damage_masked: float = 0.01, out: Path | None = None) -> dict:
    # how much tune F1 a wider grid would add; never looks at the holdout tiles and does not change the parameters
    from ..data import load_kate
    chosen = json.load(open(params_path))["chosen"]
    trials = run_trials(load_reference(split="tune"), load_kate("validation"), WIDE_GRID)
    best, ok = pick(trials, max_damage_masked)
    res = dict(created=datetime.now(UTC).isoformat(timespec="seconds"), level="pixel", split="tune", grid=WIDE_GRID, trials=len(trials), feasible=len(ok),
               best=best, chosen=next((t for t in trials if t["params"] == chosen), None))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(dict(best=best, chosen=res["chosen"]), indent=1))
    return res


def calibrate(max_damage_masked: float = 0.01, out: Path | None = None) -> dict:
    # parameters are chosen on the tune tiles and KATE-CD validation only; holdout tiles are scored once at the end
    from ..data import load_kate
    tune, holdout = load_reference(split="tune"), load_reference(split="holdout")
    if not tune or not holdout:
        raise SystemExit("the reference set needs at least one 'done' tile in each split (damagelens-mask status)")
    kate = load_kate("validation")
    trials = run_trials(tune, kate)
    best, ok = pick(trials, max_damage_masked)
    chosen = MaskParams(**best["params"])

    def ours(t, p=chosen):
        return unusable(None, t["post"], p)

    res = dict(
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        level="pixel", target="snow or cloud in the post image (reference/snowcloud), unsure pixels left out",
        constraint=dict(kate_split="validation", max_damage_masked=max_damage_masked),
        grid=GRID, trials=len(trials), feasible=len(ok),
        chosen=chosen.to_dict(),
        tune=best["tune"], tune_tiles=reference_scores(tune, ours)["per_tile"], kate_val=best["kate_val"],
        holdout=dict(chosen=reference_scores(holdout, ours),
                     prototype=reference_scores(holdout, lambda t: unusable(None, t["post"], PROTOTYPE)),
                     old_rule=reference_scores(holdout, lambda t: old_rule(t["post"]))),
        kate_val_prototype=kate_damage_masked(kate, PROTOTYPE),
        tiles=dict(tune=[t["id"] for t in tune], holdout=[t["id"] for t in holdout]),
        top=sorted(ok, key=lambda t: -t["tune"]["f1"])[:10],
    )
    if out:
        out.parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("chosen", "tune", "kate_val")} | {"holdout": res["holdout"]["chosen"]["pooled"]}, indent=1))
    return res


def raw_scene_effect(model, thr, name, p: MaskParams, gsd: float = 0.5) -> dict:
    from PIL import Image

    from ..summarize import damage_map
    raw = DATA_DIR / "maxar_tr" / "raw"
    pre = np.array(Image.open(raw / f"{name}_pre.png").convert("RGB")); post = np.array(Image.open(raw / f"{name}_post.png").convert("RGB"))
    prob, _ = damage_map(model, pre, post, mask=p)
    valid = ~np.isnan(prob); dmg = np.nan_to_num(prob, nan=-1) > thr
    unmasked_prob, _ = damage_map(model, pre, post)
    dmg0 = unmasked_prob > thr
    m2 = gsd * gsd
    return dict(scene=name, level="pixel", gsd=gsd, masked_frac=float(1 - valid.mean()),
                damage_area_m2_unmasked=float(dmg0.sum() * m2), damage_area_m2_masked=float(dmg.sum() * m2),
                damage_hidden_by_mask_frac=float((dmg0 & ~valid).sum() / max(dmg0.sum(), 1)),
                damaged_frac_unmasked=float(dmg0.mean()), damaged_frac_of_valid=float(dmg[valid].mean()) if valid.any() else None)


def effect(model_path: Path, params_path: Path, out: Path | None = None, splits=("validation",),
           scenes=("kahramanmaras-center", "antakya-center")) -> dict:
    from ..data import load_kate
    from ..models import load_model, predict
    p = MaskParams(**json.load(open(params_path))["chosen"])
    model, meta = load_model(model_path); thr = meta.get("thr", 0.5)
    res = dict(created=datetime.now(UTC).isoformat(timespec="seconds"), model=str(Path(model_path).as_posix()), thr=thr, params=p.to_dict(), kate={})
    for split in splits:
        data = load_kate(split); gt = np.stack([d.mask for d in data]) > 0
        pred = predict(model, np.stack([d.pre for d in data]), np.stack([d.post for d in data])) > thr
        valid = ~np.stack([unusable(d.pre, d.post, p) for d in data])
        res["kate"][split] = dict(
            dataset="KATE-CD", level="pixel", tiles=len(data),
            unmasked=binary_scores(pred, gt), masked=binary_scores(pred, gt, valid),
            masked_frac=float(1 - valid.mean()), damage_masked_frac=float((gt & ~valid).sum() / max(gt.sum(), 1)),
            predicted_damage_masked_frac=float((pred & ~valid).sum() / max(pred.sum(), 1)))
    res["raw_maxar"] = [raw_scene_effect(model, thr, s, p) for s in scenes if (DATA_DIR / "maxar_tr" / "raw" / f"{s}_post.png").exists()]
    if out:
        out.parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    return res


def figure(params_path: Path, out: Path) -> None:
    # reference (outline colours of the labeling UI) next to the mask's hits, misses and false alarms on every tile
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = MaskParams(**json.load(open(params_path))["chosen"]); tiles = load_reference()
    fig, ax = plt.subplots(2, len(tiles), figsize=(2.3 * len(tiles), 5.2), squeeze=False)
    for i, t in enumerate(tiles):
        lab = t["labels"]; m = unusable(None, t["post"], p); target = (lab == VALUE["snow"]) | (lab == VALUE["cloud"]); sure = lab != VALUE["unsure"]
        view = t["post"].astype(np.float32)
        for sel, colour in ((m & target, (60, 200, 90)), (~m & target, (240, 70, 60)), (m & ~target & sure, (250, 190, 40)), (~sure, (120, 130, 150))):
            view[sel] = 0.5 * view[sel] + 0.5 * np.array(colour, np.float32)
        ax[0, i].imshow(t["post"]); ax[1, i].imshow(view.astype(np.uint8))
        ax[0, i].set_title(f"{t['id']}\n({t['split']})", fontsize=8)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("post image", fontsize=9); ax[1, 0].set_ylabel("mask vs reference", fontsize=9)
    fig.text(0.5, 0.01, "green: masked snow/cloud   red: missed snow/cloud   yellow: masked but usable   grey: unsure, not scored"
             "   |   imagery: Maxar Open Data, CC BY-NC 4.0", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110); plt.close(fig)
