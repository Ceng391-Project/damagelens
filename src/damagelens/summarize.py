import argparse
import json
from pathlib import Path

import numpy as np

from .align import register_phase
from .data import tiles
from .mask import MaskParams, unusable
from .models import load_model, predict


def damage_map(model, pre: np.ndarray, post: np.ndarray, tile: int = 512, register: bool = True, max_shift: float = 40,
               mask: MaskParams | None = None, mask_pre: bool = False):
    # with mask, snow/cloud and missing pixels come back as NaN: no prediction, not "no damage"
    h, w = post.shape[:2]
    prob = np.zeros((h, w), np.float32); shifts = []
    for y, x in tiles(h, w, tile):
        a, b = pre[y:y + tile, x:x + tile], post[y:y + tile, x:x + tile]
        if register:
            a, sh, ok = register_phase(b, a, max_shift)
            shifts.append(float(np.hypot(*sh)) if ok else float("nan"))
        prob[y:y + tile, x:x + tile] = predict(model, a, b)
        if mask is not None:
            prob[y:y + tile, x:x + tile][unusable(a, b, mask, mask_pre)] = np.nan
    return prob, shifts


def grid_summary(mask: np.ndarray, cell_px: int, valid: np.ndarray | None = None) -> np.ndarray:
    # with valid, each cell is the damaged share of its valid pixels; a cell without any valid pixel is NaN
    k0, k1 = mask.shape[0] // cell_px, mask.shape[1] // cell_px
    def cells(a):
        return a[: k0 * cell_px, : k1 * cell_px].reshape(k0, cell_px, k1, cell_px).astype(np.float64)
    if valid is None:
        return cells(mask).mean((1, 3))
    n = cells(valid).sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, cells(np.asarray(mask, bool) & valid).sum((1, 3)) / n, np.nan)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Damage grid for a pre/post scene stored as .npy (H, W, 3) uint8")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--pre", type=Path, required=True)
    ap.add_argument("--post", type=Path, required=True)
    ap.add_argument("--gsd", type=float, default=0.5, help="metres per pixel")
    ap.add_argument("--cell-m", type=float, default=48)
    ap.add_argument("--out", type=Path, default=Path("damage_grid.npy"))
    ap.add_argument("--snow-mask", type=Path, help="calibration JSON from damagelens-mask calibrate; leaves snow/cloud and missing pixels out")
    ap.add_argument("--mask-pre", action="store_true", help="also mask snow/cloud in the pre image")
    a = ap.parse_args(argv)
    if a.mask_pre and not a.snow_mask:
        ap.error("--mask-pre needs --snow-mask")
    model, meta = load_model(a.model)
    params = MaskParams(**json.load(open(a.snow_mask))["chosen"]) if a.snow_mask else None
    prob, shifts = damage_map(model, np.load(a.pre), np.load(a.post), mask=params, mask_pre=a.mask_pre)
    valid = ~np.isnan(prob); dmg = prob > meta.get("thr", 0.5)
    g = grid_summary(dmg, int(round(a.cell_m / a.gsd)), valid if params else None)
    np.save(a.out, g)
    print(json.dumps(dict(damaged_frac=float(dmg[valid].mean()) if valid.any() else None, masked_frac=float(1 - valid.mean()),
                          cells=list(g.shape), median_shift_px=float(np.nanmedian(shifts)) if shifts else None), indent=1))


if __name__ == "__main__":
    main()
