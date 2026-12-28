from pathlib import Path

import numpy as np
from rasterio.features import rasterize as burn

from ..label.dataset import CLASS_VALUE, rasterize, read_annotation
from .boundaries import scene_size, to_scene


MIN_COVERAGE = 0.25  # below this a district's share describes a few blocks, not the district; it is reported but not ranked


def ring_area(r: np.ndarray) -> float:
    x, y = r.T
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2


def district_index(fc: dict, m: dict) -> np.ndarray:
    # 0 = outside every district, k = fc["features"][k - 1]
    n = scene_size(m)
    shapes = [(dict(type="MultiPolygon", coordinates=[[r.tolist() for r in poly] for poly in to_scene(f["geometry"], m)]), k + 1)
              for k, f in enumerate(fc["features"])]
    return burn(shapes, out_shape=(n, n), fill=0, dtype="int32") if shapes else np.zeros((n, n), np.int32)


def label_layers(area_dir: Path, m: dict):
    # only tiles marked "done" count: a skipped or untouched tile is unknown, not undamaged
    n = scene_size(m); k = m["tile"]
    cls = np.zeros((n, n), np.uint8); done = np.zeros((n, n), bool); buildings = []
    for t in m["tiles"]:
        ann = read_annotation(area_dir, t["id"])
        if ann.get("status") != "done":
            continue
        r, c = t["row"], t["col"]
        cls[r:r + k, c:c + k] = rasterize(ann["polygons"], k); done[r:r + k, c:c + k] = True
        for p in ann["polygons"]:
            if len(p["points"]) >= 3:
                buildings.append(dict(cls=p["cls"], points=[(x + c, y + r) for x, y in p["points"]]))
    return cls, done, buildings


def share(a, b):
    return float(a) / float(b) if b else None


def district_table(fc: dict, m: dict, idx: np.ndarray, prob: np.ndarray | None = None, thr: float = 0.5, labels=None) -> list[dict]:
    # shares are damaged area / assessed area, where assessed leaves out snow, cloud, missing and unlabelled pixels
    size = len(fc["features"]) + 1; px_ha = m["gsd"] ** 2 / 1e4
    count = lambda mask: np.bincount(idx[mask], minlength=size)
    seen = np.bincount(idx.ravel(), minlength=size)
    if prob is not None:
        valid = ~np.isnan(prob); hit = valid & (np.nan_to_num(prob) > thr)
        n_valid, n_hit = count(valid), count(hit)
    if labels is not None:
        cls, done, buildings = labels
        damaged = (cls == CLASS_VALUE["damaged"]) | (cls == CLASS_VALUE["destroyed"])
        n_done, n_dam = count(done), count(done & damaged)
        per = np.zeros((size, 4), int)
        for b in buildings:
            x, y = np.clip(np.mean(b["points"], 0).astype(int), 0, idx.shape[0] - 1)
            per[idx[y, x], CLASS_VALUE[b["cls"]]] += 1
        if prob is not None:
            both_valid, both_hit = count(done & valid), count(done & hit)
    rows = []
    for k in range(size):
        if not seen[k]:
            continue
        if k:
            f = fc["features"][k - 1]
            total = sum(ring_area(p[0]) - sum(ring_area(h) for h in p[1:]) for p in to_scene(f["geometry"], m))
            row = dict(id=k, osm_id=f["properties"]["osm_id"], name=f["properties"]["name"], area_ha=total * px_ha, in_scene=min(1.0, seen[k] / total))
        else:
            total = seen[0]; row = dict(id=0, osm_id=None, name="(no neighbourhood)", area_ha=total * px_ha, in_scene=1.0)
        if prob is not None:
            row["model"] = dict(assessed_ha=float(n_valid[k] * px_ha), coverage=min(1.0, n_valid[k] / total), damaged_share=share(n_hit[k], n_valid[k]))
        if labels is not None:
            row["labels"] = dict(assessed_ha=float(n_done[k] * px_ha), coverage=min(1.0, n_done[k] / total), damaged_share=share(n_dam[k], n_done[k]),
                                 damaged=int(per[k, 1]), destroyed=int(per[k, 2]), intact=int(per[k, 3]))
            if prob is not None:
                row["labels"]["model_share_here"] = share(both_hit[k], both_valid[k])
        for s in ({"model", "labels"} & row.keys()):
            row[s]["ranked"] = bool(k and row[s]["coverage"] >= MIN_COVERAGE)
        rows.append(row)
    return rows


def scene_total(idx: np.ndarray, m: dict, prob=None, thr: float = 0.5, labels=None) -> dict:
    row = district_table(dict(features=[]), m, np.zeros_like(idx), prob, thr, labels)[0]
    return {k: row[k] for k in ("area_ha", "model", "labels") if k in row}
