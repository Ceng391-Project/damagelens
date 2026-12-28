import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .. import REPO_ROOT
from ..metrics import binary_scores

REF_DIR = REPO_ROOT / "reference" / "snowcloud"
TILE = 512
GSD = 0.5
CRS = "EPSG:32637"
SOURCE = "Maxar Open Data, Kahramanmaras-turkey-earthquake-23 (CC BY-NC 4.0)"
# drawing order: a later class wins where polygons overlap, so "unsure" always ends up ignored
CLASSES = [
    dict(name="bright", color="#f4a261", key="3", label="bright, not snow (white roof, light rubble, road)"),
    dict(name="snow", color="#4cc9f0", key="1", label="snow"),
    dict(name="cloud", color="#b388ff", key="2", label="cloud / haze hiding the ground"),
    dict(name="unsure", color="#8d99ae", key="4", label="unsure (ignored)"),
]
VALUE = {c["name"]: k + 1 for k, c in enumerate(CLASSES)}
HELP = ("Done: every snow and cloud area in the post image is drawn; draw clear white roofs and light rubble as 'bright' "
        "(not every one, but the large and obvious ones); mark hard cases as 'unsure'. Thin haze counts as cloud only "
        "when the ground under it cannot be read.")


def new_manifest() -> dict:
    return dict(name="snowcloud", tile=TILE, gsd=GSD, crs=CRS, source=SOURCE, classes=CLASSES, help=HELP, tiles=[])


def load_manifest(ref_dir: Path = REF_DIR) -> dict:
    return json.load(open(ref_dir / "manifest.json"))


def cut(t: dict, index: list[dict], gsd: float = GSD, crs: str = CRS) -> tuple[np.ndarray | None, np.ndarray]:
    from ..align import register_phase
    from ..data.maxar import mosaic
    by_id = {m["id"]: m for m in index}
    side = TILE * gsd
    post = mosaic([by_id[i] for i in t["post_items"]], t["lon"], t["lat"], side, gsd, crs)
    if not t.get("pre_items"):
        return None, post
    pre = mosaic([by_id[i] for i in t["pre_items"]], t["lon"], t["lat"], side, gsd, crs)
    return register_phase(post, pre)[0], post


def ensure_tiles(ref_dir: Path = REF_DIR) -> dict:
    # tiles are not in git (Maxar licence); the manifest pins scene ids, centre and GSD so they come out identical
    m = load_manifest(ref_dir); out = ref_dir / "tiles"
    todo = [t for t in m["tiles"] if not (out / f"{t['id']}_post.png").exists()]
    if todo:
        from ..data.maxar import load_index
        index = load_index(); out.mkdir(parents=True, exist_ok=True)
        for t in todo:
            pre, post = cut(t, index, m["gsd"], m["crs"])
            Image.fromarray(post).save(out / f"{t['id']}_post.png")
            if pre is not None:
                Image.fromarray(pre).save(out / f"{t['id']}_pre.png")
    return m


def rasterize(polygons, size: int = TILE) -> np.ndarray:
    img = Image.new("L", (size, size), 0); d = ImageDraw.Draw(img)
    for poly in sorted(polygons, key=lambda p: VALUE[p["cls"]]):
        if len(poly["points"]) >= 3:
            d.polygon([tuple(pt) for pt in poly["points"]], fill=VALUE[poly["cls"]])
    return np.array(img)


def load_reference(ref_dir: Path = REF_DIR, split: str | None = None, done_only: bool = True) -> list[dict]:
    m = ensure_tiles(ref_dir); out = []
    for t in m["tiles"]:
        if split and t["split"] != split:
            continue
        f = ref_dir / "annotations" / f"{t['id']}.json"
        ann = json.load(open(f)) if f.exists() else dict(status="todo", polygons=[])
        if done_only and ann.get("status") != "done":
            continue
        pre_f = ref_dir / "tiles" / f"{t['id']}_pre.png"
        out.append(dict(t, post=np.array(Image.open(ref_dir / "tiles" / f"{t['id']}_post.png").convert("RGB")),
                        pre=np.array(Image.open(pre_f).convert("RGB")) if pre_f.exists() else None,
                        labels=rasterize(ann["polygons"], m["tile"]), status=ann.get("status")))
    return out


def score(pred: np.ndarray, labels: np.ndarray) -> dict:
    # pixel level; target = snow or cloud, "unsure" pixels are left out; bright_masked = share of the
    # drawn bright-but-not-snow pixels that the mask would hide
    target = (labels == VALUE["snow"]) | (labels == VALUE["cloud"])
    valid = labels != VALUE["unsure"]
    bright = labels == VALUE["bright"]
    s = binary_scores(pred, target, valid)
    return s | dict(tp=int((pred & target & valid).sum()), target_px=int(target[valid].sum()), masked_px=int(pred[valid].sum()), bright_px=int(bright.sum()),
                    bright_masked_px=int((pred & bright).sum()),
                    **{f"{c}_{k}": int(v) for c in ("snow", "cloud") for k, v in (("px", (labels == VALUE[c]).sum()), ("masked_px", (pred & (labels == VALUE[c])).sum()))})


def pooled(rows: list[dict]) -> dict:
    tp = sum(r["tp"] for r in rows); masked = sum(r["masked_px"] for r in rows)
    target = sum(r["target_px"] for r in rows)
    p = tp / max(masked, 1); r = tp / max(target, 1)
    bpx = sum(r["bright_px"] for r in rows)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9), target_px=target, masked_px=masked, bright_px=bpx,
                bright_masked=sum(r["bright_masked_px"] for r in rows) / max(bpx, 1), tiles=len(rows))
