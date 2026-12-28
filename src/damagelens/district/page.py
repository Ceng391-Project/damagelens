import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from .boundaries import to_scene

TEMPLATE = Path(__file__).parent / "static" / "map.html"


def data_uri(img: Image.Image, fmt: str, **kw) -> str:
    buf = io.BytesIO(); img.save(buf, fmt, **kw)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def photo(rgb: np.ndarray, px: int) -> str:
    return data_uri(Image.fromarray(rgb).resize((px, px), Image.LANCZOS), "JPEG", quality=82)


def anchors(idx: np.ndarray, step: int = 8) -> dict[int, list[int]]:
    # name position: the visible point farthest from the district's border and the scene edge
    small = np.pad(idx[::step, ::step], 1); out = {}
    for k in np.unique(small):
        if k:
            d = distance_transform_edt(small == k); y, x = np.unravel_index(d.argmax(), d.shape)
            out[int(k)] = [int(x - 1) * step, int(y - 1) * step, round(float(d.max()) * step)]
    return out


def build_page(m: dict, summary: dict, fc: dict, idx: np.ndarray, pre: np.ndarray, post: np.ndarray,
               prob: np.ndarray | None = None, thr: float = 0.5, labels=None, px: int = 2048) -> str:
    n = idx.shape[0]; pos = anchors(idx)
    shapes = {r["id"]: dict(d="".join("M" + "L".join(f"{x:.0f},{y:.0f}" for x, y in ring) + "Z"
                                      for poly in to_scene(fc["features"][r["id"] - 1]["geometry"], m) for ring in poly),
                            at=pos.get(r["id"])) for r in summary["districts"] if r["id"]}
    data = dict(size=n, summary=summary, shapes=shapes, pre=photo(pre, px), post=photo(post, px))
    if prob is not None:
        hit = np.nan_to_num(prob) > thr; rgba = np.zeros((n, n, 4), np.uint8); rgba[hit] = (230, 57, 70, 255)
        rgba[np.isnan(prob)] = (150, 160, 168, 150)
        data["model_px"] = data_uri(Image.fromarray(rgba), "PNG")
    if labels is not None:
        _, done, buildings = labels; k = m["tile"]
        data["done_tiles"] = [[t["col"], t["row"], k] for t in m["tiles"] if done[t["row"], t["col"]]]
        data["buildings"] = [dict(c=b["cls"], p=" ".join(f"{x:.0f},{y:.0f}" for x, y in b["points"])) for b in buildings]
    # "</" would end the script element early
    return TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
