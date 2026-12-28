import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from pyproj import Transformer

from .. import REPO_ROOT

DISTRICT_DIR = REPO_ROOT / "reference" / "districts"
OVERPASS = "https://overpass-api.de/api/interpreter"
SOURCE = "OpenStreetMap contributors (ODbL 1.0), https://www.openstreetmap.org/copyright"


def scene_origin(m: dict) -> tuple[float, float]:
    t = m["tiles"][0]
    return t["x0"] - t["col"] * m["gsd"], t["y0"] + t["row"] * m["gsd"]


def scene_size(m: dict) -> int:
    return int(m["side_m"] / m["gsd"])


def scene_bbox(m: dict) -> tuple[float, float, float, float]:
    x, y = scene_origin(m); s = m["side_m"]
    lon, lat = Transformer.from_crs(m["crs"], "EPSG:4326", always_xy=True).transform([x, x + s, x, x + s], [y, y, y - s, y - s])
    return min(lat), min(lon), max(lat), max(lon)


def stitch(ways: list[list[tuple]]) -> list[list[tuple]]:
    # OSM splits a boundary into ways in any order and direction; neighbours share their end nodes
    ways = [list(w) for w in ways if len(w) > 1]; rings = []
    while ways:
        ring = ways.pop(0)
        while ring[0] != ring[-1]:
            for k, w in enumerate(ways):
                if ring[-1] in (w[0], w[-1]):
                    ring += (w if w[0] == ring[-1] else w[::-1])[1:]; ways.pop(k); break
            else:
                raise ValueError("boundary ring is not closed")
        rings.append(ring)
    return rings


def inside(pt, ring) -> bool:
    x, y = pt; hit = False
    for (x0, y0), (x1, y1) in zip(ring, ring[1:], strict=False):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            hit = not hit
    return hit


def relation_geometry(rel: dict) -> dict:
    def rings(inner):
        return stitch([[(p["lon"], p["lat"]) for p in w["geometry"]] for w in rel["members"]
                       if w["type"] == "way" and (w["role"] == "inner") == inner])
    polys = [[r] for r in rings(False)]
    for hole in rings(True):
        next((p for p in polys if inside(hole[0], p[0])), polys[0]).append(hole)
    return dict(type="MultiPolygon", coordinates=[[[list(p) for p in r] for r in poly] for poly in polys])


def from_overpass(data: dict) -> dict:
    feats, skipped = [], []
    for rel in sorted(data["elements"], key=lambda e: e["id"]):
        name = rel["tags"].get("name")
        try:
            geom = relation_geometry(rel)
        except ValueError:
            geom = None
        if not name or not geom or not geom["coordinates"]:
            skipped.append(rel["id"]); continue
        feats.append(dict(type="Feature", properties=dict(osm_id=rel["id"], name=name.removesuffix(" Mahallesi")), geometry=geom))
    return dict(type="FeatureCollection", source=SOURCE, osm_timestamp=data["osm3s"]["timestamp_osm_base"], skipped_relations=skipped, features=feats)


def fetch_boundaries(m: dict, url: str = OVERPASS) -> dict:
    # admin_level 8 is the neighbourhood (mahalle) level of the Turkish boundaries in OSM
    box = ",".join(f"{v:.6f}" for v in scene_bbox(m))
    q = f'[out:json][timeout:60];relation["boundary"="administrative"]["admin_level"="8"]({box});out geom;'
    req = urllib.request.Request(url, data=urllib.parse.urlencode(dict(data=q)).encode(), headers={"User-Agent": "damagelens"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return from_overpass(json.load(r))


def load_boundaries(area: str, root: Path = DISTRICT_DIR) -> dict:
    with open(root / f"{area}.geojson", encoding="utf-8") as f:
        return json.load(f)


def to_scene(geom: dict, m: dict) -> list[list[np.ndarray]]:
    # lon/lat rings → (x, y) pixels of the scene mosaic
    x0, y0 = scene_origin(m); tf = Transformer.from_crs("EPSG:4326", m["crs"], always_xy=True)
    out = []
    for poly in geom["coordinates"]:
        rings = []
        for ring in poly:
            x, y = tf.transform(*np.asarray(ring, float).T)
            rings.append(np.stack([(np.asarray(x) - x0) / m["gsd"], (y0 - np.asarray(y)) / m["gsd"]], -1))
        out.append(rings)
    return out
