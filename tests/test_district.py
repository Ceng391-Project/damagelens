import json

import numpy as np
import pytest
from pyproj import Transformer

from damagelens.district import district_index, district_table, label_layers, load_boundaries
from damagelens.district.boundaries import from_overpass, stitch
from damagelens.district.page import build_page
from damagelens.district.stats import scene_total

X0, Y0, GSD, N = 240000.0, 4010000.0, 0.5, 256
M = dict(name="x", crs="EPSG:32637", gsd=GSD, side_m=N * GSD, tile=128,
         tiles=[dict(id=f"x_{k:03d}", row=r, col=c, x0=X0 + c * GSD, y0=Y0 - r * GSD) for k, (r, c) in enumerate([(0, 0), (0, 128), (128, 0), (128, 128)])])


def box(name, x0, y0, x1, y1):
    # pixel box → lon/lat feature
    xs, ys = np.array([x0, x1, x1, x0, x0]), np.array([y0, y0, y1, y1, y0])
    lon, lat = Transformer.from_crs(M["crs"], "EPSG:4326", always_xy=True).transform(X0 + xs * GSD, Y0 - ys * GSD)
    return dict(type="Feature", properties=dict(osm_id=1, name=name), geometry=dict(type="MultiPolygon", coordinates=[[list(map(list, zip(lon, lat, strict=True)))]]))


@pytest.fixture
def fc():
    return dict(features=[box("West", -128, 0, 128, 256), box("East", 128, 0, 256, 128)])  # half of West is outside the scene


def write(area, tile, status, *polys):
    (area / "annotations").mkdir(exist_ok=True)
    (area / "annotations" / f"{tile}.json").write_text(json.dumps(dict(tile=tile, status=status, polygons=[dict(cls=c, points=p) for c, p in polys])))


def square(x, y, s):
    return [[x, y], [x + s - 1, y], [x + s - 1, y + s - 1], [x, y + s - 1]]


def test_stitch_joins_unordered_and_reversed_ways():
    a, b, c, d = (0, 0), (1, 0), (1, 1), (0, 1)
    ring, = stitch([[a, b], [d, c], [b, c], [a, d]])
    assert ring[0] == ring[-1] and set(ring) == {a, b, c, d} and len(ring) == 5
    with pytest.raises(ValueError):
        stitch([[a, b], [b, c]])


def test_from_overpass_keeps_holes_and_reports_open_relations():
    way = lambda role, pts: dict(type="way", role=role, geometry=[dict(lon=x, lat=y) for x, y in pts])
    outer, inner = [(0, 0), (9, 0), (9, 9), (0, 9), (0, 0)], [(3, 3), (4, 3), (4, 4), (3, 3)]
    fc = from_overpass(dict(osm3s=dict(timestamp_osm_base="t"), elements=[
        dict(id=2, tags=dict(name="Emek Mahallesi"), members=[way("inner", inner), way("outer", outer)]),
        dict(id=1, tags=dict(name="Open"), members=[way("outer", outer[:3])])]))
    f, = fc["features"]
    assert f["properties"]["name"] == "Emek" and len(f["geometry"]["coordinates"][0]) == 2 and fc["skipped_relations"] == [1]


def test_index_and_model_share_leave_out_masked_pixels(fc):
    idx = district_index(fc, M)
    assert (idx[:, :128] == 1).all() and (idx[:128, 128:] == 2).all() and (idx[128:, 128:] == 0).all()
    prob = np.zeros((N, N), np.float32); prob[:64, :128] = 0.9; prob[64:128, :128] = np.nan; prob[:128, 128:] = np.nan
    none, west, east = district_table(fc, M, idx, prob, 0.5)
    assert west["name"] == "West" and west["model"]["damaged_share"] == pytest.approx(64 / 192)
    assert west["in_scene"] == pytest.approx(0.5, abs=1e-3) and west["model"]["coverage"] == pytest.approx(0.375, abs=1e-3)
    assert east["model"]["damaged_share"] is None      # nothing usable: unknown, not zero
    assert none["model"]["damaged_share"] == 0


def test_only_done_tiles_count_as_labelled(fc, tmp_path):
    write(tmp_path, "x_000", "done", ("damaged", square(0, 0, 32)), ("destroyed", square(64, 64, 32)), ("intact", square(0, 64, 32)))
    write(tmp_path, "x_001", "skip", ("damaged", square(0, 0, 32)))
    labels = label_layers(tmp_path, M); idx = district_index(fc, M)
    none, west, east = district_table(fc, M, idx, np.full((N, N), 0.9, np.float32), 0.5, labels)
    lab = west["labels"]
    assert (lab["damaged"], lab["destroyed"], lab["intact"]) == (1, 1, 1)
    assert lab["damaged_share"] == pytest.approx(2 * 32 ** 2 / 128 ** 2) and lab["coverage"] == pytest.approx(0.25, abs=1e-3)
    assert lab["model_share_here"] == 1
    assert west["model"]["ranked"] and not east["labels"]["ranked"] and not none["model"]["ranked"]
    assert east["labels"]["damaged_share"] is None and east["labels"]["damaged"] == 0
    assert scene_total(idx, M, labels=labels)["labels"]["coverage"] == pytest.approx(0.25)


def test_page_is_self_contained_and_escapes_names(fc):
    fc["features"][0]["properties"]["name"] = "</script><b>"
    idx = district_index(fc, M); prob = np.zeros((N, N), np.float32); img = np.zeros((N, N, 3), np.uint8)
    summary = dict(area="x", min_coverage=0.25, districts=district_table(fc, M, idx, prob), scene=scene_total(idx, M, prob))
    html = build_page(M, summary, fc, idx, img, img, prob, px=64)
    assert html.count("</script>") == 1 and "/*DATA*/null" not in html
    assert "src=\"http" not in html and "href=\"http" not in html


@pytest.mark.parametrize("area", ["antakya-center", "kahramanmaras-center"])
def test_committed_boundaries_cover_most_of_the_scene(area):
    from damagelens import REPO_ROOT
    m = json.load(open(REPO_ROOT / "labels" / area / "manifest.json")); fc = load_boundaries(area)
    assert (district_index(fc, m) > 0).mean() > 0.7 and "ODbL" in fc["source"]


def test_a_barely_covered_district_is_not_ranked(fc):
    prob = np.full((N, N), np.nan, np.float32); prob[:20, :128] = 0.9   # 4 % of West, all of it damaged
    west = district_table(fc, M, district_index(fc, M), prob, 0.5)[1]["model"]
    assert west["damaged_share"] == 1 and not west["ranked"]
