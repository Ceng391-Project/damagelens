import json

import numpy as np
import pytest
from PIL import Image

from damagelens.label import prepare
from damagelens.negatives import (
    AREAS,
    building_flags,
    building_scores,
    equal_false_alarm,
    false_alarm_scores,
    load_negatives,
    seed_summary,
    training_negatives,
    valid_pixels,
)


def make_area(root, name, tiles):
    area = root / name; (area / "tiles").mkdir(parents=True); (area / "annotations").mkdir()
    for tid, (status, polygons) in tiles.items():
        for kind in ("pre", "post"):
            Image.fromarray(np.full((64, 64, 3), 90, np.uint8)).save(area / "tiles" / f"{tid}_{kind}.png")
        json.dump(dict(tile=tid, status=status, user="t", polygons=polygons), open(area / "annotations" / f"{tid}.json", "w"))
    json.dump(dict(name=name, gsd=0.5, tile=64, tiles=[dict(id=t) for t in tiles]), open(area / "manifest.json", "w"))


def square(cls, x, y, n):
    return dict(cls=cls, points=[[x, y], [x + n, y], [x + n, y + n], [x, y + n]])


def test_train_and_test_areas_are_disjoint():
    assert not set(AREAS["train"]) & set(AREAS["test"])
    with pytest.raises(ValueError, match="held-out"):
        training_negatives([AREAS["test"][0]])


def test_load_negatives_uses_reviewed_tiles_only(tmp_path):
    make_area(tmp_path, "a", {"a_0": ("done", []), "a_1": ("todo", []), "a_2": ("skip", []), "a_3": ("done", [square("intact", 5, 5, 20)])})
    assert [p.meta["tile"] for p in load_negatives(["a"], tmp_path)] == ["a_0", "a_3"]


def test_load_negatives_rejects_damage(tmp_path):
    make_area(tmp_path, "b", {"b_0": ("done", [square("damaged", 5, 5, 20)])})
    with pytest.raises(ValueError, match="b_0"):
        load_negatives(["b"], tmp_path)


def test_false_alarm_scores():
    pred = np.zeros((2, 100, 100), bool); valid = np.ones_like(pred)
    pred[0, 10:30, 10:30] = True   # 400 px = 100 m2: one region
    pred[0, 50:52, 50:52] = True   # 1 m2: counts as pixels, not as a region
    valid[1, :50] = False; pred[1, :50] = True   # missing pixels are left out
    s = false_alarm_scores(pred, valid, gsd=0.5)
    assert s["pixel_rate"] == pytest.approx(404 / 15000)
    assert s["km2"] == pytest.approx(15000 * 0.25 / 1e6)
    assert s["regions_per_km2"] == pytest.approx(1 / s["km2"])
    assert s["tiles_with_region"] == 0.5


def test_valid_pixels():
    pre = np.full((4, 4, 3), 9, np.uint8); post = pre.copy(); pre[0] = 0; post[:, 0] = 0
    assert valid_pixels(pre, post).sum() == 9


def test_building_flags_separates_false_alarms_from_detections():
    pred = np.zeros((64, 64), bool); pred[0:20, 0:20] = True
    ann = {"t": dict(polygons=[square("intact", 2, 2, 10), square("intact", 40, 40, 10), square("destroyed", 5, 5, 10)])}
    f = building_flags({"t": pred}, ann)
    assert f["intact"] == dict(buildings=2, flagged=0.5)
    assert f["destroyed"] == dict(buildings=1, flagged=1.0)
    assert f["damaged"] == dict(buildings=0, flagged=None)


def test_building_scores_agree_with_building_flags():
    prob = np.random.default_rng(0).random((64, 64)) ** 3
    ann = {"t": dict(polygons=[square(c, x, y, 9) for x in (2, 20, 40) for y, c in ((2, "intact"), (20, "damaged"), (40, "destroyed"))])}
    s = building_scores({"t": prob}, ann)
    for thr in (0.1, 0.3, 0.45, 0.5, 0.6):
        f = building_flags({"t": prob > thr}, ann)
        assert {c: (v > thr).mean() for c, v in s.items()} == {c: f[c]["flagged"] for c in f}


def test_equal_false_alarm_ignores_how_confident_a_model_is():
    undamaged = np.linspace(0, 0.8, 10001); scores = {"intact": np.array([0.1, 0.2]), "destroyed": np.array([0.1, 0.79, 0.9]), "damaged": np.array([])}
    a = equal_false_alarm(undamaged, scores, [0.05]); b = equal_false_alarm(undamaged / 100, {c: v / 100 for c, v in scores.items()}, [0.05])
    assert (undamaged > a["0.05"]["thr"]).mean() == pytest.approx(0.05, abs=1e-3)
    assert a["0.05"]["destroyed"] == b["0.05"]["destroyed"] == pytest.approx(2 / 3)
    assert a["0.05"]["intact"] == 0 and a["0.05"]["damaged"] is None


def test_seed_summary_groups_by_seed_suffix():
    s = seed_summary({"real_s0": dict(thr=0.8, areas=dict(a=dict(r=1.0))), "real_s1": dict(thr=0.6, areas=dict(a=dict(r=3.0))), "single": dict(thr=0.5)})
    assert list(s) == ["real"] and s["real"]["seeds"] == 2
    assert s["real"]["thr"][0] == pytest.approx(0.7) and s["real"]["areas/a/r"] == [2.0, pytest.approx(2 ** 0.5)]


def test_unregistered_tiles_stay_unregistered_when_rebuilt(tmp_path, monkeypatch):
    img = np.random.default_rng(0).integers(1, 255, (512, 512, 3), np.uint8)
    monkeypatch.setattr(prepare, "load_index", lambda: [])
    monkeypatch.setattr(prepare, "items_near", lambda *a: ({"p": np.roll(img, 7, 1)}, {"q": img}))
    monkeypatch.setattr(prepare, "mosaic", lambda items, *a: items)
    out, m = prepare.prepare_area("c", 36.9, 37.6, 256, 0.5, "p", "q", tmp_path, register=False)
    assert m["register"] is False and m["tiles"][0]["pre_shift_px"] == [0.0, 0.0]
    first = np.array(Image.open(out / "tiles" / "c_000_pre.png")); assert (first == np.roll(img, 7, 1)).all()
    for f in (out / "tiles").iterdir():
        f.unlink()
    prepare.ensure_tiles(out)
    assert (np.array(Image.open(out / "tiles" / "c_000_pre.png")) == first).all()
