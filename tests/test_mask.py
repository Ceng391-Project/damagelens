import json
import threading
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer

import numpy as np
from PIL import Image

import damagelens.summarize as summarize
from damagelens.label.server import Handler
from damagelens.mask import MaskParams, snow_cloud_mask, unusable
from damagelens.mask.reference import CLASSES, VALUE, new_manifest, pooled, rasterize, score
from damagelens.summarize import damage_map, grid_summary


def ground(size=256, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(90, 25, (size, size, 3)).clip(0, 255).astype(np.uint8)


def test_mask_keeps_snow_field_and_drops_roof_rubble_and_colour():
    img = ground()
    img[20:120, 20:120] = 235                                              # snow field: bright, grey, smooth, large
    img[150:162, 150:162] = 240                                            # single white roof: too small
    rng = np.random.default_rng(1)
    img[150:230, 20:100] = rng.integers(150, 256, (80, 80, 1)).repeat(3, -1)  # light rubble: bright but textured
    img[20:120, 150:250] = [250, 200, 120]                                 # bright but coloured
    m = snow_cloud_mask(img, MaskParams(grow=0))
    assert m[30:110, 30:110].all()
    assert not m[150:162, 150:162].any()
    assert m[160:220, 30:90].mean() < 0.05
    assert not m[30:110, 160:240].any()


def test_unusable_adds_missing_pixels_and_optional_pre_mask():
    post = ground(); pre = ground(seed=2)
    post[:10] = 0
    pre[100:200, 100:200] = 235
    assert unusable(pre, post)[:10].all()
    assert not unusable(pre, post)[120:180, 120:180].any()
    assert unusable(pre, post, use_pre=True)[120:180, 120:180].all()


def test_grid_summary_ignores_masked_pixels():
    dmg = np.zeros((96, 96), bool); dmg[:48, :24] = True
    valid = np.ones_like(dmg); valid[:48, 24:48] = False; valid[48:, 48:] = False
    g = grid_summary(dmg, 48, valid)
    assert np.isclose(g[0, 0], 1.0)           # half the cell is masked, all valid pixels are damaged
    assert np.isnan(g[1, 1])                  # nothing valid: unknown, not zero
    assert g[1, 0] == 0 and np.allclose(grid_summary(dmg, 48), [[0.5, 0], [0, 0]])


def test_damage_map_returns_nan_where_masked(monkeypatch):
    monkeypatch.setattr(summarize, "predict", lambda model, a, b: np.full(b.shape[:2], 0.9, np.float32))
    post = ground(); post[:128, :128] = 235; post[200:, 200:] = 0
    prob, _ = damage_map(None, ground(seed=3), post, tile=128, register=False, mask=MaskParams(grow=0))
    assert np.isnan(prob[10:100, 10:100]).all() and np.isnan(prob[220:, 220:]).all()
    assert (prob[140:190, 140:190] == np.float32(0.9)).all()
    plain, _ = damage_map(None, ground(seed=3), post, tile=128, register=False)
    assert not np.isnan(plain).any()


def test_eval_mask_applies_to_single_and_multi_seed_runs(monkeypatch, tmp_path, capsys):
    import damagelens.evaluate as evaluate
    from damagelens.data.pairs import Pair
    post = ground(); post[:128, :128] = 235
    gt = np.zeros((256, 256), np.uint8); gt[200:220, 200:220] = 1
    pred = gt.astype(np.float32); pred[40:80, 40:80] = 1  # false damage inside the snow field
    monkeypatch.setattr(evaluate, "load_model", lambda path: (None, {}))
    monkeypatch.setattr(evaluate, "load_kate", lambda split: [Pair(ground(seed=2), post, gt, {})])
    monkeypatch.setattr(evaluate, "predict", lambda model, pre, post: pred[None])
    params = tmp_path / "c.json"; json.dump(dict(chosen=MaskParams().to_dict()), open(params, "w"))
    argv = ["--model", "a.pt", "--models", "a.pt", "b.pt"]
    evaluate.main(argv); plain = json.loads(capsys.readouterr().out)
    evaluate.main(argv + ["--snow-mask", str(params)]); masked = json.loads(capsys.readouterr().out)
    assert plain["model"]["0"]["precision"] < 0.5 and masked["model"]["0"]["precision"] == 1
    assert masked["multiseed"]["summary"]["0"]["precision"]["mean"] == 1 and masked["multiseed"]["summary"]["0"]["masked_frac"]["mean"] > 0


def test_reference_scores_ignore_unsure_and_count_bright():
    polys = [dict(cls="snow", points=[[0, 0], [32, 0], [32, 32], [0, 32]]),
             dict(cls="bright", points=[[40, 40], [60, 40], [60, 60], [40, 60]]),
             dict(cls="unsure", points=[[0, 0], [8, 0], [8, 8], [0, 8]])]
    lab = rasterize(polys, 64)
    assert lab[4, 4] == VALUE["unsure"] and lab[20, 20] == VALUE["snow"] and lab[50, 50] == VALUE["bright"]
    pred = np.zeros((64, 64), bool); pred[:32, :32] = True; pred[40:50, 40:60] = True
    s = score(pred, lab)
    assert s["target_px"] == 33 * 33 - 9 * 9 and s["tp"] == 32 * 32 - 9 * 9
    assert s["bright_masked_px"] == 10 * 20
    assert s["snow_px"] == s["target_px"] and s["snow_masked_px"] == s["tp"] and s["cloud_px"] == 0
    p = pooled([s, s])
    assert np.isclose(p["precision"], s["precision"]) and np.isclose(p["bright_masked"], 200 / s["bright_px"])


def test_labeler_accepts_the_manifest_classes(tmp_path):
    area = tmp_path / "snowcloud"; (area / "tiles").mkdir(parents=True)
    Image.fromarray(np.zeros((32, 32, 3), np.uint8)).save(area / "tiles" / "a_post.png")
    m = new_manifest() | dict(tile=32, tiles=[dict(id="a")])
    json.dump(m, open(area / "manifest.json", "w"))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, area=area))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        sq = [[1, 1], [9, 1], [9, 9]]
        body = json.dumps(dict(status="done", user="x", polygons=[dict(cls="snow", points=sq), dict(cls="damaged", points=sq)])).encode()
        urllib.request.urlopen(urllib.request.Request(f"{base}/api/ann/a", data=body, method="POST"))
        saved = json.load(urllib.request.urlopen(f"{base}/api/ann/a"))
        assert [p["cls"] for p in saved["polygons"]] == ["snow"]
        assert [c["name"] for c in json.load(urllib.request.urlopen(f"{base}/api/manifest"))["classes"]] == [c["name"] for c in CLASSES]
    finally:
        httpd.shutdown()


def test_calibration_sweep_matches_the_mask():
    from damagelens.mask import features, mask_from_features
    from damagelens.mask.calibrate import sweep
    img = ground(128); img[10:70, 10:70] = 230; img[90:100, 90:100] = 240; img[80:120, 10:50] = 200
    grid = dict(bright=(180, 210), grey=(30,), smooth=(0.04,), min_area=(1, 50, 400), grow=(0, 3))
    f = features(img); n = 0
    for p, m in sweep(*f, grid):
        assert (m == mask_from_features(*f, p)).all(), p; n += 1
    assert n == 12


def test_defaults_are_the_committed_calibration():
    from damagelens import REPO_ROOT
    chosen = json.load(open(REPO_ROOT / "docs" / "snow-cloud-mask" / "calibration.json"))["chosen"]
    assert MaskParams().to_dict() == chosen
