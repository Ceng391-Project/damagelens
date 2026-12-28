import numpy as np
import torch

from damagelens.align import apply_shift, estimate_shift, register_orb, register_phase
from damagelens.augment import colour_jitter, misregister, photometric, random_shadow
from damagelens.baselines import BASELINES, dnbr
from damagelens.data import tiles
from damagelens.metrics import binary_scores, building_confusion, xview2_scores
from damagelens.models import build_unet, normalize, predict
from damagelens.summarize import grid_summary


def scene(seed=0, size=256):
    rng = np.random.default_rng(seed)
    img = rng.normal(110, 18, (size, size, 3)).clip(0, 255).astype(np.uint8)
    for _ in range(40):
        y, x = rng.integers(0, size - 30, 2); h, w = rng.integers(8, 30, 2)
        img[y:y + h, x:x + w] = rng.integers(40, 255, 3)
    return img


def test_phase_correlation_recovers_shift():
    a = scene()
    b = apply_shift(a, np.array([6.0, -4.0]))
    assert np.allclose(estimate_shift(a, b), [-6, 4], atol=0.5)
    aligned, sh, ok = register_phase(a, b)
    assert ok and np.abs(aligned.astype(int) - a.astype(int))[20:-20, 20:-20].mean() < 5


def test_orb_registration_recovers_shift():
    a = scene(1)
    b = apply_shift(a, np.array([5.0, 3.0]))
    aligned, model, n, ok = register_orb(a, b)
    assert ok and n >= 12
    assert np.allclose(model.translation, [-3, -5], atol=1.0)


def test_baselines_flag_the_changed_block():
    a = scene(2); b = a.copy(); b[100:160, 100:160] = [250, 250, 250]
    gt = np.zeros(a.shape[:2], bool); gt[100:160, 100:160] = True
    for name, fn in BASELINES.items():
        s = fn(a, b)
        assert s.shape == gt.shape
        assert s[gt].mean() > s[~gt].mean(), name


def test_dnbr_sign():
    assert dnbr(np.array(0.4), np.array(0.1), np.array(0.1), np.array(0.3)) > 0.66


def test_tiles_cover_image():
    cover = np.zeros((1000, 700), int)
    for y, x in tiles(1000, 700, 512):
        cover[y:y + 512, x:x + 512] += 1
    assert cover.min() >= 1


def test_metrics():
    assert binary_scores([1, 1, 0, 0], [1, 0, 1, 0])["f1"] == 0.5
    gt = np.zeros((20, 20), np.uint8); gt[2:6, 2:6] = 4; gt[10:14, 10:14] = 1
    cm = building_confusion(gt, gt)
    assert cm[4, 4] == 1 and cm[1, 1] == 1
    pix = np.bincount(gt.ravel() * 5 + gt.ravel(), minlength=25).reshape(5, 5)
    assert xview2_scores(pix)["loc_f1"] == 1.0


def test_grid_summary():
    m = np.zeros((96, 96), bool); m[:48, :48] = True
    assert np.allclose(grid_summary(m, 48), [[1, 0], [0, 0]])


def test_model_forward_and_misregister():
    model = build_unet(1, pretrained=False).eval()
    p = predict(model, scene(3, 64), scene(4, 64))
    assert p.shape == (64, 64) and 0 <= p.min() <= p.max() <= 1
    x = torch.rand(2, 6, 32, 32)
    y = misregister(x, 4)
    assert torch.equal(y[:, 3:], x[:, 3:]) and not torch.equal(y[:, :3], x[:, :3])


def test_align_compare_recovers_synthetic_misregistration():
    from damagelens.align.compare import displacement_error, estimate, gradient_ncc, misalign
    a = scene(3)
    moved, truth = misalign(a, 8.0, 0.0, np.random.default_rng(0))
    assert gradient_ncc(a, moved) < gradient_ncc(a, a)
    for method in ("phase", "phase_hann", "orb"):
        model, _ = estimate(method, a, moved)
        assert model is not None and displacement_error(model, truth, a.shape) < 1.0
    # a rotation cannot be modelled by phase correlation, but ORB's affine model handles it
    moved, truth = misalign(a, 4.0, 3.0, np.random.default_rng(1))
    orb, _ = estimate("orb", a, moved)
    assert orb is not None and displacement_error(orb, truth, a.shape) < 1.0


def test_tiepoint_residual():
    from skimage.transform import AffineTransform
    from damagelens.align.tiepoints import residual
    pre = np.array([[10.0, 20.0], [100.0, 50.0], [300.0, 400.0]])
    post = pre + [5.0, -3.0]
    assert np.allclose(residual(None, pre, post), np.hypot(5, 3))
    assert np.allclose(residual(AffineTransform(translation=(5, -3)), pre, post), 0)


def test_aggregate_scores_multiseed():
    from damagelens.evaluate import aggregate_scores
    runs = [
        {"f1": 0.50, "iou": 0.30},
        {"f1": 0.60, "iou": 0.40},
        {"f1": 0.70, "iou": 0.50},
    ]
    s = aggregate_scores(runs)
    assert np.isclose(s["f1"]["mean"], 0.60)
    assert np.isclose(s["f1"]["std"], 0.10)
    assert s["f1"]["min"] == 0.50 and s["f1"]["max"] == 0.70 and s["f1"]["n"] == 3
    assert aggregate_scores(runs[:1])["f1"]["std"] == 0.0
    assert aggregate_scores([]) == {}


def test_colour_jitter_and_shadow():
    torch.manual_seed(0)
    x = torch.rand(4, 6, 32, 32)
    c = colour_jitter(x, p=1.0)
    s = random_shadow(x, p=1.0)
    assert c.shape == x.shape and s.shape == x.shape
    assert torch.isfinite(c).all() and torch.isfinite(s).all()
    assert 0.0 <= c.min() and c.max() <= 1.0
    assert 0.0 <= s.min() and s.max() <= 1.0
    assert (s <= x).all()  # shadow only darkens raw [0, 1] pixels
    assert not torch.equal(c, x) and not torch.equal(s, x)
    # p=0 must leave input unchanged
    assert torch.equal(colour_jitter(x, p=0.0), x)
    assert torch.equal(random_shadow(x, p=0.0), x)


def test_photometric_matches_training_layout():
    x = torch.randint(0, 256, (2, 32, 32, 6), dtype=torch.uint8)
    out = photometric(x, colour=True, shadow=True)
    assert out.shape == (2, 6, 32, 32) and out.dtype == torch.float32
    assert 0.0 <= out.min() and out.max() <= 255.0
    assert normalize(out).shape == (2, 6, 32, 32)


def test_siamese_shapes_and_roundtrip(tmp_path):
    from damagelens.models import build_model, load_model, save_model
    x = np.random.default_rng(0).integers(0, 255, (2, 64, 64, 3), dtype=np.uint8)
    for fusion in ("concat", "diff"):
        m = build_model("siamese", 1, pretrained=False, fusion=fusion).eval()
        p = predict(m, x, x[::-1])
        assert p.shape == (2, 64, 64) and np.isfinite(p).all()
        save_model(m, tmp_path / fusion / "model.pt", arch="siamese", fusion=fusion, classes=1, encoder="resnet18")
        m2, meta = load_model(tmp_path / fusion / "model.pt", dev="cpu")
        assert meta["arch"] == "siamese" and np.allclose(predict(m2, x, x[::-1]), predict(m.cpu(), x, x[::-1]), atol=1e-5)


def test_siamese_diff_is_symmetric_and_shares_weights():
    from damagelens.models import SiameseUnet
    m = SiameseUnet(pretrained=False, fusion="diff").eval()
    a, b = (torch.randn(1, 3, 64, 64) for _ in range(2))
    assert torch.allclose(m(torch.cat([a, b], 1)), m(torch.cat([b, a], 1)), atol=1e-5)
    assert next(m.encoder.parameters()).shape[1] == 3  # one 3-channel encoder used for both dates
