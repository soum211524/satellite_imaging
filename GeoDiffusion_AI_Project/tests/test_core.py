"""Unit tests that run without downloading any model."""
import numpy as np

from backend.app.services.change_detection import coregister, detect_change, semantic_change, spectral_change, summarize
from backend.app.services.degrade import BRANCH_FOR, DEGRADATIONS, degrade
from backend.app.services.evaluation import binary_prf, psnr, segmentation_iou
from backend.app.services.io import iter_tiles
from backend.app.services.quality import estimate_noise_sigma, quality_assessment
from backend.app.services.restoration import ClassicalRestorer, DiffusionRestorer, color_transfer, dehaze_dcp


def scene(seed=0, size=256):
    rng = np.random.default_rng(seed)
    x = np.zeros((size, size, 3), np.uint8)
    x[:, :] = (70, 110, 60)
    for _ in range(25):
        y0, x0 = rng.integers(0, size - 20, 2)
        x[y0:y0 + 16, x0:x0 + 16] = rng.integers(120, 230, 3)
    x[size // 2 - 3:size // 2 + 3] = (150, 150, 150)
    return x


def test_noise_estimator_tracks_sigma():
    clean = scene()
    s25 = estimate_noise_sigma(degrade(clean, "noise")[..., 0])
    assert 18 < s25 < 32


def test_quality_routing():
    clean = scene()
    assert quality_assessment(degrade(clean, "noise"))["branch"] == "denoise"
    assert quality_assessment(degrade(clean, "haze"))["branch"] == "dehaze"


def test_classical_restorer_improves_psnr():
    clean = scene()
    r = ClassicalRestorer()
    for d in ("noise", "haze"):
        deg = degrade(clean, d)
        out = r.restore(deg, BRANCH_FOR[d], quality_assessment(deg))
        assert out.shape == clean.shape
        assert psnr(out, clean) > psnr(deg, clean)


def test_diffusion_restorer_tiling_with_stub():
    class Stub(DiffusionRestorer):
        def _sr4(self, low):
            return np.repeat(np.repeat(low, 4, 0), 4, 1)
    out = Stub(low_tile=32, overlap=8).restore(scene(size=200), "super_resolution")
    assert out.shape == (200, 200, 3)


def test_dehaze_and_color_transfer_shapes():
    x = degrade(scene(), "haze")
    assert dehaze_dcp(x).shape == x.shape
    assert color_transfer(x, scene()).shape == x.shape


def test_metrics():
    a = np.array([[0, 1], [1, 2]])
    assert segmentation_iou(a, a, 3)["miou"] == 1.0
    assert binary_prf(a == 1, a == 1)["f1"] == 1.0


def test_tiles_cover_image():
    cov = np.zeros((700, 900), int)
    for y0, y1, x0, x1 in iter_tiles(700, 900, 512, 32):
        cov[y0:y1, x0:x1] += 1
    assert cov.min() >= 1


def test_change_detection():
    x = scene()
    diff, mask = detect_change(x, x, 0.1)
    assert float(diff.max()) < 1e-4 and int(mask.sum()) == 0
    shifted = np.roll(x, 3, axis=1)
    _, _, warp, ok = coregister(x, shifted)
    assert ok and abs(abs(warp[0, 2]) - 3) < 1.0
    a = np.full((50, 50), 5, np.uint8)
    b = a.copy()
    b[10:30, 10:30] = 1
    s = summarize(semantic_change(a, b))
    assert s["urban_growth"]["pixels"] == 400
    ia = {"NDVI": np.full((40, 40), 0.6), "NDWI": np.full((40, 40), -0.4), "NDBI": np.full((40, 40), -0.2)}
    ib = {k: v.copy() for k, v in ia.items()}
    ib["NDVI"][:20] = 0.1
    assert (spectral_change(ia, ib) == 1).sum() == 800


def test_degradations_deterministic():
    x = scene()
    for d in DEGRADATIONS:
        assert np.array_equal(degrade(x, d, seed=1), degrade(x, d, seed=1))
