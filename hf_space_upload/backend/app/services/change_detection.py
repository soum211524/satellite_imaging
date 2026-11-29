"""Multi-date change detection (FR-10).

1. Co-registration: ECC image alignment (Evangelidis & Psarakis, 2008), Euclidean motion.
2. Three complementary change layers:
   * pixel   - normalised absolute RGB difference (generic "something changed")
   * spectral- index differencing when Sentinel-2 bands are present:
               NDVI drop -> vegetation loss / deforestation
               NDWI rise -> new water / flooding
               NDBI rise -> new built-up / urban growth
   * semantic- class transitions between two SegFormer land-cover maps (RGB-only data)
3. Cleaning with morphological opening and a minimum region size.
Change codes: 0 none, 1 vegetation loss, 2 water gain (flood), 3 urban growth.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import CONFIG

CHANGE_NAMES = {1: "vegetation_loss", 2: "water_gain_flood", 3: "urban_growth"}
CHANGE_COLORS = np.array([[0, 0, 0], [230, 120, 20], [30, 120, 255], [220, 30, 30]], np.uint8)


def coregister(ref_rgb: np.ndarray, mov_rgb: np.ndarray, extra: np.ndarray | None = None):
    """Align mov to ref. Returns (aligned_rgb, aligned_extra, warp 2x3, success)."""
    h, w = ref_rgb.shape[:2]
    if mov_rgb.shape[:2] != (h, w):
        mov_rgb = cv2.resize(mov_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        if extra is not None:
            extra = np.stack([cv2.resize(b, (w, h)) for b in extra])
    a = cv2.GaussianBlur(cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, (5, 5), 0)
    b = cv2.GaussianBlur(cv2.cvtColor(mov_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, (5, 5), 0)
    warp = np.eye(2, 3, dtype=np.float32)
    ok = True
    try:
        cv2.findTransformECC(a, b, warp, cv2.MOTION_EUCLIDEAN,
                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5)
    except cv2.error:
        ok, warp = False, np.eye(2, 3, dtype=np.float32)
    flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    aligned = cv2.warpAffine(mov_rgb, warp, (w, h), flags=flags, borderMode=cv2.BORDER_REFLECT)
    if extra is not None:
        extra = np.stack([cv2.warpAffine(bd.astype(np.float32), warp, (w, h), flags=flags, borderMode=cv2.BORDER_REFLECT) for bd in extra])
    return aligned, extra, warp, ok


def pixel_change(rgb_a, rgb_b, threshold=None):
    threshold = CONFIG["change_detection"]["pixel_threshold"] if threshold is None else threshold
    a = rgb_a.astype(np.float32) / 255.0
    b = rgb_b.astype(np.float32) / 255.0
    # remove global brightness differences between dates before differencing
    b = (b - b.mean((0, 1))) / (b.std((0, 1)) + 1e-6) * a.std((0, 1)) + a.mean((0, 1))
    diff = np.mean(np.abs(a - b), axis=2)
    mask = (diff >= threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return diff, mask


def _nd(x, y):
    return (x - y) / (x + y + 1e-6)


def spectral_indices(bands: dict) -> dict:
    """bands: dict name->float array (reflectance). Needs B03, B04, B08, B11."""
    return {
        "NDVI": _nd(bands["B08"], bands["B04"]),
        "NDWI": _nd(bands["B03"], bands["B08"]),
        "NDBI": _nd(bands["B11"], bands["B08"]),
    }


def _clean(m, min_px):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab]


def spectral_change(idx_a: dict, idx_b: dict) -> np.ndarray:
    c = CONFIG["change_detection"]
    out = np.zeros(idx_a["NDVI"].shape, np.uint8)
    veg_loss = (idx_a["NDVI"] > 0.3) & (idx_a["NDVI"] - idx_b["NDVI"] > c["ndvi_drop"])
    water = (idx_b["NDWI"] > 0.0) & (idx_b["NDWI"] - idx_a["NDWI"] > c["ndwi_rise"])
    urban = (idx_b["NDBI"] - idx_a["NDBI"] > c["ndbi_rise"]) & (idx_b["NDVI"] < 0.25) & ~water
    out[_clean(veg_loss & ~water & ~urban, c["min_region_px"])] = 1
    out[_clean(water, c["min_region_px"])] = 2
    out[_clean(urban, c["min_region_px"])] = 3
    return out


def semantic_change(seg_a: np.ndarray, seg_b: np.ndarray) -> np.ndarray:
    """Land-cover transitions (classes from segmentation.CLASSES)."""
    c = CONFIG["change_detection"]
    out = np.zeros(seg_a.shape, np.uint8)
    veg_a = np.isin(seg_a, [5, 6])
    veg_loss = veg_a & np.isin(seg_b, [0, 4])
    water = (seg_a != 3) & (seg_b == 3)
    urban = (seg_a != 1) & (seg_b == 1)
    out[_clean(veg_loss, c["min_region_px"])] = 1
    out[_clean(water, c["min_region_px"])] = 2
    out[_clean(urban, c["min_region_px"])] = 3
    return out


def summarize(change: np.ndarray, pixel_area_m2: float | None = None) -> dict:
    s = {}
    for code, name in CHANGE_NAMES.items():
        px = int((change == code).sum())
        s[name] = {"pixels": px, "fraction": round(px / change.size, 5)}
        if pixel_area_m2:
            s[name]["hectares"] = round(px * pixel_area_m2 / 1e4, 2)
    return s


def colorize_change(change: np.ndarray, base_rgb: np.ndarray | None = None) -> np.ndarray:
    col = CHANGE_COLORS[change]
    if base_rgb is None:
        return col
    out = (base_rgb.astype(np.float32) * 0.55).astype(np.uint8)
    m = change > 0
    out[m] = col[m]
    return out


# kept for backwards compatibility with the first prototype
def detect_change(rgb_a, rgb_b, threshold=0.15):
    return pixel_change(rgb_a, rgb_b, threshold)
