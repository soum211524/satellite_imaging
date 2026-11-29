"""Controlled synthetic degradations used by the experiment (FR-14).

Starting from a clean labelled image lets us measure exactly how much a degradation
hurts segmentation and how much of that loss each restoration method recovers.
All functions are deterministic for a given seed.
"""
import cv2
import numpy as np

DEGRADATIONS = ("noise", "blur", "haze", "lowres")


def add_noise(rgb, sigma=25.0, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(rgb.astype(np.float32) + rng.normal(0, sigma, rgb.shape), 0, 255).astype(np.uint8)


def add_blur(rgb, sigma=2.5):
    return cv2.GaussianBlur(rgb, (0, 0), sigma)


def add_haze(rgb, strength=0.55, seed=0):
    """Atmospheric scattering model I = J*t + A*(1-t) with a smooth random transmission map,
    plus a few soft cloud patches."""
    rng = np.random.default_rng(seed)
    h, w = rgb.shape[:2]
    field = cv2.resize(rng.random((6, 6)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    field = (field - field.min()) / (np.ptp(field) + 1e-6)
    t = np.clip(1.0 - strength * (0.6 + 0.4 * field), 0.15, 1.0)[..., None]
    A = np.array([0.92, 0.93, 0.95], dtype=np.float32) * 255
    out = rgb.astype(np.float32) * t + A * (1 - t)
    return np.clip(out, 0, 255).astype(np.uint8)


def add_lowres(rgb, factor=4):
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (w // factor, h // factor), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def degrade(rgb, kind, seed=0, level="default"):
    levels = {
        "noise": {"mild": 12.0, "default": 25.0, "severe": 40.0},
        "blur": {"mild": 1.5, "default": 2.5, "severe": 4.0},
        "haze": {"mild": 0.35, "default": 0.55, "severe": 0.75},
        "lowres": {"mild": 2, "default": 4, "severe": 8},
    }
    p = levels[kind][level]
    if kind == "noise":
        return add_noise(rgb, p, seed)
    if kind == "blur":
        return add_blur(rgb, p)
    if kind == "haze":
        return add_haze(rgb, p, seed)
    if kind == "lowres":
        return add_lowres(rgb, int(p))
    raise ValueError(kind)


BRANCH_FOR = {"noise": "denoise", "blur": "deblur", "haze": "dehaze", "lowres": "super_resolution"}
