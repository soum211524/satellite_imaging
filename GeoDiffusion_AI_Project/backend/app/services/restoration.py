"""Restoration module (FR-04..FR-07).

Two restorers share one interface so the experiment can compare them on equal terms:

* ClassicalRestorer - degradation-aware OpenCV baseline (non-local means, unsharp masking,
  dark-channel-prior dehazing, bicubic upsampling). Deterministic and fast.
* DiffusionRestorer - pretrained latent-diffusion 4x super-resolution model
  (CompVis/ldm-super-resolution-4x-openimages). Every branch is expressed as
  "project to a quarter-resolution image where the degradation is weak, then let the
  diffusion prior regenerate the detail at full resolution":
      denoise          -> light NLM, 4x area downsample (averages noise), diffusion 4x
      deblur           -> 4x area downsample (blur becomes sub-pixel), diffusion 4x
      dehaze / cloud   -> dark-channel-prior dehaze, then the same diffusion refinement
      super_resolution -> 4x area downsample recovers the low-res grid, diffusion 4x
  A per-channel colour transfer in LAB space keeps the output radiometrically close to
  the input, which limits colour drift (a known diffusion artefact).
"""
from __future__ import annotations

import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from ..config import CONFIG, resolve_model


# ----------------------------------------------------------------------------- classical
def _guided_filter(I, p, r=40, eps=1e-3):
    mean = lambda x: cv2.boxFilter(x, cv2.CV_32F, (r, r))
    mI, mp = mean(I), mean(p)
    a = (mean(I * p) - mI * mp) / (mean(I * I) - mI * mI + eps)
    b = mp - a * mI
    return mean(a) * I + mean(b)


def dehaze_dcp(rgb: np.ndarray, omega=0.90, t0=0.15, patch=15) -> np.ndarray:
    """Single-image dehazing with the dark channel prior (He, Sun & Tang, 2009)."""
    I = rgb.astype(np.float32) / 255.0
    dc = cv2.erode(I.min(axis=2), cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)))
    n = max(1, int(dc.size * 0.001))
    idx = np.argsort(dc.ravel())[-n:]
    A = I.reshape(-1, 3)[idx].mean(axis=0)
    norm = I / np.maximum(A, 1e-3)
    t = 1 - omega * cv2.erode(norm.min(axis=2), cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)))
    t = _guided_filter(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0, t.astype(np.float32))
    t = np.clip(t, t0, 1)[..., None]
    J = (I - A) / t + A
    return np.clip(J * 255, 0, 255).astype(np.uint8)


def unsharp(rgb, sigma=1.5, amount=1.2):
    blur = cv2.GaussianBlur(rgb, (0, 0), sigma)
    return cv2.addWeighted(rgb, 1 + amount, blur, -amount, 0)


def nlm(rgb, sigma_est: float):
    h = float(np.clip(0.8 * sigma_est, 3, 30))
    return cv2.fastNlMeansDenoisingColored(rgb, None, h, h, 7, 21)


class ClassicalRestorer:
    name = "classical-opencv"

    def restore(self, rgb: np.ndarray, branch: str, quality: dict | None = None) -> np.ndarray:
        quality = quality or {}
        if branch == "denoise":
            return nlm(rgb, quality.get("noise_score", 20.0))
        if branch == "deblur":
            return unsharp(rgb, sigma=2.0, amount=1.5)
        if branch == "dehaze":
            return dehaze_dcp(rgb)
        if branch == "super_resolution":
            h, w = rgb.shape[:2]
            small = cv2.resize(rgb, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
            return unsharp(up, 1.0, 0.6)
        return rgb.copy()


# ------------------------------------------------------------------------------ diffusion
def color_transfer(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Reinhard colour transfer: match LAB mean/std of src to ref."""
    s = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    r = cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    for c in range(3):
        sm, ss = s[..., c].mean(), s[..., c].std() + 1e-6
        rm, rs = r[..., c].mean(), r[..., c].std() + 1e-6
        s[..., c] = (s[..., c] - sm) * (rs / ss) + rm
    return cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


@lru_cache(maxsize=1)
def _load_ldm(model_id: str):
    import torch
    from diffusers import LDMSuperResolutionPipeline
    pipe = LDMSuperResolutionPipeline.from_pretrained(resolve_model(model_id))
    pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
    pipe.set_progress_bar_config(disable=True)
    return pipe


class DiffusionRestorer:
    name = "ldm-sr4x-diffusion"

    def __init__(self, model_id=None, steps=None, seed=None, eta=None, low_tile=128, overlap=16):
        cfg = CONFIG["diffusion"]
        self.model_id = model_id or cfg["model_id"]
        self.steps = int(steps or cfg["steps"])
        self.seed = int(seed if seed is not None else cfg["seed"])
        self.eta = float(eta if eta is not None else cfg["eta"])
        self.low_tile = low_tile
        self.overlap = overlap
        self.last_seconds = 0.0

    # The pipeline call is isolated so tests can replace it.
    def _sr4(self, low_rgb: np.ndarray) -> np.ndarray:
        import torch
        pipe = _load_ldm(self.model_id)
        g = torch.Generator(device=pipe.device).manual_seed(self.seed)
        out = pipe(image=Image.fromarray(low_rgb), num_inference_steps=self.steps, eta=self.eta, generator=g).images[0]
        return np.asarray(out.convert("RGB"), dtype=np.uint8)

    def upscale4(self, low: np.ndarray) -> np.ndarray:
        """Tile-wise 4x diffusion SR with feathered blending (handles any image size)."""
        h, w = low.shape[:2]
        T, ov = self.low_tile, self.overlap
        if h <= T and w <= T:
            ph, pw = (-h) % 8, (-w) % 8
            padded = cv2.copyMakeBorder(low, 0, ph, 0, pw, cv2.BORDER_REFLECT)
            return self._sr4(padded)[: h * 4, : w * 4]
        acc = np.zeros((h * 4, w * 4, 3), np.float32)
        wsum = np.zeros((h * 4, w * 4, 1), np.float32)
        step = T - ov
        ys = list(range(0, max(h - T, 0) + 1, step))
        xs = list(range(0, max(w - T, 0) + 1, step))
        if ys[-1] + T < h:
            ys.append(h - T)
        if xs[-1] + T < w:
            xs.append(w - T)
        ramp = np.minimum(np.arange(T * 4) + 1, np.arange(T * 4)[::-1] + 1).astype(np.float32)
        wt = np.minimum(np.minimum.outer(ramp, ramp), ov * 4)[..., None]
        for y in ys:
            for x in xs:
                tile = low[y:y + T, x:x + T]
                sr = self._sr4(tile).astype(np.float32)
                acc[y * 4:(y + T) * 4, x * 4:(x + T) * 4] += sr * wt
                wsum[y * 4:(y + T) * 4, x * 4:(x + T) * 4] += wt
        return np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).astype(np.uint8)

    def restore(self, rgb: np.ndarray, branch: str, quality: dict | None = None) -> np.ndarray:
        quality = quality or {}
        t0 = time.time()
        h, w = rgb.shape[:2]
        if branch == "none":
            return rgb.copy()
        x = rgb
        if branch == "dehaze":
            x = dehaze_dcp(x)
        elif branch == "denoise":
            x = nlm(x, 0.5 * quality.get("noise_score", 20.0))
        lh, lw = max(8, h // 4), max(8, w // 4)
        low = cv2.resize(x, (lw, lh), interpolation=cv2.INTER_AREA)
        out = self.upscale4(low)
        if out.shape[:2] != (h, w):
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        out = color_transfer(out, x)
        self.last_seconds = time.time() - t0
        return out


def get_restorer(kind: str):
    if kind == "diffusion":
        if not CONFIG["diffusion"]["enabled"]:
            raise RuntimeError("Diffusion is disabled (DIFFUSION_ENABLED=false).")
        return DiffusionRestorer()
    return ClassicalRestorer()


# Backwards-compatible helper used by older code/tests.
def baseline_restore(rgb: np.ndarray) -> np.ndarray:
    return ClassicalRestorer().restore(rgb, "denoise", {"noise_score": 10.0})
