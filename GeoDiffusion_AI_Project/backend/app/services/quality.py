"""Quality assessment (FR-03): estimates blur, noise, haze, cloud cover and low resolution,
then decides which restoration branch the image should go through."""
import cv2
import numpy as np

from ..config import CONFIG


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer (1996) fast noise-variance estimator, returns sigma on a 0-255 scale."""
    g = gray.astype(np.float64)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(g, -1, k)
    h, w = g.shape
    return float(np.sqrt(np.pi / 2) / (6 * (w - 2) * (h - 2)) * np.abs(conv[1:-1, 1:-1]).sum())


def dark_channel(rgb: np.ndarray, patch: int = 15) -> np.ndarray:
    """He et al. (2009) dark channel; high values over large areas indicate haze."""
    m = (rgb.astype(np.float32) / 255.0).min(axis=2)
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)))


def high_freq_ratio(gray: np.ndarray) -> float:
    """Share of spectral energy in the top half of frequencies; low values mean upsampled/low-res."""
    f = np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float32) - gray.mean())))
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2) / (min(h, w) / 2)
    total = f.sum() + 1e-9
    return float(f[r > 0.5].sum() / total)


def cloud_mask(rgb: np.ndarray) -> np.ndarray:
    """Bright, low-saturation, spatially smooth pixels = thick cloud candidates."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 2] > 210) & (hsv[..., 1] < 40)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return m


def quality_assessment(rgb: np.ndarray) -> dict:
    q = CONFIG["quality"]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    noise = estimate_noise_sigma(gray)
    dc = dark_channel(rgb)
    haze = float(np.median(dc))
    cloud = float(cloud_mask(rgb).mean())
    hf = high_freq_ratio(gray)

    flags = {
        "noise_flag": noise > q["noise_sigma_threshold"],
        # A noisy image has a high Laplacian variance, so blur is judged only when noise is low.
        "blur_flag": blur < q["blur_laplacian_threshold"] and noise <= q["noise_sigma_threshold"],
        "haze_flag": haze > q["haze_dark_channel_threshold"],
        "cloud_flag": cloud > q["cloud_fraction_threshold"],
        "lowres_flag": hf < q["lowres_hf_threshold"] and noise <= q["noise_sigma_threshold"],
    }
    # Routing (one primary branch, in order of how much it damages analysis).
    if flags["cloud_flag"] or flags["haze_flag"]:
        branch = "dehaze"
    elif flags["noise_flag"]:
        branch = "denoise"
    elif flags["lowres_flag"]:
        branch = "super_resolution"
    elif flags["blur_flag"]:
        branch = "deblur"
    else:
        branch = "none"
    return {
        "blur_score": round(blur, 2),
        "noise_score": round(noise, 2),
        "haze_score": round(haze, 3),
        "cloud_score": round(cloud, 4),
        "hf_ratio": round(hf, 4),
        **flags,
        "branch": branch,
    }
