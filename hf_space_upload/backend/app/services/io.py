"""Image ingestion, normalisation, tiling and GeoTIFF writing (FR-01, FR-02, NFR-06)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling

RASTER_EXT = (".tif", ".tiff")
IMAGE_EXT = (".png", ".jpg", ".jpeg")

# Sentinel-2 band order used when a 5-band file is produced by scripts/get_sentinel_pair.py
S2_BANDS = ["B02", "B03", "B04", "B08", "B11"]


def read_raster(path: str):
    """Read a GeoTIFF or plain image. Returns (array CxHxW, profile|None, bounds, crs, tags)."""
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXT:
        arr = np.asarray(Image.open(path).convert("RGB")).transpose(2, 0, 1)
        return arr, None, None, None, {}
    with rasterio.open(path) as src:
        arr = src.read()
        profile = src.profile.copy()
        bounds = tuple(src.bounds) if src.crs else None
        crs = str(src.crs) if src.crs else None
        tags = src.tags()
        desc = list(src.descriptions or [])
        if any(desc):
            tags["band_names"] = ",".join(d or "" for d in desc)
    return arr, profile, bounds, crs, tags


def bounds_wgs84(bounds, crs):
    """Convert raster bounds to (west, south, east, north) in EPSG:4326 for map display."""
    if not bounds or not crs:
        return None
    from rasterio.warp import transform_bounds
    try:
        return tuple(transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21))
    except Exception:
        return None


def band_index(tags: dict, name: str):
    names = [n.strip().upper() for n in tags.get("band_names", "").split(",") if n.strip()]
    return names.index(name) if name in names else None


def to_rgb_uint8(arr: np.ndarray, tags: dict | None = None) -> np.ndarray:
    """Map any 1/3/N-band array to an 8-bit RGB view with a 2-98 % percentile stretch.

    For Sentinel-2 files written by this project, bands B04,B03,B02 are used as R,G,B.
    uint8 input that already spans 0-255 (e.g. PNG) is returned unchanged.
    """
    tags = tags or {}
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.dtype == np.uint8 and arr.shape[0] >= 3:
        return np.ascontiguousarray(np.transpose(arr[:3], (1, 2, 0)))
    idx = [band_index(tags, b) for b in ("B04", "B03", "B02")]
    if all(i is not None for i in idx):
        x = arr[idx]
    elif arr.shape[0] == 1:
        x = np.repeat(arr, 3, axis=0)
    else:
        x = arr[:3]
    x = x.astype(np.float32)
    out = np.zeros_like(x)
    for i in range(3):
        valid = x[i][np.isfinite(x[i]) & (x[i] > 0)]
        if valid.size == 0:
            continue
        lo, hi = np.percentile(valid, [2, 98])
        if hi <= lo:
            lo, hi = float(valid.min()), float(valid.max()) + 1e-6
        out[i] = np.clip((x[i] - lo) / (hi - lo), 0, 1)
    return (np.transpose(out, (1, 2, 0)) * 255).astype(np.uint8)


def save_rgb_png(arr: np.ndarray, path: str):
    Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(path)


def save_raster_like(img: np.ndarray, profile: dict | None, path: str, dtype="uint8"):
    """Write HxWxC or HxW array as GeoTIFF, keeping CRS/transform of the source (NFR-06).

    If the output size differs from the source (super-resolution), the geotransform is
    rescaled so the georeferenced footprint stays identical.
    """
    if img.ndim == 2:
        img = img[..., None]
    h, w, c = img.shape
    out = {"driver": "GTiff", "height": h, "width": w, "count": c, "dtype": dtype, "compress": "deflate"}
    if profile and profile.get("crs") is not None:
        t = profile["transform"]
        sx, sy = profile["width"] / w, profile["height"] / h
        out.update(crs=profile["crs"], transform=t * t.scale(sx, sy))
    with rasterio.open(path, "w", **out) as dst:
        dst.write(np.transpose(img, (2, 0, 1)).astype(dtype))


def iter_tiles(h: int, w: int, tile: int = 512, overlap: int = 32):
    """Yield (y0, y1, x0, x1) windows covering an HxW image with overlap (FR-02, NFR-02)."""
    step = max(1, tile - overlap)
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    for y in ys:
        for x in xs:
            yield max(y, 0), min(y + tile, h), max(x, 0), min(x + tile, w)


def resample_bands(arr: np.ndarray, size_hw):
    """Resize a CxHxW array to the given (H, W) with bilinear resampling."""
    import cv2
    return np.stack([cv2.resize(b.astype(np.float32), (size_hw[1], size_hw[0]), interpolation=cv2.INTER_LINEAR) for b in arr])


__all__ = ["read_raster", "to_rgb_uint8", "save_rgb_png", "save_raster_like", "iter_tiles",
           "bounds_wgs84", "band_index", "Resampling", "S2_BANDS", "resample_bands"]
