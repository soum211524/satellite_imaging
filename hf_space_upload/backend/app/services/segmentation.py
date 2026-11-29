"""Land-cover segmentation with SegFormer (FR-08).

Output classes follow LoveDA (Wang et al., NeurIPS 2021 Datasets track):
    0 background, 1 building, 2 road, 3 water, 4 barren, 5 forest, 6 agriculture
255 is used for "ignore" in ground truth.

Primary model: SegFormer-B0 fine-tuned on LoveDA by scripts/finetune_segformer.py.
Fallback: the ADE20K SegFormer-B0 with its 150 classes mapped by name onto the 7 above.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from ..config import CONFIG, resolve_model
from .io import iter_tiles

CLASSES = ["background", "building", "road", "water", "barren", "forest", "agriculture"]
PALETTE = np.array([
    [200, 200, 200],  # background
    [220, 40, 40],    # building
    [250, 210, 60],   # road
    [40, 110, 230],   # water
    [160, 110, 60],   # barren
    [20, 130, 50],    # forest
    [150, 220, 90],   # agriculture
], dtype=np.uint8)

_ADE_KEYWORDS = {
    1: ["building", "house", "skyscraper", "hovel", "tower", "shed", "roof", "booth", "tent"],
    2: ["road", "sidewalk", "path", "runway", "dirt track", "highway", "bridge", "parking", "crosswalk"],
    3: ["water", "sea", "river", "lake", "pool", "waterfall", "fountain"],
    4: ["earth", "sand", "rock", "mountain", "hill", "land", "dirt"],
    5: ["tree", "palm", "plant", "flora"],
    6: ["grass", "field"],
}


def ade_to_landcover(id2label: dict) -> np.ndarray:
    lut = np.zeros(len(id2label), dtype=np.uint8)
    for i, name in id2label.items():
        n = name.lower()
        for cls, words in _ADE_KEYWORDS.items():
            if any(wd in n for wd in words):
                lut[int(i)] = cls
                break
    return lut


@lru_cache(maxsize=2)
def load_segformer(model_ref: str | None = None):
    import torch
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    cfg = CONFIG["segformer"]
    ref = model_ref or resolve_model(cfg["landcover_model"])
    is_landcover = Path(ref).exists()
    if not is_landcover:
        ref = resolve_model(cfg["fallback_model"])
    model = SegformerForSemanticSegmentation.from_pretrained(ref).eval()
    processor = SegformerImageProcessor(do_resize=False, do_reduce_labels=False)
    lut = None
    if model.config.num_labels != len(CLASSES):
        lut = ade_to_landcover(model.config.id2label)
    torch.set_grad_enabled(False)
    name = Path(ref).name if Path(ref).exists() else ref
    return model, processor, lut, name


def segformer_logits(rgb: np.ndarray, model, processor):
    import torch
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    up = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return up[0].softmax(0).cpu().numpy()


def segment(rgb: np.ndarray, model_ref: str | None = None, tile: int = 512, overlap: int = 64):
    """Return (mask HxW uint8 in CLASSES ids, model name). Large images are tiled (NFR-02)."""
    model, processor, lut, name = load_segformer(model_ref)
    h, w = rgb.shape[:2]
    n = model.config.num_labels
    probs = np.zeros((n, h, w), np.float32)
    for y0, y1, x0, x1 in iter_tiles(h, w, tile, overlap):
        probs[:, y0:y1, x0:x1] += segformer_logits(np.ascontiguousarray(rgb[y0:y1, x0:x1]), model, processor)
    mask = probs.argmax(0).astype(np.uint8)
    if lut is not None:
        mask = lut[mask]
        name += " (ADE20K->land-cover mapping)"
    return mask, name


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    out = PALETTE[np.clip(mask, 0, len(PALETTE) - 1)]
    out[mask == 255] = 0
    return out


def class_fractions(mask: np.ndarray) -> dict:
    total = mask.size
    return {c: round(float((mask == i).sum()) / total, 4) for i, c in enumerate(CLASSES)}


def overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    return (rgb.astype(np.float32) * (1 - alpha) + colorize_mask(mask).astype(np.float32) * alpha).astype(np.uint8)
