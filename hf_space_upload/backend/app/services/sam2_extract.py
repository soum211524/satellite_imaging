"""Infrastructure extraction with SAM 2 (FR-09).

SAM 2 is promptable: it needs to be told *where* to look. SegFormer's building and road
regions provide the prompts automatically:
  * buildings - one bounding-box prompt per connected building component
  * roads     - three positive point prompts per road component (boxes around long,
                diagonal roads would include too much background)
The image is encoded once and the embedding reused for every prompt.
A SAM mask is accepted only if it overlaps its prompting component (IoU >= 0.2) and is not
much larger than it, which stops SAM from "growing" into neighbouring fields.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from ..config import CONFIG, resolve_model

BUILDING, ROAD = 1, 2


@lru_cache(maxsize=1)
def load_sam2(model_id: str | None = None):
    from transformers import Sam2Model, Sam2Processor
    ref = resolve_model(model_id or CONFIG["sam2"]["model_id"])
    model = Sam2Model.from_pretrained(ref).eval()
    processor = Sam2Processor.from_pretrained(ref)
    return model, processor


def _components(binary: np.ndarray, min_px: int, max_n: int):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    comps = [(i, stats[i]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_px]
    comps.sort(key=lambda c: -c[1][cv2.CC_STAT_AREA])
    return lab, comps[:max_n]


def _road_points(comp_mask: np.ndarray, k: int = 3):
    dist = cv2.distanceTransform(comp_mask.astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(dist >= max(1.0, dist.max() * 0.5))
    if len(xs) == 0:
        ys, xs = np.nonzero(comp_mask)
    order = np.argsort(xs + ys)
    pick = order[np.linspace(0, len(order) - 1, k).astype(int)]
    return [[float(xs[i]), float(ys[i])] for i in pick]


class Sam2Extractor:
    def __init__(self, model_id=None):
        self.cfg = CONFIG["sam2"]
        self.model, self.processor = load_sam2(model_id)

    def _run(self, inputs_kwargs, emb, original_sizes):
        import torch
        with torch.no_grad():
            out = self.model(image_embeddings=emb, multimask_output=False, **inputs_kwargs)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), original_sizes)[0]
        return masks[:, 0].numpy().astype(bool)

    def extract(self, rgb: np.ndarray, seg_mask: np.ndarray) -> dict:
        import torch
        h, w = seg_mask.shape
        inputs = self.processor(images=rgb, return_tensors="pt")
        with torch.no_grad():
            emb = self.model.get_image_embeddings(inputs["pixel_values"])
        osz = inputs["original_sizes"]
        result = {}
        for cls, name in ((BUILDING, "building"), (ROAD, "road")):
            binary = seg_mask == cls
            lab, comps = _components(binary, self.cfg["min_component_px"], self.cfg["max_prompts"])
            refined = np.zeros((h, w), bool)
            accepted = 0
            if comps:
                if cls == BUILDING:
                    boxes = [[float(s[0]), float(s[1]), float(s[0] + s[2]), float(s[1] + s[3])] for _, s in comps]
                    enc = self.processor(images=rgb, input_boxes=[boxes], return_tensors="pt")
                    masks = self._run({"input_boxes": enc["input_boxes"]}, emb, osz)
                else:
                    pts = [_road_points(lab == i) for i, _ in comps]
                    labels = [[1] * len(p) for p in pts]
                    enc = self.processor(images=rgb, input_points=[pts], input_labels=[labels], return_tensors="pt")
                    masks = self._run({"input_points": enc["input_points"], "input_labels": enc["input_labels"]}, emb, osz)
                for (i, s), m in zip(comps, masks):
                    comp = lab == i
                    inter = np.logical_and(m, comp).sum()
                    union = np.logical_or(m, comp).sum()
                    if union and inter / union >= 0.2 and m.sum() <= 4 * s[cv2.CC_STAT_AREA] + 400:
                        refined |= m
                        accepted += 1
                    else:
                        refined |= comp  # keep SegFormer region when SAM disagrees strongly
            result[name] = {"mask": refined, "prompts": len(comps), "accepted": accepted}
        return result


def refine_mask(seg_mask: np.ndarray, sam_out: dict) -> np.ndarray:
    """Write SAM-refined building/road pixels back into a land-cover map."""
    out = seg_mask.copy()
    out[(seg_mask == BUILDING) & ~sam_out["building"]["mask"]] = 0
    out[(seg_mask == ROAD) & ~sam_out["road"]["mask"]] = 0
    out[sam_out["road"]["mask"]] = ROAD
    out[sam_out["building"]["mask"]] = BUILDING
    return out
