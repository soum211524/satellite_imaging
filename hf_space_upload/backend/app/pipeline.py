"""End-to-end processing of one scene (SDS 4.1):

raw image -> preprocessing -> quality assessment -> restoration -> land-cover segmentation
(raw and enhanced) -> SAM 2 infrastructure extraction -> vectorisation -> report.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .config import CONFIG, OUTPUT_DIR
from .services.io import read_raster, save_raster_like, save_rgb_png, to_rgb_uint8
from .services.quality import quality_assessment
from .services.report import generate_report
from .services.restoration import get_restorer
from .services.segmentation import CLASSES, class_fractions, colorize_mask, overlay, segment
from .services.vectorize import mask_to_features, save_geojson

DISPLAY_MAX = 2048


def _display(img):
    h, w = img.shape[:2]
    s = DISPLAY_MAX / max(h, w)
    if s >= 1:
        return img
    interp = cv2.INTER_NEAREST if img.ndim == 2 else cv2.INTER_AREA
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=interp)


def process_scene(scene, run_id: str, restoration: str = "auto", method: str = "diffusion",
                  run_segmentation: bool = True, run_sam2: bool = True, progress=lambda msg: None) -> dict:
    t_start = time.time()
    out = OUTPUT_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)

    progress("reading image")
    arr, profile, bounds, crs, tags = read_raster(scene.path)
    rgb = to_rgb_uint8(arr, tags)
    h, w = rgb.shape[:2]

    progress("quality assessment")
    quality = quality_assessment(rgb)
    branch = quality["branch"] if restoration == "auto" else restoration

    progress(f"restoration ({method}, {branch})")
    restorer = get_restorer(method)
    t0 = time.time()
    enhanced = restorer.restore(rgb, branch, quality)
    rest_seconds = round(time.time() - t0, 2)

    save_rgb_png(_display(rgb), str(out / "raw.png"))
    save_rgb_png(_display(enhanced), str(out / "enhanced.png"))
    save_raster_like(enhanced, profile, str(out / "enhanced.tif"))

    transform = None
    if profile and profile.get("crs") is not None:
        transform = profile["transform"]

    result = {
        "run_id": run_id,
        "scene": {"filename": scene.filename, "crs": crs, "width": w, "height": h, "bands": int(arr.shape[0])},
        "quality": quality,
        "restoration": {"method": restorer.name, "branch": branch, "seconds": rest_seconds},
        "files": {"raw": "raw.png", "enhanced": "enhanced.png", "enhanced_tif": "enhanced.tif"},
    }

    if run_segmentation:
        progress("land-cover segmentation (raw and enhanced)")
        seg_raw, model_name = segment(rgb)
        seg, _ = segment(enhanced)
        save_rgb_png(_display(colorize_mask(seg)), str(out / "landcover.png"))
        save_rgb_png(_display(overlay(enhanced, seg)), str(out / "landcover_overlay.png"))
        save_rgb_png(_display(colorize_mask(seg_raw)), str(out / "landcover_raw.png"))
        cv2.imwrite(str(out / "landcover_mask.png"), seg)
        agree = float((seg == seg_raw).mean())
        result["land_cover"] = {"model": model_name, "fractions": class_fractions(seg),
                                "fractions_raw": class_fractions(seg_raw), "raw_vs_enhanced_agreement": round(agree, 4)}
        names = {i: c for i, c in enumerate(CLASSES) if i > 0}
        fc = mask_to_features(seg, names, transform, crs, min_px=50)
        save_geojson(fc, str(out / "landcover.geojson"))
        result["files"].update(landcover="landcover.png", landcover_overlay="landcover_overlay.png",
                               landcover_raw="landcover_raw.png", landcover_geojson="landcover.geojson")

        if run_sam2 and CONFIG["sam2"]["enabled"]:
            progress("SAM 2 building / road extraction")
            try:
                from .services.sam2_extract import Sam2Extractor
                sam = Sam2Extractor().extract(enhanced, seg)
                infra = np.zeros((h, w), np.uint8)
                infra[sam["road"]["mask"]] = 2
                infra[sam["building"]["mask"]] = 1
                vis = (enhanced.astype(np.float32) * 0.6).astype(np.uint8)
                vis[infra == 1] = (230, 40, 40)
                vis[infra == 2] = (255, 215, 0)
                save_rgb_png(_display(vis), str(out / "infrastructure.png"))
                fc_i = mask_to_features(infra, {1: "building", 2: "road"}, transform, crs, min_px=20)
                save_geojson(fc_i, str(out / "infrastructure.geojson"))
                result["infrastructure"] = {
                    "model": CONFIG["sam2"]["model_id"],
                    "building_objects": sum(1 for f in fc_i["features"] if f["properties"]["class"] == "building"),
                    "road_objects": sum(1 for f in fc_i["features"] if f["properties"]["class"] == "road"),
                    "building_fraction": round(float((infra == 1).mean()), 4),
                    "road_fraction": round(float((infra == 2).mean()), 4),
                    "prompts": {k: v["prompts"] for k, v in sam.items()},
                }
                result["files"].update(infrastructure="infrastructure.png", infrastructure_geojson="infrastructure.geojson")
            except Exception as exc:  # SAM2 is optional; never fail the whole run
                result["infrastructure"] = {"error": f"SAM 2 unavailable: {exc}"}

    progress("writing report")
    payload = {k: v for k, v in result.items() if k != "files"}
    report, provider = generate_report(payload)
    (out / "report.md").write_text(report, encoding="utf-8")
    result["report"] = report
    result["report_provider"] = provider
    result["files"]["report"] = "report.md"
    result["seconds_total"] = round(time.time() - t_start, 2)
    result["config"] = {"diffusion": CONFIG["diffusion"], "segformer": CONFIG["segformer"], "sam2": CONFIG["sam2"]}
    (out / "run.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result
