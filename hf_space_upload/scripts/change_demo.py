"""Real-data demonstration on the two Sentinel-2 scenes (FR-10, FR-06, FR-11).

1. Spectral change detection 2019 -> 2025 (NDVI / NDWI / NDBI differencing after ECC co-registration).
2. Semantic change detection with SegFormer on the RGB composites (for comparison).
3. Diffusion 4x super-resolution of a 10 m crop (visual only - there is no 2.5 m ground truth).
4. LLM / template report for the change result.
"""
import json
import time

import numpy as np
from PIL import Image

from common import EXP_DIR, SENTINEL_DIR, log, save_json
from backend.app.services import change_detection as cd
from backend.app.services.io import band_index, read_raster, to_rgb_uint8
from backend.app.services.report import generate_report
from backend.app.services.restoration import ClassicalRestorer, DiffusionRestorer
from backend.app.services.segmentation import colorize_mask, segment


def main():
    files = sorted(SENTINEL_DIR.glob("*.tif"))
    if len(files) < 2:
        log("Sentinel-2 scenes missing - skipping change demo")
        return
    out = EXP_DIR / "change"
    out.mkdir(exist_ok=True)
    (a_arr, a_prof, _, crs, ta), (b_arr, _, _, _, tb) = read_raster(str(files[0])), read_raster(str(files[1]))
    rgb_a, rgb_b = to_rgb_uint8(a_arr, ta), to_rgb_uint8(b_arr, tb)
    rgb_b_al, b_al, warp, ok = cd.coregister(rgb_a, rgb_b, b_arr.astype(np.float32))
    names = ("B03", "B04", "B08", "B11")
    ia = cd.spectral_indices({n: a_arr[band_index(ta, n)].astype(np.float32) for n in names})
    ib = cd.spectral_indices({n: b_al[band_index(tb, n)] for n in names})
    spec = cd.spectral_change(ia, ib)
    t = a_prof["transform"]
    px_area = abs(t.a * t.e)
    seg_a, model = segment(rgb_a)
    seg_b, _ = segment(rgb_b_al)
    sem = cd.semantic_change(seg_a, seg_b)
    diff, pmask = cd.pixel_change(rgb_a, rgb_b_al)
    agree = {}
    for code, nm in cd.CHANGE_NAMES.items():
        s, m = spec == code, sem == code
        inter, union = (s & m).sum(), (s | m).sum()
        agree[nm] = round(float(inter / union), 4) if union else None
    summary = {"scene_a": files[0].name, "scene_b": files[1].name, "date_a": ta.get("DATE_ACQUIRED"),
               "date_b": tb.get("DATE_ACQUIRED"), "size_px": list(rgb_a.shape[:2]), "pixel_size_m": abs(t.a),
               "crs": crs, "coregistration": {"converged": bool(ok), "shift_px": [round(float(warp[0, 2]), 2), round(float(warp[1, 2]), 2)]},
               "spectral": cd.summarize(spec, px_area), "semantic": cd.summarize(sem, px_area),
               "pixel_change_fraction": round(float(pmask.mean()), 4), "spectral_vs_semantic_iou": agree,
               "segformer_model": model,
               "mean_ndvi": {"a": round(float(np.nanmean(ia["NDVI"])), 4), "b": round(float(np.nanmean(ib["NDVI"])), 4)},
               "mean_ndbi": {"a": round(float(np.nanmean(ia["NDBI"])), 4), "b": round(float(np.nanmean(ib["NDBI"])), 4)}}
    for nm, img in (("date_a", rgb_a), ("date_b", rgb_b_al), ("spectral_change", cd.colorize_change(spec, rgb_b_al)),
                    ("semantic_change", cd.colorize_change(sem, rgb_b_al)), ("seg_a", colorize_mask(seg_a)),
                    ("seg_b", colorize_mask(seg_b))):
        Image.fromarray(img).save(out / f"{nm}.png")
    np.save(out / "ndvi_diff.npy", (ib["NDVI"] - ia["NDVI"]).astype(np.float32))

    # diffusion SR on a 128x128 crop of the 2025 composite (-> 512x512, 2.5 m effective)
    h, w = rgb_b.shape[:2]
    y0, x0 = max(0, h // 2 - 64), max(0, w // 2 - 64)
    crop = np.ascontiguousarray(rgb_b[y0:y0 + 128, x0:x0 + 128])
    t0 = time.time()
    sr = DiffusionRestorer().upscale4(crop)
    sr_s = time.time() - t0
    bic = np.asarray(Image.fromarray(crop).resize((512, 512), Image.BICUBIC))
    cls = ClassicalRestorer().restore(bic, "deblur")
    for nm, img in (("s2_crop_10m", crop), ("s2_bicubic_x4", bic), ("s2_classical_x4", cls), ("s2_diffusion_x4", sr)):
        Image.fromarray(img).save(out / f"{nm}.png")
    summary["diffusion_sr_seconds_128px"] = round(sr_s, 1)

    payload = {"scene": {"filename": f"{files[0].name} -> {files[1].name}", "crs": crs},
               "change": {**summary["spectral"], "method": "spectral-index (NDVI/NDWI/NDBI)",
                          "dates": [summary["date_a"], summary["date_b"]]}}
    rep, provider = generate_report(payload)
    (out / "report.md").write_text(rep, encoding="utf-8")
    summary["report_provider"] = provider
    save_json(summary, out / "change_summary.json")
    log(f"change demo written to {out} (report by {provider})")


if __name__ == "__main__":
    main()
