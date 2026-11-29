"""GeoDiffusion AI REST API (SDS 4.6). Interactive docs at /docs."""
from __future__ import annotations

import io
import json
import shutil
import traceback
import uuid
import zipfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from .config import OUTPUT_DIR, ROOT, UPLOAD_DIR
from .db import (ChangeResult, InfrastructureOutput, ProcessingRun, Report, Scene, SegmentationOutput,
                 SessionLocal, get_db, init_db, sync_postgis)
from .schemas import ChangeDetectionRequest, ProcessRequest
from .services.io import IMAGE_EXT, RASTER_EXT, bounds_wgs84, read_raster, save_rgb_png, to_rgb_uint8

app = FastAPI(title="GeoDiffusion AI API", version="1.0.0",
              description="Satellite image restoration and environmental analysis.")


@app.on_event("startup")
def startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "ok", "service": "GeoDiffusion AI", "version": app.version}


# ------------------------------------------------------------------ ingestion (FR-01)
@app.post("/api/v1/upload")
async def upload(file: UploadFile = File(...), db: Session = Depends(get_db)):
    name = Path(file.filename or "scene").name
    if not name.lower().endswith(RASTER_EXT + IMAGE_EXT):
        raise HTTPException(400, "Upload a GeoTIFF (.tif/.tiff) or an image (.png/.jpg).")
    scene_id = uuid.uuid4().hex[:12]
    dest = UPLOAD_DIR / f"{scene_id}_{name}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        arr, profile, bounds, crs, tags = read_raster(str(dest))
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, f"Could not read image: {exc}")
    wgs = bounds_wgs84(bounds, crs)
    source = "sentinel-2" if "B08" in tags.get("band_names", "") else ("geotiff" if crs else "image")
    scene = Scene(id=scene_id, filename=name, path=str(dest), source=source, crs=crs,
                  bounds=json.dumps(wgs) if wgs else None, width=int(arr.shape[2]), height=int(arr.shape[1]),
                  bands=int(arr.shape[0]),
                  acquisition_date=tags.get("DATE_ACQUIRED") or tags.get("ACQUISITION_DATE") or tags.get("datetime"))
    db.add(scene)
    db.commit()
    return _scene_dict(scene)


def _scene_dict(s: Scene):
    return {"scene_id": s.id, "filename": s.filename, "source": s.source, "crs": s.crs,
            "bounds": json.loads(s.bounds) if s.bounds else None, "width": s.width, "height": s.height,
            "bands": s.bands, "acquisition_date": s.acquisition_date}


@app.get("/api/v1/scenes")
def scenes(db: Session = Depends(get_db)):
    return [_scene_dict(s) for s in db.query(Scene).order_by(Scene.created_at.desc()).all()]


# ------------------------------------------------------------------ processing (FR-02..FR-09, FR-11)
def _run_job(run_id: str, scene_id: str, req: dict):
    from .pipeline import process_scene
    db = SessionLocal()
    run = db.get(ProcessingRun, run_id)
    scene = db.get(Scene, scene_id)
    try:
        run.status = "running"
        db.commit()

        def progress(msg):
            run.progress = msg
            db.commit()

        res = process_scene(scene, run_id, req["restoration"], req["method"], req["run_segmentation"],
                            req["run_sam2"], progress)
        run.branch = res["restoration"]["branch"]
        run.model_version = json.dumps({"restoration": res["restoration"]["method"],
                                        "segmentation": res.get("land_cover", {}).get("model"),
                                        "sam2": res.get("infrastructure", {}).get("model")})
        run.quality_json = json.dumps(res["quality"])
        run.result_json = json.dumps(res, default=str)
        run.seconds = res["seconds_total"]
        _store_vectors(db, run_id, georef=bool(scene.crs))
        db.add(Report(run_id=run_id, provider=res["report_provider"], summary=res["report"]))
        run.status, run.progress = "completed", "done"
        db.commit()
    except Exception as exc:
        db.rollback()
        run = db.get(ProcessingRun, run_id)
        run.status, run.error = "failed", f"{exc}\n{traceback.format_exc()[-1500:]}"
        db.commit()
    finally:
        db.close()


def _store_vectors(db, run_id, georef: bool):
    out = OUTPUT_DIR / run_id
    for fname, model, key in (("landcover.geojson", SegmentationOutput, "class_name"),
                              ("infrastructure.geojson", InfrastructureOutput, "object_type")):
        p = out / fname
        if not p.exists():
            continue
        for f in json.loads(p.read_text())["features"][:5000]:
            db.add(model(run_id=run_id, **{key: f["properties"]["class"]},
                         area=f["properties"]["area_map_units"], geometry=json.dumps(f["geometry"])))
    db.commit()
    if georef:
        sync_postgis(db, run_id)


@app.post("/api/v1/process/{scene_id}")
def process(scene_id: str, request: ProcessRequest, background: BackgroundTasks, db: Session = Depends(get_db)):
    if not db.get(Scene, scene_id):
        raise HTTPException(404, "Scene not found")
    run_id = uuid.uuid4().hex[:12]
    db.add(ProcessingRun(id=run_id, scene_id=scene_id, restoration_type=f"{request.method}:{request.restoration}",
                         status="queued"))
    db.commit()
    if request.sync:
        _run_job(run_id, scene_id, request.model_dump())
        return result(run_id, db)
    background.add_task(_run_job, run_id, scene_id, request.model_dump())
    return {"run_id": run_id, "status": "queued"}


@app.get("/api/v1/status/{run_id}")
def status(run_id: str, db: Session = Depends(get_db)):
    run = db.get(ProcessingRun, run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    db.refresh(run)
    return {"run_id": run.id, "status": run.status, "progress": run.progress, "error": run.error}


@app.get("/api/v1/result/{run_id}")
def result(run_id: str, db: Session = Depends(get_db)):
    run = db.get(ProcessingRun, run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    db.refresh(run)
    body = json.loads(run.result_json) if run.result_json else {}
    body.update({"run_id": run.id, "status": run.status, "error": run.error})
    body["urls"] = {k: f"/api/v1/file/{run_id}/{v}" for k, v in body.get("files", {}).items()}
    return body


@app.get("/api/v1/runs")
def runs(db: Session = Depends(get_db)):
    q = (db.query(ProcessingRun, Scene).join(Scene, Scene.id == ProcessingRun.scene_id)
         .order_by(ProcessingRun.created_at.desc()).limit(50))
    return [{"run_id": r.id, "scene_id": r.scene_id, "filename": s.filename, "restoration": r.restoration_type,
             "branch": r.branch, "status": r.status, "seconds": r.seconds, "created_at": str(r.created_at)[:19]}
            for r, s in q]


# ------------------------------------------------------------------ visualisation (FR-12)
@app.get("/api/v1/layers/{run_id}")
def layers(run_id: str, db: Session = Depends(get_db)):
    run = db.get(ProcessingRun, run_id)
    if not run or run.status != "completed":
        raise HTTPException(404, "Completed run not found")
    scene = db.get(Scene, run.scene_id)
    files = json.loads(run.result_json)["files"]
    raster = {k: f"/api/v1/file/{run_id}/{files[k]}" for k in
              ("raw", "enhanced", "landcover", "landcover_raw", "infrastructure") if k in files}
    vector = {k: f"/api/v1/file/{run_id}/{files[k]}" for k in ("landcover_geojson", "infrastructure_geojson") if k in files}
    return {"bounds": json.loads(scene.bounds) if scene.bounds else None, "raster_layers": raster,
            "vector_layers": vector, "georeferenced": bool(scene.crs)}


@app.get("/api/v1/file/{run_id}/{filename}")
def file_output(run_id: str, filename: str):
    path = OUTPUT_DIR / Path(run_id).name / Path(filename).name
    if not path.exists():
        raise HTTPException(404, "Output not found")
    return FileResponse(path)


# ------------------------------------------------------------------ report + export (FR-11, FR-13)
@app.get("/api/v1/report/{run_id}")
def report(run_id: str, db: Session = Depends(get_db)):
    rep = db.query(Report).filter(Report.run_id == run_id).order_by(Report.generated_at.desc()).first()
    if not rep:
        raise HTTPException(404, "Report not found")
    return {"run_id": run_id, "provider": rep.provider, "report": rep.summary, "generated_at": str(rep.generated_at)}


@app.get("/api/v1/report/{run_id}/pdf")
def report_pdf(run_id: str):
    from fastapi.responses import Response
    from .services.pdf_report import build_pdf
    out = OUTPUT_DIR / Path(run_id).name
    if not (out / "run.json").exists():
        raise HTTPException(404, "Completed run not found")
    return Response(build_pdf(out), media_type="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename=geodiffusion_report_{run_id}.pdf"})


@app.get("/api/v1/export/{run_id}")
def export(run_id: str):
    out = OUTPUT_DIR / Path(run_id).name
    if not out.exists():
        raise HTTPException(404, "Run not found")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            z.write(p, arcname=p.name)
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f"attachment; filename=geodiffusion_{run_id}.zip"})


# ------------------------------------------------------------------ change detection (FR-10)
@app.post("/api/v1/change-detection")
def change_detection(request: ChangeDetectionRequest, db: Session = Depends(get_db)):
    from .services import change_detection as cd
    from .services.io import band_index
    from .services.report import generate_report
    from .services.segmentation import segment
    from .services.vectorize import mask_to_features, save_geojson

    a, b = db.get(Scene, request.scene_a_id), db.get(Scene, request.scene_b_id)
    if not a or not b:
        raise HTTPException(404, "One or both scenes not found")
    arr_a, prof_a, _, crs_a, tags_a = read_raster(a.path)
    arr_b, _, _, _, tags_b = read_raster(b.path)
    rgb_a, rgb_b = to_rgb_uint8(arr_a, tags_a), to_rgb_uint8(arr_b, tags_b)

    names = ("B03", "B04", "B08", "B11")
    spectral = all(band_index(tags_a, n) is not None for n in names) and all(band_index(tags_b, n) is not None for n in names)
    extra_b = arr_b.astype(np.float32) if spectral else None
    rgb_b_al, extra_b, warp, ok = cd.coregister(rgb_a, rgb_b, extra_b)
    diff, pix_mask = cd.pixel_change(rgb_a, rgb_b_al, request.threshold)

    if spectral:
        fa = {n: arr_a[band_index(tags_a, n)].astype(np.float32) for n in names}
        fb = {n: extra_b[band_index(tags_b, n)] for n in names}
        change = cd.spectral_change(cd.spectral_indices(fa), cd.spectral_indices(fb))
        method = "spectral-index (NDVI/NDWI/NDBI)"
    else:
        seg_a, _ = segment(rgb_a)
        seg_b, _ = segment(rgb_b_al)
        change = cd.semantic_change(seg_a, seg_b)
        method = "semantic (SegFormer land-cover transitions)"

    px_area = None
    if prof_a and prof_a.get("crs") is not None and prof_a["crs"].is_projected:
        t = prof_a["transform"]
        px_area = abs(t.a * t.e)
    summary = cd.summarize(change, px_area)
    summary["pixel_change_fraction"] = round(float(pix_mask.mean()), 4)
    summary["coregistration"] = {"converged": ok, "shift_px": [round(float(warp[0, 2]), 2), round(float(warp[1, 2]), 2)]}

    change_id = uuid.uuid4().hex[:12]
    out = OUTPUT_DIR / f"change_{change_id}"
    out.mkdir(parents=True, exist_ok=True)
    heat = np.clip(diff * 3, 0, 1)
    heat_rgb = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    save_rgb_png(rgb_a, str(out / "date_a.png"))
    save_rgb_png(rgb_b_al, str(out / "date_b_aligned.png"))
    save_rgb_png(heat_rgb, str(out / "change_heatmap.png"))
    save_rgb_png(cd.colorize_change(change, rgb_b_al), str(out / "change_map.png"))
    fc = mask_to_features(change, cd.CHANGE_NAMES, prof_a["transform"] if prof_a and prof_a.get("crs") else None, crs_a, min_px=10)
    save_geojson(fc, str(out / "change.geojson"))

    payload = {"scene": {"filename": f"{a.filename} -> {b.filename}", "crs": crs_a, "width": rgb_a.shape[1], "height": rgb_a.shape[0]},
               "change": {**summary, "method": method}}
    rep, provider = generate_report(payload)
    (out / "report.md").write_text(rep, encoding="utf-8")
    db.add(ChangeResult(id=change_id, scene_a_id=a.id, scene_b_id=b.id, method=method,
                        summary_json=json.dumps(summary), geometry=json.dumps(fc)))
    db.add(Report(change_id=change_id, provider=provider, summary=rep))
    db.commit()
    base = f"/api/v1/change-file/{change_id}"
    return {"change_id": change_id, "method": method, "summary": summary, "report": rep,
            "changed_fraction": summary["pixel_change_fraction"],
            "urls": {k: f"{base}/{k}.png" for k in ("date_a", "date_b_aligned", "change_heatmap", "change_map")} |
                    {"geojson": f"{base}/change.geojson"}}


@app.get("/api/v1/change-file/{change_id}/{filename}")
def change_file(change_id: str, filename: str):
    path = OUTPUT_DIR / f"change_{Path(change_id).name}" / Path(filename).name
    if not path.exists():
        raise HTTPException(404, "Change output not found")
    return FileResponse(path)


# ------------------------------------------------------------------ evaluation (FR-14)
@app.get("/api/v1/evaluation")
def evaluation():
    p = ROOT / "outputs" / "experiment" / "results.json"
    if not p.exists():
        raise HTTPException(404, "Run scripts/run_experiment.py first.")
    return json.loads(p.read_text())
