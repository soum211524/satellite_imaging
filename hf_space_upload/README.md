---
title: GeoDiffusion AI
emoji: 🛰️
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Satellite image restoration and land-cover analysis
---

# GeoDiffusion AI

Satellite image restoration with a diffusion model, followed by land-cover segmentation (SegFormer),
building/road extraction (SAM 2), multi-date change detection, and an LLM-written report, all served
through a FastAPI backend and a Streamlit GIS dashboard. The project also measures whether
restoration actually improves downstream segmentation (raw vs enhanced experiment).

CS400M Minor Project, BIT Mesra Jaipur Campus, MO-2026.

## Quick start (Windows, CPU only)

1. Install Python 3.11, 3.12 or 3.13 from python.org (tick "Add to PATH").
2. Double-click **`SETUP_AND_RUN.bat`**. It will:
   * create `.venv` and install everything from `backend/requirements.txt`
   * run the unit tests
   * download the pretrained models (~850 MB) into `models/`
   * download a LoveDA subset (340 images) and two Sentinel-2 scenes of Jaipur
   * fine-tune SegFormer-B0 on LoveDA for 45 min (CPU)
   * run the raw-vs-enhanced experiment on 24 test images
   * run the Sentinel-2 change-detection demo and draw all figures

   Total time is about 2-3 hours on a laptop CPU. Use `SETUP_AND_RUN.bat --quick` for a roughly 1-hour version.
   The script is resumable: if it stops, run it again and finished steps are skipped.
3. Double-click **`START_APP.bat`**. Then open the dashboard at http://localhost:8501 and the API docs at http://127.0.0.1:8000/docs.
4. Optional, for LLM-written reports: install Ollama, then run `ollama pull llama3.2:3b`.
   Without Ollama the app falls back to a template report.

## Models

| Task | Model | Notes |
|---|---|---|
| Restoration | `CompVis/ldm-super-resolution-4x-openimages` | Latent diffusion, 4× SR, DDIM 25 steps, seed 42 |
| Classical baseline | OpenCV | NLM denoise, unsharp mask, dark-channel-prior dehaze, bicubic |
| Land cover | SegFormer-B0 | Starts from `nvidia/segformer-b0-finetuned-ade-512-512`; fine-tuned on LoveDA (7 classes) |
| Infrastructure | `facebook/sam2.1-hiera-tiny` | Prompted with SegFormer building boxes and road points |
| Report | Ollama `llama3.2:3b` | Falls back to a template; the LLM only rewords the computed numbers |

## How restoration works

The quality module (`backend/app/services/quality.py`) measures blur (Laplacian variance), noise
(Immerkaer estimator), haze (dark channel), clouds and missing high frequencies. It then routes the
image to one branch: `denoise`, `deblur`, `dehaze`, `super_resolution` or `none`.

The diffusion restorer reduces the image to a quarter of its resolution, where the degradation is weak
(noise is averaged out, blur becomes sub-pixel). The latent-diffusion model then regenerates full-resolution
detail. Haze is removed with the dark-channel prior first. A LAB colour transfer keeps the colours of the input.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | health check |
| POST | `/api/v1/upload` | upload a GeoTIFF/PNG/JPG; metadata is stored |
| GET | `/api/v1/scenes` | list scenes |
| POST | `/api/v1/process/{scene_id}` | start the pipeline (`method`, `restoration`, `run_segmentation`, `run_sam2`) |
| GET | `/api/v1/status/{run_id}` | status and progress |
| GET | `/api/v1/result/{run_id}` | all results and file URLs |
| GET | `/api/v1/layers/{run_id}` | map layers (raster and GeoJSON) and WGS84 bounds |
| GET | `/api/v1/report/{run_id}` | generated report |
| GET | `/api/v1/export/{run_id}` | ZIP of all outputs (GeoTIFF, GeoJSON, PNG, report) |
| POST | `/api/v1/change-detection` | compare two scenes |
| GET | `/api/v1/evaluation` | experiment results |

## Project layout

```
backend/app/            FastAPI app, pipeline, database models
backend/app/services/   io, quality, degrade, restoration, segmentation, sam2_extract,
                        change_detection, vectorize, evaluation, report
frontend/app.py         Streamlit dashboard
scripts/                setup_models, get_data, finetune_segformer, run_experiment,
                        change_demo, make_figures, run_all
configs/default.yaml    all parameters (also logged with every run)
tests/                  unit tests (no model download needed)
```

## Database

SQLite is used by default. To use PostgreSQL + PostGIS, run `docker compose up postgis` and set
`DATABASE_URL=postgresql+psycopg2://geo:geo@localhost:5432/geodiffusion` in `.env`. The tables are
scenes, processing_runs, segmentation_outputs, infrastructure_outputs, change_results and reports.
On PostGIS, a `geom` column with a GiST index is filled automatically.

## Docker

`docker compose up --build` starts PostGIS, the API and the dashboard. Run the scripts once first so that `models/` exists.

## Data and licences

* LoveDA: Wang et al., NeurIPS 2021, Zenodo record 5706578, CC BY-NC-SA 4.0.
* Sentinel-2 L2A: Copernicus data via Microsoft Planetary Computer.
* Model licences are given on their Hugging Face pages.

## Limitations

The diffusion model is a general-purpose 4× SR model, not one trained on satellite images, so it can create
plausible detail that is not on the ground. SegFormer was fine-tuned for a short time on a CPU on 300 images.
See the report for measured results, including the cases where enhancement made things worse.
