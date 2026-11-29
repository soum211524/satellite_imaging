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

**Restore damaged satellite images with a diffusion model, then map what is on the ground and what changed.**

GeoDiffusion AI takes a satellite image that is hazy, noisy, blurred or low-resolution, and:

1. checks what is wrong with it,
2. repairs it with a pretrained **latent diffusion** model (or classical OpenCV methods for comparison),
3. maps **land cover** with SegFormer and outlines **buildings and roads** with SAM 2,
4. compares two dates to find **vegetation loss, flooding and urban growth**,
5. writes a short **report** with a local LLM, and shows everything on an interactive **map dashboard**.

It also answers a research question: *does restoring the image actually give a better map?*
The built-in experiment scores clean, damaged and repaired images against the same ground truth.

> AI400M Minor Project, MO-2026 · Department of Computer Science & Engineering (AI & ML), BIT Mesra, Off-Campus Jaipur

![Dashboard](docs/ui_preview.png)

---

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Quick start (Windows)](#quick-start-windows)
- [Manual setup (any OS)](#manual-setup-any-os)
- [Using the dashboard](#using-the-dashboard)
- [Running the experiment](#running-the-experiment)
- [REST API](#rest-api)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Deployment](#deployment)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Team and credits](#team-and-credits)

---

## Features

| Area | What you get |
|---|---|
| **Input** | GeoTIFF (Sentinel-2, Landsat, any CRS) and PNG/JPG; location data is kept in every output |
| **Quality check** | Blur, noise, haze, cloud and low-resolution scores; picks the right repair automatically |
| **Restoration** | Diffusion (LDM 4× super-resolution) and classical OpenCV, for denoise, deblur, dehaze and super-resolution |
| **Land cover** | 7 classes: background, building, road, water, barren, forest, agriculture (SegFormer-B0 fine-tuned on LoveDA) |
| **Buildings and roads** | SAM 2.1 draws clean outlines using SegFormer regions as prompts |
| **Change detection** | Two dates aligned with ECC; NDVI / NDWI / NDBI for Sentinel-2, class changes for RGB images; areas in hectares |
| **Report** | Local Llama 3.2 via Ollama (no data leaves your PC); template fallback |
| **Dashboard** | Live pipeline tracker, before/after slider, interactive map with layers, method comparison, run history |
| **Export** | Restored GeoTIFF, GeoJSON polygons, PNG layers, Markdown and **PDF report**, all-in-one ZIP |
| **Storage** | SQLite out of the box; PostgreSQL + PostGIS with spatial indexes |
| **Research** | Reproducible experiment with fixed seeds, logged settings and figures |

---

## How it works

![Architecture](docs/architecture.png)

```mermaid
flowchart LR
    A[Satellite image] --> B[Pre-processing]
    B --> C[Quality check]
    C --> D[Diffusion restoration]
    D --> E[SegFormer land cover]
    E --> F[SAM 2 buildings & roads]
    E --> G[Change detection]
    F --> H[LLM report]
    G --> H
    H --> I[Dashboard & export]
```

**Diffusion restoration in one line:** the image is shrunk to a quarter of its size (noise averages out, blur becomes
sub-pixel), then the diffusion model enlarges it back and redraws the detail. Haze is removed first with the dark
channel prior, and a colour transfer keeps the colours true to the input.

| Task | Model | Notes |
|---|---|---|
| Restoration | `CompVis/ldm-super-resolution-4x-openimages` | Latent diffusion, 25 DDIM steps, seed 42 |
| Classical baseline | OpenCV | Non-local means, unsharp mask, dark channel prior, bicubic |
| Land cover | SegFormer-B0 | From `nvidia/segformer-b0-finetuned-ade-512-512`, fine-tuned on LoveDA |
| Buildings / roads | `facebook/sam2.1-hiera-tiny` | Box prompts for buildings, point prompts for roads |
| Report | Ollama `llama3.2:3b` | Rewrites computed numbers only |

---

## Quick start (Windows)

Needs **Python 3.11–3.13** ([python.org](https://www.python.org/downloads/), tick *Add to PATH*) and an internet connection the first time.

| Step | Do this | Time |
|---|---|---|
| 1 | Double-click **`SETUP_AND_RUN.bat`** | ~1 hour, **once only** |
| 2 | Double-click **`START_APP.bat`** | 10–20 s |
| 3 | Open **http://localhost:8501** | |

`SETUP_AND_RUN.bat` creates a virtual environment, installs everything, runs the tests, downloads the models (~1.5 GB)
and data, fine-tunes SegFormer, runs the experiment and draws the figures. If it stops, run it again: finished steps are skipped.

`START_APP.bat` opens two windows (API and dashboard). Keep both open; close both to stop.

Optional, for LLM-written reports: install [Ollama](https://ollama.com) and run `ollama pull llama3.2:3b`.

---

## Manual setup (any OS)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements.txt

python scripts/run_all.py            # models + data + fine-tuning + experiment (add --full for the longer run)

uvicorn backend.app.main:app --port 8000          # terminal 1
streamlit run frontend/app.py                      # terminal 2
```

Dashboard: http://localhost:8501 · API docs: http://127.0.0.1:8000/docs

---

## Using the dashboard

| Tab | What to do |
|---|---|
| **Upload & run** | Upload an image or pick a **sample**, then press **Run pipeline**. The tracker shows each stage live. |
| **Image quality** | See the damage scores and which repair was chosen. |
| **Before / after** | Drag the slider between original and restored; compare land-cover maps; see buildings (red) and roads (yellow). |
| **Compare methods** | Run classical and diffusion side by side with PSNR/SSIM, or test all four kinds of damage at once. |
| **Map** | GeoTIFFs only: toggle raster and vector layers over OpenStreetMap or satellite basemaps. |
| **Change over time** | Pick two dates of the same place; get a change map, areas in hectares and a report. |
| **Evaluation** | Results of the experiment (tables and charts). |
| **Report & export** | Read the report; download PDF, GeoTIFF, GeoJSON or a ZIP of everything. |
| **History** | All earlier runs; open any finished run instantly. |

**Sidebar settings:** restoration method (diffusion / classical), branch (auto or forced), and switches for SegFormer and SAM 2.

### Sample images

Four LoveDA images ship with the app (`frontend/samples/`), with their clean originals for scoring:

| Sample | Damage | Suggested setting |
|---|---|---|
| Hazy city | Haze | auto → dehaze |
| Noisy city | Gaussian noise | auto → denoise |
| Low-resolution village | 4× downsampled | choose `super_resolution` |
| Clean village | None | auto → none |

For change detection, upload `data/sentinel/jaipur_2019.tif` and `jaipur_2025.tif` (downloaded by the setup).

### Expected speed (laptop CPU)

| Step | Time |
|---|---|
| Quality check + classical repair | 1–2 s |
| Diffusion repair, 512×512 | 30–60 s (first run also loads the model) |
| SegFormer | 1–2 s |
| SAM 2 | 5–15 s |

Set `DIFFUSION_STEPS=10` in `.env` for roughly 2× faster diffusion. With an NVIDIA GPU, diffusion takes a few seconds.

---

## Running the experiment

```bash
python scripts/run_all.py          # quick: 120 training / 12 test images, 25 min fine-tuning
python scripts/run_all.py --full   # longer: 45 min fine-tuning, 24 test images
```

| Setting | Value |
|---|---|
| Data | LoveDA validation split (Hugging Face mirror, Zenodo fallback), seed 2026 |
| Image size | 1024 → 512 px (0.6 m per pixel) |
| Damage | Noise σ = 25 · Blur σ = 2.5 px · Haze strength 0.55 · Low-res ×4 |
| Conditions | Clean (upper bound) · Damaged (baseline) · Classical · Diffusion |
| Metrics | mIoU, per-class IoU, building/road precision-recall-F1 (± SAM 2), PSNR, SSIM, routing accuracy, run time |

Outputs: `outputs/experiment/results.json`, per-image `records.jsonl`, figures in `docs/figures/`,
Sentinel-2 change demo in `outputs/experiment/change/`.

---

## REST API

Interactive docs at **`/docs`**.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/api/v1/upload` | Upload an image; returns metadata and `scene_id` |
| GET | `/api/v1/scenes` | List uploaded images |
| POST | `/api/v1/process/{scene_id}` | Start a run (`method`, `restoration`, `run_segmentation`, `run_sam2`) |
| GET | `/api/v1/status/{run_id}` | Status and current stage |
| GET | `/api/v1/result/{run_id}` | All results and file links |
| GET | `/api/v1/runs` | Run history |
| GET | `/api/v1/layers/{run_id}` | Map layers and WGS 84 bounds |
| GET | `/api/v1/report/{run_id}` | Report text |
| GET | `/api/v1/report/{run_id}/pdf` | PDF report |
| GET | `/api/v1/export/{run_id}` | ZIP of all outputs |
| POST | `/api/v1/change-detection` | Compare two images |
| GET | `/api/v1/evaluation` | Experiment results |

```bash
curl -F "file=@frontend/samples/demo1_hazy_city.png" http://127.0.0.1:8000/api/v1/upload
curl -X POST http://127.0.0.1:8000/api/v1/process/<scene_id> -H "Content-Type: application/json" \
     -d '{"method": "diffusion", "restoration": "auto"}'
```

---

## Project structure

```
GeoDiffusion_AI_Project/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI routes, background jobs
│   │   ├── pipeline.py          # one complete run
│   │   ├── db.py                # SQLite / PostGIS models
│   │   └── services/
│   │       ├── io.py            # GeoTIFF read/write, tiling
│   │       ├── quality.py       # damage scores and routing
│   │       ├── restoration.py   # diffusion + classical restorers
│   │       ├── segmentation.py  # SegFormer land cover
│   │       ├── sam2_extract.py  # buildings and roads
│   │       ├── change_detection.py
│   │       ├── vectorize.py     # masks -> GeoJSON
│   │       ├── report.py        # LLM / template report
│   │       ├── pdf_report.py
│   │       ├── degrade.py       # synthetic damage for the experiment
│   │       └── evaluation.py    # IoU, F1, PSNR, SSIM
│   └── requirements.txt
├── frontend/
│   ├── app.py                   # Streamlit dashboard
│   ├── style.py                 # visual identity
│   └── samples/                 # demo images + clean originals
├── scripts/                     # setup_models, get_data, finetune_segformer,
│                                # run_experiment, change_demo, make_figures, run_all
├── configs/default.yaml         # every parameter (logged with each run)
├── tests/test_core.py
├── SETUP_AND_RUN.bat · START_APP.bat
├── Dockerfile · start.sh        # Hugging Face Spaces image
└── docker-compose.yml           # PostGIS + API + dashboard
```

---

## Configuration

Copy `.env.example` to `.env` and change what you need:

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | SQLite file | Use `postgresql+psycopg2://geo:geo@localhost:5432/geodiffusion` for PostGIS |
| `DIFFUSION_ENABLED` | `true` | Turn diffusion off on very slow machines |
| `DIFFUSION_STEPS` | `25` | Fewer = faster, less detail |
| `SAM2_ENABLED` | `true` | Building/road outlines |
| `REPORT_PROVIDER` | `auto` | `ollama`, `openai`, `template` or `auto` |
| `OLLAMA_MODEL` | `llama3.2:3b` | Any model pulled in Ollama |

All other parameters (thresholds, tile size, prompts) are in `configs/default.yaml`.

---

## Deployment

### Hugging Face Spaces (free public link)

1. Create a Space → **Docker → Blank**, hardware **CPU basic**.
2. Upload the contents of the `hf_space_upload` folder (or this repo without `models/`, `data/`, `.venv/`).
3. Wait ~10–15 min for the build; the app runs on port 7860.

The `Dockerfile` installs CPU PyTorch and bakes the models into the image. Free CPU is slow (similar to a laptop),
and the Space sleeps after inactivity.

### Docker Compose (with PostGIS)

```bash
docker compose up --build
```

Starts PostGIS, the API (port 8000) and the dashboard (port 8501). Run the setup once first so `models/` exists.

---

## Testing

```bash
pytest -q
```

Nine unit tests run without downloading any model: noise estimation, quality routing, classical restoration,
diffusion tiling, dehaze, metrics, tiling coverage, change detection (including ECC shift recovery) and
deterministic degradations.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Backend is not answering" | Start `START_APP.bat` and keep both windows open, then refresh |
| `KeyError` or odd errors after an update | Close **both** windows and run `START_APP.bat` again |
| First diffusion run is very slow | The 1.3 GB model is loading; later runs are faster |
| Map tab says "no georeferencing" | PNG/JPG have no location; use a GeoTIFF |
| Data download fails | Run `SETUP_AND_RUN.bat` again; it switches source and resumes |
| Land cover looks rough | Fine-tuned model missing; run `SETUP_AND_RUN.bat` once |
| Report says "Written by: template" | Install Ollama and run `ollama pull llama3.2:3b` |

---

## Limitations

- Everything runs on CPU, so the experiment uses a small test set and short fine-tuning.
- The diffusion model was trained on photographs, not satellite images, and can add detail that is not real.
- Thick cloud that fully hides the ground cannot be recovered from one image.
- Change detection on Sentinel-2 has no ground truth; thresholds are hand-set.

---

## Team and credits

| Role | Name | Roll no. |
|---|---|---|
| Team member | Harsh Chaturvedi | BTECH/25043/23 |
| Team member | Soumyadip Manna | BTECH/25125/23 |
| Team member | Krishnanshu Yadav | BTECH/25058/23 |
| Faculty mentor | Mr. Binay Kumar Singh | |

**Data:** LoveDA (Wang et al., NeurIPS 2021, CC BY-NC-SA 4.0); Copernicus Sentinel-2 via Microsoft Planetary Computer.
**Models:** CompVis latent diffusion, NVIDIA SegFormer, Meta SAM 2, Meta Llama 3.2. See each model card for its licence.
**Libraries:** PyTorch, Hugging Face Diffusers and Transformers, OpenCV, Rasterio, FastAPI, Streamlit, Folium.
