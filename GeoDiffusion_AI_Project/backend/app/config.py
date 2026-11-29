"""Central configuration: YAML defaults, overridable by environment variables / .env."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _env_bool(name, default):
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


def load_config():
    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["diffusion"]["enabled"] = _env_bool("DIFFUSION_ENABLED", cfg["diffusion"]["enabled"])
    cfg["diffusion"]["model_id"] = os.getenv("DIFFUSION_MODEL_ID", cfg["diffusion"]["model_id"])
    cfg["diffusion"]["steps"] = int(os.getenv("DIFFUSION_STEPS", cfg["diffusion"]["steps"]))
    cfg["segformer"]["landcover_model"] = os.getenv("SEGFORMER_MODEL", cfg["segformer"]["landcover_model"])
    cfg["sam2"]["enabled"] = _env_bool("SAM2_ENABLED", cfg["sam2"]["enabled"])
    cfg["report"]["provider"] = os.getenv("REPORT_PROVIDER", cfg["report"]["provider"])
    cfg["report"]["ollama_model"] = os.getenv("OLLAMA_MODEL", cfg["report"]["ollama_model"])
    cfg["report"]["ollama_url"] = os.getenv("OLLAMA_URL", cfg["report"]["ollama_url"])
    return cfg


CONFIG = load_config()
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(ROOT / 'geodiffusion.db').as_posix()}")
DATA_DIR = ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = ROOT / "outputs"
MODELS_DIR = ROOT / CONFIG.get("models_dir", "models")
for _d in (UPLOAD_DIR, OUTPUT_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def resolve_model(path_or_id: str) -> str:
    """Return a local folder if the model was downloaded by scripts/setup_models.py, else the hub id."""
    p = Path(path_or_id)
    if not p.is_absolute():
        p = ROOT / p
    if p.exists():
        return str(p)
    local = MODELS_DIR / path_or_id.replace("/", "__")
    if local.exists():
        return str(local)
    return path_or_id
