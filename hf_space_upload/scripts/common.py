"""Shared helpers for the scripts (run from the project root)."""
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

LOVEDA_DIR = ROOT / "data" / "loveda"
SENTINEL_DIR = ROOT / "data" / "sentinel"
EXP_DIR = ROOT / "outputs" / "experiment"
FIG_DIR = ROOT / "docs" / "figures"
for d in (LOVEDA_DIR, SENTINEL_DIR, EXP_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

LOG = ROOT / "outputs" / "run_all.log"


def log(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def hardware_info():
    info = {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "python": sys.version.split()[0], "cpu_count": os.cpu_count()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
        info["torch_threads"] = torch.get_num_threads()
    except Exception:
        pass
    for mod in ("transformers", "diffusers", "cv2", "rasterio", "numpy"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    return info


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
