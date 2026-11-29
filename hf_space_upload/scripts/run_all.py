"""One command for everything the report needs. Safe to re-run: finished steps are skipped.

    python scripts/run_all.py                 # full run (~2-3 h on a laptop CPU)
    python scripts/run_all.py --quick         # smaller run (~1 h): 12 test images, 25 min fine-tuning
"""
import argparse
import subprocess
import sys
import time

from common import ROOT, log, hardware_info, save_json, EXP_DIR

PY = sys.executable


def step(name, args):
    log(f"===== {name} =====")
    t = time.time()
    r = subprocess.run([PY, *args], cwd=ROOT, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if r.stderr:
        sys.stderr.write(r.stderr)
        if r.returncode != 0:
            log("ERROR OUTPUT:\n" + r.stderr[-3000:])
    log(f"===== {name}: {'OK' if r.returncode == 0 else 'FAILED'} ({(time.time() - t) / 60:.1f} min)")
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="longer fine-tuning (45 min) and 24 test images")
    a = ap.parse_args()
    save_json(hardware_info(), EXP_DIR / "hardware.json")
    ok = step("1/6 download models", ["scripts/setup_models.py"])
    ok = step("2/6 download data", ["scripts/get_data.py"]) and ok
    if not ok:
        log("Model or data download failed - check your internet connection and run again.")
        sys.exit(1)
    step("3/6 fine-tune SegFormer on LoveDA", ["scripts/finetune_segformer.py", "--minutes", "45" if a.full else "25"])
    step("4/6 restoration experiment", ["scripts/run_experiment.py", "--n", "24" if a.full else "12"])
    step("5/6 Sentinel-2 change detection demo", ["scripts/change_demo.py"])
    step("6/6 figures", ["scripts/make_figures.py"])
    log("ALL DONE. Results: outputs/experiment/results.json, figures: docs/figures/")


if __name__ == "__main__":
    main()
