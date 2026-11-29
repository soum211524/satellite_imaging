"""PDF version of a run's report (FR-11, FR-13). Uses matplotlib only, so no extra dependency."""
from __future__ import annotations

import io
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from PIL import Image  # noqa: E402

INK, RED, TEAL, GREY = "#14213D", "#B3202E", "#1F7A8C", "#55657E"
A4 = (8.27, 11.69)


def _page(pdf, title):
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.955, "GeoDiffusion AI", fontsize=9, color=GREY)
    fig.text(0.07, 0.925, title, fontsize=17, weight="bold", color=INK)
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.915, 0.915], color=RED, lw=1.5))
    return fig


def _img(fig, path, rect, label):
    ax = fig.add_axes(rect)
    ax.imshow(Image.open(path))
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(label, fontsize=10, color=INK, loc="left")


def _table(fig, rows, top, left=0.07, col=0.38, size=10):
    y = top
    for k, v in rows:
        fig.text(left, y, k, fontsize=size, color=GREY)
        fig.text(left + col, y, str(v), fontsize=size, color=INK)
        y -= 0.024
    return y


def build_pdf(run_dir: Path) -> bytes:
    res = json.loads((run_dir / "run.json").read_text())
    q, r = res["quality"], res["restoration"]
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = _page(pdf, "Analysis report")
        sc = res["scene"]
        y = _table(fig, [("Image", sc["filename"]), ("Size", f'{sc["width"]} x {sc["height"]} px, {sc["bands"]} band(s)'),
                         ("Coordinate system", sc.get("crs") or "not georeferenced"),
                         ("Restoration", f'{r["method"]}, branch "{r["branch"]}", {r["seconds"]} s'),
                         ("Total time", f'{res.get("seconds_total")} s')], 0.88)
        fig.text(0.07, y - 0.012, "Image quality", fontsize=12, weight="bold", color=INK)
        _table(fig, [("Blur (Laplacian variance)", f'{q["blur_score"]}  {"flagged" if q["blur_flag"] else "ok"}'),
                     ("Noise sigma", f'{q["noise_score"]}  {"flagged" if q["noise_flag"] else "ok"}'),
                     ("Haze (dark channel)", f'{q["haze_score"]}  {"flagged" if q["haze_flag"] else "ok"}'),
                     ("Cloud fraction", f'{q["cloud_score"]}  {"flagged" if q["cloud_flag"] else "ok"}'),
                     ("Selected branch", q["branch"])], y - 0.045)
        _img(fig, run_dir / "raw.png", [0.07, 0.10, 0.41, 0.41], "Original")
        _img(fig, run_dir / "enhanced.png", [0.52, 0.10, 0.41, 0.41], "Restored")
        pdf.savefig(fig)
        plt.close(fig)

        if (run_dir / "landcover.png").exists():
            fig = _page(pdf, "Land cover and infrastructure")
            lc = res.get("land_cover", {})
            _img(fig, run_dir / "landcover_raw.png", [0.07, 0.50, 0.41, 0.38], "Land cover (original)")
            _img(fig, run_dir / "landcover.png", [0.52, 0.50, 0.41, 0.38], "Land cover (restored)")
            if (run_dir / "infrastructure.png").exists():
                _img(fig, run_dir / "infrastructure.png", [0.07, 0.07, 0.41, 0.38], "Buildings (red) and roads (yellow)")
            fr = sorted(lc.get("fractions", {}).items(), key=lambda kv: -kv[1])
            fig.text(0.52, 0.43, "Share of image (restored)", fontsize=11, weight="bold", color=INK)
            _table(fig, [(k.capitalize(), f"{100 * v:.1f} %") for k, v in fr], 0.40, left=0.52, col=0.22)
            inf = res.get("infrastructure") or {}
            if "building_objects" in inf:
                _table(fig, [("Building objects", inf["building_objects"]), ("Road segments", inf["road_objects"])], 0.20, left=0.52, col=0.22)
            fig.text(0.07, 0.035, f'Model: {lc.get("model", "")}', fontsize=8, color=GREY)
            pdf.savefig(fig)
            plt.close(fig)

        fig = _page(pdf, "Written summary")
        text = (run_dir / "report.md").read_text(encoding="utf-8") if (run_dir / "report.md").exists() else ""
        y = 0.88
        for line in text.splitlines():
            line = line.replace("**", "").strip()
            if not line:
                y -= 0.008
                continue
            head = line.startswith("#")
            line = line.lstrip("#").strip()
            for part in textwrap.wrap(line, 95 if not head else 70) or [""]:
                fig.text(0.07, y, part, fontsize=12 if head else 9.5, weight="bold" if head else "normal", color=INK)
                y -= 0.026 if head else 0.019
            if y < 0.06:
                pdf.savefig(fig)
                plt.close(fig)
                fig = _page(pdf, "Written summary (contd.)")
                y = 0.88
        fig.text(0.07, 0.035, f'Written by: {res.get("report_provider")}', fontsize=8, color=GREY)
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()
