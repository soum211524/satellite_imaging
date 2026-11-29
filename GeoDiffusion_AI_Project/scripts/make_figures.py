"""Turn outputs/experiment/*.json into the figures and tables used in the report."""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from common import EXP_DIR, FIG_DIR, log  # noqa: E402

DEG = ["noise", "blur", "haze", "lowres"]
DEG_LABEL = {"noise": "Noise (σ=25)", "blur": "Blur (σ=2.5 px)", "haze": "Haze / thin cloud", "lowres": "Low resolution (¼)"}
METHODS = ["degraded", "classical", "diffusion"]
COL = {"clean": "#2b2b2b", "degraded": "#c0504d", "classical": "#4f81bd", "diffusion": "#2e8b57"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def bar_metric(res, key_fn, ylabel, fname, title=None):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(DEG))
    wdt = 0.26
    for i, m in enumerate(METHODS):
        vals = [key_fn(res["conditions"][f"{d}/{m}"]) for d in DEG]
        b = ax.bar(x + (i - 1) * wdt, vals, wdt, label=m.capitalize(), color=COL[m])
        ax.bar_label(b, fmt="%.3f" if max(vals) < 2 else "%.1f", fontsize=7, padding=1)
    if "clean" in res["conditions"]:
        try:
            ax.axhline(key_fn(res["conditions"]["clean"]), color=COL["clean"], ls="--", lw=1, label="Clean image")
        except (KeyError, TypeError):
            pass
    ax.set_xticks(x, [DEG_LABEL[d] for d in DEG])
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, bbox_inches="tight")
    plt.close(fig)


def per_class_heatmap(res):
    classes = res["classes"]
    rows = ["clean"] + [f"{d}/{m}" for d in DEG for m in METHODS]
    M = np.array([[res["conditions"][r]["segformer"]["per_class_iou"][c] or np.nan for c in classes] for r in rows])
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    im = ax.imshow(M, cmap="YlGn", vmin=0, vmax=max(0.8, np.nanmax(M)))
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, label="IoU")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_perclass_iou.png", bbox_inches="tight")
    plt.close(fig)


def train_curve():
    p = EXP_DIR / "train_log.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(open(p)))
    it = np.array([int(r["iter"]) for r in rows])
    loss = np.array([float(r["loss"]) for r in rows])
    k = 25
    sm = np.convolve(loss, np.ones(k) / k, mode="valid") if len(loss) > k else loss
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.plot(it, loss, color="#bbbbbb", lw=0.6, label="per iteration")
    ax.plot(it[len(it) - len(sm):], sm, color="#2e8b57", lw=1.6, label=f"moving average ({k})")
    ax.set_xlabel("Iteration (batch of 8 crops)")
    ax.set_ylabel("Cross-entropy loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_train_loss.png", bbox_inches="tight")
    plt.close(fig)


def qualitative():
    ex = EXP_DIR / "examples"
    if not ex.exists():
        return
    names = sorted({p.name.split("_clean.png")[0] for p in ex.glob("*_clean.png")})[:2]
    for name in names:
        for d in DEG:
            cols = [("clean", "Clean"), (f"{d}_degraded", "Degraded"), (f"{d}_classical", "Classical"), (f"{d}_diffusion", "Diffusion")]
            fig, axes = plt.subplots(2, 5, figsize=(10, 4.3))
            for j, (k, t) in enumerate(cols):
                axes[0, j].imshow(Image.open(ex / f"{name}_{k}.png"))
                axes[0, j].set_title(t, fontsize=9)
                axes[1, j].imshow(Image.open(ex / f"{name}_{k}_seg.png"))
            axes[0, 4].imshow(Image.open(ex / f"{name}_clean.png"))
            axes[0, 4].set_title("Image", fontsize=9)
            axes[1, 4].imshow(Image.open(ex / f"{name}_gt.png"))
            axes[1, 4].set_title("Ground truth", fontsize=9)
            for a in axes.ravel():
                a.set_xticks([])
                a.set_yticks([])
            axes[0, 0].set_ylabel("Image")
            axes[1, 0].set_ylabel("SegFormer output")
            fig.tight_layout()
            fig.savefig(FIG_DIR / f"fig_qual_{name}_{d}.png", bbox_inches="tight")
            plt.close(fig)


def change_fig():
    c = EXP_DIR / "change"
    if not (c / "change_summary.json").exists():
        return
    s = json.loads((c / "change_summary.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
    for a, (f, t) in zip(axes, [("date_a", f"Sentinel-2 {s['date_a']}"), ("date_b", f"Sentinel-2 {s['date_b']}"),
                                ("spectral_change", "Spectral change"), ("semantic_change", "Semantic change")]):
        a.imshow(Image.open(c / f"{f}.png"))
        a.set_title(t, fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=np.array(x) / 255, label=l) for x, l in
                        [((230, 120, 20), "Vegetation loss"), ((30, 120, 255), "Water gain / flood"), ((220, 30, 30), "Urban growth")]],
               loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG_DIR / "fig_change_s2.png", bbox_inches="tight")
    plt.close(fig)
    if (c / "s2_diffusion_x4.png").exists():
        fig, axes = plt.subplots(1, 4, figsize=(11, 3.1))
        for a, (f, t) in zip(axes, [("s2_crop_10m", "Sentinel-2 crop (10 m)"), ("s2_bicubic_x4", "Bicubic ×4"),
                                    ("s2_classical_x4", "Classical ×4"), ("s2_diffusion_x4", "Diffusion ×4")]):
            a.imshow(Image.open(c / f"{f}.png"), interpolation="nearest")
            a.set_title(t, fontsize=9)
            a.set_xticks([])
            a.set_yticks([])
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig_s2_sr.png", bbox_inches="tight")
        plt.close(fig)


def main():
    rp = EXP_DIR / "results.json"
    if rp.exists():
        res = json.loads(rp.read_text())
        bar_metric(res, lambda c: c["segformer"]["miou"], "mIoU (7 classes)", "fig_miou.png")
        bar_metric(res, lambda c: c["psnr"], "PSNR (dB) vs clean", "fig_psnr.png")
        bar_metric(res, lambda c: c["ssim"], "SSIM vs clean", "fig_ssim.png")
        bar_metric(res, lambda c: c["segformer"]["building"]["f1"], "Building F1", "fig_building_f1.png")
        if "segformer_sam2" in res["conditions"]["clean"]:
            bar_metric(res, lambda c: c["segformer_sam2"]["building"]["f1"], "Building F1 (SegFormer + SAM 2)", "fig_building_f1_sam2.png")
        per_class_heatmap(res)
    train_curve()
    qualitative()
    change_fig()
    log(f"figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
