"""Raw-vs-enhanced experiment (SRS 3.1.1, 4.5; FR-14).

For each LoveDA test image (clean, with ground truth):
  for each degradation d in {noise, blur, haze, lowres}:
      degraded  = degrade(clean, d)
      classical = ClassicalRestorer(degraded, branch(d))
      diffusion = DiffusionRestorer(degraded, branch(d))
  run SegFormer on clean / degraded / classical / diffusion, optionally SAM 2 refinement,
  and score against the ground truth.

Restoration uses the *known* branch for each degradation so the restorers are compared
fairly; the quality-assessment module's routing accuracy is reported separately.
Results are cached per image (records.jsonl) so an interrupted run resumes.
"""
import argparse
import json
import time

import numpy as np
from PIL import Image

from common import EXP_DIR, LOVEDA_DIR, hardware_info, log, save_json
from backend.app.config import CONFIG
from backend.app.services.degrade import BRANCH_FOR, DEGRADATIONS, degrade
from backend.app.services.evaluation import binary_prf, confusion, iou_from_confusion, psnr, ssim
from backend.app.services.quality import quality_assessment
from backend.app.services.restoration import ClassicalRestorer, DiffusionRestorer
from backend.app.services.segmentation import CLASSES, colorize_mask, segment

N_CLS = len(CLASSES)
BUILDING, ROAD = 1, 2


def load_test(n):
    ims = sorted((LOVEDA_DIR / "test" / "images").glob("*.png"))
    # interleave urban / rural so any prefix is balanced
    u = [p for p in ims if p.name.startswith("U_")]
    r = [p for p in ims if p.name.startswith("R_")]
    order = [x for pair in zip(u, r) for x in pair] + u[len(r):] + r[len(u):]
    out = []
    for p in order[:n]:
        x = np.asarray(Image.open(p).convert("RGB"))
        y = np.asarray(Image.open(LOVEDA_DIR / "test" / "masks" / p.name)).astype(np.int64)
        out.append((p.stem, x, np.where(y == 0, 255, y - 1).astype(np.uint8)))
    return out


def score(pred, gt):
    cm = confusion(pred, gt, N_CLS)
    valid = gt != 255
    return {"cm": cm.tolist(),
            "building": binary_prf(pred == BUILDING, gt == BUILDING, valid),
            "road": binary_prf(pred == ROAD, gt == ROAD, valid)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24, help="number of test images")
    ap.add_argument("--steps", type=int, default=CONFIG["diffusion"]["steps"])
    ap.add_argument("--no-sam2", action="store_true")
    ap.add_argument("--save-examples", type=int, default=4)
    a = ap.parse_args()

    data = load_test(a.n)
    log(f"experiment on {len(data)} LoveDA test images, degradations={DEGRADATIONS}, diffusion steps={a.steps}")
    classical, diffusion = ClassicalRestorer(), DiffusionRestorer(steps=a.steps)
    sam = None
    if not a.no_sam2 and CONFIG["sam2"]["enabled"]:
        try:
            from backend.app.services.sam2_extract import Sam2Extractor, refine_mask
            sam = Sam2Extractor()
        except Exception as e:
            log(f"SAM 2 not available ({e}); continuing without it")

    rec_path = EXP_DIR / "records.jsonl"
    done = {}
    if rec_path.exists():
        for line in rec_path.read_text().splitlines():
            r = json.loads(line)
            done[r["image"]] = r
    ex_dir = EXP_DIR / "examples"
    ex_dir.mkdir(exist_ok=True)
    model_name = None
    t_start = time.time()

    for k, (name, clean, gt) in enumerate(data):
        if name in done:
            continue
        t_img = time.time()
        rec = {"image": name, "domain": "urban" if name.startswith("U_") else "rural", "conditions": {}}

        def analyse(img, cond):
            nonlocal model_name
            t = time.time()
            pred, model_name = segment(img)
            entry = {"seg_s": round(time.time() - t, 3), "segformer": score(pred, gt)}
            if sam is not None:
                t = time.time()
                refined = refine_mask(pred, sam.extract(img, pred))
                entry["sam2_s"] = round(time.time() - t, 3)
                entry["segformer_sam2"] = score(refined, gt)
            if k < a.save_examples:
                Image.fromarray(img).save(ex_dir / f"{name}_{cond}.png")
                Image.fromarray(colorize_mask(pred)).save(ex_dir / f"{name}_{cond}_seg.png")
            return entry

        rec["conditions"]["clean"] = analyse(clean, "clean")
        if k < a.save_examples:
            Image.fromarray(colorize_mask(gt)).save(ex_dir / f"{name}_gt.png")
        for d in DEGRADATIONS:
            deg = degrade(clean, d, seed=k)
            q = quality_assessment(deg)
            br = BRANCH_FOR[d]
            rec.setdefault("routing", {})[d] = {"predicted": q["branch"], "expected": br}
            for method, restorer, img in (("degraded", None, deg),
                                          ("classical", classical, None),
                                          ("diffusion", diffusion, None)):
                t = time.time()
                if restorer is not None:
                    img = restorer.restore(deg, br, q)
                rest_s = round(time.time() - t, 3)
                e = analyse(img, f"{d}_{method}")
                e.update(psnr=round(psnr(img, clean), 3), ssim=round(ssim(img, clean), 4), restore_s=rest_s)
                rec["conditions"][f"{d}/{method}"] = e
        with open(rec_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        done[name] = rec
        el = time.time() - t_start
        left = (len(data) - k - 1) * (time.time() - t_img)
        log(f"  [{k + 1}/{len(data)}] {name} done in {time.time() - t_img:.0f}s  (~{left / 60:.0f} min left)")

    aggregate([done[n] for n, _, _ in data if n in done], model_name, a)


def _prf_from(sum_d):
    tp, fp, fn = sum_d["tp"], sum_d["fp"], sum_d["fn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def aggregate(records, model_name, args):
    conds = list(records[0]["conditions"].keys())
    res = {"n_images": len(records), "classes": CLASSES, "segformer_model": model_name,
           "diffusion": {"model": CONFIG["diffusion"]["model_id"], "steps": args.steps, "seed": CONFIG["diffusion"]["seed"]},
           "sam2_model": CONFIG["sam2"]["model_id"], "hardware": hardware_info(), "conditions": {}}
    for c in conds:
        out = {}
        for key in ("segformer", "segformer_sam2"):
            if key not in records[0]["conditions"][c]:
                continue
            cm = sum(np.array(r["conditions"][c][key]["cm"]) for r in records)
            iou = iou_from_confusion(cm)
            acc = float(np.trace(cm) / cm.sum())
            per_img = []
            for r in records:
                ci = iou_from_confusion(np.array(r["conditions"][c][key]["cm"]))
                per_img.append(float(np.nanmean(ci)))
            bsum = {k: sum(r["conditions"][c][key]["building"][k] for r in records) for k in ("tp", "fp", "fn")}
            rsum = {k: sum(r["conditions"][c][key]["road"][k] for r in records) for k in ("tp", "fp", "fn")}
            out[key] = {"miou": round(float(np.nanmean(iou)), 4), "pixel_acc": round(acc, 4),
                        "per_class_iou": {CLASSES[i]: (None if np.isnan(v) else round(float(v), 4)) for i, v in enumerate(iou)},
                        "miou_img_std": round(float(np.std(per_img)), 4), "miou_per_image": per_img,
                        "building": _prf_from(bsum), "road": _prf_from(rsum)}
        e0 = records[0]["conditions"][c]
        if "psnr" in e0:
            out["psnr"] = round(float(np.mean([r["conditions"][c]["psnr"] for r in records])), 3)
            out["ssim"] = round(float(np.mean([r["conditions"][c]["ssim"] for r in records])), 4)
            out["restore_s"] = round(float(np.mean([r["conditions"][c]["restore_s"] for r in records])), 3)
        out["seg_s"] = round(float(np.mean([r["conditions"][c]["seg_s"] for r in records])), 3)
        if "sam2_s" in e0:
            out["sam2_s"] = round(float(np.mean([r["conditions"][c]["sam2_s"] for r in records])), 3)
        res["conditions"][c] = out
    # routing accuracy of the quality-assessment module
    routing = {}
    for d in DEGRADATIONS:
        preds = [r["routing"][d]["predicted"] for r in records]
        routing[d] = {"accuracy": round(float(np.mean([p == BRANCH_FOR[d] for p in preds])), 4),
                      "predicted_counts": {p: preds.count(p) for p in set(preds)}}
    res["routing"] = routing
    # paired win/loss of diffusion vs degraded, per image (where does enhancement help or hurt?)
    wl = {}
    for d in DEGRADATIONS:
        for m in ("classical", "diffusion"):
            a = np.array(res["conditions"][f"{d}/{m}"]["segformer"]["miou_per_image"])
            b = np.array(res["conditions"][f"{d}/degraded"]["segformer"]["miou_per_image"])
            wl[f"{d}/{m}"] = {"improved": int((a > b + 0.005).sum()), "worse": int((a < b - 0.005).sum()),
                              "mean_delta": round(float(np.mean(a - b)), 4)}
    res["paired_vs_degraded"] = wl
    save_json(res, EXP_DIR / "results.json")
    log(f"results written to {EXP_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
