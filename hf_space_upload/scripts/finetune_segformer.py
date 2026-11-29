"""Fine-tune SegFormer-B0 on the LoveDA training subset - CPU friendly, time-capped.

Start: nvidia/segformer-b0-finetuned-ade-512-512 (ImageNet + ADE20K pretrained).
The 150-class decode head is replaced by a 7-class LoveDA head.
Training: random 256x256 crops of the 512x512 images, flips/rot90, AdamW
(encoder lr 6e-5, head lr 6e-4), poly LR decay, batch 8, cross-entropy ignoring nodata.
Stops at --minutes (default 45) or --max-iters, whichever comes first.
Writes models/segformer-b0-loveda/ and outputs/experiment/train_log.csv.
"""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import EXP_DIR, LOVEDA_DIR, ROOT, log
from backend.app.config import resolve_model
from backend.app.services.segmentation import CLASSES


def load_split(part):
    ims = sorted((LOVEDA_DIR / part / "images").glob("*.png"))
    X = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in ims])
    Y = np.stack([np.asarray(Image.open(LOVEDA_DIR / part / "masks" / p.name)) for p in ims]).astype(np.int64)
    Y = np.where(Y == 0, 255, Y - 1)  # LoveDA: 0 = no-data, 1..7 = classes
    return X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--max-iters", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    a = ap.parse_args()

    out_dir = ROOT / "models" / "segformer-b0-loveda"
    if (out_dir / "config.json").exists():
        log("fine-tuned SegFormer already exists - skipping (delete models/segformer-b0-loveda to retrain)")
        return
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    X, Y = load_split("train")
    log(f"fine-tuning SegFormer-B0 on {len(X)} LoveDA images, budget {a.minutes} min")
    id2label = dict(enumerate(CLASSES))
    model = SegformerForSemanticSegmentation.from_pretrained(
        resolve_model("nvidia/segformer-b0-finetuned-ade-512-512"), num_labels=len(CLASSES),
        id2label=id2label, label2id={v: k for k, v in id2label.items()}, ignore_mismatched_sizes=True)
    model.train()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    head = [p for n, p in model.named_parameters() if n.startswith("decode_head")]
    enc = [p for n, p in model.named_parameters() if not n.startswith("decode_head")]
    opt = torch.optim.AdamW([{"params": enc, "lr": 6e-5}, {"params": head, "lr": 6e-4}], weight_decay=0.01)
    base = [g["lr"] for g in opt.param_groups]

    t0, it, c = time.time(), 0, a.crop
    rows = []
    while True:
        el = (time.time() - t0) / 60
        if el >= a.minutes or it >= a.max_iters:
            break
        idx = np.random.randint(0, len(X), a.batch)
        xs, ys = [], []
        for i in idx:
            y0, x0 = np.random.randint(0, 512 - c + 1, 2)
            xi, yi = X[i, y0:y0 + c, x0:x0 + c], Y[i, y0:y0 + c, x0:x0 + c]
            k = np.random.randint(4)
            xi, yi = np.rot90(xi, k), np.rot90(yi, k)
            if np.random.rand() < 0.5:
                xi, yi = xi[:, ::-1], yi[:, ::-1]
            xs.append(np.ascontiguousarray(xi))
            ys.append(np.ascontiguousarray(yi))
        xb = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float() / 255
        xb = (xb - mean) / std
        yb = torch.from_numpy(np.stack(ys))
        frac = min(el / a.minutes, it / a.max_iters)
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * (1 - frac) ** 0.9
        loss = model(pixel_values=xb, labels=yb).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        it += 1
        rows.append((it, round(el, 2), loss.item()))
        if it % 25 == 0:
            log(f"  iter {it}  {el:.1f} min  loss {np.mean([r[2] for r in rows[-25:]]):.3f}")

    model.eval()
    model.save_pretrained(out_dir)
    SegformerImageProcessor(do_resize=False).save_pretrained(out_dir)
    with open(EXP_DIR / "train_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter", "minutes", "loss"])
        w.writerows(rows)
    (out_dir / "training_info.txt").write_text(
        f"iterations={it}\nminutes={(time.time() - t0) / 60:.1f}\nbatch={a.batch}\ncrop={c}\n"
        f"train_images={len(X)}\ninit=nvidia/segformer-b0-finetuned-ade-512-512\n")
    log(f"saved fine-tuned model to {out_dir} after {it} iterations")


if __name__ == "__main__":
    main()
