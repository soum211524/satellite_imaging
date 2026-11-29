"""Evaluation metrics (FR-14, NFR-04)."""
from __future__ import annotations

import numpy as np


def confusion(pred: np.ndarray, truth: np.ndarray, n_classes: int, ignore: int = 255) -> np.ndarray:
    valid = truth != ignore
    p = pred[valid].astype(np.int64)
    t = truth[valid].astype(np.int64)
    return np.bincount(t * n_classes + p, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def iou_from_confusion(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, tp / denom, np.nan)


def segmentation_iou(pred, truth, n_classes=7, ignore=255):
    """Per-class IoU and mean IoU (classes absent from both pred and truth are skipped)."""
    iou = iou_from_confusion(confusion(pred, truth, n_classes, ignore))
    return {"per_class": [None if np.isnan(v) else float(v) for v in iou], "miou": float(np.nanmean(iou))}


def binary_prf(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray | None = None):
    pred, truth = pred.astype(bool), truth.astype(bool)
    if valid is not None:
        pred, truth = pred[valid], truth[valid]
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


# kept for the original API
def binary_precision_recall(pred, truth):
    r = binary_prf(pred, truth)
    return {"precision": r["precision"], "recall": r["recall"]}


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))
