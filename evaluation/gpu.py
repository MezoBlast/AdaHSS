"""Native-resolution float64 CUDA metrics with reusable GT geometry."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as F

from evaluation.core import confusion_metrics, curve_summary, read_mask

EPS = np.finfo(np.float64).eps


def _object(values):
    mean = values.mean()
    std = values.std(unbiased=True) if values.numel() > 1 else mean.new_zeros(())
    return 2 * mean / (mean.square() + 1 + std + EPS)


def _ssim(pred, gt):
    x, y = pred.mean(), gt.mean()
    count = pred.numel()
    vx = (pred - x).square().sum() / (count - 1 + EPS)
    vy = (gt - y).square().sum() / (count - 1 + EPS)
    cov = ((pred - x) * (gt - y)).sum() / (count - 1 + EPS)
    alpha = 4 * x * y * cov
    beta = (x.square() + y.square()) * (vx + vy)
    return torch.where(alpha != 0, alpha / (beta + EPS), (beta == 0).to(pred.dtype))


def _structure(pred, gt, geometry):
    height, width = gt.shape
    total = height * width
    fraction = geometry["foreground"] / total
    if fraction == 0:
        return 1 - pred.mean()
    if fraction == 1:
        return pred.mean()
    object_score = fraction * _object(pred[gt]) + (1 - fraction) * _object(
        1 - pred[~gt]
    )
    cy, cx = geometry["centroid"]
    region = pred.new_zeros(())
    weights = [cx * cy / total, cy * (width - cx) / total, (height - cy) * cx / total]
    weights.append(1 - sum(weights))
    for (ys, xs), weight in zip(
        [
            (slice(0, cy), slice(0, cx)),
            (slice(0, cy), slice(cx, width)),
            (slice(cy, height), slice(0, cx)),
            (slice(cy, height), slice(cx, width)),
        ],
        weights,
    ):
        if weight:
            region += weight * _ssim(pred[ys, xs], gt[ys, xs].to(pred.dtype))
    return ((object_score + region) * 0.5).clamp_min(0)


def _weighted(pred, gt, geometry, nearest, importance):
    if not geometry["foreground"]:
        return pred.new_zeros(())
    error = (pred - gt.to(pred.dtype)).abs()
    propagated = torch.where(gt, error, error.flatten()[nearest.long()])
    axis = torch.arange(-3, 4, dtype=pred.dtype, device=pred.device)
    kernel = torch.exp(-axis.square() / 50)
    kernel = kernel / kernel.sum()
    smoothed = F.conv2d(
        propagated[None, None], kernel[None, None, None, :], padding=(0, 3)
    )
    smoothed = F.conv2d(smoothed, kernel[None, None, :, None], padding=(3, 0))[0, 0]
    minimum = torch.where(gt & (smoothed < error), smoothed, error)
    weighted = minimum * importance
    foreground = weighted[gt]
    tp = geometry["foreground"] - foreground.sum()
    fp = weighted[~gt].sum()
    recall = 1 - foreground.mean()
    precision = tp / (tp + fp + EPS)
    return 2 * recall * precision / (recall + precision + EPS)


def _ground_truth(path, cache, scene_id):
    """The mask and its weighted-F distance maps, cached per scene for the source file."""
    path = Path(path)
    stat = path.stat()
    identity = dict(
        path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns
    )
    folder = Path(cache) / scene_id
    metadata = folder / "geometry.json"
    if metadata.exists():
        saved = json.loads(metadata.read_text())
        if saved["source"] == identity:
            arrays = [
                np.load(folder / f"{name}.npy", mmap_mode="c", allow_pickle=False)
                for name in ("mask", "nearest", "importance")
            ]
            return *arrays, saved
    gt = read_mask(path)
    foreground = int(gt.sum())
    centroid = (
        (np.argwhere(gt).mean(axis=0).round().astype(int) + 1).tolist()
        if foreground
        else [0, 0]
    )
    if foreground:
        distance, indices = distance_transform_edt(~gt, return_indices=True)
        nearest = (indices[0] * gt.shape[1] + indices[1]).astype(np.int32)
        importance = np.where(gt, 1.0, 2 - np.exp(np.log(0.5) / 5 * distance))
    else:
        nearest = np.zeros(gt.shape, np.int32)
        importance = np.ones(gt.shape, np.float64)
    geometry = dict(
        source=identity, foreground=foreground, centroid=centroid, shape=list(gt.shape)
    )
    folder.mkdir(parents=True, exist_ok=True)
    for name, array in [("mask", gt), ("nearest", nearest), ("importance", importance)]:
        np.save(folder / f"{name}.npy", array, allow_pickle=False)
    metadata.write_text(json.dumps(geometry) + "\n")
    return gt, nearest, importance, geometry


def _divide(numerator, denominator):
    return torch.where(
        denominator != 0, numerator / denominator, torch.zeros_like(numerator)
    )


def _fmeasure(tp, fp, foreground, beta):
    precision = _divide(tp, tp + fp)
    recall = _divide(tp, torch.full_like(tp, foreground))
    return _divide((1 + beta) * precision * recall, beta * precision + recall)


def _curves(pred, gt, foreground):
    # Integer-valued bins reproduce PySODMetrics' uint8 threshold histogram.
    values = (pred * 255).to(torch.uint8).to(torch.int16) + gt.to(torch.int16) * 256
    histogram = torch.histc(values.float(), bins=512, min=0, max=512).to(torch.float64)
    fp = histogram[:256].flip(0).cumsum(0)
    tp = histogram[256:].flip(0).cumsum(0)
    count = pred.numel()
    positive = tp + fp
    negative = count - positive
    if foreground == 0:
        enhanced = negative
    elif foreground == count:
        enhanced = positive
    else:
        fn = foreground - tp
        tn = negative - fn
        mean_pred = positive / count
        mean_gt = foreground / count
        enhanced = torch.zeros_like(tp)
        for size, a, b in [
            (tp, 1 - mean_pred, 1 - mean_gt),
            (fp, 1 - mean_pred, -mean_gt),
            (fn, -mean_pred, 1 - mean_gt),
            (tn, -mean_pred, -mean_gt),
        ]:
            alignment = 2 * a * b / (a.square() + b * b + EPS)
            enhanced += size * (alignment + 1).square() / 4
    return {
        "F_beta0.3": _fmeasure(tp, fp, foreground, 0.3),
        "F1_beta1": _fmeasure(tp, fp, foreground, 1.0),
        "E": enhanced / (count - 1 + EPS),
    }


@torch.no_grad()
def evaluate_prediction(probability, mask_path, scene_id, cache, threshold=0.5):
    """All metrics of a float64 probability map on the GT resolution."""
    gt, nearest, importance, geometry = _ground_truth(mask_path, cache, scene_id)
    pred = torch.as_tensor(probability, dtype=torch.float64, device="cuda")
    mask = torch.as_tensor(gt, device="cuda")
    binary = pred >= threshold
    tp = int((binary & mask).sum())
    fp = int(binary.sum()) - tp
    fn = geometry["foreground"] - tp
    tn = pred.numel() - geometry["foreground"] - fp
    counts = dict(TP=tp, FP=fp, FN=fn, TN=tn)
    scores = dict(
        MAE=float((pred - mask.double()).abs().mean()), **confusion_metrics(counts)
    )
    sm = _structure(pred, mask, geometry)
    weighted = _weighted(
        pred,
        mask,
        geometry,
        torch.as_tensor(nearest, device="cuda"),
        torch.as_tensor(importance, device="cuda"),
    )
    curves = {
        key: value.cpu().numpy()
        for key, value in _curves(pred, mask, geometry["foreground"]).items()
    }
    adaptive = pred >= torch.clamp(2 * pred.mean(), max=1)
    adp_tp = (adaptive & mask).sum().double()
    adp_fp = adaptive.sum().double() - adp_tp
    scores.update(
        Smeasure=float(sm),
        wF_beta1=float(weighted),
        **{"adpF_beta0.3": float(_fmeasure(adp_tp, adp_fp, geometry["foreground"], 0.3))},
    )
    scores.update(curve_summary(curves))
    return scores
