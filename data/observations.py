"""Selected measurements in the predictor's training coordinates."""

import json

import numpy as np
import torch

from .spectral import CANVAS_HW, CONTENT_HW, resized_spectrum, rgb_image
from .residual import band_residuals


def observations(row, bands, cfg, rgb=None):
    """Scaled raw bands and their RGB residuals, K×2×canvas."""
    if not bands:
        return torch.empty(0, 2, *CANVAS_HW)
    cache = scene_folder(cfg, row) / "measurements.npy"
    if cache.is_file():
        pair = torch.from_numpy(np.load(cache, mmap_mode="r")[bands].copy())
    else:
        pair = raw_measurements(row, bands, rgb)
    return pair / cfg["intensity_scale"]


def raw_measurements(row, bands, rgb=None):
    raw = resized_spectrum(row, bands)
    height, width = CONTENT_HW
    rgb = rgb_image(row) if rgb is None else rgb
    residual = torch.zeros_like(raw)
    residual[:, :height, :width] = (
        band_residuals(raw[:, :height, :width], rgb[:, :height, :width]).half().float()
    )
    return torch.stack((raw, residual), dim=1)


def scene_folder(cfg, row):
    return cfg["work_dir"] / "data" / row["split"] / str(row["scene_id"])


def read_feature(cfg, row, name, weights):
    """Cached RGB or SAM3 features, if they were computed from the current weights."""
    folder = scene_folder(cfg, row)
    feature = folder / (name + ".npy")
    metadata = folder / "features.json"
    if feature.is_file() and metadata.is_file():
        recorded = json.loads(metadata.read_text())
        key = "sam3" if name == "vit" else "rgb"
        if recorded.get(key) == [str(weights), weights.stat().st_mtime_ns]:
            return torch.from_numpy(np.load(feature))
    return None
