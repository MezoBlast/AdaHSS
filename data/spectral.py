"""RGB and selected-band inputs on the model canvas."""

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from data.io import load_cube_bands, load_image, transpose_spatial

CONTENT_HW = (336, 455)
CANVAS_HW = (336, 462)
NUM_BANDS = 200


def wavelength_grid(device="cpu"):
    """Nominal 400–1000 nm coordinates recorded in the dataset manifests."""
    return torch.linspace(400.0, 1000.0, NUM_BANDS, dtype=torch.float32).to(device)


def flip_canvas(tensor, flip=0):
    """Flip a padded canvas: bit 0 is horizontal, bit 1 is vertical."""
    axes = ([-1] if flip & 1 else []) + ([-2] if flip & 2 else [])
    return tensor.flip(axes) if axes else tensor


def pad_canvas(tensor, canvas=CANVAS_HW):
    height, width = tensor.shape[-2:]
    return F.pad(
        tensor, (0, canvas[1] - width, 0, canvas[0] - height), mode="replicate"
    )


def rgb_image(row):
    """Resized, ImageNet-normalized RGB on the canvas."""
    rgb = load_image(row, "rgb").resize(CONTENT_HW[::-1], Image.Resampling.BILINEAR)
    rgb = (
        torch.from_numpy(np.array(rgb, copy=True).transpose(2, 0, 1))
        .float()
        .div_(255.0)
    )
    mean = rgb.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = rgb.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    return pad_canvas((rgb - mean) / std)


def rgb_and_mask(row):
    rgb = rgb_image(row)
    mask = load_image(row, "mask").resize(CONTENT_HW[::-1], Image.Resampling.BICUBIC)
    mask = torch.from_numpy(np.array(mask, copy=True))[None].float().div_(255.0)
    return rgb, pad_canvas(mask)


def load_selected_bands(row, bands):
    """Read target-grid bands, linearly interpolating the 400-band HyperCOD scene 22."""
    native = np.load(row["cube"], mmap_mode="r").shape[0]
    if native == NUM_BANDS:
        return load_cube_bands(row, bands).astype(np.float32, copy=False)
    positions = np.asarray(bands, dtype=np.float64) * (native - 1) / (NUM_BANDS - 1)
    lower, upper = np.floor(positions).astype(int), np.ceil(positions).astype(int)
    needed = np.unique(np.concatenate((lower, upper)))
    source = load_cube_bands(row, needed.tolist()).astype(np.float32, copy=False)
    weight = (positions - lower).astype(np.float32)[:, None, None]
    low_values = source[np.searchsorted(needed, lower)]
    high_values = source[np.searchsorted(needed, upper)]
    return low_values * (1 - weight) + high_values * weight


def resized_spectrum(row, bands, chunk_size=8):
    """Read selected bands and area-average them to the content rectangle."""
    output = torch.empty((len(bands), *CANVAS_HW), dtype=torch.float32)
    for start in range(0, len(bands), chunk_size):
        source = torch.from_numpy(
            load_selected_bands(row, bands[start : start + chunk_size])
        )[None]
        output[start : start + source.shape[1]] = pad_canvas(
            F.interpolate(source, CONTENT_HW, mode="area")
        )[0]
    return output


def original_probability(probability, row):
    """Resize a 1×1×H×W content-area probability to the original GT file."""
    image = load_image(row, "rgb")
    probability = F.interpolate(
        probability.to(torch.float64),
        (image.height, image.width),
        mode="bilinear",
        align_corners=False,
    )
    probability = transpose_spatial(probability)[0, 0]
    if row.get("mask_rotation_ccw_degrees") == 90:
        probability = torch.rot90(probability, -1, (-2, -1))
    return probability


def restore_probability(logits, row):
    """Map canvas logits to probabilities on the original GT file."""
    content = logits.to(torch.float64)[..., : CONTENT_HW[0], : CONTENT_HW[1]]
    return original_probability(content.sigmoid(), row)
