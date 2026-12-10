"""Boundary-weighted BCE and IoU at valid RGB content pixels."""

from torch.nn import functional as F

from data.spectral import CONTENT_HW


def structure_loss(logits, mask):
    weight = 1 + 5 * (F.avg_pool2d(mask, 31, stride=1, padding=15) - mask).abs()
    bce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    bce = (weight * bce).sum((1, 2, 3)) / weight.sum((1, 2, 3))
    p = logits.sigmoid()
    intersection = (p * mask * weight).sum((1, 2, 3))
    union = ((p + mask) * weight).sum((1, 2, 3))
    return (bce + 1 - (intersection + 1) / (union - intersection + 1)).mean()


def content_view(tensor, flip, content_hw=CONTENT_HW):
    dims = ([-1] if flip & 1 else []) + ([-2] if flip & 2 else [])
    if dims:
        tensor = tensor.flip(dims)
    return tensor[..., : content_hw[0], : content_hw[1]]
