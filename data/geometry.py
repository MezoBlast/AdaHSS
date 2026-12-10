"""Baseline input canvases: the common content area padded to each backbone's grid."""

import math

from data.spectral import CONTENT_HW

MULTIPLE = dict(
    sam3_unet=14,
    birefnet=32,
    zoomnext=64,
    poolnet=1,
    dssn=32,
    hsi_adapter=16,
    hypersigma=8,
    dstc=16,
)


def sizes(method):
    """Content and padded canvas sizes for a method."""
    multiple = MULTIPLE[method]
    canvas = tuple(math.ceil(side / multiple) * multiple for side in CONTENT_HW)
    return CONTENT_HW, canvas


def crop_output(tensor, content, canvas):
    """Crop each output scale to its valid extent without stretching padding."""
    height, width = tensor.shape[-2:]
    valid = (
        math.ceil(height * content[0] / canvas[0]),
        math.ceil(width * content[1] / canvas[1]),
    )
    return tensor[..., : valid[0], : valid[1]]
