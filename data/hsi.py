"""Full-spectrum baseline inputs on the common content area."""

import numpy as np
import torch
from torch.nn import functional as F

from data.geometry import sizes
from data.io import load_cube, load_image, read_manifest
from data.spectral import pad_canvas


class SpectrumDataset:
    def __init__(self, args, flip=False):
        self.rows = read_manifest(args.manifest, args.split)
        self.size, self.canvas = sizes(args.method)
        self.flip = args.augment and args.split == "train" and flip

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        mask = np.asarray(load_image(row, "mask"), dtype=np.float32) / 255
        cube = load_cube(row)
        if len(cube) == 400:
            # HyperCOD scene 22: average adjacent band pairs onto the 200-band grid.
            parts = []
            for i in range(0, 400, 8):
                pairs = cube[i : i + 8].astype(np.float32).reshape(4, 2, *cube.shape[1:])
                parts.append(area_resize(pairs.mean(1), self.size))
            image = np.concatenate(parts)
        else:
            image = area_resize(cube, self.size)
        label = F.interpolate(
            torch.from_numpy(mask)[None, None], size=self.size, mode="nearest"
        )[0]
        image = torch.from_numpy(image)
        if self.flip and np.random.random() < 0.5:
            image, label = image.flip([-1]), label.flip([-1])
        return dict(cube=pad_canvas(image, self.canvas), mask=(label > 0.5).float())


def area_resize(cube, size):
    """Area-average in band chunks to bound float32 working memory."""
    output = np.empty((cube.shape[0], *size), dtype=np.float32)
    for start in range(0, cube.shape[0], 8):
        chunk = torch.from_numpy(np.array(cube[start : start + 8], dtype=np.float32))
        output[start : start + 8] = F.interpolate(chunk[None], size=size, mode="area")[
            0
        ].numpy()
    return output
