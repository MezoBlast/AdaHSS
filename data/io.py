"""Scene manifests and the file-to-model spatial convention.

Images, converted NPY cubes and caches on disk use the image-file axes. Model
inputs use the transposed axes, which is also the axis order of the native
MAT/H5 cubes.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def transpose_spatial(array):
    """Exchange the last two axes; maps file coordinates to model coordinates and back."""
    return array.swapaxes(-2, -1)


def load_image(row, key="rgb"):
    """Read an RGB image or gray mask in model coordinates."""
    with Image.open(row[key]) as source:
        image = source.convert("RGB" if key == "rgb" else "L")
    return image.transpose(Image.TRANSPOSE)


def load_cube(row):
    """Read a full-band cube as CHW in model coordinates, preserving dtype."""
    path = Path(row["cube"])
    if path.suffix == ".npy":
        return transpose_spatial(np.load(path, mmap_mode="r"))
    # Raw MAT/H5 cubes are read only when data.prepare converts them.
    import h5py
    import hdf5plugin  # noqa: F401 - registers the HDF5 compression filters
    from scipy.io import loadmat

    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as handle:
            return handle[row["cube_key"]][:]
    return loadmat(path)[row["cube_key"]]


def load_cube_bands(row, bands):
    """Read the listed bands of a converted NPY cube as KHW in model coordinates."""
    return transpose_spatial(np.load(row["cube"], mmap_mode="r")[bands])


def read_manifest(path, split):
    lines = Path(path).read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [row for row in rows if row["split"] == split]


def indexed_images(folder):
    return {
        path.stem: path
        for path in sorted(Path(folder).iterdir())
        if path.suffix.lower() in IMAGE_EXTENSIONS
    }


def build_manifest(dataset, root, split, ids=None):
    root = Path(root).resolve()
    if dataset == "hypercod":
        base = root / split
        rgb_dir, mask_dir = base / "RGB", base / "GT"
    else:
        base = root
        rgb_dir, mask_dir = base / "color", base / "ground_truth"
    rgb, masks = indexed_images(rgb_dir), indexed_images(mask_dir)
    rows = []
    for scene in ids if ids is not None else sorted(rgb):
        cube = next(
            path
            for ext in (".npy", ".mat", ".h5")
            if (path := base / "hyperspectral" / f"{scene}{ext}").is_file()
        )
        rows.append(
            dict(
                dataset=dataset,
                scene_id=scene,
                split=split,
                rgb=str(rgb[scene]),
                mask=str(masks[scene]),
                cube=str(cube),
                cube_key="hypercube" if dataset == "hypercod" else "dataset",
            )
        )
    return rows
