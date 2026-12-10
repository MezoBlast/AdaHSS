"""Prepare both datasets using the same scene and coordinate conventions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.io import build_manifest, load_cube, read_manifest, transpose_spatial
from data.observations import raw_measurements, scene_folder
from data.spectral import flip_canvas, rgb_image
from predictor.sam3_unet import load_rgb, pure_trunk
from settings import manifest, read_config

SPLITS = Path(__file__).resolve().parents[1] / "configs" / "splits"
# HSOD-BIT-V2 scenes whose masks are stored rotated 90° clockwise.
ROTATED = {*range(352, 366), 367}


def convert_cube(row, directory):
    """Store a MAT/H5 cube as a float16 NPY in image-file coordinates."""
    if Path(row["cube"]).suffix == ".npy":
        return
    path = directory / (row["scene_id"] + ".npy")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        cube = transpose_spatial(load_cube(row))
        tmp = path.with_suffix(".partial.npy")
        converted = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.float16, shape=cube.shape
        )
        for start in range(0, len(cube), 8):
            converted[start : start + 8] = cube[start : start + 8]
        del converted
        tmp.replace(path)
    row["cube"] = str(path)


def cache_features(cfg, device, limit=None):
    """Store scaled-band inputs and frozen RGB and SAM3 features for every scene."""
    rgb_model = load_rgb(cfg["rgb_checkpoint"], device).eval()
    trunk = pure_trunk(cfg["sam3_weights"], device)
    with torch.no_grad():
        for split in ("train", "test"):
            for row in read_manifest(manifest(cfg, split), split)[:limit]:
                folder = scene_folder(cfg, row)
                folder.mkdir(parents=True, exist_ok=True)
                rgb = rgb_image(row)
                spectrum = folder / "measurements.npy"
                if not spectrum.exists():
                    tmp = folder / "measurements.partial.npy"
                    mapped = np.lib.format.open_memmap(
                        tmp,
                        mode="w+",
                        dtype=np.float32,
                        shape=(200, 2, *rgb.shape[-2:]),
                    )
                    for i in range(0, 200, 8):
                        mapped[i : i + 8] = raw_measurements(
                            row, list(range(i, i + 8)), rgb
                        ).numpy()
                    del mapped
                    tmp.replace(spectrum)
                info = folder / "features.json"
                info.unlink(missing_ok=True)
                for flip in range(4 if split == "train" else 1):
                    x = flip_canvas(rgb, flip)[None].to(device)
                    feature = rgb_model.encode_rgb(x)[0]
                    np.save(folder / f"rgb_{flip}.npy", feature.float().cpu().numpy())
                with torch.autocast(
                    torch.device(device).type,
                    dtype=torch.bfloat16,
                    enabled=torch.device(device).type == "cuda",
                ):
                    feature = trunk(rgb[None].to(device))[-1][0]
                np.save(folder / "vit.npy", feature.half().cpu().numpy())
                info.write_text(
                    json.dumps(
                        {
                            key: [str(path), path.stat().st_mtime_ns]
                            for key, path in (
                                ("rgb", cfg["rgb_checkpoint"]),
                                ("sam3", cfg["sam3_weights"]),
                            )
                        }
                    )
                )
                print(f"cached {split}/{row['scene_id']}", flush=True)


def prepare(cfg):
    for split in ("train", "test"):
        ids = None
        if cfg["dataset"] == "hsod-bit-v2":
            ids = (SPLITS / (split + "_ids.txt")).read_text().split()
        rows = build_manifest(cfg["dataset"], cfg["data_root"], split, ids)
        path = manifest(cfg, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        for row in rows:
            convert_cube(row, path.parent / split / "cubes")
            if cfg["dataset"] == "hsod-bit-v2" and int(row["scene_id"]) in ROTATED:
                corrected = path.parent / "aligned_masks" / (row["scene_id"] + ".png")
                corrected.parent.mkdir(exist_ok=True)
                with Image.open(row["mask"]) as image:
                    image.transpose(Image.ROTATE_90).save(corrected)
                row.update(
                    source_mask=row["mask"],
                    mask=str(corrected),
                    mask_rotation_ccw_degrees=90,
                )
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"{split}: {len(rows)} scenes -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=("manifest", "cache"), default="manifest")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--limit", type=int, help="Cache at most this many scenes per split"
    )
    args = parser.parse_args()
    cfg = read_config(args.config)
    if args.stage == "manifest":
        prepare(cfg)
    else:
        cache_features(cfg, args.device, args.limit)
