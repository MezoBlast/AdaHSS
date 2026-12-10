"""Train a segmentation method on the split specified by the dataset config."""

import argparse
import importlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from data.io import read_manifest
from settings import manifest, read_config, save_weights, seed_all
from predictor.schedule import BaselineSchedule

RECIPES = json.loads(Path(__file__).with_name("recipes.json").read_text())


def baseline(cfg, method, split, device, *, augment=True):
    recipe = RECIPES[method]
    path = manifest(cfg, split)
    args = SimpleNamespace(
        method=method,
        manifest=str(path),
        split=split,
        augment=augment,
        size=336,
        device=device,
        batch_size=recipe["batch"],
        train_samples=len(read_manifest(path, split)),
        weights=str(
            cfg["sam3_weights"]
            if method == "sam3_unet"
            else cfg["pretrained_dir"] / recipe["weights"]
        ),
        spectral_weights=str(
            cfg["pretrained_dir"] / "spec-vit-base-ultra-checkpoint-1599.pth"
        ),
    )
    session = importlib.import_module("predictor." + method).Session(args)
    return session, session.dataset(args)


def batches_to_device(batch, device):
    return {name: tensor.to(device) for name, tensor in batch.items()}


def train_baseline(cfg, method, device, batch_size=None):
    recipe = RECIPES[method]
    session, dataset = baseline(cfg, method, "train", device)
    per_update = recipe["batch"] * recipe["accumulation"]
    plan = dict(
        method=method,
        images_per_update=per_update,
        total_updates=150 * math.ceil(len(dataset) / per_update),
    )
    schedule = BaselineSchedule(session, plan)
    loader = DataLoader(
        dataset,
        batch_size=batch_size or recipe["batch"],
        shuffle=True,
        generator=torch.Generator().manual_seed(2026),
    )

    def count_update(optimizer, args, kwargs):
        schedule.completed += 1

    session.optimizer.register_step_post_hook(count_update)
    for epoch in range(1, 151):
        schedule.epoch_start(epoch)
        seen = 0
        for values in loader:
            values = batches_to_device(values, device)
            # The last update of an epoch may hold fewer images.
            schedule.batch_rates(
                min(per_update, len(dataset) - (seen // per_update) * per_update)
            )
            result = session.step(values)
            seen += len(next(iter(values.values())))
            if not math.isfinite(result["loss"]):
                raise FloatingPointError(f"Nonfinite loss for {method}")
        schedule.epoch_end()
    save_weights(
        cfg["work_dir"] / method / "model.pt",
        dict(model=session.model.state_dict(), epoch=150),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=[*RECIPES, "adahss"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = read_config(args.config)
    seed_all()
    if args.method == "adahss":
        # Imported on demand: the CUDA 11.8 baselines run without the SAM3 stack.
        from predictor.adahss import train_predictor

        train_predictor(cfg, args.device)
    else:
        train_baseline(cfg, args.method, args.device)


if __name__ == "__main__":
    main()
