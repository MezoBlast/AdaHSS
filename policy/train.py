"""Train or fit one acquisition method using the dataset's frozen predictor."""

import argparse
import json
import math
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from data.io import read_manifest
from data.observations import observations
from data.spectral import CONTENT_HW, NUM_BANDS, rgb_and_mask, wavelength_grid
from evaluation.quality import Smeasure, nauc
from policy import fixed_anchor, population_greedy
from policy.adahss import AdaHSSPolicy
from policy.dime import DIME, trajectory
from policy.model import GRID, to_grid
from policy.scene import Runtime
from policy.sefa import OUT_HW, SEFA, draw_sets, forward_loss
from settings import manifest, read_config, save_weights, seed_all

# Steps, batch size, learning rate and warmup steps.
RECIPES = {
    "adahss": (64000, 64, 3e-4, 1000),
    "dime": (1500, 32, 3e-4, 100),
    "sefa": (20000, 32, 5e-4, 500),
}
MODELS = {"adahss": AdaHSSPolicy, "dime": DIME, "sefa": SEFA}
RULES = {"fixed_anchor": fixed_anchor.fit, "population_greedy": population_greedy.fit}


def target(row, device):
    return rgb_and_mask(row)[1][0, : CONTENT_HW[0], : CONTENT_HW[1]].to(device) > 0.5


class GainBank:
    """Labelled states from policy.build_bank; the loss covers each state's candidates."""

    def __init__(self, scenes, device):
        self.device = device
        self.records = [
            (scene, record) for scene in scenes for record in scene["records"]
        ]

    def loss(self, model, indices, waves):
        records = [self.records[i] for i in indices]
        width = max(len(r["bands"]) for _, r in records)
        images = torch.zeros(len(records), width, *GRID)
        band_waves = torch.zeros(len(records), width)
        mask = torch.zeros(len(records), width, dtype=torch.bool)
        candidates, targets, p_cur, p_rgb, vit = [], [], [], [], []
        for i, (scene, record) in enumerate(records):
            bands, count = record["bands"], len(record["bands"])
            if count:
                images[i, :count] = scene["images"][bands]
                band_waves[i, :count] = waves[bands].cpu()
                mask[i, :count] = True
            candidates.append(record["candidates"])
            targets.append(record["target"])
            p_cur.append(record["current"])
            p_rgb.append(scene["p_rgb"])
            vit.append(scene["vit"])
        inputs = [
            torch.stack(vit).float(),
            torch.stack(p_rgb).float(),
            torch.stack(p_cur).float(),
            images,
            band_waves,
            mask,
        ]
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            scores = model(
                *(x.to(self.device) for x in inputs),
                waves[torch.tensor(candidates, device=self.device)],
            )
        return F.huber_loss(scores.float(), torch.stack(targets).to(self.device))


class SEFAScenes:
    """SAM3 features, all band images and masks of the training scenes, loaded once."""

    def __init__(self, runtime, rows):
        self.waves = runtime.waves
        vit, images, masks = [], [], []
        for row in rows:
            view = runtime.view(row)
            bands = torch.zeros(NUM_BANDS, *GRID, dtype=torch.float16)
            for start in range(0, NUM_BANDS, 16):
                ids = list(range(start, min(start + 16, NUM_BANDS)))
                measured = observations(row, ids, runtime.cfg, view.rgb)
                bands[ids] = to_grid(measured[:, :1].to(runtime.device))[:, 0].half().cpu()
            vit.append(view.vit.cpu())
            images.append(bands)
            masks.append(target(row, "cpu"))
        self.vit, self.images, self.masks = (
            torch.cat(vit),
            torch.stack(images),
            torch.stack(masks),
        )

    def __len__(self):
        return len(self.masks)

    def loss(self, model, selected, generator):
        device = self.waves.device
        acquired = draw_sets(len(selected), 0.75, generator, device)
        selected = torch.as_tensor(selected)
        batch = SimpleNamespace(
            images=self.images[selected].to(device),
            vit=self.vit[selected].to(device),
            waves=self.waves,
        )
        targets = F.adaptive_avg_pool2d(
            self.masks[selected].to(device).float()[:, None], OUT_HW
        )[:, 0]
        nll, kl = forward_loss(model, batch, acquired, targets, 8, generator)
        return (nll + 0.001 * kl).mean()


def monitor_dime(model, runtime, rows):
    """Mean S-measure area over budgets 0..16 of greedy rollouts on 24 training scenes."""
    model.eval()
    areas = []
    for index in np.linspace(0, len(rows) - 1, 24, dtype=int):
        row = rows[index]
        view = runtime.view(row)
        scorer = Smeasure(target(row, runtime.device))
        curve = []
        for k in range(33):
            curve.append(
                float(
                    scorer(
                        view.logits[0, 0, : CONTENT_HW[0], : CONTENT_HW[1]].sigmoid()
                    )
                )
            )
            if k < 32:
                view.acquire(model.choose(view))
        areas.append(nauc(curve, 16))
    return np.mean(areas)


def optimize(name, data, device, batch_size=None):
    """Train a learned policy on a GainBank, (runtime, rows) for DIME, or SEFAScenes."""
    seed_all()
    steps, default_batch, lr, warmup = RECIPES[name]
    batch = batch_size or default_batch
    model = MODELS[name]().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (
            min(1.0, (s + 1) / warmup)
            * (0.01 + 0.99 * (1 + math.cos(math.pi * s / steps)) / 2)
        ),
    )
    rng = np.random.default_rng(2026)
    generator = torch.Generator(device=device).manual_seed(2026)
    waves = wavelength_grid(device)
    epsilon, best = 0.05, -1.0
    for step in range(steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if name == "adahss":
            loss = data.loss(model, rng.integers(0, len(data.records), batch), waves)
            loss.backward()
        elif name == "dime":
            runtime, rows = data
            selected = rng.choice(len(rows), batch, replace=False)
            views = [runtime.view(rows[i]) for i in selected]
            targets = torch.stack([target(v.row, device) for v in views])
            # The trajectory backpropagates the loss of every step.
            loss = trajectory(model, views, targets, 32, epsilon, generator)
        else:
            selected = rng.choice(len(data), batch, replace=False)
            loss = data.loss(model, selected, generator)
            loss.backward()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {name} loss at step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if name == "dime" and (step + 1) % 100 == 0:
            # Reduce exploration whenever the monitored area stops improving.
            score = monitor_dime(model, *data)
            if score > best:
                best = score
            else:
                epsilon *= 0.2
        if (step + 1) % 100 == 0:
            print(f"{name} step {step + 1}/{steps} loss {loss.item():.5f}", flush=True)
    return model


def train(cfg, name, device):
    device = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    rows = read_manifest(manifest(cfg, "train"), "train")
    directory = cfg["work_dir"] / "policy" / name
    if name in RULES:
        values = RULES[name](Runtime(cfg, device, with_trunk=False), rows)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "rule.json").write_text(json.dumps(values))
        return
    if name == "adahss":
        shards = [
            torch.load(
                cfg["work_dir"] / "bank" / (row["scene_id"] + ".pt"),
                map_location="cpu",
                weights_only=True,
            )
            for row in rows
        ]
        data = GainBank(shards, device)
    else:
        runtime = Runtime(cfg, device)
        data = (runtime, rows) if name == "dime" else SEFAScenes(runtime, rows)
    save_weights(directory / "model.pt", optimize(name, data, device).state_dict())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--method", choices=(*MODELS, *RULES), required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    train(read_config(args.config), args.method, args.device)


if __name__ == "__main__":
    main()
