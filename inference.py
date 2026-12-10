"""Export a segmentation or simulate an acquisition budget on a scene manifest."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.io import read_manifest
from data.observations import observations
from data.spectral import NUM_BANDS, original_probability, restore_probability
from policy.adahss import AdaHSSPolicy
from policy.dime import DIME
from policy.farthest_point import FarthestPoint
from policy.fixed_anchor import FixedAnchor
from policy.model import SetPolicy
from policy.population_greedy import PopulationGreedy
from policy.rgb_anchor import RGBAnchor
from policy.scene import Runtime
from policy.sefa import SEFA
from policy.uniform import Uniform
from predictor.train import RECIPES, baseline, batches_to_device
from settings import manifest, read_config

POLICIES = (
    "adahss",
    "dime",
    "sefa",
    "uniform",
    "farthest_point",
    "fixed_anchor",
    "population_greedy",
    "rgb_anchor",
)


def add_arguments(p):
    p.add_argument("--config", required=True)
    p.add_argument("--method", choices=["adahss", *RECIPES], default="adahss")
    p.add_argument(
        "--checkpoint", type=Path, help="Override the segmentation checkpoint"
    )
    p.add_argument("--policy", choices=POLICIES)
    p.add_argument(
        "--policy-weights", type=Path, help="Policy checkpoint or fitted rule JSON"
    )
    p.add_argument("--budget", type=int, default=16)
    p.add_argument(
        "--bands",
        type=int,
        nargs="*",
        help="Explicit zero-based indices (default: all 200)",
    )
    p.add_argument("--split", choices=["train", "test"], default="test")
    p.add_argument("--limit", type=int)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")


def load_policy(name, cfg, device, checkpoint=None):
    if name == "uniform":
        return Uniform()
    if name == "farthest_point":
        return FarthestPoint()
    directory = cfg["work_dir"] / "policy" / name
    if name in ("fixed_anchor", "population_greedy"):
        record = json.loads(Path(checkpoint or directory / "rule.json").read_text())
        if name == "fixed_anchor":
            return FixedAnchor(record["common_first"])
        return PopulationGreedy(record["order"])
    if name == "rgb_anchor":
        return RGBAnchor(load_policy("adahss", cfg, device, checkpoint))
    if name == "adahss":
        model, default = AdaHSSPolicy(), cfg["policy_checkpoint"]
    else:
        model, default = (DIME() if name == "dime" else SEFA()), directory / "model.pt"
    model.load_state_dict(
        torch.load(checkpoint or default, map_location="cpu", weights_only=True)
    )
    return model.to(device).eval()


@torch.no_grad()
def set_logits(view, bands):
    if not bands:
        return view.logits
    measured = observations(view.row, bands, view.runtime.cfg, view.rgb).to(view.device)
    with view.runtime.amp():
        return view.runtime.model(view.features, measured[None], view.waves[bands])[
            0
        ].float()


def trajectory(view, policy, budget, curve=False):
    """Yield (budget, bands, logits) at every budget up to `budget`, or only at `budget`."""
    if isinstance(policy, SetPolicy):
        for k in range(budget + 1) if curve else [budget]:
            bands = policy.select_set(k, view)
            yield k, bands, set_logits(view, bands)
    else:
        for k in range(budget + 1):
            if curve or k == budget:
                yield k, list(view.bands), view.logits
            if k < budget:
                view.acquire(policy.choose(view))


@torch.no_grad()
def predictions(args, curve=False):
    """Yield (row, budget, bands, probability on the original GT) per output."""
    cfg = read_config(args.config)
    rows = read_manifest(manifest(cfg, args.split), args.split)[: args.limit]
    if args.method != "adahss":
        model, dataset = baseline(
            cfg, args.method, args.split, args.device, augment=False
        )
        weights = args.checkpoint or cfg["work_dir"] / args.method / "model.pt"
        model.model.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)["model"]
        )
        for i, row in enumerate(rows):
            batch = batches_to_device(
                {key: x[None] for key, x in dataset[i].items()}, args.device
            )
            probability = model.predict(batch).float().cpu()
            yield row, None, None, original_probability(probability, row).numpy()
        return
    if args.checkpoint:
        cfg["predictor_checkpoint"] = args.checkpoint
    learned = args.policy in ("adahss", "dime", "sefa", "rgb_anchor")
    runtime = Runtime(
        cfg, args.device, with_trunk=learned, acquisition=bool(args.policy)
    )
    policy = (
        load_policy(args.policy, cfg, args.device, args.policy_weights)
        if args.policy
        else None
    )
    bands = args.bands if args.bands is not None else list(range(NUM_BANDS))
    for row in rows:
        view = runtime.view(row)
        outputs = (
            trajectory(view, policy, args.budget, curve)
            if policy
            else [(len(bands), bands, set_logits(view, bands))]
        )
        for k, selected, logits in outputs:
            yield row, k, selected, restore_probability(logits.cpu(), row).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.jsonl").open("w") as records:
        for row, k, bands, probability in predictions(args):
            path = args.output / (row["scene_id"] + ".npy")
            np.save(path, probability)
            record = dict(
                scene_id=row["scene_id"],
                split=args.split,
                dataset=row["dataset"],
                budget=k,
                bands=bands,
                prediction=path.name,
                prediction_type="probability",
            )
            records.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
