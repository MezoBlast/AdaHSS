"""Score original-resolution segmentation and acquisition curves, one scene at a time."""

import argparse
import json
from collections import defaultdict

import numpy as np

from evaluation import core
from evaluation.gpu import evaluate_prediction
from evaluation.quality import nauc
from inference import add_arguments, predictions
from settings import read_config


def score(probability, row, device, cache):
    """Report metrics: S, mean E, IoU and adaptive F in percent, MAE in [0, 1]."""
    mask = row.get("source_mask", row["mask"])
    if device == "cuda":
        result = evaluate_prediction(probability, mask, row["scene_id"], cache)
    else:
        gt = core.read_mask(mask)
        binary = probability >= 0.5
        union = int(np.count_nonzero(binary | gt))
        result = dict(
            IoU=np.count_nonzero(binary & gt) / union if union else 1.0,
            MAE=float(np.abs(probability - gt).mean()),
            **core.sod_metrics(probability, gt),
        )
    return {
        k: float(result[k]) * (1 if k == "MAE" else 100)
        for k in ("Smeasure", "meanE", "IoU", "MAE", "adpF_beta0.3")
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    p.add_argument("--metric-device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    by_scene, by_budget = defaultdict(list), defaultdict(list)
    cache = args.output / "gt_cache"
    with (args.output / "scenes.jsonl").open("w") as file:
        for row, k, bands, prob in predictions(args, curve=bool(args.policy)):
            metrics = score(prob, row, args.metric_device, cache)
            file.write(
                json.dumps(
                    dict(
                        scene_id=row["scene_id"], budget=k, bands=bands, metrics=metrics
                    )
                )
                + "\n"
            )
            by_scene[row["scene_id"]].append(metrics)
            by_budget["full" if k is None else k].append(metrics)
    summary = {
        k: {m: float(np.mean([r[m] for r in values])) for m in values[0]}
        for k, values in by_budget.items()
    }
    report = dict(
        dataset=read_config(args.config)["dataset"],
        split=args.split,
        scenes=len(by_scene),
        predictor=args.method,
        policy=args.policy,
        by_budget=summary,
    )
    if args.policy and args.budget >= 16:
        report["area_0_16"] = {
            m: float(
                np.mean(
                    [nauc([r[m] for r in curve], 16) for curve in by_scene.values()]
                )
            )
            for m in ("Smeasure", "IoU")
        }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
