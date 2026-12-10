"""Dataset paths and shared reproducibility settings."""

import json
import random
from pathlib import Path

import numpy as np
import torch


def read_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    for key in (
        "data_root",
        "work_dir",
        "pretrained_dir",
        "sam3_weights",
        "rgb_checkpoint",
        "predictor_checkpoint",
        "policy_checkpoint",
    ):
        if key in cfg:
            cfg[key] = (path.parent / cfg[key]).resolve()
    return cfg


def seed_all():
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)


def manifest(cfg, split):
    return cfg["work_dir"] / "data" / (split + ".jsonl")


def save_weights(path, value):
    """Write through a temporary file so an interrupted save never truncates `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    torch.save(value, temp)
    temp.replace(path)
