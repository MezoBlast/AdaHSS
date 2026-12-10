"""PoolNet ResNet50 with its source preprocessing and gradient accumulation."""

import random
import sys

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from data.geometry import sizes
from predictor.model import SupervisedPredictor, THIRD_PARTY

sys.path.insert(0, str(THIRD_PARTY / "poolnet"))
from networks.poolnet import build_model, weights_init  # noqa: E402


class Session(SupervisedPredictor):
    def __init__(self, args):
        self.model = build_model("resnet").to(args.device)
        self.model.apply(weights_init)
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        self.model.base.resnet.load_state_dict(state, strict=False)
        self.model.eval()
        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=5e-5,
            weight_decay=5e-4,
        )
        self.microstep = 0
        self.content, self.canvas = sizes(args.method)

    def transform(self, image, mask, row):
        image = image.resize(self.content[::-1], Image.Resampling.BILINEAR)
        mask = mask.resize(self.content[::-1], Image.Resampling.NEAREST)
        array = np.asarray(image, dtype=np.float32)[:, :, ::-1].copy()
        array -= np.array([104.00699, 116.66877, 122.67892], dtype=np.float32)
        label = np.asarray(mask, dtype=np.float32)[None] / 255
        array = array.transpose(2, 0, 1)
        if row["split"] == "train" and random.randint(0, 1):
            array, label = array[:, :, ::-1], label[:, :, ::-1]
        return dict(
            rgb=torch.from_numpy(array.copy()), mask=torch.from_numpy(label.copy())
        )

    def step(self, batch):
        # The source trains with frozen BatchNorm statistics.
        self.model.eval()
        if self.microstep % 10 == 0:
            self.optimizer.zero_grad(set_to_none=True)
        prediction = self.model(batch["rgb"])
        loss = F.binary_cross_entropy_with_logits(
            prediction, batch["mask"], reduction="sum"
        ) / (10 * batch["rgb"].shape[0])
        loss.backward()
        self.microstep += 1
        if self.microstep % 10 == 0:
            self.optimizer.step()
        return dict(loss=float(loss.detach()))

    def predict(self, batch):
        self.model.eval()
        return self.model(batch["rgb"]).sigmoid()
