"""PVT-v2-B2 image ZoomNeXt with its source augmentation and loss."""

import math
import sys

import albumentations as A
import cv2
import numpy as np
import torch

from data.geometry import sizes
from predictor.model import SupervisedPredictor, THIRD_PARTY

sys.path.insert(0, str(THIRD_PARTY / "zoomnext"))
from methods import PvtV2B2_ZoomNeXt  # noqa: E402
from utils.ops.array_ops import ms_resize, resize  # noqa: E402
from utils.pt_utils import frozen_bn_stats  # noqa: E402


class Session(SupervisedPredictor):
    drop_last = True

    def __init__(self, args):
        self.model = PvtV2B2_ZoomNeXt(pretrained=False).to(args.device)
        weights = torch.load(args.weights, map_location="cpu", weights_only=True)
        weights.pop("head.weight")
        weights.pop("head.bias")
        self.model.encoder.load_state_dict(weights, strict=True)
        groups = self.model.get_grouped_params()
        self.optimizer = torch.optim.Adam(
            [
                dict(params=groups["pretrained"], lr=1e-5),
                dict(params=groups["retrained"], lr=1e-4),
            ],
            weight_decay=0,
        )
        self.scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        self.augmentation = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.Rotate(
                    limit=90,
                    p=0.5,
                    interpolation=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_REPLICATE,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.1, contrast_limit=0.1, p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=10, p=0.5
                ),
            ]
        )
        self.content, self.canvas = sizes(args.method)
        # The auxiliary loss weight follows the fraction of training batches seen.
        self.index = 0
        self.total = 150 * math.ceil(args.train_samples / args.batch_size)

    def transform(self, image, mask, row):
        result = dict(
            image=np.asarray(image), mask=(np.asarray(mask) > 0).astype(np.float32)
        )
        if row["split"] == "train":
            result = self.augmentation(**result)
        content = resize(result["image"], *self.content)
        padded = cv2.copyMakeBorder(
            content,
            0,
            self.canvas[0] - self.content[0],
            0,
            self.canvas[1] - self.content[1],
            cv2.BORDER_REPLICATE,
        )
        images = ms_resize(padded, (0.5, 1, 1.5), *self.canvas)
        batch = {
            key: torch.from_numpy(array).div(255).permute(2, 0, 1)
            for key, array in zip(("image_s", "image_m", "image_l"), images)
        }
        batch["mask"] = torch.from_numpy(resize(result["mask"], *self.content))[None]
        return batch

    def step(self, batch):
        self.model.train()
        frozen_bn_stats(self.model.encoder, freeze_affine=True)
        self.optimizer.zero_grad(set_to_none=False)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = self.model.body(data=batch)[
                ..., : self.content[0], : self.content[1]
            ]
            coefficient = self.model.get_coef(
                iter_percentage=self.index / self.total, method="cos", milestones=(0, 1)
            )
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, batch["mask"]
            )
            loss = (
                loss
                + coefficient * (1 - (2 * logits.sigmoid() - 1).abs().pow(2)).mean()
            )
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.index += 1
        return dict(loss=float(loss.detach()))

    def predict(self, batch):
        self.model.eval()
        with torch.autocast("cuda", dtype=torch.float16):
            return (
                self.model(batch)
                .float()[..., : self.content[0], : self.content[1]]
                .sigmoid()
            )
