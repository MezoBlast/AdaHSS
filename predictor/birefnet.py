"""BiRefNet COD/Swin-L with the source multi-scale and gradient-reference losses."""

import math
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms

from data.geometry import crop_output, sizes
from data.spectral import pad_canvas
from predictor.model import SupervisedPredictor, THIRD_PARTY

sys.path.insert(0, str(THIRD_PARTY / "birefnet"))
import config as config_module  # noqa: E402


class Session(SupervisedPredictor):
    def __init__(self, args):
        self.content, self.canvas = sizes(args.method)

        class CODConfig(config_module.Config):
            def __init__(self):
                super().__init__()
                self.task = "COD"
                self.batch_size = args.batch_size
                self.lr = 1e-5 * math.sqrt(self.batch_size / 4)
                self.finetune_last_epochs = -20
                self.compile = False
                self.size = (args.size, args.size)

        # BiRefNet modules read the configuration when they are imported.
        config_module.Config = CODConfig
        from models.birefnet import BiRefNet
        from image_proc import preproc
        from loss import PixLoss

        self.config = CODConfig()
        torch.set_float32_matmul_precision("high")
        self.model = BiRefNet(bb_pretrained=False).to(args.device)
        state = torch.load(args.weights, map_location="cpu", weights_only=True)["model"]
        backbone = self.model.bb.state_dict()
        self.model.bb.load_state_dict(
            {
                k: v
                for k, v in state.items()
                if k in backbone and v.shape == backbone[k].shape
            },
            strict=False,
        )
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.config.lr,
            weight_decay=0.01,
        )
        self.pix_loss = PixLoss()
        self.preproc = preproc
        self.normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.tensor = transforms.ToTensor()

    def transform(self, image, mask, row):
        image = Image.fromarray(
            cv2.resize(
                np.asarray(image), self.content[::-1], interpolation=cv2.INTER_LINEAR
            )
        )
        mask = Image.fromarray(
            cv2.resize(
                np.asarray(mask), self.content[::-1], interpolation=cv2.INTER_LINEAR
            )
        )
        if row["split"] == "train":
            image, mask = self.preproc(
                image, mask, preproc_methods=self.config.preproc_methods
            )
        return dict(
            rgb=pad_canvas(self.normalize(image), self.canvas), mask=self.tensor(mask)
        )

    def step(self, batch):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predictions, _ = self.model(batch["rgb"])
            (edge_predictions, edge_labels), predictions = predictions
        # BCE is not autocast-safe; the losses run in float32.
        predictions = [
            crop_output(p.float(), self.content, self.canvas) for p in predictions
        ]
        edge_predictions = [
            crop_output(p.float(), self.content, self.canvas) for p in edge_predictions
        ]
        edge_labels = [
            crop_output(g.float(), self.content, self.canvas) for g in edge_labels
        ]
        pixel_loss, _ = self.pix_loss(predictions, batch["mask"].clamp(0, 1))
        edge_loss = sum(
            F.binary_cross_entropy(
                F.interpolate(
                    p.float(), size=g.shape[2:], mode="bilinear", align_corners=True
                ).sigmoid(),
                g.float().sigmoid(),
            )
            for p, g in zip(edge_predictions, edge_labels)
        )
        loss = pixel_loss + edge_loss
        loss.backward()
        self.optimizer.step()
        return dict(loss=float(loss.detach()))

    def predict(self, batch):
        self.model.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (
                self.model(batch["rgb"])[-1]
                .float()[..., : self.content[0], : self.content[1]]
                .sigmoid()
            )
