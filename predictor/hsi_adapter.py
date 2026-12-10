"""All-module DINOv2 HSI-Adapter with binary UPerNet and auxiliary CE."""

import sys
from unittest.mock import patch

import torch
from mmengine.config import Config
from mmengine.optim import build_optim_wrapper
from mmengine.structures import PixelData
from torch.nn import functional as F

from data.geometry import sizes
from data.hsi import SpectrumDataset
from predictor.model import SupervisedPredictor, THIRD_PARTY

ROOT = THIRD_PARTY / "hsi_adapter"
sys.path.insert(0, str(ROOT))
from mmseg.registry import MODELS  # noqa: E402
from mmseg.structures import SegDataSample  # noqa: E402
from mmseg.utils import register_all_modules  # noqa: E402


class Session(SupervisedPredictor):
    def __init__(self, args):
        register_all_modules(init_default_scope=True)
        cfg = Config.fromfile(str(ROOT / "configs/HSIAdapter/hsidrive.py"))
        cfg.model.backbone.input_channels = 200
        cfg.model.backbone.vit_pretrained = True
        cfg.model.decode_head.num_classes = 2
        cfg.model.auxiliary_head.num_classes = 2
        cfg.model.decode_head.norm_cfg = dict(type="BN", requires_grad=True)
        cfg.model.auxiliary_head.norm_cfg = dict(type="BN", requires_grad=True)
        weights = torch.load(args.weights, map_location="cpu", weights_only=True)
        with patch.object(torch.hub, "load_state_dict_from_url", return_value=weights):
            self.model = MODELS.build(cfg.model)
        self.model.init_weights()
        self.model = self.model.to(args.device)
        self.optimizer = build_optim_wrapper(self.model, cfg.optim_wrapper).optimizer
        self.content, self.size = sizes(args.method)

    def dataset(self, args):
        return SpectrumDataset(args, flip=True)

    def step(self, batch):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        samples = []
        for mask in batch["mask"]:
            mask = F.pad(
                mask,
                (0, self.size[1] - self.content[1], 0, self.size[0] - self.content[0]),
                value=255,
            )
            sample = SegDataSample(
                metainfo=dict(
                    img_shape=self.size, ori_shape=self.size, pad_shape=self.size
                )
            )
            sample.gt_sem_seg = PixelData(data=mask.long())
            samples.append(sample)
        losses = self.model.loss(batch["cube"], samples)
        loss = sum(
            value.mean()
            if torch.is_tensor(value)
            else sum(item.mean() for item in value)
            for key, value in losses.items()
            if "loss" in key
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.01)
        self.optimizer.step()
        return dict(loss=float(loss.detach()))

    def predict(self, batch):
        self.model.eval()
        logits = self.model.decode_head.forward(self.model.extract_feat(batch["cube"]))
        logits = F.interpolate(
            logits, size=self.size, mode="bilinear", align_corners=False
        )
        return logits.softmax(1)[:, 1:2, : self.content[0], : self.content[1]]
