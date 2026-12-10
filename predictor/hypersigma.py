"""HyperSIGMA-B dense head with both official pretrained encoders."""

import argparse
import sys

import torch
from mmengine.optim import build_optim_wrapper
from torch.nn import functional as F

from data.geometry import sizes
from data.hsi import SpectrumDataset
from predictor.model import SupervisedPredictor, THIRD_PARTY

sys.path.insert(0, str(THIRD_PARTY / "hypersigma" / "ImageClassification"))
import mmcv_custom  # noqa: E402,F401 - registers the layer-decay optimizer
from model.ss_fusion_seg import SSFusionFramework  # noqa: E402


class Session(SupervisedPredictor):
    def __init__(self, args):
        self.model = SSFusionFramework(
            img_size=args.size,
            in_channels=200,
            patch_size=8,
            classes=2,
            model_size="base",
        ).to(args.device)
        self.content, self.size = sizes(args.method)
        # Rebuild the two canvas-size tensors; neither is loaded from the encoders.
        spatial = self.model.spat_encoder
        grid = (self.size[0] // 8, self.size[1] // 8)
        spatial.patch_embed.img_size = self.size
        spatial.patch_embed.patch_shape = grid
        spatial.patch_embed.num_patches = grid[0] * grid[1]
        spatial.pos_embed = torch.nn.Parameter(
            torch.zeros(1, grid[0] * grid[1], 768, device=args.device)
        )
        torch.nn.init.trunc_normal_(spatial.pos_embed, std=0.02)
        spectral = self.model.spec_encoder
        spectral.spat_map = torch.nn.Linear(self.size[0] * self.size[1], 768).to(
            args.device
        )
        spectral.spat_map.apply(spectral._init_weights)
        target = self.model.state_dict()
        loaded = {}
        for branch, path in [
            ("spat_encoder", args.weights),
            ("spec_encoder", args.spectral_weights),
        ]:
            with torch.serialization.safe_globals([argparse.Namespace]):
                source = torch.load(path, map_location="cpu", weights_only=True)[
                    "model"
                ]
            for key, value in source.items():
                omit = (
                    any(
                        s in key
                        for s in (
                            "patch_embed.proj",
                            "spat_map",
                            "spat_output_maps",
                            "pos_embed",
                        )
                    )
                    if branch == "spat_encoder"
                    else any(
                        s in key for s in ("patch_embed", "spat_map", "fpn1.0.weight")
                    )
                )
                name = branch + "." + key
                if not omit and name in target:
                    loaded[name] = value
        self.model.load_state_dict(loaded, strict=False)
        wrapper = build_optim_wrapper(
            self.model,
            dict(
                optimizer=dict(
                    type="AdamW", lr=6e-5, betas=(0.9, 0.999), weight_decay=0.05
                ),
                constructor="LayerDecayOptimizerConstructor_ViT",
                paramwise_cfg=dict(num_layers=12, layer_decay_rate=0.9),
            ),
        )
        self.optimizer = wrapper.optimizer

    def dataset(self, args):
        return SpectrumDataset(args)

    def step(self, batch):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(batch["cube"])
        logits = logits.reshape(logits.shape[0], *self.size, -1)[
            :, : self.content[0], : self.content[1]
        ]
        loss = F.cross_entropy(logits.permute(0, 3, 1, 2), batch["mask"][:, 0].long())
        loss.backward()
        self.optimizer.step()
        return dict(loss=float(loss.detach()))

    def predict(self, batch):
        self.model.eval()
        logits = self.model(batch["cube"])
        return logits.softmax(-1)[:, :, 1].reshape(-1, 1, *self.size)[
            ..., : self.content[0], : self.content[1]
        ]
