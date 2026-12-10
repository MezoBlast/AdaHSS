"""Full-band binary DSTC with the source supertoken supervision."""

import sys
from unittest.mock import patch

import torch
import yaml
from torch.nn import functional as F

from data.geometry import sizes
from data.hsi import SpectrumDataset
from predictor.model import SupervisedPredictor, THIRD_PARTY

ROOT = THIRD_PARTY / "dstc"
sys.path.insert(0, str(ROOT))
import models.backbones.resnet as resnet  # noqa: E402
from models.modeling import DSTC  # noqa: E402


class Session(SupervisedPredictor):
    def __init__(self, args):
        cfg = yaml.safe_load((ROOT / "models/yamls/resnet.yaml").read_text())
        cfg.update(in_channels=200, num_classes=2, img_size=args.size)
        weights = torch.load(args.weights, map_location="cpu", weights_only=True)
        with patch.object(resnet, "load_state_dict_from_url", return_value=weights):
            self.model = DSTC(cfg).to(args.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=5e-4, weight_decay=1e-4
        )
        self.content, self.canvas = sizes(args.method)

    def dataset(self, args):
        return SpectrumDataset(args)

    def step(self, batch):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        # Padding gets label -1, which the source label generator excludes.
        target = F.pad(
            batch["mask"][:, 0].long(),
            (0, self.canvas[1] - self.content[1], 0, self.canvas[0] - self.content[0]),
            value=-1,
        )
        pred, labels, _ = self.model(batch["cube"], target)
        loss = F.cross_entropy(pred.permute(0, 2, 1), labels)
        loss.backward()
        self.optimizer.step()
        return dict(loss=float(loss.detach()))

    def predict(self, batch):
        self.model.eval()
        # The target only shapes the discarded supervision output.
        dummy = torch.zeros(
            batch["cube"].shape[0],
            *batch["cube"].shape[-2:],
            dtype=torch.long,
            device=batch["cube"].device,
        )
        pred, _, mapping = self.model(batch["cube"], dummy)
        probability = pred.softmax(-1)[:, :, 1]
        return torch.gather(probability, 1, mapping.long().flatten(1)).reshape_as(
            dummy
        )[:, None, : self.content[0], : self.content[1]]
