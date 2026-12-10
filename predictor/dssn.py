"""DSSN full-band transfer with the source model, auxiliary loss and clipping."""

import sys
from unittest.mock import patch

import torch

from data.geometry import crop_output, sizes
from data.hsi import SpectrumDataset
from predictor.model import SupervisedPredictor, THIRD_PARTY

sys.path.insert(0, str(THIRD_PARTY / "dssn"))
import models.MobileNetV2 as mobile  # noqa: E402
from models.deep_spec_sal import DeepSpectralSaliency, get_config  # noqa: E402


class Session(SupervisedPredictor):
    def __init__(self, args):
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        with patch.object(mobile, "load_state_dict_from_url", return_value=state):
            self.model = DeepSpectralSaliency(get_config(), in_channels=200).to(
                args.device
            )
        self.model.pyramid_last[-1] = torch.nn.Identity()
        self.content, self.canvas = sizes(args.method)
        original_loss = self.model.cal_loss
        self.model.cal_loss = lambda prediction, mask: original_loss(
            crop_output(prediction, self.content, self.canvas), mask
        )
        self.optimizer = torch.optim.NAdam(self.model.parameters(), lr=3e-3)

    def dataset(self, args):
        return SpectrumDataset(args, flip=True)

    def step(self, batch):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        _, loss = self.model(batch["cube"], batch["mask"])
        loss.backward()
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                parameter.grad.clamp_(-0.003, 0.003)
        self.optimizer.step()
        return dict(loss=float(loss.detach()))

    def predict(self, batch):
        self.model.eval()
        return crop_output(
            self.model(batch["cube"]), self.content, self.canvas
        ).sigmoid()
