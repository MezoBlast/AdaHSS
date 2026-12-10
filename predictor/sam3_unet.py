"""RGB training and the frozen SAM3 components used for spectral segmentation."""

import sys

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

from data.geometry import sizes
from data.spectral import CANVAS_HW, pad_canvas
from predictor.losses import structure_loss
from predictor.model import SupervisedPredictor, THIRD_PARTY

sys.path.insert(0, str(THIRD_PARTY / "sam3_unet"))
from SAM3UNet import SAM3UNet, _create_vit_backbone  # noqa: E402

TRUNK_PREFIX = "detector.backbone.vision_backbone.trunk."


def configure_rope(blocks, canvas_hw):
    height, width = (side // 14 for side in canvas_hw)
    for block in blocks:
        if block.window_size == 0:
            attention = block.attn
            attention.input_size = (height, width)
            attention.freqs_cis = attention.compute_cis(
                end_x=width, end_y=height, scale_pos=attention.rope_pt_size[0] / height
            ).to(attention.freqs_cis.device)


class Session(SupervisedPredictor):
    def __init__(self, args):
        # Imported here: BiRefNet has its own top-level module named dataset.
        import dataset as sam3_data

        self.model = SAM3UNet(args.weights, img_size=args.size).to(args.device)
        self.content, self.canvas = sizes(args.method)
        configure_rope(
            (layer.block for layer in self.model.sam3_vit.blocks), self.canvas
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=2e-4, weight_decay=5e-4
        )
        self.preprocessing = transforms.Compose(
            [
                sam3_data.Resize(self.content),
                sam3_data.RandomHorizontalFlip(0.5),
                sam3_data.RandomVerticalFlip(0.5),
                sam3_data.ToTensor(),
                sam3_data.Normalize(),
            ]
        )
        self.validation_preprocessing = transforms.Compose(
            [
                sam3_data.Resize(self.content),
                sam3_data.ToTensor(),
                sam3_data.Normalize(),
            ]
        )

    def transform(self, image, mask, row):
        preprocessing = (
            self.preprocessing
            if row["split"] == "train"
            else self.validation_preprocessing
        )
        data = preprocessing({"image": image, "label": mask})
        return dict(rgb=pad_canvas(data["image"], self.canvas), mask=data["label"])

    def step(self, batch):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        prediction = self.model(batch["rgb"])
        loss = structure_loss(
            prediction[..., : self.content[0], : self.content[1]], batch["mask"]
        )
        loss.backward()
        self.optimizer.step()
        return dict(loss=float(loss.detach()))

    def predict(self, batch):
        self.model.eval()
        return self.model(batch["rgb"])[
            ..., : self.content[0], : self.content[1]
        ].sigmoid()


class FrozenRGB(nn.Module):
    def __init__(self, model: nn.Module, canvas_hw=CANVAS_HW):
        super().__init__()
        self.model = model
        self.canvas_hw = tuple(canvas_hw)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        self.model.sam3_vit.eval()
        return self

    @torch.no_grad()
    def encode_rgb(self, rgb):
        # Full FP32 matches the cached RGB features.
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            return self.model.sam3_vit(rgb)[-1]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    def decode_features(
        self, features, prompt=None, projections=None, nonempty_mask=None
    ):
        height, width = self.canvas_hw
        levels = []
        for i, divisor in enumerate((4, 8, 16, 32)):
            reduced = getattr(self.model, f"reduce{i + 1}")(features)
            level = F.interpolate(
                reduced, size=(height // divisor, width // divisor), mode="bilinear"
            )
            if prompt is not None and projections[i] is not None:
                residual = F.interpolate(
                    projections[i](prompt), size=level.shape[-2:], mode="bilinear"
                )
                if nonempty_mask is not None:
                    residual = residual * nonempty_mask
                level = level + residual
            levels.append(level)
        x1, x2, x3, x4 = levels
        output = self.model.up4(x4)
        output = self.model.up3(output, x3)
        output = self.model.up2(output, x2)
        output = self.model.up1(output, x1)
        if prompt is not None:
            residual = F.interpolate(
                projections[4](prompt), size=output.shape[-2:], mode="bilinear"
            )
            if nonempty_mask is not None:
                residual = residual * nonempty_mask
            output = output + residual
        return F.interpolate(
            self.model.head(output), size=self.canvas_hw, mode="bilinear"
        )

    def forward(self, rgb):
        return self.decode_features(self.encode_rgb(rgb))


def load_rgb(checkpoint, device="cpu", canvas_hw=CANVAS_HW):
    """Load a complete trained task checkpoint, including its adapters."""
    model = SAM3UNet(img_size=canvas_hw[0])
    configure_rope((layer.block for layer in model.sam3_vit.blocks), canvas_hw)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state.get("model", state), strict=True)
    return FrozenRGB(model, canvas_hw).to(device)


def pure_trunk(weights, device):
    vit = _create_vit_backbone(CANVAS_HW[0])
    configure_rope(vit.blocks, CANVAS_HW)
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    state = {
        k[len(TRUNK_PREFIX) :]: v
        for k, v in state.items()
        if k.startswith(TRUNK_PREFIX) and not k.endswith("freqs_cis")
    }
    vit.load_state_dict(state, strict=False)
    return vit.requires_grad_(False).eval().to(device)
