"""AdaHSS predictor: a band-set prompt fused into the frozen SAM3-UNet RGB decoder."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.io import read_manifest
from data.observations import observations, read_feature
from data.spectral import CONTENT_HW, flip_canvas, rgb_and_mask, wavelength_grid
from data.subsets import sample_training_bands
from predictor.losses import content_view, structure_loss
from predictor.model import Predictor
from predictor.sam3_unet import FrozenRGB, load_rgb
from settings import manifest, save_weights


def _conv_block(in_channels, width=32):
    return nn.Sequential(
        nn.Conv2d(in_channels, width, 3, padding=1),
        nn.GroupNorm(8, width),
        nn.GELU(),
        nn.Conv2d(width, width, 3, padding=1),
        nn.GroupNorm(8, width),
        nn.GELU(),
    )


def _deep_block(in_channels, width=64, out=32):
    layers, channels = [], in_channels
    for dilation in (1, 2, 4, 8):
        layers += [
            nn.Conv2d(channels, width, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, width),
            nn.GELU(),
        ]
        channels = width
    return nn.Sequential(
        *layers, nn.Conv2d(width, out, 1), nn.GroupNorm(8, out), nn.GELU()
    )


class BandEncoder(nn.Module):
    def __init__(self, prompt_hw):
        super().__init__()
        self.prompt_hw = tuple(prompt_hw)
        self.layers = _deep_block(5)

    def forward(self, observed, wavelengths):
        extra = observed[:, :, 1].flatten(0, 1)[:, None]
        observed = observed[:, :, 0]
        batch, count, height, width = observed.shape
        image = observed.reshape(batch * count, 1, height, width)
        if (height, width) != self.prompt_hw:
            image = F.interpolate(image, size=self.prompt_hw, mode="area")
            extra = F.interpolate(extra, size=self.prompt_hw, mode="area")
        # Replicate borders keep local contrasts zero on constant images.
        local5 = F.avg_pool2d(F.pad(image, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
        local15 = F.avg_pool2d(
            F.pad(image, (7, 7, 7, 7), mode="replicate"), 15, stride=1
        )
        wavelength_map = (wavelengths.reshape(-1, 1, 1, 1) - 400) / 600
        wavelength_map = wavelength_map.expand(-1, 1, *self.prompt_hw)
        inputs = torch.cat(
            (image, image - local5, image - local15, wavelength_map, extra), dim=1
        )
        return self.layers(inputs).reshape(batch, count, 32, *self.prompt_hw)


class _CheckpointPool(torch.autograd.Function):
    """Mean and max pooling over bands that recomputes the encoder chunk by chunk in backward.

    Only the inputs and the max winner indices are saved, so activation memory
    does not grow with the number of bands.
    """

    @staticmethod
    def forward(ctx, encoder, chunk_size, observed, wavelengths, *parameters):
        ctx.encoder = encoder
        ctx.chunk_size = chunk_size
        ctx.device_type = observed.device.type
        ctx.autocast_enabled = torch.is_autocast_enabled(ctx.device_type)
        ctx.autocast_dtype = torch.get_autocast_dtype(ctx.device_type)
        total = maximum = winners = None
        for start in range(0, observed.shape[1], chunk_size):
            encoded = encoder(
                observed[:, start : start + chunk_size],
                wavelengths[:, start : start + chunk_size],
            )
            chunk_sum = encoded.float().sum(dim=1)
            chunk_max, chunk_index = encoded.max(dim=1)
            if total is None:
                total, maximum = chunk_sum, chunk_max
                winners = chunk_index + start
            else:
                total.add_(chunk_sum)
                larger = chunk_max > maximum
                winners = torch.where(larger, chunk_index + start, winners)
                maximum = torch.maximum(maximum, chunk_max)
        ctx.save_for_backward(observed, wavelengths, winners, *parameters)
        mean = (total / observed.shape[1]).to(maximum.dtype)
        return torch.cat((mean, maximum), dim=1)

    @staticmethod
    def backward(ctx, pooled_grad):
        observed, wavelengths, winners, *parameters = ctx.saved_tensors
        observed_grad = torch.zeros_like(observed) if ctx.needs_input_grad[2] else None
        wavelength_grad = (
            torch.zeros_like(wavelengths) if ctx.needs_input_grad[3] else None
        )
        parameter_grads = [None] * len(parameters)
        count = observed.shape[1]
        mean_grad, maximum_grad = pooled_grad.split(32, dim=1)
        for start in range(0, count, ctx.chunk_size):
            with (
                torch.enable_grad(),
                torch.autocast(
                    device_type=ctx.device_type,
                    enabled=ctx.autocast_enabled,
                    dtype=ctx.autocast_dtype,
                ),
            ):
                bands = observed[:, start : start + ctx.chunk_size].detach()
                waves = wavelengths[:, start : start + ctx.chunk_size].detach()
                bands.requires_grad_(observed_grad is not None)
                waves.requires_grad_(wavelength_grad is not None)
                encoded = ctx.encoder(bands, waves)
                indices = torch.arange(
                    start, start + encoded.shape[1], device=encoded.device
                ).view(1, -1, 1, 1, 1)
                grad = mean_grad[:, None] / count
                grad = grad + maximum_grad[:, None] * (winners[:, None] == indices)
                inputs = [bands] if observed_grad is not None else []
                inputs += [waves] if wavelength_grad is not None else []
                trainable = [
                    (i, p) for i, p in enumerate(parameters) if p.requires_grad
                ]
                inputs += [p for _, p in trainable]
                grads = torch.autograd.grad(encoded, inputs, grad.to(encoded.dtype))
            offset = 0
            if observed_grad is not None:
                observed_grad[:, start : start + ctx.chunk_size] = grads[offset]
                offset += 1
            if wavelength_grad is not None:
                wavelength_grad[:, start : start + ctx.chunk_size] = grads[offset]
                offset += 1
            for (index, _), grad in zip(trainable, grads[offset:]):
                parameter_grads[index] = (
                    grad
                    if parameter_grads[index] is None
                    else parameter_grads[index] + grad
                )
        return (None, None, observed_grad, wavelength_grad, *parameter_grads)


@dataclass
class PoolState:
    """Running sum and maximum of encoded bands for incremental acquisition."""

    count: int = 0
    total: torch.Tensor | None = None
    maximum: torch.Tensor | None = None


class SetPrompt(nn.Module):
    def __init__(self, prompt_hw, chunk_size=8):
        super().__init__()
        self.chunk_size = chunk_size
        self.psi = BandEncoder(prompt_hw)
        self.rho = _conv_block(64)

    def forward(self, observed, waves):
        """B×K×2×H×W observations and K wavelengths → B×32 prompt."""
        waves = waves.expand(len(observed), -1)
        pooled = _CheckpointPool.apply(
            self.psi, self.chunk_size, observed, waves, *self.psi.parameters()
        )
        return self.rho(pooled)

    @torch.no_grad()
    def update_state(self, state, observed, waves):
        waves = waves.expand(len(observed), -1)
        for start in range(0, observed.shape[1], self.chunk_size):
            encoded = self.psi(
                observed[:, start : start + self.chunk_size],
                waves[:, start : start + self.chunk_size],
            )
            total, maximum = encoded.float().sum(dim=1), encoded.max(dim=1).values
            if state.count == 0:
                state.total, state.maximum = total, maximum
            else:
                state.total.add_(total)
                state.maximum = torch.maximum(state.maximum, maximum)
            state.count += encoded.shape[1]
        return state

    def from_state(self, state):
        if state.count == 0:
            return None
        mean = (state.total / state.count).to(state.maximum.dtype)
        return self.rho(torch.cat((mean, state.maximum), dim=1))


class AdaHSSPredictor(nn.Module, Predictor):
    """Canvas logits from cached RGB features and globally scaled observations.

    A ragged batch is a list of K_i×2×H×W observations and runs one joint
    decoder pass. Samples without bands get the RGB decoder output and zero
    auxiliary logits.
    """

    def __init__(self, base: FrozenRGB, chunk_size=8):
        super().__init__()
        self.base = base
        self.set_prompt = SetPrompt(base.canvas_hw, chunk_size)
        self.projections = nn.ModuleList(nn.Conv2d(32, 128, 1) for _ in range(5))
        for projection in self.projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.aux_head = nn.Conv2d(32, 1, 1)
        self.base.requires_grad_(False)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def encode_rgb(self, rgb):
        return self.base.encode_rgb(rgb)

    @torch.no_grad()
    def predict(self, batch):
        logits, _ = self(**batch)
        return logits[..., : CONTENT_HW[0], : CONTENT_HW[1]].float().sigmoid()

    def adaptation_state_dict(self):
        """Trainable weights and the RGB decoder; the frozen SAM3 trunk is omitted."""
        return {
            key: value
            for key, value in self.state_dict().items()
            if not key.startswith("base.model.sam3_vit.")
        }

    def fuse(self, features, prompt, nonempty=None):
        if prompt is None:
            return self.base.decode_features(features), None
        if nonempty is not None:
            nonempty = torch.tensor(
                nonempty, device=prompt.device, dtype=prompt.dtype
            ).reshape(-1, 1, 1, 1)
        logits = self.base.decode_features(features, prompt, self.projections, nonempty)
        auxiliary = F.interpolate(
            self.aux_head(prompt), size=self.base.canvas_hw, mode="bilinear"
        )
        if nonempty is not None:
            auxiliary = auxiliary * nonempty
        return logits, auxiliary

    def forward(self, features, observed, waves):
        if torch.is_tensor(observed):
            return self.fuse(features, self.set_prompt(observed, waves))
        nonempty = [len(bands) > 0 for bands in observed]
        prompts = [
            self.set_prompt(bands[None], band_waves) if present else None
            for bands, band_waves, present in zip(observed, waves, nonempty)
        ]
        exemplar = next((item for item in prompts if item is not None), None)
        if exemplar is None:
            return self.fuse(features, None)
        prompt = torch.cat(
            [item if item is not None else torch.zeros_like(exemplar) for item in prompts]
        )
        return self.fuse(features, prompt, nonempty)

    @torch.no_grad()
    def update_state(self, state, observed, waves):
        return self.set_prompt.update_state(state, observed, waves)

    @torch.no_grad()
    def predict_state(self, features, state):
        return self.fuse(features, self.set_prompt.from_state(state))


def load_predictor(cfg, device, trained=True):
    model = AdaHSSPredictor(load_rgb(cfg["rgb_checkpoint"], device)).to(device)
    if trained:
        saved = torch.load(
            cfg["predictor_checkpoint"], map_location="cpu", weights_only=True
        )["model"]
        # Released checkpoints store the RGB base under the prefix "a0.".
        saved = {
            "base." + key[3:] if key.startswith("a0.") else key: value
            for key, value in saved.items()
        }
        model.load_state_dict(saved, strict=False)
    return model.eval()


def train_predictor(cfg, device, batch_size=12):
    rows = read_manifest(manifest(cfg, "train"), "train")
    model = load_predictor(cfg, device, trained=False).train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=2e-4, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 150, eta_min=1e-7)
    rng = np.random.default_rng(2026)
    all_waves = wavelength_grid(device)
    for _ in range(150):
        tasks = [
            (rows[i], sample_training_bands(rng), int(rng.integers(4)))
            for i in rng.permutation(len(rows))
        ]
        for start in range(0, len(tasks), batch_size):
            features, observed, waves, masks, flips = [], [], [], [], []
            for row, bands, flip in tasks[start : start + batch_size]:
                rgb, mask = rgb_and_mask(row)
                cached = read_feature(cfg, row, f"rgb_{flip}", cfg["rgb_checkpoint"])
                if cached is not None:
                    feature = cached.to(device)
                else:
                    feature = model.encode_rgb(flip_canvas(rgb, flip)[None].to(device))[0]
                features.append(feature)
                observed.append(
                    flip_canvas(observations(row, bands, cfg, rgb), flip).to(device)
                )
                waves.append(all_waves[bands])
                masks.append(flip_canvas(mask, flip)[None].to(device))
                flips.append(flip)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                torch.device(device).type,
                dtype=torch.bfloat16,
                enabled=torch.device(device).type == "cuda",
            ):
                logits, aux = model(torch.stack(features), observed, waves)
                losses = []
                for j, flip in enumerate(flips):
                    gt = content_view(masks[j], flip)
                    value = structure_loss(
                        content_view(logits[j : j + 1], flip).float(), gt
                    )
                    if len(waves[j]):
                        value = value + 0.4 * structure_loss(
                            content_view(aux[j : j + 1], flip).float(), gt
                        )
                    losses.append(value)
                loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite segmentation loss")
            # A batch of RGB-only samples has no trainable path.
            if loss.requires_grad:
                loss.backward()
                optimizer.step()
        scheduler.step()
    save_weights(
        cfg["work_dir"] / "adahss/model.pt",
        dict(model=model.adaptation_state_dict(), epoch=150),
    )
