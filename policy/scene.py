"""A visible acquisition state and the frozen components shared by all policies."""

import torch

from data.observations import observations, read_feature
from data.spectral import wavelength_grid, rgb_image
from policy.model import GRID, to_grid
from predictor.adahss import PoolState, load_predictor
from predictor.sam3_unet import pure_trunk


class Runtime:
    """The frozen predictor, SAM3 trunk and wavelength grid.

    Acquisition runs in bf16 with TF32; full-spectrum evaluation uses the
    precision set in the dataset config.
    """

    def __init__(self, cfg, device, with_trunk=True, acquisition=True):
        self.cfg = cfg
        self.bf16 = acquisition or cfg.get("full_spectrum_precision", "bf16") == "bf16"
        torch.backends.cuda.matmul.allow_tf32 = acquisition or cfg.get(
            "full_spectrum_tf32", False
        )
        self.device = torch.device(device)
        self.model = load_predictor(cfg, device).requires_grad_(False)
        self.trunk = pure_trunk(cfg["sam3_weights"], device) if with_trunk else None
        self.waves = wavelength_grid(device)

    def amp(self):
        return torch.autocast(
            self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda" and self.bf16,
        )

    @torch.no_grad()
    def view(self, row):
        return View(self, row)


class View:
    """What a policy sees for one scene: RGB inputs, acquired bands and the current prediction."""

    def __init__(self, runtime, row):
        self.runtime, self.row = runtime, row
        self.device, self.waves = runtime.device, runtime.waves
        self.rgb = rgb_image(row)
        rgb = self.rgb[None].to(self.device)
        cached = read_feature(runtime.cfg, row, "rgb_0", runtime.cfg["rgb_checkpoint"])
        self.features = (
            cached[None].to(self.device)
            if cached is not None
            else runtime.model.encode_rgb(rgb)
        )
        self.state = PoolState()
        self.bands = []
        self.images = torch.empty(1, 0, *GRID, device=self.device)
        with runtime.amp():
            self.vit = None
            if runtime.trunk is not None:
                cached = read_feature(
                    runtime.cfg, row, "vit", runtime.cfg["sam3_weights"]
                )
                self.vit = (
                    runtime.trunk(rgb)[-1].half().float()
                    if cached is None
                    else cached[None].to(self.device).float()
                )
        self.decode()
        self.p_rgb = self.p_cur

    @torch.no_grad()
    def decode(self):
        with self.runtime.amp():
            self.logits = self.runtime.model.predict_state(self.features, self.state)[
                0
            ].float()
        self.p_cur = to_grid(self.logits.sigmoid())

    def inputs(self):
        bands = torch.tensor(self.bands, device=self.device, dtype=torch.long)
        mask = torch.ones(1, len(bands), device=self.device, dtype=torch.bool)
        return (
            self.vit,
            self.p_rgb,
            self.p_cur,
            self.images,
            self.waves[bands][None],
            mask,
            self.waves[None],
        )

    @torch.no_grad()
    def acquire(self, band):
        value = observations(self.row, [band], self.runtime.cfg, self.rgb).to(
            self.device
        )
        with self.runtime.amp():
            self.runtime.model.update_state(
                self.state, value[None], self.waves[band : band + 1]
            )
        self.images = torch.cat(
            (self.images, to_grid(value[:, :1]).half().float()), dim=1
        )
        self.bands.append(band)
        self.decode()
