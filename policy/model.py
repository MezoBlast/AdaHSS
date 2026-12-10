"""Policy interfaces and the Perceiver-style value network shared by AdaHSS and DIME."""

from abc import ABC, abstractmethod
import math

import torch
from torch import nn
from torch.nn import functional as F

from data.spectral import CONTENT_HW

FREQS = 8
WAVE_DIM = 2 * FREQS
COUNT_SCALE = 32
SCENE_HW = (24, 33)  # SAM3 feature grid
GRID = (84, 116)  # policy grid for probability maps and band images
CELLS = (3, 4)  # tokens per band image


class Policy(nn.Module, ABC):
    @abstractmethod
    def choose(self, view):
        """Return an unobserved band index for the current scene."""


def wave_code(waves):
    """Sinusoidal code of wavelengths normalized to [0, 1] over 400–1000 nm."""
    x = (torch.as_tensor(waves, dtype=torch.float32) - 400) / 600
    angles = (
        x[..., None]
        * (2 ** torch.arange(FREQS, device=x.device, dtype=torch.float32))
        * math.pi
    )
    return torch.cat((angles.sin(), angles.cos()), -1)


def to_grid(x):
    """Average-pool the content area of B×C×canvas maps to B×C×GRID."""
    return F.adaptive_avg_pool2d(x[..., : CONTENT_HW[0], : CONTENT_HW[1]].float(), GRID)


def _conv(channels):
    layers = []
    for c_in, c_out in zip(channels, channels[1:]):
        layers += [nn.Conv2d(c_in, c_out, 3, stride=2, padding=1), nn.GELU()]
    return nn.Sequential(*layers)


class CrossBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm_query, self.norm_memory, self.norm_ff = (
            nn.LayerNorm(dim),
            nn.LayerNorm(dim),
            nn.LayerNorm(dim),
        )
        self.attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
        )

    def forward(self, query, memory, padding=None):
        memory = self.norm_memory(memory)
        query = (
            query
            + self.attn(
                self.norm_query(query),
                memory,
                memory,
                key_padding_mask=padding,
                need_weights=False,
            )[0]
        )
        return query + self.ff(self.norm_ff(query))


class SelfBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm, self.norm_ff = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
        )

    def forward(self, x):
        y = self.norm(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.ff(self.norm_ff(x))


class FeedbackPolicy(Policy):
    def __init__(
        self,
        dim=512,
        latents=256,
        heads=8,
        depth=6,
        decoder=3,
        dropout=0.1,
        map_inputs=4,
        cells=CELLS,
    ):
        super().__init__()
        self.map_inputs, self.cells = map_inputs, tuple(cells)
        self.vit = nn.Sequential(
            nn.Conv2d(1024, dim - 128, 1), nn.GroupNorm(8, dim - 128), nn.GELU()
        )
        self.maps = nn.Sequential(
            nn.Conv2d(map_inputs, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.GELU(),
        )
        self.mix = nn.Conv2d(dim, dim, 1)
        self.position = nn.Parameter(torch.zeros(1, dim, *SCENE_HW))
        self.band = _conv((3, 32, 64, 128))
        self.band_out = nn.Linear(128, dim)
        self.cell = nn.Parameter(torch.zeros(1, 1, self.cells[0] * self.cells[1], dim))
        self.wave = nn.Linear(WAVE_DIM, dim)
        self.count = nn.Linear(2, dim)
        self.latents = nn.Parameter(torch.zeros(1, latents, dim))
        self.read = nn.ModuleList(
            (CrossBlock(dim, heads, dropout), CrossBlock(dim, heads, dropout))
        )
        self.process = nn.ModuleList(
            SelfBlock(dim, heads, dropout) for _ in range(depth)
        )
        self.query = nn.Sequential(
            nn.Linear(WAVE_DIM + 1, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.decode = nn.ModuleList(
            CrossBlock(dim, heads, dropout) for _ in range(decoder)
        )
        self.out = nn.Linear(dim, 1)
        for p in (self.position, self.cell, self.latents):
            nn.init.trunc_normal_(p, std=0.02)

    def band_tokens(self, images, p_cur, waves):
        """B×K×GRID band images → B×(K·cells)×dim tokens."""
        b, k = images.shape[:2]
        x = torch.stack(
            (images, p_cur.expand(-1, k, -1, -1), images * p_cur), 2
        ).flatten(0, 1)
        x = F.adaptive_avg_pool2d(self.band(x), self.cells).flatten(2).transpose(1, 2)
        tokens = self.band_out(x).view(b, k, self.cells[0] * self.cells[1], -1)
        return (tokens + self.cell + self.wave(wave_code(waves))[:, :, None]).flatten(
            1, 2
        )

    def encode(self, vit, p_rgb, p_cur, images, waves, mask):
        b = vit.shape[0]
        maps = self.maps(
            torch.cat((p_rgb, p_cur), 1)
            if self.map_inputs == 2
            else torch.cat((p_rgb, p_cur, p_cur - p_rgb, 4 * p_cur * (1 - p_cur)), 1)
        )
        scene = (
            self.mix(
                torch.cat(
                    (self.vit(vit), F.adaptive_avg_pool2d(maps, vit.shape[-2:])), 1
                )
            )
            + self.position
        )
        scene = scene.flatten(2).transpose(1, 2)
        k = mask.sum(1, keepdim=True).float()
        count = self.count(torch.cat((k / COUNT_SCALE, (k == 0).float()), -1))[:, None]
        tokens, padding = (
            [scene, count],
            [torch.zeros(b, scene.shape[1] + 1, dtype=torch.bool, device=vit.device)],
        )
        if mask.shape[1]:
            tokens.append(self.band_tokens(images, p_cur, waves))
            padding.append((~mask).repeat_interleave(self.cells[0] * self.cells[1], 1))
        memory, padding = torch.cat(tokens, 1), torch.cat(padding, 1)
        latent = self.latents.expand(b, -1, -1)
        for block in self.read:
            latent = block(latent, memory, padding)
        for block in self.process:
            latent = block(latent)
        return latent, scene

    def forward(self, vit, p_rgb, p_cur, images, waves, mask, candidates):
        """Score M candidate wavelengths for each of B states.

        vit is B×1024×SCENE_HW, p_rgb and p_cur are B×1×GRID, images is
        B×K×GRID, waves and mask are B×K and candidates is B×M.
        """
        latent, scene = self.encode(vit, p_rgb, p_cur, images, waves, mask)
        if mask.shape[1]:
            # Distance to the nearest acquired wavelength.
            gap = (
                (candidates[..., None] - waves[:, None])
                .abs()
                .masked_fill(~mask[:, None], float("inf"))
                .min(-1)
                .values
            )
            gap = torch.where(torch.isfinite(gap), gap / 600, torch.ones_like(gap))
        else:
            gap = torch.ones_like(candidates)
        query = self.query(torch.cat((wave_code(candidates), gap[..., None]), -1))
        memory = torch.cat((latent, scene), 1)
        x = query
        for block in self.decode:
            x = block(x, memory)
        return self.out(x)[..., 0]

    def choose(self, view):
        with torch.no_grad(), torch.autocast(view.device.type, dtype=torch.bfloat16):
            scores = self(*view.inputs())[0].float()
        scores[view.bands] = -torch.inf
        return int(scores.argmax())


class SetPolicy(nn.Module, ABC):
    """A rule that builds the selected set independently at each budget."""

    @abstractmethod
    def select_set(self, budget, view):
        """Return the band indices for a budget, given the RGB-only view."""
