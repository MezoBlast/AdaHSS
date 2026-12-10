"""SEFA: a stochastic latent segmenter that scores bands by their share of the output gradient.

Each band and the RGB features own a Gaussian latent group. A band is scored by
the norm of the predicted foreground probability's gradient with respect to its
latent, relative to the gradients of all groups.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from policy.model import GRID, WAVE_DIM, Policy, wave_code

BANDS = 200
LATENT = 4
RGB_LATENT = 16
OUT_HW = (48, 66)
STRIDE = 8
MIN_SIGMA = 1e-3


def positions():
    """The 6×8 output cells whose gradients are scored, every STRIDE cells from STRIDE/2."""
    ys, xs = (
        torch.arange(STRIDE // 2, OUT_HW[0], STRIDE),
        torch.arange(STRIDE // 2, OUT_HW[1], STRIDE),
    )
    return ys[:, None].expand(-1, len(xs)).flatten(), xs[None].expand(
        len(ys), -1
    ).flatten()


class BandEncoder(nn.Module):
    """Latent mean and standard deviation of one band on SCENE_HW.

    The input is the band image on GRID, zeroed when the band is not acquired,
    its acquisition flag and its wavelength.
    """

    def __init__(self, hidden=64, latent=LATENT):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, hidden, 3, stride=2, padding=1),
        )
        self.wave = nn.Linear(WAVE_DIM, hidden)
        self.out = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, 2 * latent, 1),
        )

    def forward(self, images, acquired, waves):
        flag = acquired.float()[:, None, None, None]
        x = F.adaptive_avg_pool2d(images[:, None].float(), OUT_HW) * flag
        h = (
            self.conv(torch.cat((x, flag.expand_as(x)), 1))
            + self.wave(wave_code(waves))[..., None, None]
        )
        mu, pre = self.out(h).chunk(2, 1)
        return mu, F.softplus(pre) + MIN_SIGMA


class Residual(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class SEFA(Policy):
    def __init__(self, dim=384, blocks=4, latent=LATENT, hidden=64):
        super().__init__()
        self.latent = latent
        self.encoder = BandEncoder(hidden, latent)
        self.rgb_encoder = nn.Sequential(
            nn.Conv2d(1024, 256, 1), nn.GELU(), nn.Conv2d(256, 2 * RGB_LATENT, 1)
        )
        self.context = nn.Conv2d(RGB_LATENT, dim, 1)
        self.mix = nn.Conv2d(BANDS * latent, dim, 1)
        self.blocks = nn.Sequential(*(Residual(dim) for _ in range(blocks)))
        self.out = nn.Sequential(
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, 64, 1),
            nn.Upsample(size=OUT_HW, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )

    def distribution(self, acquired, images, waves):
        """Band latents for B states, each B×200×latent×SCENE_HW.

        `acquired` is B×200 and `images` is B×200×GRID; only acquired images are read.
        """
        b = len(acquired)
        mu, sigma = self.encoder(
            torch.zeros(BANDS, *images.shape[-2:], device=waves.device),
            torch.zeros(BANDS, dtype=torch.bool, device=waves.device),
            waves,
        )
        mu = mu[None].expand(b, -1, -1, -1, -1).clone()
        sigma = sigma[None].expand(b, -1, -1, -1, -1).clone()
        state, band = acquired.nonzero(as_tuple=True)
        if len(state):
            band_mu, band_sigma = self.encoder(
                images[state, band],
                torch.ones_like(band, dtype=torch.bool),
                waves[band],
            )
            mu = mu.index_put((state, band), band_mu.to(mu.dtype))
            sigma = sigma.index_put((state, band), band_sigma.to(sigma.dtype))
        return mu, sigma

    def rgb(self, vit):
        """RGB latent mean and standard deviation from 1024×SCENE_HW SAM3 features."""
        mu, pre = self.rgb_encoder(vit).chunk(2, 1)
        return mu, F.softplus(pre) + MIN_SIGMA

    @staticmethod
    def draw(mu, sigma, samples, generator):
        return mu + sigma * torch.randn(
            (samples, *mu.shape), device=mu.device, generator=generator
        )

    def logits(self, z, c):
        """Foreground logits S×B×OUT_HW from S samples of band latents z and RGB latents c."""
        s, b = z.shape[:2]
        x = self.mix(z.flatten(0, 1).flatten(1, 2)) + self.context(c.flatten(0, 1))
        return self.out(self.blocks(x))[:, 0].view(s, b, *OUT_HW)

    @torch.no_grad()
    def scores(self, vit, images, acquired, waves, samples, generator):
        """B×200 acquisition scores; acquired bands are -inf."""
        mu, sigma = self.distribution(acquired, images, waves)
        rgb_mu, rgb_sigma = self.rgb(vit)
        noise = torch.randn((samples, *mu.shape), device=mu.device, generator=generator)
        z = (mu + sigma * noise).requires_grad_(True)
        c = self.draw(rgb_mu, rgb_sigma, samples, generator).requires_grad_(True)
        ys, xs = positions()
        total = torch.zeros(acquired.shape, device=mu.device)
        with torch.enable_grad():
            p = self.logits(z, c).float().sigmoid()[..., ys, xs].sum((0, 1))
            for v in range(len(ys)):
                band_grad, rgb_grad = torch.autograd.grad(
                    p[v], (z, c), retain_graph=v < len(ys) - 1
                )
                band_norm = band_grad.flatten(3).norm(dim=-1)
                rgb_norm = rgb_grad.flatten(2).norm(dim=-1)[..., None]
                total += (
                    band_norm / (band_norm.sum(-1, keepdim=True) + rgb_norm + 1e-8)
                ).mean(0)
        return (total / len(ys)).masked_fill(acquired, float("-inf"))

    def choose(self, view):
        count = len(view.waves)
        acquired = torch.zeros(1, count, dtype=torch.bool, device=view.device)
        acquired[0, view.bands] = True
        images = torch.zeros(1, count, *GRID, device=view.device, dtype=torch.float16)
        if view.bands:
            images[0, view.bands] = view.images[0].half()
        seed = 2026 * 10**7 + int(view.row["scene_id"]) * 1000 + len(view.bands)
        generator = torch.Generator(device=view.device).manual_seed(seed)
        with (
            torch.enable_grad(),
            torch.autocast(view.device.type, dtype=torch.bfloat16),
        ):
            scores = self.scores(view.vit, images, acquired, view.waves, 16, generator)
        return int(scores.masked_fill(acquired, -torch.inf).argmax(1)[0])


def kl_normal(mu, sigma):
    """KL(N(mu, sigma²) ‖ N(0, 1)) per state, divided by the number of output pixels."""
    return (
        0.5
        * (sigma.square() + mu.square() - 2 * sigma.log() - 1).flatten(1).sum(1)
        / (OUT_HW[0] * OUT_HW[1])
    )


def mixture_nll(logits, target):
    """Per-state pixel NLL of the sample mixture p = mean_s sigmoid(logits_s)."""
    log_s = math.log(len(logits))
    log_p = torch.logsumexp(F.logsigmoid(logits), 0) - log_s
    log_q = torch.logsumexp(F.logsigmoid(-logits), 0) - log_s
    return -(target * log_p + (1 - target) * log_q).mean((-2, -1))


def forward_loss(model, scenes, acquired, targets, samples, generator):
    """Mixture NLL and the KL of all band and RGB latent groups per state."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mu, sigma = model.distribution(acquired, scenes.images, scenes.waves)
        rgb_mu, rgb_sigma = model.rgb(scenes.vit.float())
        z = mu + sigma * torch.randn(
            (samples, *mu.shape), device=mu.device, generator=generator
        )
        logits = model.logits(z, model.draw(rgb_mu, rgb_sigma, samples, generator))
    nll = mixture_nll(logits.float(), targets)
    kl = kl_normal(mu.float(), sigma.float()) + kl_normal(
        rgb_mu.float(), rgb_sigma.float()
    )
    return nll, kl


def draw_sets(b, low_share, generator, device):
    """B random acquired sets.

    The size is uniform on 0..32 with probability `low_share` and uniform on
    33..200 otherwise; the bands are uniform given the size.
    """
    low = torch.rand(b, device=device, generator=generator) < low_share
    k = torch.where(
        low,
        torch.randint(0, 33, (b,), device=device, generator=generator),
        torch.randint(33, BANDS + 1, (b,), device=device, generator=generator),
    )
    rank = (
        torch.rand(b, BANDS, device=device, generator=generator).argsort(1).argsort(1)
    )
    return rank < k[:, None]
