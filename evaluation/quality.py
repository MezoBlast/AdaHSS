import numpy as np
import torch


class Smeasure:
    """PySODMetrics 1.6.2 S-measure without per-image normalization.

    A scorer holds one boolean GT. Candidate probability maps have shape
    B x H x W. Float64 reductions preserve the reference's sample variance,
    centroid rounding and epsilon, including small foreground regions.
    """

    def __init__(self, gt):
        self.gt = gt.bool()
        self.fraction = float(self.gt.double().mean())
        self.regions = []
        h, w = self.gt.shape
        if 0 < self.fraction < 1:
            cy, cx = self.gt.nonzero().double().mean(0).round().long().tolist()
            cy, cx = cy + 1, cx + 1
            for ys, xs in (
                (slice(0, cy), slice(0, cx)),
                (slice(0, cy), slice(cx, w)),
                (slice(cy, h), slice(0, cx)),
                (slice(cy, h), slice(cx, w)),
            ):
                target = self.gt[ys, xs].double().flatten()
                if target.numel():
                    self.regions.append((ys, xs, target, target.numel() / (h * w)))

    def __call__(self, probability):
        p = probability.double()
        if p.ndim == 2:
            p = p[None]
        if tuple(p.shape[-2:]) != tuple(self.gt.shape):
            raise ValueError(
                "Search probabilities and GT must have the same resolution"
            )
        if self.fraction == 0:
            return 1 - p.mean((-2, -1))
        if self.fraction == 1:
            return p.mean((-2, -1))
        eps = np.spacing(1.0)
        obj = p.new_zeros(p.shape[0])
        for mask, weight, invert in (
            (self.gt, self.fraction, False),
            (~self.gt, 1 - self.fraction, True),
        ):
            x = p[:, mask]
            if invert:
                x = 1 - x
            mean = x.mean(1)
            std = x.std(1, correction=1) if x.shape[1] > 1 else torch.zeros_like(mean)
            obj += weight * 2 * mean / (mean.square() + 1 + std + eps)
        region = torch.zeros_like(obj)
        for ys, xs, target, weight in self.regions:
            x = p[:, ys, xs].flatten(1)
            mx, my = x.mean(1), target.mean()
            dx, dy = x - mx[:, None], target - my
            denominator = target.numel() - 1 + eps
            vx, vy = dx.square().sum(1) / denominator, dy.square().sum() / denominator
            cov = (dx * dy).sum(1) / denominator
            alpha = 4 * mx * my * cov
            beta = (mx.square() + my.square()) * (vx + vy)
            ssim = torch.where(alpha != 0, alpha / (beta + eps), (beta == 0).double())
            region += weight * ssim
        return ((obj + region) / 2).clamp_min(0)


def nauc(q, budget):
    """Trapezoid area of one curve q[0..budget] divided by budget."""
    q = np.asarray(q[: budget + 1], dtype=float)
    if len(q) != budget + 1:
        raise ValueError(
            f"curve has {len(q)} points, budget {budget} needs {budget + 1}"
        )
    return float((q[0] / 2 + q[1:-1].sum() + q[-1] / 2) / budget)
