import torch
from torch.nn import functional as F

from policy.model import FeedbackPolicy

TARGET_SCALE = 1000.0


class DIME(FeedbackPolicy):
    """Value network trained to predict the one-step reduction in segmentation BCE."""


def pixel_bce(logits, gt):
    """Per-scene mean BCE of B×1×canvas predictor logits against B×H×W content-area masks."""
    x = logits[:, 0, : gt.shape[-2], : gt.shape[-1]].float()
    return F.binary_cross_entropy_with_logits(x, gt.float(), reduction="none").mean(
        (1, 2)
    )


def explore(values, acquired, eps, generator):
    """Epsilon-greedy choice among the unacquired bands of each state."""
    best = values.masked_fill(acquired, float("-inf")).argmax(1)
    uniform = torch.multinomial((~acquired).float(), 1, generator=generator)[:, 0]
    coin = torch.rand(len(values), device=values.device, generator=generator) < eps
    return torch.where(coin, uniform, best)


def trajectory(model, views, targets, steps, epsilon, generator):
    """Accumulate the mean one-step value loss along epsilon-greedy trajectories."""
    acquired = torch.zeros(len(views), 200, dtype=torch.bool, device=views[0].device)
    losses = []
    for _ in range(steps):
        before = pixel_bce(torch.cat([v.logits for v in views]), targets)
        inputs = tuple(torch.cat(group) for group in zip(*(v.inputs() for v in views)))
        with views[0].runtime.amp():
            scores = model(*inputs).float()
        actions = explore(scores.detach(), acquired, epsilon, generator)
        for view, band in zip(views, actions.tolist()):
            view.acquire(band)
        after = pixel_bce(torch.cat([v.logits for v in views]), targets)
        delta = (before - after) * TARGET_SCALE
        predicted = scores.gather(1, actions[:, None])[:, 0]
        loss = F.mse_loss(predicted, delta)
        (loss / steps).backward()
        losses.append(loss.detach())
        acquired.scatter_(1, actions[:, None], True)
    return torch.stack(losses).mean()
