import numpy as np

from evaluation.quality import nauc
from policy.build_bank import ScoredScene
from policy.model import SetPolicy
from policy.uniform import uniform_bands


def snapped(picks, k):
    """The k-band uniform set with each pick replacing its nearest free uniform band."""
    if k <= len(picks):
        return list(picks[:k])
    grid, fixed = uniform_bands(k), set()
    for p in picks:
        if p in grid:
            fixed.add(grid.index(p))
            continue
        i = min(
            (i for i in range(k) if i not in fixed),
            key=lambda i: (abs(grid[i] - p), grid[i]),
        )
        grid[i] = p
        fixed.add(i)
    return sorted(grid)


class FixedAnchor(SetPolicy):
    def __init__(self, anchor):
        super().__init__()
        self.anchor = int(anchor)

    def select_set(self, budget, view):
        return snapped([self.anchor], budget)


def fit(runtime, rows, budget=16):
    """The anchor band with the highest mean training-scene S-measure area over budgets 0..16."""
    anchors = range(len(runtime.waves))
    sets = [[snapped([anchor], k) for k in range(budget + 1)] for anchor in anchors]
    bands = sorted({b for curve in sets for subset in curve for b in subset})
    totals = np.zeros(len(anchors))
    for row in rows:
        scored = ScoredScene(runtime, row, bands)
        scores = {}
        for anchor, curve in enumerate(sets):
            for subset in curve:
                key = tuple(subset)
                if key not in scores:
                    scores[key] = float(scored.evaluate(scored.state(subset))[0][0])
            totals[anchor] += nauc([scores[tuple(s)] for s in curve], budget)
    return dict(common_first=int(totals.argmax()))
