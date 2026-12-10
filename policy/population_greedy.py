import numpy as np

from policy.build_bank import ScoredScene
from policy.farthest_point import complete_order
from policy.model import Policy


class PopulationGreedy(Policy):
    def __init__(self, order):
        super().__init__()
        self.order = list(order)

    def choose(self, view):
        return self.order[len(view.bands)]


def fit(runtime, rows, steps=32):
    """Greedily add the band with the highest mean training-scene S-measure, then complete by farthest point.

    Band codes take about 2 GB per scene, so each step encodes every scene again.
    """
    bands = list(range(len(runtime.waves)))
    order = []
    for _ in range(steps):
        remaining = [i for i in bands if i not in order]
        quality = np.zeros(len(remaining), dtype=np.float64)
        for row in rows:
            scored = ScoredScene(runtime, row, bands)
            quality += scored.candidates(scored.state(order), remaining).numpy()
            del scored
        order.append(remaining[int(quality.argmax())])
    return dict(order=complete_order(order, runtime.waves.cpu().numpy()))
