import numpy as np

from policy.model import Policy


def complete_order(prefix, waves):
    """Append the band farthest in wavelength from those chosen; the lower index breaks ties."""
    order = list(prefix)
    waves = np.asarray(waves)
    while len(order) < len(waves):
        remaining = [i for i in range(len(waves)) if i not in order]
        distance = np.abs(waves[remaining, None] - waves[order][None]).min(1)
        order.append(remaining[int(np.argmax(distance))])
    return order


class FarthestPoint(Policy):
    def choose(self, view):
        if not view.bands:
            return (len(view.waves) - 1) // 2
        return complete_order(view.bands, view.waves.cpu().numpy())[len(view.bands)]
