import numpy as np

from policy.model import SetPolicy


def uniform_bands(k, count=200):
    return np.rint(np.linspace(0, count - 1, k)).astype(int).tolist() if k else []


class Uniform(SetPolicy):
    def select_set(self, budget, view):
        return uniform_bands(budget, len(view.waves))
