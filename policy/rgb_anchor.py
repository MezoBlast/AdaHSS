from policy.fixed_anchor import snapped
from policy.model import SetPolicy


class RGBAnchor(SetPolicy):
    """The AdaHSS policy's first choice from RGB alone, snapped into the uniform set."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def select_set(self, budget, view):
        return snapped([self.policy.choose(view)], budget) if budget else []
