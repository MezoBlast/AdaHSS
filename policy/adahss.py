import torch

from policy.model import FeedbackPolicy


class AdaHSSPolicy(FeedbackPolicy):
    """FeedbackPolicy on the RGB-only and current probability maps.

    Parameters whose shapes match the four-map network start from a seeded
    four-map initialization, so seed 2026 reproduces the paper's initialization.
    """

    def __init__(self):
        donor = FeedbackPolicy()
        with torch.random.fork_rng():
            super().__init__(map_inputs=2)
        target = self.state_dict()
        target.update(
            {
                k: v
                for k, v in donor.state_dict().items()
                if k in target and target[k].shape == v.shape
            }
        )
        self.load_state_dict(target)
