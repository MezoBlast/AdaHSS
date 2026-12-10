import numpy as np


def sample_training_bands(rng, num_bands=200):
    if rng.random() < 0.1:
        return []
    if rng.random() < 0.7:
        count = int(rng.integers(1, 17))
    else:
        count = int(
            np.clip(
                np.rint(np.exp(rng.uniform(np.log(17), np.log(num_bands)))),
                17,
                num_bands,
            )
        )
    return sorted(rng.choice(num_bands, count, replace=False).tolist())
