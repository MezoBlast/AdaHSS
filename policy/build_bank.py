"""Label four random trajectories per training scene with one-step S-measure gains."""

import argparse

import numpy as np
import torch

from data.io import read_manifest
from data.observations import observations
from data.spectral import CONTENT_HW, rgb_and_mask
from evaluation.quality import Smeasure
from policy.model import to_grid
from policy.scene import Runtime
from predictor.adahss import PoolState
from settings import manifest, read_config, save_weights


def scene_states(index, count=200):
    """Prefixes of four random orders and up to 49 random candidates for each prefix."""
    rng = np.random.default_rng(2026 + index)
    orders = [rng.permutation(count).tolist() for _ in range(4)]
    for k in [*range(25), 28, 32]:
        for order in orders[: 4 if k < 16 or k in (20, 24) else 2]:
            chosen = order[:k]
            free = np.setdiff1d(np.arange(count), chosen)
            yield (
                chosen,
                sorted(rng.choice(free, min(49, len(free)), replace=False).tolist()),
            )


class ScoredScene:
    """Predictor quality of band sets on one training scene, scored against its mask.

    Every requested band is encoded once; sets are then evaluated from pooled codes.
    """

    def __init__(self, runtime, row, bands):
        self.runtime = runtime
        self.view = runtime.view(row)
        self.scorer = Smeasure(
            rgb_and_mask(row)[1][0, : CONTENT_HW[0], : CONTENT_HW[1]].to(runtime.device)
            > 0.5
        )
        self.encoded, self.images = {}, {}
        with torch.no_grad(), runtime.amp():
            for start in range(0, len(bands), 8):
                ids = bands[start : start + 8]
                pair = observations(row, ids, runtime.cfg, self.view.rgb).to(
                    runtime.device
                )
                enc = runtime.model.set_prompt.psi(
                    pair[None], runtime.waves[ids][None]
                )[0]
                for band, code, image in zip(ids, enc, to_grid(pair[:, :1]).half()):
                    self.encoded[band] = code.cpu()
                    self.images[band] = image[0].cpu()

    def state(self, bands):
        if not bands:
            return PoolState()
        codes = torch.stack([self.encoded[b] for b in bands]).to(self.runtime.device)
        return PoolState(
            len(bands), codes.float().sum(0, keepdim=True), codes.amax(0, keepdim=True)
        )

    @torch.no_grad()
    def evaluate(self, state):
        batch = 1 if state.count == 0 else len(state.total)
        features = self.view.features.expand(batch, -1, -1, -1)
        with self.runtime.amp():
            logits = self.runtime.model.predict_state(features, state)[0].float()
        prob = logits.sigmoid()[:, 0, : CONTENT_HW[0], : CONTENT_HW[1]]
        return self.scorer(prob), to_grid(prob[:, None])

    def candidates(self, state, bands, batch=4):
        pieces = []
        for start in range(0, len(bands), batch):
            codes = torch.stack(
                [self.encoded[b] for b in bands[start : start + batch]]
            ).to(self.runtime.device)
            total = codes.float() if not state.count else state.total + codes.float()
            maximum = codes if not state.count else torch.maximum(state.maximum, codes)
            gain, _ = self.evaluate(PoolState(state.count + 1, total, maximum))
            pieces.append(gain.cpu())
        return torch.cat(pieces)


@torch.no_grad()
def label_scene(runtime, row, states):
    """One-step S-measure gains (×100) of the candidates in each (acquired, candidates) state."""
    ids = sorted({b for chosen, candidates in states for b in chosen + candidates})
    scored = ScoredScene(runtime, row, ids)
    records = []
    for chosen, candidates in states:
        parent = scored.state(chosen)
        q, current = scored.evaluate(parent)
        targets = 100 * (scored.candidates(parent, candidates) - q.cpu())
        records.append(
            dict(
                bands=chosen,
                candidates=candidates,
                target=targets.float(),
                current=current[0].half().cpu(),
            )
        )
    images = torch.zeros(200, *scored.view.p_cur.shape[-2:], dtype=torch.float16)
    for band, image in scored.images.items():
        images[band] = image
    return dict(
        scene_id=row["scene_id"],
        vit=scored.view.vit[0].half().cpu(),
        p_rgb=scored.view.p_rgb[0].half().cpu(),
        images=images,
        records=records,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    cfg = read_config(args.config)
    runtime = Runtime(cfg, args.device)
    for index, row in enumerate(read_manifest(manifest(cfg, "train"), "train")):
        dest = cfg["work_dir"] / "bank" / (row["scene_id"] + ".pt")
        save_weights(dest, label_scene(runtime, row, list(scene_states(index))))
        print(dest, flush=True)


if __name__ == "__main__":
    main()
