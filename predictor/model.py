"""Training and inference contract for a segmentation method."""

from abc import ABC, abstractmethod
from pathlib import Path

from torch.utils.data import Dataset

from data.io import load_image, read_manifest

THIRD_PARTY = Path(__file__).resolve().parents[1] / "third_party"


class RGBDataset(Dataset):
    def __init__(self, args, transform):
        self.rows = read_manifest(args.manifest, args.split)
        self.transform = transform
        self.augment = args.augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return self.transform(
            load_image(row, "rgb"),
            load_image(row, "mask"),
            row if self.augment else dict(row, split="test"),
        )


class Predictor(ABC):
    @abstractmethod
    def predict(self, batch):
        """Return foreground probabilities on the content area."""


class SupervisedPredictor(Predictor):
    def dataset(self, args):
        return RGBDataset(args, self.transform)

    @abstractmethod
    def step(self, batch):
        """Train on a batch and return its loss."""
