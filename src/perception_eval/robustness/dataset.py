"""A degraded view of a dataset, made in memory while images are loaded."""
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from perception_eval.data.annotations import ImageAnnotation
from perception_eval.data.loader import Dataset
from perception_eval.robustness.transforms import apply_transform


@dataclass(frozen=True)
class Condition:
    transform: str
    level: float

    @property
    def name(self) -> str:
        return f"{self.transform}_{self.level}"


def conditions(robustness: Mapping[str, Mapping]) -> list[Condition]:
    """Every (transform, level) of a robustness config section, in its order."""
    return [Condition(name, level) for name, settings in robustness.items()
            for level in settings["levels"]]


def image_rng(seed: int, transform: str, image_id: str) -> np.random.Generator:
    """The same for an image however many others are processed, and in any order.

    The level is deliberately left out: severities of one transform share the random
    pattern (noise, blur direction), so they differ in strength, not in luck.
    """
    key = repr((seed, transform, image_id)).encode("utf-8")
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


@dataclass(frozen=True)
class TransformedDataset(Dataset):
    """Same files and ground truth as the original; only the loaded pixels differ."""

    condition: Condition
    seed: int

    def load_image(self, record: ImageAnnotation) -> np.ndarray:
        rng = image_rng(self.seed, self.condition.transform, record.image_id)
        return apply_transform(self.condition.transform, super().load_image(record),
                               record.objects, self.condition.level, rng)


def transformed(dataset: Dataset, condition: Condition, seed: int) -> TransformedDataset:
    return TransformedDataset(dataset.root, dataset.annotations, condition, seed)
