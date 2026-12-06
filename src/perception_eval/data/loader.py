"""Load a dataset folder: annotations.json plus the images it refers to."""
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from perception_eval.data.annotations import (
    ANNOTATION_FILE,
    AnnotationError,
    DatasetAnnotations,
    ImageAnnotation,
    load_annotations,
)


class ImageReadError(OSError):
    """An image is missing or cannot be decoded."""


def decode_image(data: bytes) -> np.ndarray | None:
    """Decode to BGR, or None when the bytes are not a readable image."""
    if not data:  # imdecode raises on an empty buffer instead of returning None
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


@dataclass(frozen=True)
class Dataset:
    """Annotations are read up front; images are read only when asked for."""

    root: Path
    annotations: DatasetAnnotations

    @property
    def classes(self) -> dict[int, str]:
        return self.annotations.classes

    def __len__(self) -> int:
        return len(self.annotations.images)

    def __iter__(self) -> Iterator[ImageAnnotation]:
        return iter(self.annotations.images)

    def image_path(self, record: ImageAnnotation) -> Path:
        return self.root / record.image_path

    def load_image(self, record: ImageAnnotation) -> np.ndarray:
        path = self.image_path(record)
        try:
            data = path.read_bytes()  # unlike cv2.imread, works with non-ASCII Windows paths
        except OSError as e:
            raise ImageReadError(f"cannot read {path}: {e.strerror}") from None
        image = decode_image(data)
        if image is None:
            raise ImageReadError(f"cannot decode {path}")
        return image


def load_dataset(path: str | Path) -> Dataset:
    root = Path(path)
    if not root.is_dir():
        raise AnnotationError(f"dataset folder not found: {root}")
    return Dataset(root, load_annotations(root / ANNOTATION_FILE))


def split_by_sequence(
    images: Sequence[ImageAnnotation], fraction: float, seed: int = 42
) -> tuple[list[ImageAnnotation], list[ImageAnnotation]]:
    """Split into two parts without ever dividing a video sequence.

    Images without a sequence_id count as sequences of one. About `fraction` of the
    sequences (not of the frames) go into the first part. Order is preserved.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between 0 and 1")

    def group(index: int) -> tuple:
        sequence = images[index].sequence_id
        return ("image", index) if sequence is None else ("sequence", sequence)

    groups = list(dict.fromkeys(group(i) for i in range(len(images))))
    random.Random(seed).shuffle(groups)
    chosen = set(groups[: round(len(groups) * fraction)])
    first, second = [], []
    for index, image in enumerate(images):
        (first if group(index) in chosen else second).append(image)
    return first, second
