"""The interface every detector implements, and the common detection format."""
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from perception_eval.boxes import Box


class ModelError(RuntimeError):
    """The detector cannot be loaded or used."""


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: Box  # xyxy pixels of the original image


class DetectorAdapter(ABC):
    """Call load() once, then predict() per image."""

    def __init__(self, name: str, confidence: float = 0.25, image_size: int = 640, device: str = "cpu"):
        self.name = name
        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self.version: str | None = None  # set by load()
        self.classes: dict[int, str] = {}  # set by load()

    @abstractmethod
    def load(self, model_path: str | Path) -> None:
        """Load the weights and set version and classes."""

    @abstractmethod
    def predict(self, image: np.ndarray) -> list[Detection]:
        """Detect objects in a BGR image, keeping only those at or above self.confidence."""

    def info(self) -> dict:
        return {"name": self.name, "version": self.version, "confidence": self.confidence,
                "image_size": self.image_size, "device": self.device}


def file_digest(path: str | Path) -> str:
    """Short content hash, so two weight files with the same name can be told apart."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
