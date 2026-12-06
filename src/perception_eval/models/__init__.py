"""Detector adapters. To add a detector, subclass DetectorAdapter and register it here."""
from perception_eval.models.base import Detection, DetectorAdapter, ModelError
from perception_eval.models.ultralytics_adapter import UltralyticsAdapter

ADAPTERS: dict[str, type[DetectorAdapter]] = {"ultralytics": UltralyticsAdapter}


def build_adapter(config) -> DetectorAdapter:
    """Create and load the detector described by a ModelConfig."""
    if config.adapter not in ADAPTERS:
        raise ModelError(f"unknown adapter '{config.adapter}', available: {sorted(ADAPTERS)}")
    adapter = ADAPTERS[config.adapter](
        name=config.name, confidence=config.confidence,
        image_size=config.image_size, device=config.device,
    )
    adapter.load(config.weights)
    return adapter


__all__ = ["ADAPTERS", "Detection", "DetectorAdapter", "ModelError", "build_adapter"]
