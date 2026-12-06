"""Adapter for Ultralytics detectors (YOLO and others it can load)."""
from pathlib import Path

import numpy as np

from perception_eval.models.base import Detection, DetectorAdapter, ModelError, file_digest


class UltralyticsAdapter(DetectorAdapter):
    _model = None

    def load(self, model_path: str | Path) -> None:
        path = Path(model_path)
        # Check first: given a missing file, Ultralytics may try to download one instead.
        if not path.is_file():
            raise ModelError(f"model weights not found: {path}")
        try:
            import ultralytics  # imported here so the rest of the tool works without it
        except ImportError:
            raise ModelError('ultralytics is not installed: pip install -e ".[yolo]"') from None
        try:
            model = ultralytics.YOLO(str(path))
        except Exception as e:  # a bad weights file can fail in many ways
            raise ModelError(f"could not load {path}: {e}") from e
        if model.task != "detect":
            raise ModelError(f"{path} is a '{model.task}' model, not a detector")
        self._model = model
        self.classes = dict(model.names)
        self.version = f"{path.name} sha256:{file_digest(path)} ultralytics {ultralytics.__version__}"

    def predict(self, image: np.ndarray) -> list[Detection]:
        if self._model is None:
            raise ModelError("call load() before predict()")
        result = self._model.predict(
            image, conf=self.confidence, imgsz=self.image_size, device=self.device,
            verbose=False, save=False,
        )[0]
        boxes = result.boxes
        return [
            Detection(int(c), self.classes[int(c)], float(p), tuple(float(v) for v in xyxy))
            for c, p, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
        ]
