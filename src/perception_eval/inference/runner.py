"""Run a loaded detector over every image of a dataset."""
import logging
import time
from dataclasses import dataclass

from perception_eval.data.loader import Dataset, ImageReadError
from perception_eval.models.base import Detection, DetectorAdapter

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImagePrediction:
    """A failed image has an error message and no time; it is not 'nothing detected'."""

    image_id: str
    detections: tuple[Detection, ...]
    inference_ms: float | None
    error: str | None = None


@dataclass(frozen=True)
class InferenceRun:
    model: dict
    predictions: tuple[ImagePrediction, ...]
    class_mismatches: tuple[str, ...]

    @property
    def failures(self) -> list[ImagePrediction]:
        return [p for p in self.predictions if p.error is not None]

    @property
    def mean_inference_ms(self) -> float | None:
        times = [p.inference_ms for p in self.predictions if p.inference_ms is not None]
        return sum(times) / len(times) if times else None


def class_mismatches(model_classes: dict[int, str], dataset_classes: dict[int, str]) -> list[str]:
    """Dataset classes the model does not know under the same id and name."""
    return [
        f"dataset class {i} '{name}' is "
        + (f"'{model_classes[i]}' in the model" if i in model_classes else "not in the model")
        for i, name in sorted(dataset_classes.items())
        if model_classes.get(i) != name
    ]


def run_inference(adapter: DetectorAdapter, dataset: Dataset) -> InferenceRun:
    """Predict every image. One bad image is recorded and does not stop the run.

    inference_ms is the wall time of adapter.predict(): pre-processing, the network and
    post-processing, but not reading the image from disk. The first readable image is
    predicted once beforehand, untimed, so that start-up cost is not counted.
    """
    mismatches = class_mismatches(adapter.classes, dataset.classes)
    if mismatches:
        log.warning("%d dataset classes do not match the model, so its predictions cannot "
                    "be scored against them; first: %s", len(mismatches), mismatches[0])

    predictions = []
    warmed_up = False
    for record in dataset:
        try:
            image = dataset.load_image(record)
            if not warmed_up:
                adapter.predict(image)
                warmed_up = True
            start = time.perf_counter()
            detections = adapter.predict(image)
            elapsed = (time.perf_counter() - start) * 1000
        except Exception as e:  # detectors raise all sorts of errors
            if not isinstance(e, ImageReadError):
                log.debug("inference failed on %s", record.image_id, exc_info=True)
            message = f"{type(e).__name__}: {e}"
            log.error("%s: %s", record.image_id, message)
            predictions.append(ImagePrediction(record.image_id, (), None, message))
        else:
            predictions.append(ImagePrediction(record.image_id, tuple(detections), elapsed))
    return InferenceRun(adapter.info(), tuple(predictions), tuple(mismatches))
