"""Save and reload predictions, so evaluation can be repeated without inference."""
import json
from dataclasses import asdict
from pathlib import Path

from perception_eval.inference.runner import ImagePrediction, InferenceRun
from perception_eval.models.base import Detection

PREDICTIONS_FILE = "predictions.json"
FORMAT_VERSION = 1


class PredictionError(ValueError):
    """A predictions file cannot be read."""


def save_predictions(run: InferenceRun, path: str | Path) -> None:
    raw = {"format_version": FORMAT_VERSION, **asdict(run)}
    Path(path).write_text(json.dumps(raw, indent=1), encoding="utf-8")


def load_predictions(path: str | Path) -> InferenceRun:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PredictionError(f"predictions file not found: {path}") from None
    except json.JSONDecodeError as e:
        raise PredictionError(f"{path} is not valid JSON: {e}") from None
    if not isinstance(raw, dict) or raw.get("format_version") != FORMAT_VERSION:
        raise PredictionError(f"{path}: not a version {FORMAT_VERSION} predictions file")
    try:
        predictions = tuple(
            ImagePrediction(
                image_id=p["image_id"],
                detections=tuple(
                    Detection(d["class_id"], d["class_name"], d["confidence"], tuple(d["bbox"]))
                    for d in p["detections"]
                ),
                inference_ms=p["inference_ms"],
                error=p["error"],
            )
            for p in raw["predictions"]
        )
        return InferenceRun(raw["model"], predictions, tuple(raw["class_mismatches"]))
    except (KeyError, TypeError) as e:
        raise PredictionError(f"{path}: missing or malformed field {e}") from None
