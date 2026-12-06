"""Draw ground truth and predictions on the images, using the same matching as the metrics."""
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from perception_eval.data.annotations import ObjectAnnotation
from perception_eval.data.loader import Dataset
from perception_eval.evaluation.evaluator import check_inputs
from perception_eval.evaluation.matching import Match, match_image
from perception_eval.inference.runner import InferenceRun
from perception_eval.models.base import Detection

log = logging.getLogger(__name__)

# BGR
CORRECT = (0, 200, 0)  # green: matched prediction
FALSE_POSITIVE = (0, 0, 255)  # red: prediction without a match
MISSED = (0, 165, 255)  # orange: ground truth without a match
TRUTH = (255, 255, 255)  # white: ground truth that was matched

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.4
BANNER_HEIGHT = 20


@dataclass(frozen=True)
class Overlay:
    image_id: str
    path: Path
    correct: int
    false_positives: int
    missed: int


def draw_box(image: np.ndarray, bbox, colour, thickness: int, label: str = "", below: bool = False):
    x1, y1, x2, y2 = (round(v) for v in bbox)
    cv2.rectangle(image, (x1, y1), (x2, y2), colour, thickness)
    if not label:
        return
    (width, height), _ = cv2.getTextSize(label, FONT, FONT_SCALE, 1)
    left = max(0, min(x1, image.shape[1] - width - 2))
    top = max(0, min(y2 - height - 4 if below else y1, image.shape[0] - height - 4))
    cv2.rectangle(image, (left, top), (left + width + 2, top + height + 4), colour, -1)
    cv2.putText(image, label, (left + 1, top + height + 1), FONT, FONT_SCALE, (0, 0, 0), 1, cv2.LINE_AA)


def draw_overlay(
    image: np.ndarray,
    detections: Sequence[Detection],
    objects: Sequence[ObjectAnnotation],
    matches: Sequence[Match],
) -> np.ndarray:
    """Return a copy with the boxes and, above the image, a legend with the counts."""
    canvas = image.copy()
    matched_detections = {m.detection for m in matches}
    matched_objects = {m.object for m in matches}
    for i, obj in enumerate(objects):
        if i in matched_objects:
            draw_box(canvas, obj.bbox, TRUTH, 1)
    for i, obj in enumerate(objects):
        if i not in matched_objects:
            draw_box(canvas, obj.bbox, MISSED, 2, f"missed {obj.class_name}", below=True)
    for i, d in enumerate(detections):
        colour = CORRECT if i in matched_detections else FALSE_POSITIVE
        prefix = "" if i in matched_detections else "false "
        draw_box(canvas, d.bbox, colour, 2, f"{prefix}{d.class_name} {d.confidence:.2f}")

    entries = [(f"correct {len(matches)}", CORRECT),
               (f"false {len(detections) - len(matches)}", FALSE_POSITIVE),
               (f"missed {len(objects) - len(matches)}", MISSED),
               ("matched truth", TRUTH)]
    widths = [cv2.getTextSize(text, FONT, FONT_SCALE, 1)[0][0] + 12 for text, _ in entries]
    # widen narrow images so the legend is never cut off
    total_width = max(image.shape[1], sum(widths) + 4)
    result = np.zeros((image.shape[0] + BANNER_HEIGHT, total_width, 3), np.uint8)
    result[BANNER_HEIGHT:, : image.shape[1]] = canvas
    x = 4
    for (text, colour), width in zip(entries, widths):
        cv2.putText(result, text, (x, 14), FONT, FONT_SCALE, colour, 1, cv2.LINE_AA)
        x += width
    return result


def file_name(image_id: str, used: set[str]) -> str:
    """image_id comes from the dataset, so it must not be able to choose a folder."""
    stem = re.sub(r"[^\w.-]", "_", image_id).strip(".") or "image"
    name, number = f"{stem}.jpg", 1
    while name.lower() in used:
        number += 1
        name = f"{stem}_{number}.jpg"
    used.add(name.lower())
    return name


def save_overlays(
    dataset: Dataset,
    run: InferenceRun,
    output_dir: str | Path,
    iou_threshold: float,
    confidence_threshold: float,
    limit: int | None = None,
) -> list[Overlay]:
    """Write one image per dataset image, most errors first in the returned list.

    With limit, only that many of the images with the most errors are written.
    Images whose inference failed are skipped.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    check_inputs(dataset, run, confidence_threshold)  # refuse what evaluation would refuse
    by_id = {p.image_id: p for p in run.predictions}

    cases = []
    for record in dataset:
        prediction = by_id[record.image_id]
        if prediction.error is not None:
            log.warning("%s: skipped, inference failed", record.image_id)
            continue
        kept = [d for d in prediction.detections
                if d.class_id in dataset.classes and d.confidence >= confidence_threshold]
        matches = match_image(kept, record.objects, iou_threshold)
        errors = len(kept) + len(record.objects) - 2 * len(matches)
        cases.append((errors, record, kept, matches))
    cases.sort(key=lambda case: -case[0])  # stable: ties keep dataset order

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    overlays = []
    for rank, (_, record, kept, matches) in enumerate(cases[:limit], start=1):
        drawn = draw_overlay(dataset.load_image(record), kept, record.objects, matches)
        ok, encoded = cv2.imencode(".jpg", drawn)
        if not ok:
            raise OSError(f"could not encode the overlay of {record.image_id}")
        # the rank prefix makes a file listing show the worst images first
        path = output_dir / f"{rank:03d}_{file_name(record.image_id, used)}"
        path.write_bytes(encoded.tobytes())
        overlays.append(Overlay(record.image_id, path, len(matches),
                                len(kept) - len(matches), len(record.objects) - len(matches)))
    return overlays
