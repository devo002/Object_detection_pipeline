"""Sort every error of a run into a category.

The categories describe how boxes relate to each other. They point at likely causes
but do not prove them. Where several apply, the first in the list wins.

False positive (a prediction without a match):
  duplicate          overlaps an object of its class that another prediction matched
  wrong_class        overlaps an object of another class
  poor_localisation  touches an object of its class, but not enough to match
  background         none of these

Missed object (ground truth without a match):
  wrong_class        a prediction of another class is on it
  low_confidence     found, but below the confidence threshold
  poor_localisation  a false positive of its class touches it, but not enough to match
  no_detection       none of these
"""
from collections.abc import Sequence
from dataclasses import dataclass

from perception_eval.boxes import Box, iou
from perception_eval.data.annotations import ObjectAnnotation
from perception_eval.evaluation.matching import Match, match_image
from perception_eval.models.base import Detection

FALSE_POSITIVE, MISSED = "false_positive", "missed"
FP_CATEGORIES = ("duplicate", "wrong_class", "poor_localisation", "background")
MISSED_CATEGORIES = ("wrong_class", "low_confidence", "poor_localisation", "no_detection")

TOUCHING_IOU = 0.1
# Saved predictions go down to ~0.001; boxes that weak are not meaningfully "found".
WEAK_CONFIDENCE = 0.05
LOOSE_IOU = 0.75
SIZES = ("small", "medium", "large")


def size_of(box: Box) -> str:
    """COCO's size limits, applied to the box area (COCO itself uses the outline's area)."""
    area = (box[2] - box[0]) * (box[3] - box[1])
    return "small" if area < 32**2 else "medium" if area < 96**2 else "large"


@dataclass(frozen=True)
class Failure:
    image_id: str
    kind: str  # FALSE_POSITIVE or MISSED
    category: str
    class_name: str
    size: str
    bbox: Box
    confidence: float | None  # of the false positive
    # the box that explains the category, if any
    related_class: str | None = None
    related_bbox: Box | None = None
    related_confidence: float | None = None
    related_iou: float | None = None


@dataclass(frozen=True)
class ImageResult:
    image_id: str
    objects: tuple[ObjectAnnotation, ...]
    detections: tuple[Detection, ...]  # at or above the confidence threshold
    matches: tuple[Match, ...]
    failures: tuple[Failure, ...]

    @property
    def matched_objects(self) -> set[int]:
        return {m.object for m in self.matches}

    @property
    def errors(self) -> int:
        return len(self.failures)

    @property
    def f1(self) -> float | None:
        total = len(self.objects) + len(self.detections)
        return 2 * len(self.matches) / total if total else None


def _best(box: Box, candidates):
    """The candidate (with a .bbox) overlapping box most, and the overlap."""
    return max(((c, iou(box, c.bbox)) for c in candidates), key=lambda p: p[1], default=(None, 0.0))


def _false_positive(image_id, d: Detection, objects, iou_threshold) -> Failure:
    same, same_iou = _best(d.bbox, [o for o in objects if o.class_id == d.class_id])
    other, other_iou = _best(d.bbox, [o for o in objects if o.class_id != d.class_id])
    if same_iou >= iou_threshold:
        category, related, overlap = "duplicate", same, same_iou
    elif other_iou >= iou_threshold:
        category, related, overlap = "wrong_class", other, other_iou
    elif same_iou >= TOUCHING_IOU:
        category, related, overlap = "poor_localisation", same, same_iou
    else:
        category, related, overlap = "background", None, None
    return Failure(
        image_id, FALSE_POSITIVE, category, d.class_name, size_of(d.bbox), d.bbox, d.confidence,
        related and related.class_name, related and related.bbox, None, overlap)


def _missed(image_id, obj, unmatched, weak, iou_threshold) -> Failure:
    """unmatched: false positives. weak: predictions below the confidence threshold."""
    other, other_iou = _best(obj.bbox, [d for d in unmatched if d.class_id != obj.class_id])
    faint, faint_iou = _best(obj.bbox, [d for d in weak if d.class_id == obj.class_id])
    near, near_iou = _best(obj.bbox, [d for d in unmatched if d.class_id == obj.class_id])
    if other_iou >= iou_threshold:
        category, related, overlap = "wrong_class", other, other_iou
    elif faint_iou >= iou_threshold:
        category, related, overlap = "low_confidence", faint, faint_iou
    elif near_iou >= TOUCHING_IOU:
        category, related, overlap = "poor_localisation", near, near_iou
    else:
        category, related, overlap = "no_detection", None, None
    return Failure(
        image_id, MISSED, category, obj.class_name, size_of(obj.bbox), obj.bbox, None,
        related and related.class_name, related and related.bbox,
        related and related.confidence, overlap)


def analyse_image(
    image_id: str,
    objects: Sequence[ObjectAnnotation],
    saved: Sequence[Detection],
    iou_threshold: float,
    confidence_threshold: float,
) -> ImageResult:
    """saved: every saved prediction of the image, including those below the threshold."""
    kept = tuple(d for d in saved if d.confidence >= confidence_threshold)
    weak = [d for d in saved if WEAK_CONFIDENCE <= d.confidence < confidence_threshold]
    matches = tuple(match_image(kept, objects, iou_threshold))
    matched_detections = {m.detection for m in matches}
    matched_objects = {m.object for m in matches}
    unmatched = [d for i, d in enumerate(kept) if i not in matched_detections]
    failures = [_false_positive(image_id, d, objects, iou_threshold) for d in unmatched]
    failures += [_missed(image_id, o, unmatched, weak, iou_threshold)
                 for i, o in enumerate(objects) if i not in matched_objects]
    return ImageResult(image_id, tuple(objects), kept, matches, tuple(failures))
