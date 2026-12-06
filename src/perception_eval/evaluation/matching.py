"""One-to-one matching of the predictions of an image to its ground truth."""
from collections.abc import Sequence
from dataclasses import dataclass

from perception_eval.boxes import iou
from perception_eval.data.annotations import ObjectAnnotation
from perception_eval.models.base import Detection


@dataclass(frozen=True)
class Match:
    detection: int  # index into the detections
    object: int  # index into the ground-truth objects
    iou: float


def match_image(
    detections: Sequence[Detection], objects: Sequence[ObjectAnnotation], iou_threshold: float
) -> list[Match]:
    """Match greedily, most confident detection first.

    Each detection takes the not-yet-matched object of its class with the highest IoU
    of at least iou_threshold. Matched detections are true positives, the other
    detections false positives, and unmatched objects false negatives.
    """
    matches, taken = [], set()
    order = sorted(range(len(detections)), key=lambda i: -detections[i].confidence)
    for d in order:
        best, best_iou = None, 0.0
        for g, obj in enumerate(objects):
            if g in taken or obj.class_id != detections[d].class_id:
                continue
            overlap = iou(detections[d].bbox, obj.bbox)
            if overlap >= iou_threshold and overlap > best_iou:
                best, best_iou = g, overlap
        if best is not None:
            taken.add(best)
            matches.append(Match(d, best, best_iou))
    return matches
