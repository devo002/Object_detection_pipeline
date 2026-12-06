"""Average precision, computed by pycocotools (the reference COCO implementation)."""
import contextlib
import io
from collections.abc import Sequence

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from perception_eval.boxes import xyxy_to_xywh
from perception_eval.data.annotations import ImageAnnotation
from perception_eval.models.base import Detection

MAX_DETECTIONS = 100  # per image and class, the COCO standard


def _coco(image_count: int, class_ids, rows) -> COCO:
    """rows: (image index, class id, xyxy box, score or None)."""
    annotations = []
    # pycocotools treats annotation id 0 as "no match", so ids start at 1
    for number, (image, class_id, box, score) in enumerate(rows, start=1):
        x, y, w, h = xyxy_to_xywh(box)
        record = {"id": number, "image_id": image, "category_id": class_id,
                  "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0}
        if score is not None:
            record["score"] = score
        annotations.append(record)
    coco = COCO()
    coco.dataset = {"images": [{"id": i} for i in range(1, image_count + 1)],
                    "categories": [{"id": c} for c in class_ids],
                    "annotations": annotations}
    coco.createIndex()
    return coco


def average_precision(
    records: Sequence[ImageAnnotation],
    detections: Sequence[Sequence[Detection]],
    class_ids: Sequence[int],
) -> dict[int, dict]:
    """AP per class at IoU 0.5, 0.75 and averaged over 0.50:0.05:0.95.

    detections[i] belongs to records[i]. A class without ground truth has no AP (None).
    """
    class_ids = sorted(class_ids)
    truth_rows = [(i, o.class_id, o.bbox, None)
                  for i, r in enumerate(records, start=1) for o in r.objects]
    found_rows = [(i, d.class_id, d.bbox, d.confidence)
                  for i, items in enumerate(detections, start=1) for d in items]
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints progress
        evaluation = COCOeval(_coco(len(records), class_ids, truth_rows),
                              _coco(len(records), class_ids, found_rows), "bbox")
        evaluation.params.maxDets = [1, 10, MAX_DETECTIONS]
        evaluation.evaluate()
        evaluation.accumulate()

    # precision[iou threshold, recall point, class, area range, max detections]
    precision = evaluation.eval["precision"][:, :, :, 0, -1]
    thresholds = evaluation.params.iouThrs

    def mean(values: np.ndarray) -> float | None:
        values = values[values > -1]  # -1 marks "no ground truth"
        return float(values.mean()) if values.size else None

    at = lambda t: int(np.argmin(np.abs(thresholds - t)))
    return {
        class_id: {
            "ap50": mean(precision[at(0.5), :, k]),
            "ap75": mean(precision[at(0.75), :, k]),
            "ap50_95": mean(precision[:, :, k]),
        }
        for k, class_id in enumerate(class_ids)
    }
