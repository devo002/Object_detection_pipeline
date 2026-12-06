"""Turn predictions and ground truth into the metrics of one experiment."""
import hashlib
import statistics
from collections import Counter

import numpy as np

from perception_eval.data.loader import Dataset
from perception_eval.data.validator import validate_dataset
from perception_eval.evaluation.coco_ap import MAX_DETECTIONS, average_precision
from perception_eval.evaluation.matching import match_image
from perception_eval.inference.runner import InferenceRun, class_mismatches

AP_KEYS = ("ap50", "ap75", "ap50_95")


class EvaluationError(ValueError):
    """Scoring these predictions against this dataset would give misleading numbers."""


def _ratio(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def _counts(tp: int, fp: int, fn: int) -> dict:
    """None means undefined (nothing to divide by), which is different from 0."""
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def _histogram(values: list[float]) -> list[int]:
    """Counts in ten equal confidence bins from 0 to 1."""
    return np.histogram(values, bins=10, range=(0.0, 1.0))[0].tolist()


def dataset_fingerprint(dataset: Dataset) -> str:
    """Changes when the classes or ground truth change (not when image pixels do)."""
    content = repr((sorted(dataset.classes.items()),
                    [(r.image_id, [(o.class_id, o.bbox) for o in r.objects]) for r in dataset]))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def check_inputs(dataset: Dataset, run: InferenceRun, confidence: float):
    report = validate_dataset(dataset)
    if not report.ok:
        first = report.errors[0]
        raise EvaluationError(
            f"the dataset has {len(report.errors)} validation errors; first: "
            f"[{first.code}] {first.image_id or ''} {first.message}. Run 'validate' for all.")

    predicted = [p.image_id for p in run.predictions]
    if sorted(predicted) != sorted(r.image_id for r in dataset):
        raise EvaluationError("the predictions are not for the images of this dataset")

    if run.class_mismatches:
        raise EvaluationError(
            f"{len(run.class_mismatches)} dataset classes do not match the model; "
            f"first: {run.class_mismatches[0]}")
    # Saved predictions may come from before an edit to the dataset's classes.
    for prediction in run.predictions:
        for d in prediction.detections:
            if dataset.classes.get(d.class_id, d.class_name) != d.class_name:
                raise EvaluationError(
                    "predictions and dataset disagree: "
                    + class_mismatches({d.class_id: d.class_name},
                                       {d.class_id: dataset.classes[d.class_id]})[0])

    floor = run.model.get("confidence")
    if floor is not None and floor > confidence:
        raise EvaluationError(
            f"predictions were saved above confidence {floor}, so they cannot be "
            f"scored at {confidence}")
    return report


def evaluate_predictions(
    dataset: Dataset, run: InferenceRun, iou_threshold: float, confidence_threshold: float
) -> dict:
    """Precision, recall and F1 use detections at or above confidence_threshold and
    matching at iou_threshold. AP uses every saved detection.

    Images whose inference failed are left out of all metrics and listed. Detections
    of classes the dataset does not declare cannot be judged and are only counted.
    """
    report = check_inputs(dataset, run, confidence_threshold)
    by_id = {p.image_id: p for p in run.predictions}
    records = [r for r in dataset if by_id[r.image_id].error is None]
    if not records:
        raise EvaluationError("inference failed on every image")

    detections = [[d for d in by_id[r.image_id].detections if d.class_id in dataset.classes]
                  for r in records]
    ignored = sum(len(by_id[r.image_id].detections) for r in records) - sum(map(len, detections))

    tp, fp, fn, truth = Counter(), Counter(), Counter(), Counter()
    ious: dict[int, list[float]] = {}
    kept_confidences = []
    for record, items in zip(records, detections):
        kept = [d for d in items if d.confidence >= confidence_threshold]
        kept_confidences += [d.confidence for d in kept]
        matches = match_image(kept, record.objects, iou_threshold)
        matched_detections = {m.detection for m in matches}
        matched_objects = {m.object for m in matches}
        for m in matches:
            class_id = kept[m.detection].class_id
            tp[class_id] += 1
            ious.setdefault(class_id, []).append(m.iou)
        fp.update(d.class_id for i, d in enumerate(kept) if i not in matched_detections)
        fn.update(o.class_id for i, o in enumerate(record.objects) if i not in matched_objects)
        truth.update(o.class_id for o in record.objects)

    ap = average_precision(records, detections, list(dataset.classes))
    per_class = [
        {
            "class_id": class_id,
            "class_name": name,
            "objects": truth[class_id],
            "predictions": tp[class_id] + fp[class_id],
            **_counts(tp[class_id], fp[class_id], fn[class_id]),
            "mean_iou": statistics.fmean(ious[class_id]) if class_id in ious else None,
            **ap[class_id],
        }
        for class_id, name in sorted(dataset.classes.items())
    ]

    def mean_over_classes(key):
        """Over classes that have ground truth."""
        values = [c[key] for c in per_class if c[key] is not None]
        return statistics.fmean(values) if values else None

    all_ious = [v for values in ious.values() for v in values]
    times = [p.inference_ms for p in run.predictions if p.inference_ms is not None]
    overall = {
        **_counts(sum(tp.values()), sum(fp.values()), sum(fn.values())),
        "mean_iou": statistics.fmean(all_ious) if all_ious else None,
        **{key: mean_over_classes(key) for key in AP_KEYS},
    }
    return {
        "settings": {"iou_threshold": iou_threshold, "confidence_threshold": confidence_threshold,
                     "max_detections_for_ap": MAX_DETECTIONS},
        "model": run.model,
        "dataset": {**report.summary, "fingerprint": dataset_fingerprint(dataset),
                    "validation_warnings": len(report.warnings)},
        "overall": overall,
        "classes_with_objects": sum(c["objects"] > 0 for c in per_class),
        "per_class": per_class,
        "counts": {
            "images_evaluated": len(records),
            "images_failed": [p.image_id for p in run.failures],
            "objects": sum(truth.values()),
            "saved_predictions": sum(map(len, detections)),
            "predictions_at_threshold": len(kept_confidences),
            "ignored_undeclared_class": ignored,
        },
        "confidence_histogram": {
            "all_saved": _histogram([d.confidence for items in detections for d in items]),
            "at_threshold": _histogram(kept_confidences),
        },
        "speed": {
            "mean_ms": statistics.fmean(times),
            "median_ms": statistics.median(times),
            "p95_ms": float(np.percentile(times, 95)),
            "fps": 1000 / statistics.fmean(times),
        } if times else None,
    }
