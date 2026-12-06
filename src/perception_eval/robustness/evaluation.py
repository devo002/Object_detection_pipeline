"""Score the detector on the original images and under every condition, and compare."""
import csv
import json
import logging
from pathlib import Path

import numpy as np

from perception_eval.data.loader import Dataset
from perception_eval.data.validator import validate_dataset
from perception_eval.evaluation.evaluator import EvaluationError, evaluate_predictions
from perception_eval.evaluation.output import write_metrics
from perception_eval.inference.runner import class_mismatches, run_inference
from perception_eval.inference.storage import PREDICTIONS_FILE, save_predictions
from perception_eval.models.base import DetectorAdapter
from perception_eval.robustness.dataset import Condition, image_rng, transformed
from perception_eval.robustness.transforms import occlusion_mask, region

log = logging.getLogger(__name__)

SUMMARY_JSON = "robustness.json"
SUMMARY_CSV = "robustness.csv"
CONDITIONS_DIR = "conditions"
ORIGINAL = "original"
COMPARED = ("ap50_95", "ap50", "precision", "recall", "f1")


def mean_occlusion_coverage(dataset: Dataset, level: float, seed: int) -> float | None:
    """Share of each object's box actually covered, averaged over all objects."""
    covered = []
    for record in dataset:
        shape = dataset.load_image(record).shape[:2]
        mask = occlusion_mask(shape, record.objects, level,
                              image_rng(seed, "occlusion", record.image_id))
        covered += [float(mask[region(o.bbox, *shape)].mean()) for o in record.objects]
    return float(np.mean(covered)) if covered else None


def degradation(baseline: float | None, value: float | None) -> tuple[float | None, float | None]:
    """(baseline - value, the same as a percentage of baseline). Positive means worse."""
    if baseline is None or value is None:
        return None, None
    drop = baseline - value
    return drop, (100 * drop / baseline if baseline else None)


def _row(condition: Condition | None, metrics: dict | None, baseline: dict | None,
         failed: int, error: str | None = None) -> dict:
    row = {
        "condition": condition.name if condition else ORIGINAL,
        "transform": condition.transform if condition else None,
        "level": condition.level if condition else None,
        "images_failed": failed,
        "error": error,
    }
    # Scores from fewer images are not comparable with the baseline, so no drop is given.
    comparable = metrics is not None and baseline is not None and not failed
    for key in COMPARED:
        value = metrics["overall"][key] if metrics else None
        drop, percent = degradation(baseline[key], value) if comparable else (None, None)
        row |= {key: value, f"{key}_drop": drop, f"{key}_drop_percent": percent}
    return row


def run_robustness(
    dataset: Dataset,
    adapter: DetectorAdapter,
    conditions: list[Condition],
    seed: int,
    run_dir: str | Path,
    iou_threshold: float,
    confidence_threshold: float,
) -> dict:
    """Write predictions and metrics per condition, then the comparison, to run_dir."""
    # Fail now rather than after a long inference run.
    report = validate_dataset(dataset)
    if not report.ok:
        raise EvaluationError(f"the dataset has {len(report.errors)} validation errors; "
                              "run 'validate' for details")
    if mismatches := class_mismatches(adapter.classes, dataset.classes):
        raise EvaluationError(f"{len(mismatches)} dataset classes do not match the model; "
                              f"first: {mismatches[0]}")

    run_dir = Path(run_dir)
    rows, baseline = [], None
    for number, condition in enumerate([None, *conditions]):
        name = condition.name if condition else ORIGINAL
        log.info("[%d/%d] %s", number + 1, len(conditions) + 1, name)
        view = transformed(dataset, condition, seed) if condition else dataset
        run = run_inference(adapter, view)
        folder = run_dir / CONDITIONS_DIR / name
        folder.mkdir(parents=True)
        save_predictions(run, folder / PREDICTIONS_FILE)

        metrics, error = None, None
        try:
            metrics = evaluate_predictions(dataset, run, iou_threshold, confidence_threshold)
            write_metrics(metrics, folder)
        except EvaluationError as e:
            if condition is None:
                raise
            error = str(e)
            log.error("%s: %s", name, error)

        if condition is None:
            if run.failures:
                raise EvaluationError(f"{len(run.failures)} original images failed, so there "
                                      "is no complete baseline to compare with")
            baseline = metrics["overall"]
        row = _row(condition, metrics, baseline, len(run.failures), error)
        row["mean_coverage"] = (
            mean_occlusion_coverage(dataset, condition.level, seed)
            if condition and condition.transform == "occlusion" else None)
        rows.append(row)

    ranked = sorted((r for r in rows[1:] if r["ap50_95_drop"] is not None),
                    key=lambda r: -r["ap50_95_drop"])
    summary = {
        "settings": {"iou_threshold": iou_threshold, "confidence_threshold": confidence_threshold,
                     "seed": seed},
        "model": adapter.info(),
        "images": len(dataset),
        "conditions": rows,
        "largest_drops": [r["condition"] for r in ranked[:5]],
        "incomplete": [r["condition"] for r in rows if r["images_failed"] or r["error"]],
    }
    (run_dir / SUMMARY_JSON).write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    with open(run_dir / SUMMARY_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def format_table(summary: dict) -> str:
    def number(value, spec=".3f"):
        return "n/a" if value is None else format(value, spec)

    lines = [f"{'condition':<22}{'mAP50-95':>9}{'drop %':>8}{'AP50':>7}{'precision':>11}{'recall':>8}"]
    for row in summary["conditions"]:
        mark = "  (incomplete)" if row["condition"] in summary["incomplete"] else ""
        lines.append(
            f"{row['condition']:<22}{number(row['ap50_95']):>9}"
            f"{number(row['ap50_95_drop_percent'], '.1f'):>8}{number(row['ap50']):>7}"
            f"{number(row['precision']):>11}{number(row['recall']):>8}{mark}")
    if summary["largest_drops"]:
        lines.append("largest mAP50-95 drops: " + ", ".join(summary["largest_drops"]))
    return "\n".join(lines)
