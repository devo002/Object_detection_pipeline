"""Analyse a finished run folder: tables and example images under <run>/analysis/."""
import csv
import json
import logging
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from perception_eval.analysis.failures import (
    FALSE_POSITIVE,
    FP_CATEGORIES,
    LOOSE_IOU,
    MISSED,
    MISSED_CATEGORIES,
    SIZES,
    ImageResult,
    analyse_image,
    size_of,
)
from perception_eval.config import Config, load_config
from perception_eval.data.loader import Dataset, load_dataset
from perception_eval.evaluation.evaluator import check_inputs, dataset_fingerprint
from perception_eval.evaluation.output import METRICS_FILE
from perception_eval.inference.storage import PREDICTIONS_FILE, load_predictions
from perception_eval.robustness.dataset import conditions, transformed
from perception_eval.robustness.evaluation import CONDITIONS_DIR, ORIGINAL
from perception_eval.visualization.overlays import (
    CORRECT,
    FALSE_POSITIVE as RED,
    MISSED as ORANGE,
    TRUTH,
    draw_box,
    draw_overlay,
    file_name,
)

log = logging.getLogger(__name__)

ANALYSIS_DIR = "analysis"
LOW_CONFIDENCE_MARGIN = 0.15  # "low confidence" is within this much above the threshold


def write_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise OSError(f"could not encode {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_results(dataset: Dataset, predictions_dir: Path, config: Config) -> dict[str, ImageResult]:
    """Per image, for the images whose inference succeeded."""
    run = load_predictions(predictions_dir / PREDICTIONS_FILE)
    check_inputs(dataset, run, config.evaluation.confidence_threshold)
    metrics = predictions_dir / METRICS_FILE
    if metrics.is_file():
        scored = json.loads(metrics.read_text(encoding="utf-8"))["dataset"]["fingerprint"]
        if scored != dataset_fingerprint(dataset):
            raise ValueError("the ground truth has changed since this run was scored")
    by_id = {p.image_id: p for p in run.predictions}
    return {
        r.image_id: analyse_image(
            r.image_id, r.objects,
            [d for d in by_id[r.image_id].detections if d.class_id in dataset.classes],
            config.evaluation.iou_threshold, config.evaluation.confidence_threshold)
        for r in dataset if by_id[r.image_id].error is None
    }


def summarise(results: dict[str, ImageResult], confidence_threshold: float) -> dict:
    failures = [f for r in results.values() for f in r.failures]

    def counts(kind, categories):
        found = Counter(f.category for f in failures if f.kind == kind)
        return {c: found[c] for c in categories}

    objects, found, loose = Counter(), Counter(), 0
    low, high = [], []  # was each prediction in the band correct?
    for result in results.values():
        matched = result.matched_objects
        for i, obj in enumerate(result.objects):
            objects[size_of(obj.bbox)] += 1
            found[size_of(obj.bbox)] += i in matched
        loose += sum(m.iou < LOOSE_IOU for m in result.matches)
        correct = {m.detection for m in result.matches}
        for i, d in enumerate(result.detections):
            band = low if d.confidence < confidence_threshold + LOW_CONFIDENCE_MARGIN else high
            band.append(i in correct)

    def band(values):
        return {"predictions": len(values),
                "precision": sum(values) / len(values) if values else None}

    worst = sorted((r for r in results.values() if r.errors), key=lambda r: (r.f1, -r.errors))
    return {
        "images": len(results),
        "correct": sum(len(r.matches) for r in results.values()),
        "false_positives": counts(FALSE_POSITIVE, FP_CATEGORIES),
        "missed": counts(MISSED, MISSED_CATEGORIES),
        "correct_but_loose": loose,
        "recall_by_size": {
            s: {"objects": objects[s], "found": found[s],
                "recall": found[s] / objects[s] if objects[s] else None} for s in SIZES},
        "low_confidence_predictions": {
            "below": confidence_threshold + LOW_CONFIDENCE_MARGIN,
            "low": band(low), "rest": band(high)},
        "worst_images": [
            {"image_id": r.image_id, "f1": r.f1, "correct": len(r.matches), "errors": r.errors}
            for r in worst[:20]],
    }


def _category_image(image: np.ndarray, failures) -> np.ndarray:
    """Only the boxes of these failures: the error in colour, what explains it in white."""
    canvas = image.copy()
    for f in failures:
        if f.related_bbox is not None:
            label = f"{f.related_class}" + (
                f" {f.related_confidence:.2f}" if f.related_confidence is not None else " (truth)")
            draw_box(canvas, f.related_bbox, TRUTH, 1, label, below=True)
        if f.kind == FALSE_POSITIVE:
            draw_box(canvas, f.bbox, RED, 2, f"false {f.class_name} {f.confidence:.2f}")
        else:
            draw_box(canvas, f.bbox, ORANGE, 2, f"missed {f.class_name}")
    return canvas


def _save_examples(dataset, results, output: Path, examples: int) -> None:
    records = {r.image_id: r for r in dataset}
    worst = sorted((r for r in results.values() if r.errors), key=lambda r: (r.f1, -r.errors))
    used: set[str] = set()
    for result in worst[:examples]:
        image = dataset.load_image(records[result.image_id])
        write_image(output / "worst_images" / file_name(result.image_id, used),
                     draw_overlay(image, result.detections, result.objects, result.matches))

    for kind, categories in ((FALSE_POSITIVE, FP_CATEGORIES), (MISSED, MISSED_CATEGORIES)):
        for category in categories:
            chosen = {
                image_id: [f for f in r.failures if (f.kind, f.category) == (kind, category)]
                for image_id, r in results.items()}
            ranked = sorted((i for i in chosen if chosen[i]), key=lambda i: -len(chosen[i]))
            used = set()
            for image_id in ranked[:examples]:
                image = dataset.load_image(records[image_id])
                write_image(output / f"{kind}_{category}" / file_name(image_id, used),
                             _category_image(image, chosen[image_id]))


def titled(image: np.ndarray, title: str) -> np.ndarray:
    bar = np.zeros((22, image.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CORRECT, 1, cv2.LINE_AA)
    return np.vstack([bar, image])


def _degradation(dataset, config, run_dir: Path, original, output: Path, examples: int):
    """Compare every condition with the original, image by image and object by object."""
    records = {r.image_id: r for r in dataset}
    rows, per_condition = [], []
    for condition in conditions(config.robustness):
        results = load_results(dataset, run_dir / CONDITIONS_DIR / condition.name, config)
        lost_sizes, changes = Counter(), []
        totals = Counter()
        for image_id, after in results.items():
            if image_id not in original:
                continue
            before = original[image_id]
            lost = before.matched_objects - after.matched_objects
            gained = after.matched_objects - before.matched_objects
            lost_sizes.update(size_of(before.objects[i].bbox) for i in lost)
            false_before = len(before.detections) - len(before.matches)
            false_after = len(after.detections) - len(after.matches)
            totals.update(lost=len(lost), gained=len(gained),
                          found_originally=len(before.matches))
            changes.append({"condition": condition.name, "image_id": image_id,
                            "lost": len(lost), "gained": len(gained),
                            "false_original": false_before, "false_condition": false_after})
        changes.sort(key=lambda c: (-(c["lost"] - c["gained"]), -c["lost"]))
        rows += changes

        view = transformed(dataset, condition, config.experiment.seed)
        used: set[str] = set()
        for change in [c for c in changes if c["lost"] > c["gained"]][:examples]:
            image_id = change["image_id"]
            sides = []
            for source, result, title in (
                (dataset, original[image_id], "original"),
                (view, results[image_id], condition.name),
            ):
                drawn = draw_overlay(source.load_image(records[image_id]), result.detections,
                                     result.objects, result.matches)
                sides.append(titled(drawn, title))
            divider = np.full((sides[0].shape[0], 6, 3), 255, np.uint8)
            write_image(output / condition.name / file_name(image_id, used),
                         np.hstack([sides[0], divider, sides[1]]))

        per_condition.append({
            "condition": condition.name, "images": len(changes),
            "found_originally": totals["found_originally"],
            "lost": totals["lost"], "gained": totals["gained"],
            "lost_by_size": {s: lost_sizes[s] for s in SIZES},
        })
    return rows, per_condition


def analyse_run(run_dir: str | Path, examples: int = 5) -> dict:
    """run_dir is the folder of an `evaluate` or a `robustness` run."""
    if examples < 0:
        raise ValueError("examples must not be negative")
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    dataset = load_dataset(config.dataset.path)
    is_robustness = (run_dir / CONDITIONS_DIR).is_dir()
    output = run_dir / ANALYSIS_DIR
    if output.exists():
        raise ValueError(f"{output} already exists; delete it to analyse this run again")

    source = run_dir / CONDITIONS_DIR / ORIGINAL if is_robustness else run_dir
    results = load_results(dataset, source, config)  # fails before anything is written
    summary = summarise(results, config.evaluation.confidence_threshold)

    output.mkdir()
    failures = [asdict(f) for r in results.values() for f in r.failures]
    _write_csv(output / "failures.csv", failures, [
        "image_id", "kind", "category", "class_name", "size", "bbox", "confidence",
        "related_class", "related_bbox", "related_confidence", "related_iou"])
    _save_examples(dataset, results, output / "examples", examples)
    if is_robustness:
        rows, summary["degradation"] = _degradation(
            dataset, config, run_dir, results, output / "degradation", examples)
        _write_csv(output / "degradation.csv", rows, [
            "condition", "image_id", "lost", "gained", "false_original", "false_condition"])
    (output / "analysis.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def format_analysis(summary: dict) -> str:
    def listing(counts):
        return ", ".join(f"{name} {n}" for name, n in counts.items())

    fp, missed = summary["false_positives"], summary["missed"]
    lines = [
        f"{summary['images']} images, {summary['correct']} correct "
        f"({summary['correct_but_loose']} of them with IoU below {LOOSE_IOU})",
        f"{sum(fp.values())} false positives: {listing(fp)}",
        f"{sum(missed.values())} missed objects: {listing(missed)}",
        "recall by object size: " + ", ".join(
            f"{s} {v['found']}/{v['objects']}" + (f" = {v['recall']:.3f}" if v["objects"] else "")
            for s, v in summary["recall_by_size"].items()),
    ]
    low = summary["low_confidence_predictions"]
    for label, band in (("below", low["low"]), ("at least", low["rest"])):
        if band["predictions"]:
            lines.append(f"predictions with confidence {label} {low['below']:.2f}: "
                         f"{band['predictions']}, precision {band['precision']:.3f}")
    for c in summary.get("degradation", []):
        lines.append(f"{c['condition']:<22} lost {c['lost']:>4} of {c['found_originally']} found "
                     f"originally, gained {c['gained']:>3}")
    return "\n".join(lines)
