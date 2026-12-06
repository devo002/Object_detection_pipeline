"""Compare two experiments on the same dataset, metric by metric and object by object.

The first experiment is the baseline. Every delta is second minus first, so for these
metrics (all higher-is-better) a positive delta means the second model scores higher.
No single "winner" is declared: the result lists where each model is ahead, and
whether the data are enough to tell the difference from chance.
"""
import csv
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from perception_eval.analysis.failures import SIZES, ImageResult, size_of
from perception_eval.analysis.report import load_results, titled
from perception_eval.comparison.experiments import Experiment, ExperimentError
from perception_eval.data.loader import Dataset, load_dataset
from perception_eval.evaluation.coco_ap import average_precision
from perception_eval.evaluation.evaluator import dataset_fingerprint
from perception_eval.inference.storage import PREDICTIONS_FILE, load_predictions
from perception_eval.robustness.evaluation import ORIGINAL
from perception_eval.visualization.overlays import draw_overlay, file_name

log = logging.getLogger(__name__)

METRICS = ("ap50_95", "ap50", "ap75", "precision", "recall", "f1")
COUNT_METRICS = ("precision", "recall", "f1")
SMALL_SAMPLE = 10  # classes with fewer objects are too few to judge
CI = (2.5, 97.5)


def _delta(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else b - a


def _ci(samples: np.ndarray, point: float | None) -> dict:
    """Percentile interval of resampled deltas; 'clear' when it excludes zero."""
    samples = samples[~np.isnan(samples)]
    if point is None or samples.size < 20:
        return {"delta": point, "ci": None, "clear": None}
    low, high = np.percentile(samples, CI)
    return {"delta": point, "ci": [float(low), float(high)], "clear": bool(low > 0 or high < 0)}


def _rates(sums: np.ndarray) -> np.ndarray:
    """Columns: precision, recall, F1 from rows of (tp, fp, fn); nan when undefined."""
    tp, fp, fn = sums[..., 0], sums[..., 1], sums[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)], axis=-1)


def _counts(results: dict[str, ImageResult], ids: list[str]) -> np.ndarray:
    return np.array([[len(r.matches), len(r.detections) - len(r.matches),
                      len(r.objects) - len(r.matches)] for r in (results[i] for i in ids)], float)


def _bootstrap_counts(a: np.ndarray, b: np.ndarray, resamples: int, rng) -> dict:
    """Precision, recall and F1 deltas with an interval from resampling images in pairs."""
    point = _rates(b.sum(axis=0)) - _rates(a.sum(axis=0))
    picks = rng.integers(0, len(a), (resamples, len(a)))
    samples = _rates(b[picks].sum(axis=1)) - _rates(a[picks].sum(axis=1))
    return {m: _ci(samples[:, i], None if np.isnan(point[i]) else float(point[i]))
            for i, m in enumerate(COUNT_METRICS)}


def _mean_ap(records, detections, class_ids) -> tuple[float | None, float | None]:
    ap = average_precision(records, detections, class_ids)
    mean = lambda key: (float(np.mean(v)) if (v := [c[key] for c in ap.values() if c[key] is not None])
                        else None)
    return mean("ap50_95"), mean("ap50")


def _bootstrap_ap(dataset, ids, saved_a, saved_b, resamples, rng) -> dict:
    """mAP deltas with an interval; each resample recomputes AP for both models."""
    records = {r.image_id: r for r in dataset}
    classes = list(dataset.classes)
    keep = lambda saved, i: [d for d in saved[i] if d.class_id in dataset.classes]
    recs = [records[i] for i in ids]
    dets_a, dets_b = [keep(saved_a, i) for i in ids], [keep(saved_b, i) for i in ids]
    point = [_delta(x, y) for x, y in zip(_mean_ap(recs, dets_a, classes), _mean_ap(recs, dets_b, classes))]
    samples = []
    for _ in range(resamples):
        pick = rng.integers(0, len(ids), len(ids))
        r = [recs[i] for i in pick]
        a = _mean_ap(r, [dets_a[i] for i in pick], classes)
        b = _mean_ap(r, [dets_b[i] for i in pick], classes)
        samples.append([_delta(x, y) if x is not None and y is not None else np.nan
                        for x, y in zip(a, b)])
    samples = np.array(samples, float).reshape(-1, 2)
    return {"ap50_95": _ci(samples[:, 0], point[0]), "ap50": _ci(samples[:, 1], point[1])}


def _setting_differences(a: Experiment, b: Experiment) -> list[str]:
    """Things besides the model itself that differ, and could explain a difference."""
    ma, mb = a.config.model, b.config.model
    notes = []
    for key in ("image_size", "device", "confidence", "adapter"):
        if getattr(ma, key) != getattr(mb, key):
            notes.append(f"model.{key}: {getattr(ma, key)} vs {getattr(mb, key)}")
    if a.config.experiment.seed != b.config.experiment.seed:
        notes.append("experiment.seed differs")
    return notes


def _check_comparable(
    a: Experiment, b: Experiment, dataset: Dataset, only: list[str] | None
) -> list[str]:
    """Raise if the experiments are not on the same footing; return shared conditions.

    only restricts the comparison to those conditions (the original is always included).
    """
    if only is not None:
        missing = [c for c in only if c not in a.conditions or c not in b.conditions]
        if missing:
            raise ExperimentError(f"condition {missing[0]} is not in both experiments")
        shared = [ORIGINAL] + [c for c in only if c != ORIGINAL]
    else:
        shared = [c for c in a.conditions if c in b.conditions]
    fingerprint = dataset_fingerprint(dataset)
    for name in shared:
        for experiment in (a, b):
            if experiment.metrics(name)["dataset"]["fingerprint"] != fingerprint:
                raise ExperimentError(f"{experiment.name}/{name} was scored on different "
                                      "ground truth than the current dataset")
        if a.metrics(name)["settings"] != b.metrics(name)["settings"]:
            raise ExperimentError(f"{name} was scored with different thresholds in the two "
                                  "experiments, so the scores are not comparable")
    for key in ("iou_threshold", "confidence_threshold"):
        if getattr(a.config.evaluation, key) != getattr(b.config.evaluation, key):
            raise ExperimentError(f"evaluation.{key} differs, so the scores are not comparable")
    if len(shared) > 1 and a.config.experiment.seed != b.config.experiment.seed:
        raise ExperimentError("robustness conditions were made with different seeds")
    return shared


def _speed(metrics: dict) -> dict | None:
    return metrics["speed"]


def compare_experiments(
    a: Experiment, b: Experiment, output_dir: str | Path, examples: int = 5,
    resamples: int = 1000, ap_resamples: int = 200, seed: int = 42, *,
    dataset: Dataset | None = None, only_conditions: list[str] | None = None,
    views: dict[str, Dataset] | None = None,
) -> dict:
    """Write the comparison to output_dir (which must not exist) and return its summary.

    dataset: the ground truth both were scored on (default: the first experiment's
    config). only_conditions: compare just these (plus the original). views: for a
    condition, the dataset whose images are degraded the same way, used to draw its
    examples; examples are made for the original and for each name in only_conditions.
    """
    if examples < 0 or resamples < 0 or ap_resamples < 0:
        raise ValueError("examples and resamples must not be negative")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ExperimentError(f"{output_dir} already exists; delete it to compare again")
    if dataset is None:
        dataset = load_dataset(a.config.dataset.path)
    shared = _check_comparable(a, b, dataset, only_conditions)
    example_conditions = set(only_conditions or []) | {ORIGINAL}
    rng = np.random.default_rng(seed)

    conditions, example_data = [], {}
    for name in shared:
        ma, mb = a.metrics(name), b.metrics(name)
        failed = sorted(set(ma["counts"]["images_failed"]) | set(mb["counts"]["images_failed"]))
        row = {"condition": name, "images_failed": len(failed)}
        for m in METRICS:
            row[m] = {"a": ma["overall"][m], "b": mb["overall"][m],
                      "delta": _delta(ma["overall"][m], mb["overall"][m])}
        # how much of each model's own original score it keeps
        for label, metrics, original in (("a", ma, a.metrics(ORIGINAL)), ("b", mb, b.metrics(ORIGINAL))):
            base, value = original["overall"]["ap50_95"], metrics["overall"]["ap50_95"]
            row[f"retained_{label}"] = value / base if base and value is not None else None
        if failed:
            log.warning("%s: %d images failed in at least one model; no object-level comparison",
                        name, len(failed))
            conditions.append(row)
            continue

        ra, rb = load_results(dataset, a.conditions[name], a.config), load_results(dataset, b.conditions[name], b.config)
        ids = [r.image_id for r in dataset if r.image_id in ra and r.image_id in rb]
        lost = {i: ra[i].matched_objects - rb[i].matched_objects for i in ids}
        fixed = {i: rb[i].matched_objects - ra[i].matched_objects for i in ids}
        sizes = lambda sets, results: {s: sum(size_of(results[i].objects[o].bbox) == s
                                              for i in ids for o in sets[i]) for s in SIZES}
        row["objects"] = {
            "found_by_a": sum(len(ra[i].matches) for i in ids),
            "found_by_b": sum(len(rb[i].matches) for i in ids),
            "newly_missed": sum(map(len, lost.values())),
            "fixed": sum(map(len, fixed.values())),
            "newly_missed_by_size": sizes(lost, ra),
            "fixed_by_size": sizes(fixed, ra),
            "false_positives_a": sum(len(ra[i].detections) - len(ra[i].matches) for i in ids),
            "false_positives_b": sum(len(rb[i].detections) - len(rb[i].matches) for i in ids),
        }
        if resamples:
            row["noise"] = _bootstrap_counts(_counts(ra, ids), _counts(rb, ids), resamples, rng)
        if name in example_conditions:
            example_data[name] = {"a": ra, "b": rb, "lost": lost, "fixed": fixed, "ids": ids}
        if name == ORIGINAL:
            if ap_resamples:
                log.info("estimating the noise in mAP (%d resamples)...", ap_resamples)
                saved = lambda e: {p.image_id: p.detections for p in
                                   load_predictions(e.conditions[ORIGINAL] / PREDICTIONS_FILE).predictions}
                row.setdefault("noise", {}).update(_bootstrap_ap(
                    dataset, ids, saved(a), saved(b), ap_resamples, rng))
        conditions.append(row)

    original = a.metrics(ORIGINAL), b.metrics(ORIGINAL)
    summary = {
        "a": {"name": a.name, "model": original[0]["model"]},
        "b": {"name": b.name, "model": original[1]["model"]},
        "dataset": original[0]["dataset"],
        "settings": original[0]["settings"],
        "setting_differences": _setting_differences(a, b),
        "only_in_a": [c for c in a.conditions if c not in b.conditions and only_conditions is None],
        "only_in_b": [c for c in b.conditions if c not in a.conditions and only_conditions is None],
        "conditions": conditions,
        "per_class": _per_class(original[0], original[1]),
        "speed": _speed_comparison(*original),
        "bootstrap": {"image_resamples": resamples, "ap_resamples": ap_resamples, "seed": seed},
    }
    summary["findings"] = _findings(summary)

    output_dir.mkdir(parents=True)
    if examples:
        for name, data in example_data.items():
            view = (views or {}).get(name, dataset)
            _save_examples(dataset, view, a, b, data, output_dir / "examples" / name, examples)
    _write(summary, output_dir)
    return summary


def _per_class(ma: dict, mb: dict) -> list[dict]:
    rows = []
    for ca, cb in zip(ma["per_class"], mb["per_class"]):
        if ca["class_id"] != cb["class_id"] or ca["objects"] == 0:
            continue
        rows.append({
            "class_name": ca["class_name"], "objects": ca["objects"],
            "small_sample": ca["objects"] < SMALL_SAMPLE,
            **{f"{m}_{s}": c[m] for m in ("ap50_95", "recall", "precision")
               for s, c in (("a", ca), ("b", cb))},
            "ap50_95_delta": _delta(ca["ap50_95"], cb["ap50_95"]),
            "recall_delta": _delta(ca["recall"], cb["recall"]),
        })
    return rows


def _speed_comparison(ma: dict, mb: dict) -> dict | None:
    sa, sb = ma["speed"], mb["speed"]
    if not sa or not sb:
        return None
    return {"a": sa, "b": sb, "time_ratio": sb["mean_ms"] / sa["mean_ms"],
            "note": "wall time per image on this machine; both runs share one CPU and were "
                    "not run at the same moment, so small differences are not meaningful"}


def _findings(summary: dict) -> list[str]:
    """Plain statements, with the evidence's strength; never a single overall verdict."""
    a, b = summary["a"]["name"], summary["b"]["name"]
    lines = []
    original = summary["conditions"][0]
    noise = original.get("noise", {})
    for m in METRICS:
        values = original[m]
        if values["delta"] is None:
            continue
        verdict = noise.get(m, {})
        strength = ("" if not verdict or verdict["clear"] is None
                    else " (clearly more than chance)" if verdict["clear"]
                    else " (within chance variation)")
        who = "no difference" if values["delta"] == 0 else f"{b} higher" if values["delta"] > 0 else f"{a} higher"
        lines.append(f"{m}: {values['a']:.3f} vs {values['b']:.3f}, {who} by {abs(values['delta']):.3f}{strength}")
    objects = original.get("objects")
    if objects:
        lines.append(f"objects: {objects['fixed']} found only by {b}, {objects['newly_missed']} found only by {a}")
    others = [c for c in summary["conditions"][1:] if c["ap50_95"]["delta"] is not None]
    if others:
        ahead = sum(c["ap50_95"]["delta"] > 0 for c in others)
        lines.append(f"mAP50-95 under degradation: {b} higher in {ahead} of {len(others)} conditions")
        kept = [(c["retained_a"], c["retained_b"]) for c in others if c["retained_a"] is not None and c["retained_b"] is not None]
        if kept:
            lines.append("share of own original mAP50-95 kept, averaged over conditions: "
                         f"{a} {np.mean([k[0] for k in kept]):.3f}, {b} {np.mean([k[1] for k in kept]):.3f}")
    if speed := summary["speed"]:
        lines.append(f"speed: {a} {speed['a']['mean_ms']:.0f} ms, {b} {speed['b']['mean_ms']:.0f} ms per image "
                     f"({speed['time_ratio']:.1f}x the time)")
    return lines


def _save_examples(dataset, view, a, b, original, output: Path, examples: int) -> None:
    """Side-by-side pictures of what only one model found; drawn on view's images."""
    records = {r.image_id: r for r in dataset}
    for folder, found in (("newly_missed", original["lost"]), ("fixed", original["fixed"])):
        ranked = sorted((i for i in original["ids"] if found[i]), key=lambda i: -len(found[i]))
        used: set[str] = set()
        for image_id in ranked[:examples]:
            image = view.load_image(records[image_id])
            sides = [titled(draw_overlay(image, r[image_id].detections, r[image_id].objects,
                                         r[image_id].matches), name)
                     for r, name in ((original["a"], a.name), (original["b"], b.name))]
            divider = np.full((sides[0].shape[0], 6, 3), 255, np.uint8)
            ok, encoded = cv2.imencode(".jpg", np.hstack([sides[0], divider, sides[1]]))
            if not ok:
                raise OSError(f"could not encode the example for {image_id}")
            path = output / folder / file_name(image_id, used)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(encoded.tobytes())


def _write(summary: dict, output_dir: Path) -> None:
    (output_dir / "comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    rows = []
    for c in summary["conditions"]:
        row = {"condition": c["condition"], "images_failed": c["images_failed"]}
        for m in METRICS:
            row |= {f"{m}_a": c[m]["a"], f"{m}_b": c[m]["b"], f"{m}_delta": c[m]["delta"]}
        row |= {"retained_a": c["retained_a"], "retained_b": c["retained_b"]}
        if "objects" in c:
            row |= {"newly_missed": c["objects"]["newly_missed"], "fixed": c["objects"]["fixed"]}
        rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    for name, table, columns in (("conditions.csv", rows, fields),
                                 ("per_class.csv", summary["per_class"],
                                  list(summary["per_class"][0]) if summary["per_class"] else [])):
        with open(output_dir / name, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerows(table)


def format_comparison(summary: dict) -> str:
    a, b = summary["a"]["name"], summary["b"]["name"]
    number = lambda v, spec=".3f": "n/a" if v is None else format(v, spec)
    lines = [f"A (baseline) = {a}", f"B = {b}", "delta = B - A; positive means B scores higher"]
    if summary["setting_differences"]:
        lines.append("other settings that differ: " + "; ".join(summary["setting_differences"]))
    lines += ["", f"{'condition':<22}{'mAP50-95 A':>11}{'B':>7}{'delta':>8}{'recall A':>10}{'B':>7}"
              f"{'delta':>8}{'lost':>6}{'fixed':>6}"]
    for c in summary["conditions"]:
        objects = c.get("objects", {})
        lines.append(
            f"{c['condition']:<22}{number(c['ap50_95']['a']):>11}{number(c['ap50_95']['b']):>7}"
            f"{number(c['ap50_95']['delta'], '+.3f'):>8}{number(c['recall']['a']):>10}"
            f"{number(c['recall']['b']):>7}{number(c['recall']['delta'], '+.3f'):>8}"
            f"{objects.get('newly_missed', 'n/a'):>6}{objects.get('fixed', 'n/a'):>6}")
    lines += ["", "lost = found by A but not B; fixed = found by B but not A.", "", "findings:"]
    lines += [f"  {line}" for line in summary["findings"]]
    return "\n".join(lines)
