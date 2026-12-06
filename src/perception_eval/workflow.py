"""The three everyday workflows: detect, stress (one degradation) and compare models.

Results are kept per dataset and model:

    outputs/<dataset>/<model>/conditions/<condition>/    predictions, metrics, pictures
    outputs/<dataset>/comparisons/<A>_vs_<B>/            model comparisons

A condition folder is reused when nothing it depends on has changed (data, model file,
thresholds, seed), so trying one degradation after another only runs the model for the
new one.
"""
import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from perception_eval.analysis.failures import SIZES, ImageResult, size_of
from perception_eval.analysis.report import load_results, titled, write_image
from perception_eval.comparison.compare import compare_experiments
from perception_eval.comparison.experiments import load_experiment
from perception_eval.config import (
    Config,
    DatasetConfig,
    EvaluationConfig,
    ExperimentConfig,
    LoggingConfig,
    ModelConfig,
)
from perception_eval.data.annotations import (
    ANNOTATION_FILE,
    AnnotationError,
    DatasetAnnotations,
)
from perception_eval.data.loader import Dataset, load_dataset
from perception_eval.data.validator import validate_dataset
from perception_eval.data.yolo_format import IMAGE_SUFFIXES, convert_yolo, load_class_names
from perception_eval.evaluation import EvaluationError, evaluate_predictions
from perception_eval.evaluation.evaluator import dataset_fingerprint
from perception_eval.evaluation.output import METRICS_FILE, write_metrics
from perception_eval.experiment import set_seed
from perception_eval.inference import (
    PREDICTIONS_FILE,
    InferenceRun,
    class_mismatches,
    load_predictions,
    run_inference,
    save_predictions,
)
from perception_eval.models import build_adapter
from perception_eval.models.base import DetectorAdapter
from perception_eval.robustness.dataset import Condition, transformed
from perception_eval.robustness.evaluation import CONDITIONS_DIR, ORIGINAL, degradation
from perception_eval.robustness.transforms import check_levels
from perception_eval.visualization.overlays import draw_overlay, save_overlays

log = logging.getLogger(__name__)

SIGNATURE_FILE = "run.json"  # written last, so a folder without it is unfinished
OVERLAYS_DIR = "overlays"
CHANGES_DIR = "changes"

# command-line option -> transform name
CONDITION_FLAGS = {
    "brightness": "brightness",
    "contrast": "contrast",
    "blur": "gaussian_blur",
    "motion_blur": "motion_blur",
    "noise": "noise",
    "jpeg": "compression",
    "downscale": "downscale",
    "occlusion": "occlusion",
}

SHOWN_METRICS = (("mAP50-95", "ap50_95"), ("AP50", "ap50"), ("AP75", "ap75"),
                 ("precision", "precision"), ("recall", "recall"), ("F1", "f1"))


@dataclass(frozen=True)
class Settings:
    output: str = "outputs"
    device: str = "cpu"
    image_size: int = 640
    confidence: float = 0.25  # threshold for precision, recall and F1
    iou: float = 0.5
    seed: int = 42
    overlays: int = 30  # pictures per folder, the ones with the most errors first
    max_images: int | None = None
    split: str | None = None
    names: str | None = None
    force: bool = False
    floor: float = 0.001  # lowest confidence kept in saved predictions; AP needs it low

    def check(self) -> None:
        if not self.floor <= self.confidence <= 1:
            raise ValueError(f"--conf must be between {self.floor} and 1")
        if not 0 < self.iou <= 1:
            raise ValueError("--iou must be above 0 and at most 1")
        if self.image_size < 1:
            raise ValueError("--imgsz must be positive")
        if self.overlays < 0:
            raise ValueError("--overlays must not be negative")
        if self.max_images is not None and self.max_images < 1:
            raise ValueError("--max-images must be at least 1")


# ---------------------------------------------------------------- dataset


def _has_images(folder: Path) -> bool:
    return any(f.suffix.lower() in IMAGE_SUFFIXES for f in folder.iterdir() if f.is_file())


def _yolo_folders(root: Path, split: str | None) -> tuple[str, str]:
    """(images folder, labels folder) relative to root."""
    images, labels = root / "images", root / "labels"
    if not (images.is_dir() and labels.is_dir()):
        raise ValueError(
            f"{root} has no {ANNOTATION_FILE} and no images/ + labels/ folders (YOLO layout), "
            "so the dataset format is not recognised")
    if split is None and not _has_images(images):
        splits = sorted(d.name for d in images.iterdir() if d.is_dir() and _has_images(d))
        if len(splits) != 1:
            raise ValueError(f"images/ has several parts {splits}; choose one with --split")
        split = splits[0]
    if split is None:
        return "images", "labels"
    for folder in (images / split, labels / split):
        if not folder.is_dir():
            raise ValueError(f"folder not found: {folder}")
    return f"images/{split}", f"labels/{split}"


def _class_names(root: Path, names: str | None, model_classes: dict[int, str]) -> dict[int, str]:
    if names == "model":
        return dict(model_classes)
    if names:
        return load_class_names(names)
    found = []
    for file in sorted(root.glob("*.yaml")):
        try:
            found.append(load_class_names(file))
        except (AnnotationError, OSError):
            pass  # not a dataset description
    if len(found) == 1:
        return found[0]
    raise ValueError(
        "cannot tell the class names of this dataset: put its .yaml file (with 'names') "
        "in the folder, or pass --names FILE, or --names model if its class ids are the "
        "model's own")


def prepare_dataset(path: str | Path, model_classes: dict[int, str], settings: Settings) -> Dataset:
    """Load a dataset folder. A YOLO-layout folder is converted once (annotations.json is
    added to it; images and labels are not touched)."""
    root = Path(path)
    if not root.is_dir():
        raise AnnotationError(f"dataset folder not found: {root}")
    if not (root / ANNOTATION_FILE).is_file():
        images, labels = _yolo_folders(root, settings.split)
        classes = _class_names(root, settings.names, model_classes)
        log.info("converting YOLO labels (%s, %s) to %s", images, labels, ANNOTATION_FILE)
        convert_yolo(root, images, labels, classes)
    dataset = load_dataset(root)
    if settings.max_images is not None:
        subset = dataset.annotations.images[: settings.max_images]
        dataset = Dataset(root, DatasetAnnotations(dataset.annotations.classes, subset))
        log.info("using the first %d of the dataset's images", len(subset))
    return dataset


# ---------------------------------------------------------------- conditions


def number(text: str) -> int | float:
    """'5' -> 5 and '0.5' -> 0.5, so that whole-number options stay whole numbers."""
    try:
        return int(text)
    except ValueError:
        return float(text)


def parse_condition(**given) -> Condition | None:
    """At most one of the CONDITION_FLAGS may be given; None means the original images."""
    chosen = {flag: level for flag, level in given.items() if level is not None}
    if len(chosen) > 1:
        names = " and ".join("--" + f.replace("_", "-") for f in chosen)
        raise ValueError(f"use one degradation at a time (got {names})")
    if not chosen:
        return None
    (flag, level), = chosen.items()
    transform = CONDITION_FLAGS[flag]
    try:
        check_levels(transform, [level])
    except ValueError as e:
        raise ValueError(f"--{flag.replace('_', '-')}: {e}") from None
    return Condition(transform, level)


# ---------------------------------------------------------------- workspace


def _safe(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("._") or "unnamed"


def dataset_label(path: str | Path, settings: Settings) -> str:
    label = _safe(Path(path).resolve().name)
    return f"{label}-first{settings.max_images}" if settings.max_images else label


@dataclass(frozen=True)
class Session:
    """Everything one model needs for one dataset."""

    dataset: Dataset
    adapter: DetectorAdapter
    config: Config
    workspace: Path
    settings: Settings


def _remove(folder: Path, settings: Settings, parent_name: str) -> None:
    """Delete a folder this tool made; refuses anything else."""
    folder = folder.resolve()
    if not folder.is_relative_to(Path(settings.output).resolve()) or folder.parent.name != parent_name:
        raise ValueError(f"refusing to delete {folder}")
    shutil.rmtree(folder)


def open_session(data: str | Path, weights: str | Path, settings: Settings) -> Session:
    settings.check()
    weights = Path(weights)
    model_name = _safe(weights.stem)
    config = Config(
        experiment=ExperimentConfig("workflow", settings.seed, str(Path(settings.output).resolve())),
        dataset=DatasetConfig(str(Path(data).resolve())),
        model=ModelConfig(model_name, str(weights.resolve()), settings.floor, "ultralytics",
                          settings.image_size, settings.device),
        evaluation=EvaluationConfig(settings.iou, settings.confidence),
        logging=LoggingConfig("INFO"),
    )
    set_seed(settings.seed)
    adapter = build_adapter(config.model)
    log.info("model: %s", adapter.version)
    dataset = prepare_dataset(data, adapter.classes, settings)

    if mismatches := class_mismatches(adapter.classes, dataset.classes):
        raise EvaluationError(
            f"{len(mismatches)} dataset classes do not match the model, so it cannot be "
            f"scored on this dataset; first: {mismatches[0]}")
    report = validate_dataset(dataset)
    if not report.ok:
        first = report.errors[0]
        raise EvaluationError(
            f"the dataset has {len(report.errors)} validation errors; first: "
            f"[{first.code}] {first.image_id or ''} {first.message}. Run 'validate' for all.")

    workspace = (Path(settings.output) / dataset_label(data, settings) / model_name).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "config.yaml").write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
    return Session(dataset, adapter, config, workspace, settings)


@dataclass(frozen=True)
class ConditionResult:
    name: str
    condition: Condition | None
    folder: Path
    metrics: dict
    run: InferenceRun
    view: Dataset  # the images as the model saw them
    reused: bool


def _signature(session: Session, condition: Condition | None) -> dict:
    s = session.settings
    return {
        "condition": condition.name if condition else ORIGINAL,
        "seed": s.seed if condition else None,  # the original has nothing random
        "dataset": dataset_fingerprint(session.dataset),
        "model": session.adapter.info(),
        "iou": s.iou,
        "confidence": s.confidence,
    }


def ensure_condition(session: Session, condition: Condition | None) -> ConditionResult:
    """Run and score the model on the original images or one degraded version of them,
    unless saved results from the same settings exist."""
    s = session.settings
    name = condition.name if condition else ORIGINAL
    folder = session.workspace / CONDITIONS_DIR / name
    view = transformed(session.dataset, condition, s.seed) if condition else session.dataset
    signature = _signature(session, condition)

    if folder.exists():
        saved = None
        if (folder / SIGNATURE_FILE).is_file():
            saved = json.loads((folder / SIGNATURE_FILE).read_text(encoding="utf-8"))
        if saved == signature:
            log.info("%s: reusing saved results in %s", name, folder)
            metrics = json.loads((folder / METRICS_FILE).read_text(encoding="utf-8"))
            return ConditionResult(name, condition, folder, metrics,
                                   load_predictions(folder / PREDICTIONS_FILE), view, True)
        if saved is not None and not s.force:
            raise ValueError(
                f"{folder} holds results made with other settings (the data, model file, "
                "thresholds or seed changed). Add --force to replace them.")
        log.warning("%s: replacing %s results in %s", name,
                    "unfinished" if saved is None else "outdated", folder)
        _remove(folder, s, CONDITIONS_DIR)

    log.info("%s: running the model on %d images", name, len(view))
    run = run_inference(session.adapter, view)
    if run.failures:
        raise EvaluationError(
            f"inference failed on {len(run.failures)} images ({name}); the scores would not "
            f"cover the same images as the others. First: {run.failures[0].error}")
    metrics = evaluate_predictions(session.dataset, run, s.iou, s.confidence)
    folder.mkdir(parents=True)
    save_predictions(run, folder / PREDICTIONS_FILE)
    write_metrics(metrics, folder)
    (folder / SIGNATURE_FILE).write_text(json.dumps(signature, indent=2), encoding="utf-8")
    return ConditionResult(name, condition, folder, metrics, run, view, False)


def save_condition_overlays(session: Session, result: ConditionResult) -> Path | None:
    """Boxes on the images the model saw, most errors first. Always redrawn (it is cheap)."""
    if session.settings.overlays == 0:
        return None
    folder = result.folder / OVERLAYS_DIR
    if folder.exists():
        _remove(folder, session.settings, result.folder.name)
    save_overlays(result.view, result.run, folder, session.settings.iou,
                  session.settings.confidence, session.settings.overlays)
    return folder


# ---------------------------------------------------------------- stress


def object_changes(before: dict[str, ImageResult], after: dict[str, ImageResult]) -> dict:
    """Which originally found objects the condition lost, and which it gained."""
    rows, lost_sizes, gained_sizes = [], dict.fromkeys(SIZES, 0), dict.fromkeys(SIZES, 0)
    for image_id, b in before.items():
        if image_id not in after:
            continue
        a = after[image_id]
        lost = b.matched_objects - a.matched_objects
        gained = a.matched_objects - b.matched_objects
        for index in lost:
            lost_sizes[size_of(b.objects[index].bbox)] += 1
        for index in gained:
            gained_sizes[size_of(b.objects[index].bbox)] += 1
        rows.append((image_id, len(lost), len(gained)))
    rows.sort(key=lambda r: (-(r[1] - r[2]), -r[1]))
    found = {s: 0 for s in SIZES}
    for b in before.values():
        for index in b.matched_objects:
            found[size_of(b.objects[index].bbox)] += 1
    return {
        "found_originally": sum(len(b.matches) for b in before.values()),
        "lost": sum(r[1] for r in rows), "gained": sum(r[2] for r in rows),
        "lost_by_size": lost_sizes, "gained_by_size": gained_sizes,
        "found_originally_by_size": found, "images": rows,
    }


def save_changes(session: Session, original: ConditionResult, degraded: ConditionResult,
                 before: dict[str, ImageResult], after: dict[str, ImageResult],
                 changes: dict) -> Path | None:
    """Original and degraded versions side by side for the images that lost the most."""
    limit = session.settings.overlays
    worst = [r for r in changes["images"] if r[1] > r[2]][:limit]
    if not worst:
        return None
    folder = degraded.folder / CHANGES_DIR
    if folder.exists():
        _remove(folder, session.settings, degraded.folder.name)
    records = {r.image_id: r for r in session.dataset}
    for rank, (image_id, _, _) in enumerate(worst, start=1):
        sides = []
        for result, ready, title in ((original, before, "original"), (degraded, after, degraded.name)):
            r = ready[image_id]
            drawn = draw_overlay(result.view.load_image(records[image_id]), r.detections,
                                 r.objects, r.matches)
            sides.append(titled(drawn, title))
        divider = np.full((sides[0].shape[0], 6, 3), 255, np.uint8)
        write_image(folder / f"{rank:03d}_{image_id}.jpg", np.hstack([sides[0], divider, sides[1]]))
    return folder


def format_stress(original: dict, degraded: dict, name: str, changes: dict) -> str:
    def cell(value):
        return "n/a" if value is None else f"{value:.3f}"

    lines = [f"{'':<10}{'original':>10}{name:>{max(len(name), 10) + 2}}{'drop':>9}{'drop %':>9}"]
    for label, key in SHOWN_METRICS:
        a, b = original["overall"][key], degraded["overall"][key]
        drop, percent = degradation(a, b)
        lines.append(f"{label:<10}{cell(a):>10}{cell(b):>{max(len(name), 10) + 2}}"
                     f"{cell(drop):>9}{'n/a' if percent is None else format(percent, '.1f'):>9}")
    lines.append("drop = original - degraded (negative means it improved); precision can "
                 "hold up while recall collapses, because a model that finds less also guesses less")
    lines.append(f"objects: {changes['lost']} of the {changes['found_originally']} found "
                 f"originally are lost, {changes['gained']} new ones are found")
    found, lost = changes["found_originally_by_size"], changes["lost_by_size"]
    lines.append("lost by size: " + ", ".join(f"{s} {lost[s]}/{found[s]}" for s in SIZES))
    return "\n".join(lines)


# ---------------------------------------------------------------- the three workflows


def run_detect(data, weights, settings: Settings) -> tuple[ConditionResult, Path | None]:
    session = open_session(data, weights, settings)
    result = ensure_condition(session, None)
    return result, save_condition_overlays(session, result)


def run_stress(data, weights, condition: Condition, settings: Settings) -> dict:
    session = open_session(data, weights, settings)
    original = ensure_condition(session, None)
    degraded = ensure_condition(session, condition)
    before = load_results(session.dataset, original.folder, session.config)
    after = load_results(session.dataset, degraded.folder, session.config)
    changes = object_changes(before, after)
    return {
        "table": format_stress(original.metrics, degraded.metrics, degraded.name, changes),
        "original": original, "degraded": degraded, "changes": changes,
        "overlays": save_condition_overlays(session, degraded),
        "side_by_side": save_changes(session, original, degraded, before, after, changes),
    }


def run_compare(data, weights_a, weights_b, condition: Condition | None, settings: Settings,
                examples: int, resamples: int, ap_resamples: int) -> tuple[dict, Path]:
    if _safe(Path(weights_a).stem) == _safe(Path(weights_b).stem):
        raise ValueError("the two models have the same file name, so their results would "
                         "share a folder; rename one")
    sessions = [open_session(data, w, settings) for w in (weights_a, weights_b)]
    names = [ORIGINAL] + ([condition.name] if condition else [])
    for session in sessions:
        for c in [None] + ([condition] if condition else []):
            ensure_condition(session, c)

    a, b = (load_experiment(s.workspace) for s in sessions)
    suffix = f"__{condition.name}" if condition else ""
    output = (sessions[0].workspace.parent / "comparisons"
              / f"{a.name}_vs_{b.name}{suffix}")
    if output.exists():
        if not settings.force:
            raise ValueError(f"{output} already exists; add --force to replace it")
        _remove(output, settings, "comparisons")
    views = {condition.name: transformed(sessions[0].dataset, condition, settings.seed)} if condition else {}
    summary = compare_experiments(
        a, b, output, examples, resamples, ap_resamples, settings.seed,
        dataset=sessions[0].dataset, only_conditions=names, views=views)
    return summary, output
