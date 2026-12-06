import csv
import json

import pytest
import yaml

from perception_eval.boxes import iou
from perception_eval.cli import main
from perception_eval.data.annotations import (
    DatasetAnnotations, ImageAnnotation, ObjectAnnotation, load_annotations, save_annotations)
from perception_eval.data.loader import load_dataset
from perception_eval.data.synthetic import CLASSES, generate_dataset
from perception_eval.evaluation import EvaluationError, evaluate_predictions, match_image
from perception_eval.inference import (
    ImagePrediction, InferenceRun, PredictionError, load_predictions, save_predictions)
from perception_eval.models import ADAPTERS, Detection, DetectorAdapter

from test_inference import ROOT

A, B, FAR = (0, 0, 10, 10), (20, 20, 40, 40), (60, 60, 80, 80)


def det(box, confidence=0.9, class_id=0):
    return Detection(class_id, CLASSES[class_id], confidence, box)


def obj(box, class_id=0):
    return ObjectAnnotation(class_id, CLASSES[class_id], box)


def test_iou():
    assert iou(A, A) == 1
    assert iou(A, B) == 0
    assert iou(A, (10, 0, 20, 10)) == 0  # touching edges
    assert iou(A, (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert iou(A, (0, 0, 5, 10)) == 0.5


def test_one_object_is_matched_only_once_by_the_most_confident():
    matches = match_image([det(A, 0.5), det(A, 0.8)], [obj(A)], 0.5)
    assert [(m.detection, m.object) for m in matches] == [(1, 0)]


def test_matching_needs_the_same_class_and_enough_overlap():
    assert not match_image([det(A, class_id=1)], [obj(A)], 0.5)
    assert not match_image([det((5, 0, 15, 10))], [obj(A)], 0.5)
    assert match_image([det((0, 0, 5, 10))], [obj(A)], 0.5)  # exactly at the threshold


def test_a_detection_takes_the_best_overlapping_object():
    matches = match_image([det(A)], [obj((0, 0, 10, 8)), obj(A)], 0.5)
    assert [(m.object, m.iou) for m in matches] == [(1, 1.0)]


def make_dataset(root, objects_per_image):
    """A real dataset on disk with the given ground truth on blank synthetic images."""
    generate_dataset(root, num_images=len(objects_per_image), width=100, height=100)
    old = load_annotations(root / "annotations.json")
    images = tuple(ImageAnnotation(r.image_id, r.image_path, tuple(objects))
                   for r, objects in zip(old.images, objects_per_image))
    save_annotations(DatasetAnnotations(dict(CLASSES), images), root / "annotations.json")
    return load_dataset(root)


def make_run(dataset, detections, floor=0.001):
    predictions = tuple(ImagePrediction(r.image_id, tuple(d), 10.0)
                        for r, d in zip(dataset, detections))
    return InferenceRun({"name": "fake", "confidence": floor}, predictions, ())


def score(tmp_path, truth, detections, confidence=0.25):
    dataset = make_dataset(tmp_path, truth)
    return evaluate_predictions(dataset, make_run(dataset, detections), 0.5, confidence)


def test_perfect_predictions(tmp_path):
    truth = [[obj(A), obj(B, 1)], [obj(FAR)]]
    metrics = score(tmp_path, truth, [[det(A), det(B, class_id=1)], [det(FAR)]])
    for key in ("precision", "recall", "f1", "mean_iou", "ap50", "ap75", "ap50_95"):
        assert metrics["overall"][key] == pytest.approx(1), key
    assert (metrics["overall"]["tp"], metrics["overall"]["fp"], metrics["overall"]["fn"]) == (3, 0, 0)
    triangle = metrics["per_class"][2]
    assert triangle["objects"] == 0 and triangle["ap50"] is None and triangle["recall"] is None
    assert metrics["classes_with_objects"] == 2


def test_empty_predictions_score_zero_not_one(tmp_path):
    overall = score(tmp_path, [[obj(A)]], [[]])["overall"]
    assert (overall["tp"], overall["fp"], overall["fn"]) == (0, 0, 1)
    assert overall["recall"] == overall["f1"] == overall["ap50"] == overall["ap50_95"] == 0
    assert overall["precision"] is None and overall["mean_iou"] is None


def test_no_ground_truth_has_no_ap_or_recall(tmp_path):
    overall = score(tmp_path, [[]], [[det(A)]])["overall"]
    assert overall["precision"] == 0 and overall["fp"] == 1
    assert overall["recall"] is None and overall["ap50"] is None


def test_counts_and_ap_by_hand(tmp_path):
    # Confidence order: wrong (0.9), then right (0.8). One of two objects is found.
    # Precision at that point is 1/2, for recall up to 0.5: 51 of the 101 recall points.
    metrics = score(tmp_path, [[obj(A), obj(B)]], [[det(FAR, 0.9), det(A, 0.8)]])
    overall = metrics["overall"]
    assert (overall["tp"], overall["fp"], overall["fn"]) == (1, 1, 1)
    assert overall["precision"] == overall["recall"] == overall["f1"] == 0.5
    assert overall["ap50"] == pytest.approx(0.5 * 51 / 101)


def test_localisation_quality_separates_ap50_from_ap75(tmp_path):
    overall = score(tmp_path, [[obj((0, 0, 100, 100))]], [[det((0, 0, 100, 62))]])["overall"]
    assert overall["ap50"] == pytest.approx(1) and overall["ap75"] == 0
    assert overall["ap50_95"] == pytest.approx(0.3)  # passes at 0.50, 0.55 and 0.60


def test_low_confidence_counts_for_ap_but_not_for_precision_recall(tmp_path):
    metrics = score(tmp_path, [[obj(A)]], [[det(A, 0.1)]])
    assert metrics["overall"]["recall"] == 0 and metrics["overall"]["ap50"] == pytest.approx(1)
    assert metrics["counts"]["saved_predictions"] == 1
    assert metrics["counts"]["predictions_at_threshold"] == 0
    assert metrics["confidence_histogram"]["all_saved"][1] == 1


def test_failed_images_are_excluded_and_listed(tmp_path):
    dataset = make_dataset(tmp_path, [[obj(A)], [obj(B)]])
    run = make_run(dataset, [[det(A)], []])
    failed = ImagePrediction(run.predictions[1].image_id, (), None, "boom")
    run = InferenceRun(run.model, (run.predictions[0], failed), ())
    metrics = evaluate_predictions(dataset, run, 0.5, 0.25)
    assert metrics["overall"]["fn"] == 0
    assert metrics["counts"]["images_failed"] == [failed.image_id]


def test_detections_of_undeclared_classes_are_ignored_and_counted(tmp_path):
    metrics = score(tmp_path, [[obj(A)]], [[det(A), Detection(50, "kite", 0.9, B)]])
    assert metrics["overall"]["fp"] == 0
    assert metrics["counts"]["ignored_undeclared_class"] == 1


@pytest.mark.parametrize("problem, message", [
    ("bad_truth", "validation errors"),
    ("other_images", "not for the images"),
    ("class_mismatch", "do not match the model"),
    ("renamed_class", "disagree"),
    ("high_floor", "cannot be scored"),
])
def test_misleading_evaluations_are_refused(tmp_path, problem, message):
    box = (0, 0, 500, 500) if problem == "bad_truth" else A
    dataset = make_dataset(tmp_path, [[obj(box)]])
    run = make_run(dataset, [[det(A)]], floor=0.5 if problem == "high_floor" else 0.001)
    if problem == "other_images":
        run = InferenceRun(run.model, (ImagePrediction("x", (), 1.0),), ())
    if problem == "class_mismatch":
        run = InferenceRun(run.model, run.predictions, ("dataset class 0 is odd",))
    if problem == "renamed_class":
        wrong = ImagePrediction(run.predictions[0].image_id, (Detection(0, "cat", 0.9, A),), 1.0)
        run = InferenceRun(run.model, (wrong,), ())
    with pytest.raises(EvaluationError, match=message):
        evaluate_predictions(dataset, run, 0.5, 0.25)


def test_predictions_round_trip(tmp_path):
    run = InferenceRun(
        {"name": "m", "confidence": 0.001},
        (ImagePrediction("a", (det((0.5, 1.25, 3, 4), 0.123456789),), 12.5),
         ImagePrediction("b", (), None, "boom")),
        ("note",))
    save_predictions(run, tmp_path / "p.json")
    assert load_predictions(tmp_path / "p.json") == run


@pytest.mark.parametrize("content", [None, "nonsense", "[]", '{"format_version": 1}'])
def test_bad_prediction_files_are_rejected(tmp_path, content):
    path = tmp_path / "p.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(PredictionError):
        load_predictions(path)


class OneBoxAdapter(DetectorAdapter):
    def load(self, model_path):
        self.version, self.classes = "one-box-1", dict(CLASSES)

    def predict(self, image):
        return [det(A)]


def test_cli_evaluate_and_re_evaluate_without_inference(tmp_path, monkeypatch):
    monkeypatch.setitem(ADAPTERS, "one_box", OneBoxAdapter)
    make_dataset(tmp_path / "data", [[obj(A)], [obj(B)]])
    raw = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    raw["model"]["adapter"] = "one_box"
    raw["dataset"]["path"] = "data"
    raw["experiment"]["output_dir"] = "runs"
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")

    assert main(["evaluate", "--config", str(config)]) == 0
    first = next((tmp_path / "runs").iterdir())
    assert {f.name for f in first.iterdir()} == {
        "config.yaml", "predictions.json", "metrics.json", "per_class.csv", "run.log"}
    metrics = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["overall"]["recall"] == 0.5
    with open(first / "per_class.csv", encoding="utf-8") as file:
        assert [r["class_name"] for r in csv.DictReader(file)] == list(CLASSES.values())

    monkeypatch.delitem(ADAPTERS, "one_box")  # re-evaluation must not need the model
    saved = str(first / "predictions.json")
    assert main(["evaluate", "--config", str(config), "--predictions", saved]) == 0
    second = next(p for p in (tmp_path / "runs").iterdir() if p != first)
    again = json.loads((second / "metrics.json").read_text(encoding="utf-8"))
    assert again == metrics
