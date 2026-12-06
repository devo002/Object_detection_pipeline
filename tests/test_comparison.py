import json

import numpy as np
import pytest
import yaml

from perception_eval.cli import main
from perception_eval.comparison.compare import (
    _bootstrap_counts, _mean_ap, compare_experiments, format_comparison)
from perception_eval.comparison.experiments import ExperimentError, load_experiment
from perception_eval.data.loader import decode_image, load_dataset
from perception_eval.models import ADAPTERS, DetectorAdapter

from test_evaluation import A, B, CLASSES, FAR, det, obj
from test_inference import ROOT
from test_robustness_evaluation import grey_dataset


class Finder(DetectorAdapter):
    """Finds the objects whose boxes are listed in `finds`, if the image is bright enough."""

    finds = ()
    min_brightness = 5

    def load(self, model_path):
        self.version, self.classes = f"{self.name}-1", dict(CLASSES)

    def predict(self, image):
        if image.mean() <= self.min_brightness:
            return []
        return [det(box) for box in self.finds]


class FindsFirst(Finder):
    finds = (A,)
    min_brightness = 30


class FindsBoth(Finder):
    finds = (A, B)
    min_brightness = 5


def make_run(tmp_path, monkeypatch, name, adapter_class, command="robustness", **changes):
    monkeypatch.setitem(ADAPTERS, name, adapter_class)
    raw = yaml.safe_load((ROOT / "configs" / "robustness.yaml").read_text(encoding="utf-8"))
    raw["model"].update(adapter=name, name=name, **changes.pop("model", {}))
    raw["dataset"]["path"] = "data"
    raw["experiment"].update(output_dir="runs", name=name)
    raw["robustness"] = {"brightness": {"levels": [0.5]}}
    raw.update(changes)
    config = tmp_path / f"{name}.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main([command, "--config", str(config)]) == 0
    return next(p for p in (tmp_path / "runs").iterdir() if p.name.startswith(name))


@pytest.fixture
def pair(tmp_path, monkeypatch):
    grey_dataset(tmp_path / "data", [[obj(A), obj(B)], [obj(A), obj(B)], [obj(A)]])
    return (make_run(tmp_path, monkeypatch, "first", FindsFirst),
            make_run(tmp_path, monkeypatch, "second", FindsBoth))


def test_load_experiment_by_path_or_name(pair):
    first = load_experiment(pair[0])
    assert first.name == pair[0].name and list(first.conditions) == ["original", "brightness_0.5"]
    assert load_experiment("first-" + first.name.split("-", 1)[1], pair[0].parent).name == first.name
    with pytest.raises(ExperimentError, match="not found"):
        load_experiment("nowhere")
    with pytest.raises(ExperimentError, match="no metrics.json"):
        (pair[0] / "conditions" / "brightness_0.5" / "metrics.json").unlink()
        load_experiment(pair[0])


def test_compare_counts_objects_and_deltas(pair, tmp_path):
    a, b = (load_experiment(p) for p in pair)
    summary = compare_experiments(a, b, tmp_path / "out", examples=1, resamples=200, ap_resamples=20)
    original, dark = summary["conditions"]
    # first finds A (3 objects), second finds A and B (5 objects)
    assert original["recall"]["a"] == pytest.approx(3 / 5) and original["recall"]["b"] == 1
    assert original["recall"]["delta"] == pytest.approx(0.4)
    assert original["objects"]["fixed"] == 2 and original["objects"]["newly_missed"] == 0
    assert original["noise"]["recall"]["ci"][0] > 0 and original["noise"]["recall"]["clear"]
    assert "ap50_95" in original["noise"]
    # at brightness 0.5 the grey images are at 20: the first model sees nothing, the second does
    assert dark["recall"]["a"] == 0 and dark["recall"]["b"] == 1
    assert dark["retained_a"] == 0 and dark["retained_b"] == pytest.approx(1)
    assert summary["per_class"][0]["class_name"] == "rectangle"
    assert any("recall" in line for line in summary["findings"])
    assert "no overall" not in " ".join(summary["findings"])
    for name in ("comparison.json", "conditions.csv", "per_class.csv"):
        assert (tmp_path / "out" / name).is_file()
    assert json.loads((tmp_path / "out" / "comparison.json").read_text(encoding="utf-8")) == summary
    fixed = list((tmp_path / "out" / "examples" / "original" / "fixed").glob("*.jpg"))
    assert len(fixed) == 1 and decode_image(fixed[0].read_bytes()).shape[1] > 200
    assert not (tmp_path / "out" / "examples" / "original" / "newly_missed").exists()
    assert "A (baseline)" in format_comparison(summary)
    with pytest.raises(ExperimentError, match="already exists"):
        compare_experiments(a, b, tmp_path / "out")


def test_swapping_the_models_flips_the_deltas(pair, tmp_path):
    a, b = (load_experiment(p) for p in pair)
    forward = compare_experiments(a, b, tmp_path / "ab", examples=0, ap_resamples=0)
    backward = compare_experiments(b, a, tmp_path / "ba", examples=0, ap_resamples=0)
    assert forward["conditions"][0]["recall"]["delta"] == -backward["conditions"][0]["recall"]["delta"]
    assert backward["conditions"][0]["objects"]["newly_missed"] == 2


def test_comparison_needs_the_same_ground_truth_and_thresholds(pair, tmp_path):
    a, b = (load_experiment(p) for p in pair)
    other = yaml.safe_load((b.run_dir / "config.yaml").read_text(encoding="utf-8"))
    other["evaluation"]["iou_threshold"] = 0.6
    (b.run_dir / "config.yaml").write_text(yaml.safe_dump(other), encoding="utf-8")
    with pytest.raises(ExperimentError, match="iou_threshold"):
        compare_experiments(a, load_experiment(b.run_dir), tmp_path / "out")
    assert not (tmp_path / "out").exists()

    grey_dataset(tmp_path / "data", [[obj(FAR)], [obj(A)], [obj(A)]])  # ground truth changes
    with pytest.raises(ExperimentError, match="different ground truth"):
        compare_experiments(a, a, tmp_path / "out2")


def test_other_differing_settings_are_listed(tmp_path, monkeypatch):
    grey_dataset(tmp_path / "data", [[obj(A)]])
    one = make_run(tmp_path, monkeypatch, "first", FindsFirst, command="evaluate")
    two = make_run(tmp_path, monkeypatch, "second", FindsBoth, command="evaluate",
                   model={"image_size": 320})
    summary = compare_experiments(load_experiment(one), load_experiment(two), tmp_path / "out",
                                  examples=0, ap_resamples=0)
    assert "model.image_size: 640 vs 320" in summary["setting_differences"]  # the test's two
    assert not any("confidence" in d or "device" in d for d in summary["setting_differences"])
    assert [c["condition"] for c in summary["conditions"]] == ["original"]  # no robustness data


def test_bootstrap_interval_separates_real_from_chance():
    rng = np.random.default_rng(0)
    counts = np.tile([[1.0, 0.0, 1.0]], (60, 1))  # each image: 1 found, 1 missed
    same = _bootstrap_counts(counts, counts.copy(), 500, rng)
    assert same["recall"]["delta"] == 0 and same["recall"]["clear"] is False
    better = counts.copy()
    better[:, 0], better[:, 2] = 2, 0  # B finds both objects everywhere
    assert _bootstrap_counts(counts, better, 500, rng)["recall"]["clear"] is True


def test_mean_ap_matches_the_evaluator(pair):
    a = load_experiment(pair[1])
    dataset = load_dataset(a.config.dataset.path)
    from perception_eval.inference import load_predictions
    saved = {p.image_id: p.detections for p in load_predictions(
        a.conditions["original"] / "predictions.json").predictions}
    ap50_95, ap50 = _mean_ap(list(dataset), [list(saved[r.image_id]) for r in dataset], list(dataset.classes))
    overall = a.metrics("original")["overall"]
    assert ap50_95 == pytest.approx(overall["ap50_95"]) and ap50 == pytest.approx(overall["ap50"])


def test_cli_compare(pair):
    args = ["compare", "--experiment", str(pair[0]), "--experiment", str(pair[1]),
            "--examples", "1", "--ap-resamples", "10"]
    assert main(args) == 0
    assert (pair[0].parent.parent / "comparisons" / f"{pair[0].name}_vs_{pair[1].name}" / "comparison.json").is_file()
    assert main(["compare", "--experiment", str(pair[0])]) == 1
