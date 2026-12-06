import csv
import json

import cv2
import numpy as np
import pytest
import yaml

from perception_eval.cli import main
from perception_eval.data.loader import load_dataset
from perception_eval.evaluation import EvaluationError
from perception_eval.inference import load_predictions
from perception_eval.models import ADAPTERS, DetectorAdapter
from perception_eval.robustness.dataset import Condition
from perception_eval.robustness.evaluation import (
    degradation, mean_occlusion_coverage, run_robustness)

from test_evaluation import A, CLASSES, det, make_dataset, obj
from test_inference import ROOT

BIG = (10, 10, 90, 90)
DARK = Condition("brightness", 0.1)
BRIGHT = Condition("brightness", 3)


class NeedsLight(DetectorAdapter):
    """Sees the object unless the image is very dark; can crash on very bright ones."""

    crash_when_bright = False

    def load(self, model_path):
        self.version, self.classes = "light-1", dict(CLASSES)

    def predict(self, image):
        if self.crash_when_bright and image.mean() > 60:
            raise RuntimeError("too bright")
        return [det(A)] if image.mean() > 5 else []


def grey_dataset(root, objects_per_image):
    dataset = make_dataset(root, objects_per_image)
    data = cv2.imencode(".png", np.full((100, 100, 3), 40, np.uint8))[1].tobytes()
    for record in dataset:
        dataset.image_path(record).write_bytes(data)
    return dataset


def setup(tmp_path):
    dataset = grey_dataset(tmp_path / "data", [[obj(A)], [obj(A)]])
    adapter = NeedsLight("light")
    adapter.load("unused")
    return dataset, adapter


def run(dataset, adapter, conditions, run_dir):
    return run_robustness(dataset, adapter, conditions, 42, run_dir, 0.5, 0.25)


def test_degradation():
    assert degradation(0.8, 0.6) == (pytest.approx(0.2), pytest.approx(25))
    assert degradation(0.5, 0.6)[0] == pytest.approx(-0.1)  # an improvement is negative
    assert degradation(0, 0) == (0, None)
    assert degradation(None, 0.5) == degradation(0.5, None) == (None, None)


def test_each_condition_is_scored_and_compared_with_the_original(tmp_path):
    dataset, adapter = setup(tmp_path)
    out = tmp_path / "run"
    summary = run(dataset, adapter, [Condition("brightness", 0.9), DARK], out)
    original, mild, dark = summary["conditions"]
    assert original["recall"] == mild["recall"] == 1 and dark["recall"] == 0
    assert mild["recall_drop"] == 0 and original["recall_drop"] == 0
    assert dark["recall_drop"] == 1 and dark["recall_drop_percent"] == 100
    assert dark["precision"] is None and dark["precision_drop"] is None  # no predictions
    assert summary["largest_drops"][0] == "brightness_0.1"
    assert summary["incomplete"] == []
    assert json.loads((out / "robustness.json").read_text(encoding="utf-8")) == summary
    with open(out / "robustness.csv", encoding="utf-8") as file:
        assert [r["condition"] for r in csv.DictReader(file)] == [
            "original", "brightness_0.9", "brightness_0.1"]
    for name in ("original", "brightness_0.9", "brightness_0.1"):
        folder = out / "conditions" / name
        assert (folder / "metrics.json").is_file() and (folder / "per_class.csv").is_file()
    assert not load_predictions(
        out / "conditions" / "brightness_0.1" / "predictions.json").predictions[0].detections


def test_a_condition_with_failures_gets_no_drop(tmp_path):
    dataset, adapter = setup(tmp_path)
    adapter.crash_when_bright = True  # only the brightened images are above the limit
    summary = run(dataset, adapter, [BRIGHT], tmp_path / "run")
    row = summary["conditions"][1]
    assert row["images_failed"] == 2 and row["error"]
    assert row["recall"] is None and row["recall_drop"] is None
    assert summary["incomplete"] == [BRIGHT.name] and summary["largest_drops"] == []


def test_unusable_inputs_are_refused_before_inference(tmp_path):
    dataset, adapter = setup(tmp_path)
    adapter.classes = {0: "something else"}
    with pytest.raises(EvaluationError, match="do not match"):
        run(dataset, adapter, [DARK], tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_mean_occlusion_coverage(tmp_path):
    make_dataset(tmp_path, [[obj(BIG)]])
    assert 0.25 < mean_occlusion_coverage(load_dataset(tmp_path), 0.3, 42) <= 0.3


def test_cli_robustness(tmp_path, monkeypatch):
    monkeypatch.setitem(ADAPTERS, "light", NeedsLight)
    grey_dataset(tmp_path / "data", [[obj(BIG)]])
    raw = yaml.safe_load((ROOT / "configs" / "robustness.yaml").read_text(encoding="utf-8"))
    raw["model"]["adapter"] = "light"
    raw["dataset"]["path"] = "data"
    raw["experiment"]["output_dir"] = "runs"
    raw["robustness"] = {"occlusion": {"levels": [0.3]}}
    config = tmp_path / "r.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["robustness", "--config", str(config)]) == 0
    run_dir = next((tmp_path / "runs").iterdir())
    summary = json.loads((run_dir / "robustness.json").read_text(encoding="utf-8"))
    assert summary["conditions"][1]["mean_coverage"] > 0.2
    assert main(["robustness", "--config", str(ROOT / "configs" / "default.yaml")]) == 1
