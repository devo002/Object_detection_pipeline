import csv
import json
from collections import Counter

import pytest
import yaml

from perception_eval.analysis.failures import analyse_image, size_of
from perception_eval.analysis.report import analyse_run, summarise
from perception_eval.cli import main
from perception_eval.data.loader import decode_image
from perception_eval.models import ADAPTERS

from test_evaluation import A, B, det, make_dataset, obj
from test_inference import ROOT
from test_robustness_evaluation import NeedsLight, grey_dataset

BOX = (0, 0, 100, 100)
ELSEWHERE = (200, 200, 300, 300)
PARTLY = (0, 0, 100, 30)  # IoU 0.3 with BOX


def categories(objects, saved):
    result = analyse_image("x", objects, saved, 0.5, 0.25)
    return Counter((f.kind, f.category) for f in result.failures)


@pytest.mark.parametrize("saved, expected", [
    ([det(BOX), det(BOX, 0.8)], {("false_positive", "duplicate"): 1}),
    ([det(BOX, class_id=1)],
     {("false_positive", "wrong_class"): 1, ("missed", "wrong_class"): 1}),
    ([det(PARTLY)],
     {("false_positive", "poor_localisation"): 1, ("missed", "poor_localisation"): 1}),
    ([det(ELSEWHERE)],
     {("false_positive", "background"): 1, ("missed", "no_detection"): 1}),
    ([det(BOX, 0.1)], {("missed", "low_confidence"): 1}),
    ([det(BOX, 0.01)], {("missed", "no_detection"): 1}),  # too weak to count as found
    ([det(BOX)], {}),
])
def test_categories(saved, expected):
    assert categories([obj(BOX)], saved) == expected


def test_size_limits():
    assert size_of((0, 0, 31, 32)) == "small"
    assert size_of((0, 0, 32, 32)) == "medium"
    assert size_of((0, 0, 96, 96)) == "large"


def test_summary_adds_up():
    results = {
        "a": analyse_image("a", [obj(BOX), obj(ELSEWHERE)], [det(BOX, 0.3), det(PARTLY, 0.9)],
                           0.5, 0.25),
        "b": analyse_image("b", [obj((0, 0, 10, 10))], [det((0, 0, 10, 6), 0.9)], 0.5, 0.25),
    }
    summary = summarise(results, 0.25)
    assert summary["correct"] == 2 and summary["correct_but_loose"] == 1
    assert sum(summary["false_positives"].values()) == 1
    assert sum(summary["missed"].values()) == 1
    assert summary["recall_by_size"]["large"] == {"objects": 2, "found": 1, "recall": 0.5}
    assert summary["recall_by_size"]["small"]["recall"] == 1
    assert summary["recall_by_size"]["medium"]["recall"] is None
    assert summary["low_confidence_predictions"]["low"] == {"predictions": 1, "precision": 1}
    assert summary["low_confidence_predictions"]["rest"]["precision"] == 0.5
    assert [w["image_id"] for w in summary["worst_images"]] == ["a"]


def robustness_run(tmp_path, monkeypatch):
    monkeypatch.setitem(ADAPTERS, "light", NeedsLight)
    grey_dataset(tmp_path / "data", [[obj(A)], [obj(A), obj(B)]])
    raw = yaml.safe_load((ROOT / "configs" / "robustness.yaml").read_text(encoding="utf-8"))
    raw["model"]["adapter"] = "light"
    raw["dataset"]["path"] = "data"
    raw["experiment"]["output_dir"] = "runs"
    raw["robustness"] = {"brightness": {"levels": [0.9, 0.1]}}
    config = tmp_path / "r.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["robustness", "--config", str(config)]) == 0
    return next((tmp_path / "runs").iterdir())


def test_analyse_a_robustness_run(tmp_path, monkeypatch):
    run_dir = robustness_run(tmp_path, monkeypatch)
    summary = analyse_run(run_dir, examples=1)
    mild, dark = summary["degradation"]
    assert (mild["lost"], mild["gained"]) == (0, 0)
    assert (dark["lost"], dark["found_originally"]) == (2, 2)
    assert dark["lost_by_size"]["small"] == 2

    output = run_dir / "analysis"
    assert json.loads((output / "analysis.json").read_text(encoding="utf-8")) == summary
    with open(output / "failures.csv", encoding="utf-8") as file:
        assert [r["category"] for r in csv.DictReader(file)] == ["no_detection"]
    assert not (output / "degradation" / "brightness_0.9").exists()
    side_by_side = list((output / "degradation" / "brightness_0.1").glob("*.jpg"))
    assert len(side_by_side) == 1
    assert decode_image(side_by_side[0].read_bytes()).shape[1] > 200
    assert len(list((output / "examples" / "worst_images").glob("*.jpg"))) == 1
    assert len(list((output / "examples" / "missed_no_detection").glob("*.jpg"))) == 1

    with pytest.raises(ValueError, match="already exists"):
        analyse_run(run_dir)


def test_changed_ground_truth_is_refused(tmp_path, monkeypatch):
    run_dir = robustness_run(tmp_path, monkeypatch)
    make_dataset(tmp_path / "data", [[obj(B)], [obj(A), obj(B)]])
    assert main(["analyze", "--run", str(run_dir)]) == 1
    assert not (run_dir / "analysis").exists()
