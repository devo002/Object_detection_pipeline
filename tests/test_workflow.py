import hashlib
import logging

import pytest

from perception_eval.cli import main
from perception_eval.data.loader import decode_image
from perception_eval.evaluation import EvaluationError
from perception_eval.models import ADAPTERS, DetectorAdapter
from perception_eval.workflow import (
    Settings, _remove, dataset_label, parse_condition, prepare_dataset, run_compare,
    run_detect, run_stress)

import cv2
import numpy as np

from test_evaluation import A, B, CLASSES, det, obj
from test_robustness_evaluation import grey_dataset


class Brightness(DetectorAdapter):
    """Finds both objects unless the image is very dark. Version = hash of the weights file."""

    calls = 0

    def load(self, model_path):
        self.classes = dict(CLASSES)
        self.version = f"{self.name} {hashlib.sha256(open(model_path, 'rb').read()).hexdigest()[:8]}"

    def predict(self, image):
        type(self).calls += 1
        return [det(A), det(B)] if image.mean() > 5 else []


class OnlyFirst(Brightness):
    def predict(self, image):
        return super().predict(image)[:1]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setitem(ADAPTERS, "ultralytics", Brightness)
    Brightness.calls = 0
    grey_dataset(tmp_path / "data", [[obj(A), obj(B)], [obj(A), obj(B)], [obj(A)]])
    (tmp_path / "good.pt").write_bytes(b"weights 1")
    (tmp_path / "weaker.pt").write_bytes(b"weights 2")
    return tmp_path, Settings(output=str(tmp_path / "out"))


def test_parse_condition():
    assert parse_condition(blur=None, jpeg=None) is None
    condition = parse_condition(blur=5, jpeg=None)
    assert (condition.transform, condition.level, condition.name) == ("gaussian_blur", 5, "gaussian_blur_5")
    assert parse_condition(occlusion=0.3).transform == "occlusion"
    with pytest.raises(ValueError, match="one degradation at a time"):
        parse_condition(blur=3, noise=0.1)
    with pytest.raises(ValueError, match="--jpeg"):
        parse_condition(jpeg=500)
    with pytest.raises(ValueError, match="--occlusion"):
        parse_condition(occlusion=0.9)


def test_detect_saves_scores_and_pictures_worst_first(env):
    tmp, settings = env
    result, overlays = run_detect(tmp / "data", tmp / "good.pt", settings)
    assert result.folder == tmp / "out" / "data" / "good" / "conditions" / "original"
    assert result.metrics["overall"]["recall"] == 1 and result.metrics["overall"]["precision"] < 1
    names = sorted(p.name for p in overlays.iterdir())
    assert len(names) == 3 and names[0].startswith("001_")
    assert (result.folder / "metrics.json").is_file() and (result.folder / "run.json").is_file()
    assert (tmp / "out" / "data" / "good" / "config.yaml").is_file()


def test_stress_shows_the_drop_and_pictures_of_the_degraded_images(env):
    tmp, settings = env
    out = run_stress(tmp / "data", tmp / "good.pt", parse_condition(brightness=0.1), settings)
    assert out["original"].metrics["overall"]["recall"] == 1
    assert out["degraded"].metrics["overall"]["recall"] == 0
    assert out["changes"]["lost"] == 5 and out["changes"]["gained"] == 0
    assert out["changes"]["lost_by_size"]["small"] == 5
    assert "recall" in out["table"] and "100.0" in out["table"]
    degraded_picture = next(out["overlays"].iterdir())
    assert decode_image(degraded_picture.read_bytes()).mean() < 20  # drawn on the dark image
    side_by_side = list(out["side_by_side"].iterdir())
    assert len(side_by_side) == 3 and decode_image(side_by_side[0].read_bytes()).shape[1] > 200


def test_the_original_is_not_run_again_for_the_next_condition(env, caplog):
    tmp, settings = env
    run_stress(tmp / "data", tmp / "good.pt", parse_condition(brightness=0.1), settings)
    first = Brightness.calls  # warm-up + 3 images, twice
    assert first == 8
    with caplog.at_level(logging.INFO):
        out = run_stress(tmp / "data", tmp / "good.pt", parse_condition(brightness=0.2), settings)
    assert Brightness.calls == first + 4  # only the new condition
    assert out["original"].reused and not out["degraded"].reused
    assert "reusing saved results" in caplog.text
    again = run_stress(tmp / "data", tmp / "good.pt", parse_condition(brightness=0.2), settings)
    assert again["degraded"].reused and Brightness.calls == first + 4


def test_changed_settings_need_force(env):
    tmp, settings = env
    run_detect(tmp / "data", tmp / "good.pt", settings)
    with pytest.raises(ValueError, match="--force"):
        run_detect(tmp / "data", tmp / "good.pt", Settings(output=settings.output, confidence=0.5))
    (tmp / "good.pt").write_bytes(b"different weights")  # same name, other content
    with pytest.raises(ValueError, match="--force"):
        run_detect(tmp / "data", tmp / "good.pt", settings)
    forced = Settings(output=settings.output, force=True)
    result, _ = run_detect(tmp / "data", tmp / "good.pt", forced)
    assert not result.reused


def test_an_unfinished_folder_is_replaced(env):
    tmp, settings = env
    result, _ = run_detect(tmp / "data", tmp / "good.pt", settings)
    (result.folder / "run.json").unlink()  # as if the run had stopped early
    again, _ = run_detect(tmp / "data", tmp / "good.pt", settings)
    assert not again.reused and (again.folder / "run.json").is_file()


def test_max_images_uses_its_own_folder(env):
    tmp, settings = env
    small = Settings(output=settings.output, max_images=2)
    result, _ = run_detect(tmp / "data", tmp / "good.pt", small)
    assert result.metrics["counts"]["images_evaluated"] == 2
    assert dataset_label(tmp / "data", small) == "data-first2"
    assert "data-first2" in str(result.folder)


def test_a_dataset_the_model_does_not_know_is_refused(env):
    tmp, settings = env
    grey_dataset(tmp / "other", [[obj(A)]])
    import json
    path = tmp / "other" / "annotations.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["classes"][0]["name"] = "cat"
    raw["images"][0]["objects"][0]["class_name"] = "cat"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(EvaluationError, match="do not match the model"):
        run_detect(tmp / "other", tmp / "good.pt", settings)
    assert not (tmp / "out" / "other").exists()


def make_yolo(root, splits=("train",), names=True):
    data = cv2.imencode(".png", np.full((100, 100, 3), 40, np.uint8))[1].tobytes()
    for split in splits:
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        (root / "images" / split / "a.png").write_bytes(data)
        (root / "labels" / split / "a.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    if names:
        (root / "data.yaml").write_text("names: [rectangle, circle, triangle]\n", encoding="utf-8")


def test_yolo_folders_are_converted_on_first_use(tmp_path):
    make_yolo(tmp_path / "yolo")
    dataset = prepare_dataset(tmp_path / "yolo", dict(CLASSES), Settings())
    assert [o.class_name for o in next(iter(dataset)).objects] == ["rectangle"]
    assert (tmp_path / "yolo" / "annotations.json").is_file()


def test_yolo_needs_a_split_choice_and_class_names(tmp_path):
    make_yolo(tmp_path / "two", splits=("train", "val"))
    with pytest.raises(ValueError, match="--split"):
        prepare_dataset(tmp_path / "two", dict(CLASSES), Settings())
    assert len(prepare_dataset(tmp_path / "two", dict(CLASSES), Settings(split="val"))) == 1

    make_yolo(tmp_path / "unnamed", names=False)
    with pytest.raises(ValueError, match="--names"):
        prepare_dataset(tmp_path / "unnamed", dict(CLASSES), Settings())
    assert len(prepare_dataset(tmp_path / "unnamed", dict(CLASSES), Settings(names="model"))) == 1

    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="not recognised"):
        prepare_dataset(tmp_path / "empty", dict(CLASSES), Settings())


def test_compare_two_models_on_the_original_and_on_one_condition(env, monkeypatch):
    tmp, settings = env
    models = {"good.pt": Brightness, "weaker.pt": OnlyFirst}
    monkeypatch.setitem(ADAPTERS, "ultralytics",
                        lambda **kw: models[kw["name"] + ".pt"](**kw))
    condition = parse_condition(brightness=0.1)
    summary, output = run_compare(tmp / "data", tmp / "good.pt", tmp / "weaker.pt", condition,
                                  settings, examples=1, resamples=50, ap_resamples=0)
    assert output == tmp / "out" / "data" / "comparisons" / "good_vs_weaker__brightness_0.1"
    original, dark = summary["conditions"]
    assert original["recall"]["a"] == 1 and original["recall"]["b"] == pytest.approx(3 / 5)
    assert original["objects"]["newly_missed"] == 2
    assert dark["recall"]["a"] == dark["recall"]["b"] == 0
    assert (output / "examples" / "original" / "newly_missed").is_dir()
    assert (output / "comparison.json").is_file()

    with pytest.raises(ValueError, match="already exists"):
        run_compare(tmp / "data", tmp / "good.pt", tmp / "weaker.pt", condition, settings, 1, 0, 0)

    (tmp / "other").mkdir()
    (tmp / "other" / "good.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="same file name"):
        run_compare(tmp / "data", tmp / "good.pt", tmp / "other" / "good.pt", None, settings, 1, 0, 0)


def test_only_tool_made_folders_can_be_deleted(env):
    tmp, settings = env
    victim = tmp / "precious" / "stuff"
    victim.mkdir(parents=True)
    with pytest.raises(ValueError, match="refusing"):
        _remove(victim, settings, "precious")  # outside the output folder
    inside = tmp / "out" / "x" / "notes"
    inside.mkdir(parents=True)
    with pytest.raises(ValueError, match="refusing"):
        _remove(inside, settings, "conditions")  # wrong kind of folder
    assert victim.exists() and inside.exists()


def test_cli(env, capsys):
    tmp, settings = env
    base = ["--data", str(tmp / "data"), "--model", str(tmp / "good.pt"), "--output", settings.output]
    assert main(["detect", *base]) == 0
    assert main(["stress", *base, "--brightness", "0.1"]) == 0
    assert main(["stress", *base]) == 1  # no degradation chosen
    assert main(["stress", *base, "--blur", "3", "--noise", "0.1"]) == 1  # two at once
    assert main(["stress", *base, "--jpeg", "1000"]) == 1
    assert main(["compare", "--data", str(tmp / "data"), "--model", str(tmp / "good.pt")]) == 1
    assert main(["compare", "--experiment", "only-one"]) == 1
