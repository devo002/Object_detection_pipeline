from pathlib import Path

import pytest
import yaml

from perception_eval.cli import main
from perception_eval.config import load_config
from perception_eval.data.loader import decode_image, load_dataset
from perception_eval.data.synthetic import CLASSES, generate_dataset
from perception_eval.inference import class_mismatches, run_inference
from perception_eval.models import (
    ADAPTERS, Detection, DetectorAdapter, ModelError, build_adapter)

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT.parent / "yolo-detect" / "yolo26n.pt"
PHOTO = ROOT.parent / "yolo-detect" / "samples" / "000000039769.jpg"  # two cats


class FakeAdapter(DetectorAdapter):
    def load(self, model_path):
        self.version, self.classes = "fake-1", dict(CLASSES)
        self.calls, self.fail_on = 0, set()

    def predict(self, image):
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("boom")
        return [Detection(0, "rectangle", 0.9, (1.0, 2.0, 3.0, 4.0))]


def fake_run(tmp_path, fail_on=(), broken_image=None):
    generate_dataset(tmp_path, num_images=3)
    dataset = load_dataset(tmp_path)
    if broken_image is not None:
        dataset.image_path(dataset.annotations.images[broken_image]).write_bytes(b"bad")
    adapter = FakeAdapter("fake")
    adapter.load("unused")
    adapter.fail_on = set(fail_on)
    return adapter, run_inference(adapter, dataset)


def test_every_image_gets_a_prediction_after_one_warmup(tmp_path):
    adapter, run = fake_run(tmp_path)
    assert adapter.calls == 4
    assert [p.image_id for p in run.predictions] == [f"synthetic_000{i}" for i in range(3)]
    assert all(p.error is None and p.inference_ms >= 0 and len(p.detections) == 1
               for p in run.predictions)
    assert run.model["version"] == "fake-1" and not run.class_mismatches


def test_a_detector_error_is_recorded_and_the_run_continues(tmp_path):
    _, run = fake_run(tmp_path, fail_on={3})  # call 1 is the warm-up
    assert [p.error for p in run.predictions] == [None, "RuntimeError: boom", None]
    assert run.predictions[1].inference_ms is None
    assert len(run.failures) == 1 and run.mean_inference_ms is not None


def test_an_unreadable_image_is_recorded(tmp_path):
    adapter, run = fake_run(tmp_path, broken_image=0)
    assert "ImageReadError" in run.predictions[0].error
    assert run.predictions[1].error is None and adapter.calls == 3


def test_all_failing_gives_no_mean_time(tmp_path):
    _, run = fake_run(tmp_path, fail_on=range(1, 10))
    assert len(run.failures) == 3 and run.mean_inference_ms is None


def test_class_mismatches():
    model = {0: "person", 1: "bicycle"}
    assert class_mismatches(model, {1: "bicycle"}) == []
    assert len(class_mismatches(model, {0: "rectangle", 5: "bus"})) == 2


def model_config(tmp_path, **changes):
    raw = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    raw["model"].update(weights=str(WEIGHTS), **changes)
    raw["dataset"]["path"] = str(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize("changes", [
    {"adapter": "nope"},
    {"weights": "missing.pt"},
])
def test_unusable_model_settings_raise_and_the_cli_fails_cleanly(tmp_path, changes):
    generate_dataset(tmp_path, num_images=1)
    path = model_config(tmp_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["model"].update(changes)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ModelError):
        build_adapter(load_config(path).model)
    assert main(["predict", "--config", str(path)]) == 1


def test_cli_predict_with_a_registered_adapter(tmp_path, monkeypatch):
    monkeypatch.setitem(ADAPTERS, "fake", FakeAdapter)
    generate_dataset(tmp_path, num_images=2)
    assert main(["predict", "--config", str(model_config(tmp_path, adapter="fake"))]) == 0


real_model = pytest.mark.skipif(
    not (WEIGHTS.is_file() and PHOTO.is_file()), reason="local weights or sample photo missing")


@real_model
def test_real_detector_output_is_in_image_pixel_coordinates(tmp_path):
    pytest.importorskip("ultralytics")
    adapter = build_adapter(load_config(model_config(tmp_path)).model)
    image = decode_image(PHOTO.read_bytes())
    detections = adapter.predict(image)
    height, width = image.shape[:2]
    assert "cat" in {d.class_name for d in detections}
    for d in detections:
        x1, y1, x2, y2 = d.bbox
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        assert adapter.classes[d.class_id] == d.class_name
        assert adapter.confidence <= d.confidence <= 1
    assert "sha256:" in adapter.version

    adapter.confidence = 0.99
    assert len(adapter.predict(image)) < len(detections)
