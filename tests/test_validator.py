import json

import cv2
import numpy as np
import pytest

from perception_eval.cli import main
from perception_eval.data.loader import load_dataset
from perception_eval.data.synthetic import generate_dataset
from perception_eval.data.validator import validate_dataset


def encode(width=100, height=80, value=0, suffix=".png"):
    ok, data = cv2.imencode(suffix, np.full((height, width, 3), value, np.uint8))
    assert ok
    return data.tobytes()


def obj(bbox=(10, 10, 50, 50), class_id=0, class_name="person"):
    return {"class_id": class_id, "class_name": class_name, "bbox": list(bbox)}


def image(image_id="a", path="a.png", objects=None):
    return {"image_id": image_id, "image_path": path,
            "objects": [obj()] if objects is None else objects}


def validate(root, images, files=None, classes=({"id": 0, "name": "person"},)):
    for name, data in ({"a.png": encode()} if files is None else files).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    raw = {"classes": list(classes), "images": images}
    (root / "annotations.json").write_text(json.dumps(raw), encoding="utf-8")
    return validate_dataset(load_dataset(root))


def codes(report):
    return {(i.severity, i.code) for i in report.issues}


def test_clean_dataset_has_no_issues(tmp_path):
    report = validate(tmp_path, [image()])
    assert report.ok and not report.issues


@pytest.mark.parametrize("bbox, code", [
    ((50, 10, 10, 50), "invalid_box"),
    ((10, 10, 10, 50), "invalid_box"),
    ((10, 10, float("nan"), 50), "invalid_box"),
    ((-1, 10, 50, 50), "box_out_of_bounds"),
    ((10, 10, 101, 50), "box_out_of_bounds"),
    ((10, 10, 50, 81), "box_out_of_bounds"),
])
def test_bad_boxes_are_errors(tmp_path, bbox, code):
    assert codes(validate(tmp_path, [image(objects=[obj(bbox)])])) == {("error", code)}


@pytest.mark.parametrize("bbox", [(0, 0, 100, 80), (-0.001, 0, 100.001, 80)])
def test_box_on_the_image_edge_is_allowed(tmp_path, bbox):
    assert not validate(tmp_path, [image(objects=[obj(bbox)])]).issues


def test_class_problems(tmp_path):
    objects = [obj(), obj(class_id=7), obj((1, 1, 5, 5), class_name="car")]
    report = validate(tmp_path, [image(objects=objects)],
                      classes=[{"id": 0, "name": "person"}, {"id": 1, "name": "dog"}])
    assert codes(report) == {("error", "unknown_class"), ("error", "class_name_mismatch"),
                             ("warning", "class_without_objects")}
    assert report.summary["class_distribution"] == {"person": 2, "dog": 0, "undeclared id 7": 1}


def test_duplicate_object_and_no_objects_are_warnings(tmp_path):
    report = validate(
        tmp_path,
        [image(objects=[obj(), obj()]), image("b", "b.png", objects=[])],
        files={"a.png": encode(), "b.png": encode(value=9)},
    )
    assert report.ok
    assert codes(report) == {("warning", "duplicate_object"), ("warning", "no_objects")}
    assert report.summary["images_without_objects"] == 1


@pytest.mark.parametrize("files, code", [
    ({}, "missing_image"),
    ({"a.png": b""}, "corrupted_image"),
    ({"a.png": b"garbage"}, "corrupted_image"),
])
def test_missing_and_corrupted_files(tmp_path, files, code):
    report = validate(tmp_path, [image()], files=files)
    assert codes(report) == {("error", code)}
    assert report.summary["readable_images"] == 0


@pytest.mark.parametrize("suffix", [".jpg", ".png"])
@pytest.mark.parametrize("keep", [0.5, 0.99])
def test_truncated_file_is_corrupted(tmp_path, suffix, keep):
    noise = np.random.default_rng(0).integers(0, 256, (80, 100, 3), dtype=np.uint8)
    data = cv2.imencode(suffix, noise)[1].tobytes()
    name = f"a{suffix}"
    report = validate(tmp_path, [image(path=name)], files={name: data[: int(len(data) * keep)]})
    assert codes(report) == {("error", "corrupted_image")}


def test_duplicates_across_images(tmp_path):
    report = validate(
        tmp_path,
        [image(), image("a", "copy.png"), image("c", "a.png")],
        files={"a.png": encode(), "copy.png": encode()},
    )
    assert codes(report) == {("error", "duplicate_image_id"), ("error", "duplicate_image_path"),
                             ("warning", "duplicate_image_content")}


def test_unlisted_image_file(tmp_path):
    report = validate(tmp_path, [image()],
                      files={"a.png": encode(), "sub/extra.PNG": encode(value=1)})
    assert codes(report) == {("warning", "unlisted_image")}
    assert "sub/extra.PNG" in report.issues[0].message


@pytest.mark.parametrize("width, height", [(500, 100), (100, 20)])
def test_unusual_dimensions(tmp_path, width, height):
    report = validate(tmp_path, [image(objects=[obj((0, 0, 10, 10))])],
                      files={"a.png": encode(width, height)})
    assert codes(report) == {("warning", "unusual_dimensions")}


def test_path_outside_the_dataset_is_an_error(tmp_path):
    (tmp_path / "outside.png").write_bytes(encode())
    root = tmp_path / "dataset"
    root.mkdir()
    report = validate(root, [image(path="../outside.png")], files={})
    assert codes(report) == {("error", "path_outside_dataset")}


def test_empty_dataset_is_an_error(tmp_path):
    assert ("error", "empty_dataset") in codes(validate(tmp_path, [], files={}))


def test_synthetic_dataset_is_clean(tmp_path):
    data = generate_dataset(tmp_path, num_images=10)
    report = validate_dataset(load_dataset(tmp_path))
    assert report.ok
    assert report.summary["images"] == report.summary["readable_images"] == 10
    assert report.summary["objects"] == sum(len(i.objects) for i in data.images)
    assert report.summary["image_sizes"] == {"320x240": 10}


def test_cli_validate_exit_codes_and_saved_report(tmp_path):
    root, output = tmp_path / "data", tmp_path / "out" / "report.json"
    generate_dataset(root, num_images=2)
    assert main(["validate", "--dataset", str(root), "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["ok"] is True

    next((root / "images").iterdir()).unlink()
    assert main(["validate", "--dataset", str(root), "--output", str(output)]) == 1
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert [i["code"] for i in saved["issues"] if i["severity"] == "error"] == ["missing_image"]


def test_cli_validate_missing_folder_fails_cleanly(tmp_path):
    assert main(["validate", "--dataset", str(tmp_path / "nowhere")]) == 1
