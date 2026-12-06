import copy

import pytest

from perception_eval.data.annotations import (
    AnnotationError,
    load_annotations,
    parse_annotations,
    save_annotations,
)

VALID = {
    "classes": [{"id": 0, "name": "person"}],
    "images": [{
        "image_id": "frame_001",
        "image_path": "images/frame_001.jpg",
        "objects": [{"class_id": 0, "class_name": "person", "bbox": [100, 120, 250, 400]}],
        "sequence_id": "drive_01",
        "metadata": {"weather": "rain"},
    }],
}


def test_parse_blueprint_example():
    data = parse_annotations(VALID)
    assert data.classes == {0: "person"}
    assert data.images[0].objects[0].bbox == (100, 120, 250, 400)
    assert data.images[0].sequence_id == "drive_01"


def test_save_then_load_gives_the_same_data(tmp_path):
    data = parse_annotations(VALID)
    save_annotations(data, tmp_path / "annotations.json")
    assert load_annotations(tmp_path / "annotations.json") == data


@pytest.mark.parametrize("key, value", [
    ("bbox", [1, 2, 3]),
    ("bbox", [1, 2, 3, "4"]),
    ("class_id", "0"),
    ("class_id", True),
])
def test_bad_object_fields_are_rejected_with_location(key, value):
    raw = copy.deepcopy(VALID)
    raw["images"][0]["objects"][0][key] = value
    with pytest.raises(AnnotationError, match=r"images\[0\]\.objects\[0\]"):
        parse_annotations(raw)


def test_geometrically_invalid_box_is_kept_for_the_validator():
    raw = copy.deepcopy(VALID)
    raw["images"][0]["objects"][0]["bbox"] = [250, 400, 100, 120]
    assert parse_annotations(raw).images[0].objects[0].bbox == (250, 400, 100, 120)


def test_duplicate_class_id_is_rejected():
    raw = copy.deepcopy(VALID)
    raw["classes"].append({"id": 0, "name": "car"})
    with pytest.raises(AnnotationError, match="duplicate"):
        parse_annotations(raw)


@pytest.mark.parametrize("content", ["{not json", "[]"])
def test_unreadable_files_raise_annotation_error(tmp_path, content):
    path = tmp_path / "annotations.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(AnnotationError):
        load_annotations(path)


def test_missing_file_raises_annotation_error(tmp_path):
    with pytest.raises(AnnotationError, match="not found"):
        load_annotations(tmp_path / "nope.json")
