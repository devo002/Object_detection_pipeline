import cv2
import numpy as np
import pytest

from perception_eval.cli import main
from perception_eval.data.annotations import AnnotationError, load_annotations
from perception_eval.data.loader import load_dataset
from perception_eval.data.validator import validate_dataset
from perception_eval.data.yolo_format import convert_yolo, load_class_names

CLASSES = {0: "person", 1: "car"}


def make_yolo(root, labels):
    """labels: file name stem -> label file text, or None for no label file."""
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    data = cv2.imencode(".png", np.zeros((100, 200, 3), np.uint8))[1].tobytes()
    for stem, text in labels.items():
        (root / "images" / f"{stem}.png").write_bytes(data)
        if text is not None:
            (root / "labels" / f"{stem}.txt").write_text(text, encoding="utf-8")
    return root


def convert(root):
    return convert_yolo(root, "images", "labels", CLASSES)


def test_converts_normalised_boxes_to_pixel_xyxy(tmp_path):
    root = make_yolo(tmp_path, {"a": "1 0.5 0.5 0.25 0.5\n\n0 0.5 0.5 1 1\n", "b": None})
    result = convert(root)
    assert result == load_annotations(root / "annotations.json")
    first, second = result.images
    assert first.image_path == "images/a.png"
    assert [(o.class_name, o.bbox) for o in first.objects] == [
        ("car", (75, 25, 125, 75)), ("person", (0, 0, 200, 100))]
    assert second.objects == ()
    assert validate_dataset(load_dataset(root)).ok


@pytest.mark.parametrize("line", [
    "0 0.5 0.5 0.2",
    "0 0.1 0.1 0.2 0.1 0.2 0.2",
    "5 0.5 0.5 0.2 0.2",
    "0.5 0.5 0.5 0.2 0.2",
    "0 a 0.5 0.2 0.2",
])
def test_bad_label_lines_are_rejected(tmp_path, line):
    root = make_yolo(tmp_path, {"a": line})
    with pytest.raises(AnnotationError):
        convert(root)
    assert not (root / "annotations.json").exists()


def test_existing_annotations_are_not_overwritten(tmp_path):
    root = make_yolo(tmp_path, {"a": None})
    (root / "annotations.json").write_text("mine", encoding="utf-8")
    with pytest.raises(AnnotationError, match="already exists"):
        convert(root)
    assert (root / "annotations.json").read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("text", ["names: [person, car]", "names: {0: person, 1: car}"])
def test_class_names_from_list_or_mapping(tmp_path, text):
    (tmp_path / "d.yaml").write_text(text, encoding="utf-8")
    assert load_class_names(tmp_path / "d.yaml") == CLASSES


def test_cli_convert(tmp_path):
    root = make_yolo(tmp_path / "data", {"a": "0 0.5 0.5 0.2 0.2"})
    names = tmp_path / "names.yaml"
    names.write_text("names: [person, car]", encoding="utf-8")
    args = ["convert-yolo", "--root", str(root), "--images", "images",
            "--labels", "labels", "--names", str(names)]
    assert main(args) == 0
    assert main(args) == 1  # already converted
