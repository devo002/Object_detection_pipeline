import cv2
import numpy as np

from perception_eval.cli import main
from perception_eval.data.annotations import load_annotations
from perception_eval.data.synthetic import generate_dataset


def read_image(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def test_boxes_match_the_drawn_pixels_exactly(tmp_path):
    data = generate_dataset(tmp_path, num_images=15, seed=1)
    for record in data.images:
        image = read_image(tmp_path / record.image_path)
        # background is a flat grey; anything different belongs to a shape
        foreground = (image != image_background(image)).any(axis=2)
        inside_any_box = np.zeros_like(foreground)
        assert record.objects
        for obj in record.objects:
            x1, y1, x2, y2 = obj.bbox
            crop = foreground[y1:y2, x1:x2]
            # tight: the shape touches all four sides of its box
            assert crop[0].any() and crop[-1].any() and crop[:, 0].any() and crop[:, -1].any()
            inside_any_box[y1:y2, x1:x2] = True
        # complete: no shape pixels outside the boxes
        assert not (foreground & ~inside_any_box).any()


def image_background(image):
    colours, counts = np.unique(image.reshape(-1, 3), axis=0, return_counts=True)
    return colours[counts.argmax()]


def test_same_seed_gives_same_dataset(tmp_path):
    first = generate_dataset(tmp_path / "a", num_images=3, seed=7)
    second = generate_dataset(tmp_path / "b", num_images=3, seed=7)
    assert first == second
    for record in first.images:
        assert (tmp_path / "a" / record.image_path).read_bytes() == (tmp_path / "b" / record.image_path).read_bytes()


def test_different_seed_gives_different_dataset(tmp_path):
    assert generate_dataset(tmp_path / "a", num_images=3, seed=1) != generate_dataset(tmp_path / "b", num_images=3, seed=2)


def test_cli_synth_writes_a_loadable_dataset(tmp_path):
    assert main(["synth", "--output", str(tmp_path), "--num-images", "2"]) == 0
    assert len(load_annotations(tmp_path / "annotations.json").images) == 2


def test_cli_reports_bad_arguments_without_traceback(tmp_path):
    assert main(["synth", "--output", str(tmp_path), "--num-images", "0"]) == 1
