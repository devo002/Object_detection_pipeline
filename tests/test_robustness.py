import numpy as np
import pytest
import yaml

from perception_eval.cli import main
from perception_eval.config import ConfigError, load_config
from perception_eval.data.annotations import ObjectAnnotation
from perception_eval.data.loader import decode_image, load_dataset
from perception_eval.data.synthetic import generate_dataset
from perception_eval.robustness import TRANSFORMS, apply_transform
from perception_eval.robustness.dataset import Condition, conditions, transformed
from perception_eval.robustness.transforms import occlusion_mask

from test_inference import ROOT

CONFIG = ROOT / "configs" / "robustness.yaml"
SECTION = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["robustness"]


def scene():
    image = np.random.default_rng(0).integers(40, 200, (120, 160, 3), dtype=np.uint8)
    image[30:90, 40:120] = (30, 200, 60)
    return image, [ObjectAnnotation(0, "thing", (40, 30, 120, 90))]


def run(name, level, seed=1):
    image, objects = scene()
    before = image.copy()
    result = apply_transform(name, image, objects, level, np.random.default_rng(seed))
    assert (image == before).all(), "input was modified"
    assert result.shape == image.shape and result.dtype == np.uint8
    return result


def test_the_example_config_covers_every_transform():
    assert set(load_config(CONFIG).robustness) == set(TRANSFORMS)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_each_transform_changes_pixels_reproducibly(name):
    level = SECTION[name]["levels"][-1]
    assert (run(name, level) != scene()[0]).any()
    assert (run(name, level) == run(name, level)).all()


@pytest.mark.parametrize("name, mild_to_severe", [
    ("brightness", [0.8, 0.6, 0.4]), ("contrast", [0.7, 0.4]), ("gaussian_blur", [1, 3, 5]),
    ("motion_blur", [5, 11, 21]), ("noise", [0.01, 0.03, 0.05]), ("compression", [50, 25, 10]),
    ("downscale", [0.75, 0.5, 0.25]), ("occlusion", [0.1, 0.3, 0.5]),
])
def test_higher_severity_changes_the_image_more(name, mild_to_severe):
    original = scene()[0].astype(float)
    changes = [np.abs(run(name, level) - original).mean() for level in mild_to_severe]
    assert changes == sorted(changes) and changes[0] < changes[-1]


def test_brightness_values():
    original = scene()[0]
    assert run("brightness", 0.5).mean() == pytest.approx(original.mean() / 2, abs=1)
    assert run("brightness", 3).max() == 255  # clipped, not wrapped around


@pytest.mark.parametrize("level", [0.1, 0.3, 0.6])
@pytest.mark.parametrize("seed", range(5))
def test_occlusion_never_covers_more_than_the_level_of_any_box(level, seed):
    boxes = [(10, 10, 90, 90), (30, 30, 50, 50), (32.5, 31.2, 70.9, 66.1), (60, 5, 99, 40),
             (0, 0, 100, 100), (95, 95, 97, 97)]
    objects = [ObjectAnnotation(0, "thing", b) for b in boxes]
    mask = occlusion_mask((100, 100), objects, level, np.random.default_rng(seed))
    for x1, y1, x2, y2 in boxes:
        region = mask[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))]
        assert region.mean() <= level


def test_occlusion_covers_close_to_the_level_when_nothing_overlaps():
    objects = [ObjectAnnotation(0, "thing", (10, 10, 110, 110))]
    mask = occlusion_mask((120, 120), objects, 0.3, np.random.default_rng(0))
    assert 0.27 < mask[10:110, 10:110].mean() <= 0.3
    assert mask.sum() == mask[10:110, 10:110].sum()  # nothing outside the box


def test_transformed_dataset_keeps_ground_truth_and_files(tmp_path):
    generate_dataset(tmp_path, num_images=3)
    dataset = load_dataset(tmp_path)
    files = {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    noisy = transformed(dataset, Condition("noise", 0.05), seed=7)
    assert noisy.annotations == dataset.annotations
    records = list(dataset)
    first = noisy.load_image(records[0])
    assert (first != dataset.load_image(records[0])).any()
    noisy.load_image(records[1])  # loading others must not change the result
    assert (noisy.load_image(records[0]) == first).all()
    other_seed = transformed(dataset, Condition("noise", 0.05), seed=8)
    assert (other_seed.load_image(records[0]) != first).any()
    assert files == {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}


def test_conditions_are_listed_in_config_order():
    section = {"noise": {"levels": [0.01, 0.05]}, "compression": {"levels": [20]}}
    assert [c.name for c in conditions(section)] == ["noise_0.01", "noise_0.05", "compression_20"]


def write(tmp_path, robustness):
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["dataset"]["path"] = "data"
    raw["experiment"]["output_dir"] = "outputs/experiments"
    raw["robustness"] = robustness
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize("robustness", [
    {}, [], {"fog": {"levels": [1]}}, {"noise": [0.1]}, {"noise": {"levels": []}},
    {"noise": {"levels": [2]}}, {"noise": {"levels": [0.1, 0.1]}},
    {"occlusion": {"levels": [0.9]}}, {"compression": {"levels": [10.5]}},
    {"brightness": {"levels": ["dark"]}}, {"noise": {"levels": [0.1], "extra": 1}},
])
def test_bad_robustness_settings_are_rejected(tmp_path, robustness):
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, robustness))


def test_cli_preview(tmp_path):
    generate_dataset(tmp_path / "data", num_images=2)
    path = write(tmp_path, {"noise": {"levels": [0.05]}, "brightness": {"levels": [0.5, 0.3]}})
    assert main(["preview", "--config", str(path), "--images", "1"]) == 0
    sheet = tmp_path / "outputs" / "previews" / "coco128-robustness" / "preview_1.png"
    assert decode_image(sheet.read_bytes()).shape == (2 * (240 + 20), 3 * 320, 3)
    no_section = ROOT / "configs" / "default.yaml"
    assert main(["preview", "--config", str(no_section)]) == 1
