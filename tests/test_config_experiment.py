from datetime import datetime
from pathlib import Path

import pytest
import yaml

from perception_eval.config import ConfigError, load_config
from perception_eval.experiment import create_run_dir

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def write_config(tmp_path, change=None):
    raw = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    if change:
        change(raw)
    path = tmp_path / "configs" / "test.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_default_config_loads():
    config = load_config(DEFAULT)
    assert config.experiment.seed == 42
    assert Path(config.dataset.path) == DEFAULT.parents[1] / "data" / "sample"


def test_paths_are_relative_to_the_config_file(tmp_path):
    config = load_config(write_config(tmp_path))
    assert Path(config.dataset.path) == (tmp_path / "data" / "sample").resolve()


@pytest.mark.parametrize("change", [
    lambda c: c["model"].update(confidence=1.5),
    lambda c: c["model"].update(confidance=0.3),
    lambda c: c["experiment"].update(seed="42"),
    lambda c: c["evaluation"].update(iou_threshold=0),
    lambda c: c.pop("dataset"),
    lambda c: c.update(extra={}),
])
def test_bad_config_is_rejected(tmp_path, change):
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, change))


def test_each_run_gets_its_own_folder_with_the_config(tmp_path):
    config = load_config(write_config(tmp_path))
    now = datetime(2026, 1, 1, 12, 0, 0)
    first, second = create_run_dir(config, now), create_run_dir(config, now)
    assert first != second
    assert yaml.safe_load((first / "config.yaml").read_text(encoding="utf-8")) == config.to_dict()
