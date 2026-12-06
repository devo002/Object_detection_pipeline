import numpy as np
import pytest
import yaml

from perception_eval.cli import main
from perception_eval.data.loader import decode_image
from perception_eval.evaluation import EvaluationError, match_image
from perception_eval.inference import save_predictions
from perception_eval.visualization import draw_overlay, save_overlays
from perception_eval.visualization.overlays import (
    BANNER_HEIGHT, CORRECT, FALSE_POSITIVE, MISSED, TRUTH)

from test_evaluation import A, B, FAR, det, make_dataset, make_run, obj
from test_inference import ROOT


def test_each_outcome_gets_its_colour_and_the_input_is_untouched():
    image = np.full((200, 300, 3), 90, np.uint8)
    matched, missed, wrong = (20, 40, 80, 100), (110, 40, 170, 100), (200, 40, 260, 100)
    shifted = (24, 44, 84, 104)
    detections, objects = [det(shifted), det(wrong)], [obj(matched), obj(missed)]
    drawn = draw_overlay(image, detections, objects, match_image(detections, objects, 0.5))
    assert drawn.shape == (200 + BANNER_HEIGHT, 300, 3)
    assert (image == 90).all()
    left_edge = lambda box: tuple(drawn[BANNER_HEIGHT + 70, box[0]])
    assert left_edge(shifted) == CORRECT
    assert left_edge(matched) == TRUTH
    assert left_edge(missed) == MISSED
    assert left_edge(wrong) == FALSE_POSITIVE


def test_most_errors_first_with_limit_and_threshold(tmp_path):
    dataset = make_dataset(tmp_path / "data", [[obj(A)], [obj(A), obj(B)]])
    run = make_run(dataset, [[det(A), det(FAR, 0.1)], [det(FAR)]])
    overlays = save_overlays(dataset, run, tmp_path / "out", 0.5, 0.25)
    assert [(o.correct, o.false_positives, o.missed) for o in overlays] == [(0, 1, 2), (1, 0, 0)]
    assert all(decode_image(o.path.read_bytes()) is not None for o in overlays)

    limited = save_overlays(dataset, run, tmp_path / "one", 0.5, 0.25, limit=1)
    assert [f.name for f in (tmp_path / "one").iterdir()] == [limited[0].path.name]
    assert limited[0].image_id == overlays[0].image_id
    with pytest.raises(ValueError):
        save_overlays(dataset, run, tmp_path / "none", 0.5, 0.25, limit=0)


def test_predictions_for_other_images_are_refused(tmp_path):
    dataset = make_dataset(tmp_path / "data", [[obj(A)], [obj(B)]])
    run = make_run(make_dataset(tmp_path / "other", [[obj(A)]]), [[det(A)]])
    with pytest.raises(EvaluationError):
        save_overlays(dataset, run, tmp_path / "out", 0.5, 0.25)
    assert not (tmp_path / "out").exists()


def test_cli_visualize_a_run_folder(tmp_path):
    dataset = make_dataset(tmp_path / "data", [[obj(A)]])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    raw = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    raw["dataset"]["path"] = str(tmp_path / "data")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    save_predictions(make_run(dataset, [[det(A)]]), run_dir / "predictions.json")
    assert main(["visualize", "--run", str(run_dir)]) == 0
    assert len(list((run_dir / "overlays").glob("*.jpg"))) == 1
    assert main(["visualize", "--run", str(tmp_path / "nowhere")]) == 1
