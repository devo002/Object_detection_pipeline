import pytest

from perception_eval.boxes import (
    normalized_cxcywh_to_xyxy,
    xywh_to_xyxy,
    xyxy_to_normalized_cxcywh,
    xyxy_to_xywh,
)


def test_coco_xywh_conversion():
    assert xywh_to_xyxy([10, 20, 30, 40]) == (10, 20, 40, 60)
    assert xyxy_to_xywh([10, 20, 40, 60]) == (10, 20, 30, 40)


def test_yolo_normalized_conversion_uses_width_and_height_correctly():
    # non-square image, so swapping width and height would fail
    assert normalized_cxcywh_to_xyxy([0.5, 0.5, 0.5, 0.5], 200, 100) == (50, 25, 150, 75)


def test_normalized_round_trip():
    box = (13, 7, 101, 55)
    normalized = xyxy_to_normalized_cxcywh(box, 320, 240)
    assert normalized_cxcywh_to_xyxy(normalized, 320, 240) == pytest.approx(box)
