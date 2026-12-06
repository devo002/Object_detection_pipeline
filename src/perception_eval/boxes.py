"""Bounding box conversions.

Internal convention everywhere: [x_min, y_min, x_max, y_max] ("xyxy") in pixels.
Coordinates are pixel edges, so width = x_max - x_min and a box covering the whole
image is [0, 0, image_width, image_height]. Convert at the boundaries only.
"""
from collections.abc import Sequence

Box = tuple[float, float, float, float]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two xyxy boxes; 0 when they do not overlap."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union


def xywh_to_xyxy(box: Sequence[float]) -> Box:
    """[x_min, y_min, width, height] (COCO) -> xyxy."""
    x, y, w, h = box
    return (x, y, x + w, y + h)


def xyxy_to_xywh(box: Sequence[float]) -> Box:
    """xyxy -> [x_min, y_min, width, height] (COCO)."""
    x1, y1, x2, y2 = box
    return (x1, y1, x2 - x1, y2 - y1)


def normalized_cxcywh_to_xyxy(box: Sequence[float], width: int, height: int) -> Box:
    """[center_x, center_y, width, height] in 0-1 (YOLO labels) -> xyxy pixels."""
    cx, cy, w, h = box
    return ((cx - w / 2) * width, (cy - h / 2) * height,
            (cx + w / 2) * width, (cy + h / 2) * height)


def xyxy_to_normalized_cxcywh(box: Sequence[float], width: int, height: int) -> Box:
    """xyxy pixels -> [center_x, center_y, width, height] in 0-1."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
            (x2 - x1) / width, (y2 - y1) / height)
