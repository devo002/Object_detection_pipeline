"""The annotation format: one annotations.json per dataset.

{
  "classes": [{"id": 0, "name": "person"}],
  "images": [{
    "image_id": "frame_001",
    "image_path": "images/frame_001.jpg",      # relative to the dataset folder
    "objects": [{"class_id": 0, "class_name": "person", "bbox": [100, 120, 250, 400]}],
    "sequence_id": "drive_01",                 # optional, for video
    "metadata": {"weather": "rain"}            # optional
  }]
}

Parsing checks structure and types only. Whether a box is sensible (inside the
image, positive area) is the validator's job, so that it can report every problem
instead of stopping at the first.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from perception_eval.boxes import Box

ANNOTATION_FILE = "annotations.json"


class AnnotationError(ValueError):
    """The annotation file does not follow the format."""


@dataclass(frozen=True)
class ObjectAnnotation:
    class_id: int
    class_name: str
    bbox: Box  # xyxy pixels


@dataclass(frozen=True)
class ImageAnnotation:
    image_id: str
    image_path: str
    objects: tuple[ObjectAnnotation, ...]
    sequence_id: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetAnnotations:
    classes: dict[int, str]
    images: tuple[ImageAnnotation, ...]


def _require(record, key: str, kind: type, where: str):
    if not isinstance(record, dict):
        raise AnnotationError(f"{where}: expected an object, got {type(record).__name__}")
    if key not in record:
        raise AnnotationError(f"{where}: missing '{key}'")
    value = record[key]
    # bool is a subclass of int, but 'true' is not a class id
    if not isinstance(value, kind) or isinstance(value, bool):
        raise AnnotationError(f"{where}: '{key}' must be {kind.__name__}, got {value!r}")
    return value


def _parse_object(record, where: str) -> ObjectAnnotation:
    bbox = _require(record, "bbox", list, where)
    if len(bbox) != 4 or not all(type(v) in (int, float) for v in bbox):
        raise AnnotationError(f"{where}: 'bbox' must be 4 numbers, got {bbox!r}")
    return ObjectAnnotation(
        class_id=_require(record, "class_id", int, where),
        class_name=_require(record, "class_name", str, where),
        bbox=tuple(bbox),
    )


def _parse_image(record, where: str) -> ImageAnnotation:
    objects = _require(record, "objects", list, where)
    sequence_id = record.get("sequence_id")
    if sequence_id is not None:
        _require(record, "sequence_id", str, where)
    return ImageAnnotation(
        image_id=_require(record, "image_id", str, where),
        image_path=_require(record, "image_path", str, where),
        objects=tuple(_parse_object(o, f"{where}.objects[{i}]") for i, o in enumerate(objects)),
        sequence_id=sequence_id,
        metadata=_require(record, "metadata", dict, where) if "metadata" in record else {},
    )


def parse_annotations(raw) -> DatasetAnnotations:
    classes = {}
    for i, item in enumerate(_require(raw, "classes", list, "root")):
        class_id = _require(item, "id", int, f"classes[{i}]")
        if class_id in classes:
            raise AnnotationError(f"classes[{i}]: duplicate class id {class_id}")
        classes[class_id] = _require(item, "name", str, f"classes[{i}]")
    images = _require(raw, "images", list, "root")
    return DatasetAnnotations(
        classes=classes,
        images=tuple(_parse_image(r, f"images[{i}]") for i, r in enumerate(images)),
    )


def load_annotations(path: str | Path) -> DatasetAnnotations:
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise AnnotationError(f"annotation file not found: {path}") from None
    except json.JSONDecodeError as e:
        raise AnnotationError(f"{path} is not valid JSON: {e}") from None
    return parse_annotations(raw)


def save_annotations(annotations: DatasetAnnotations, path: str | Path) -> None:
    images = []
    for image in annotations.images:
        record = {
            "image_id": image.image_id,
            "image_path": image.image_path,
            "objects": [
                {"class_id": o.class_id, "class_name": o.class_name, "bbox": list(o.bbox)}
                for o in image.objects
            ],
        }
        if image.sequence_id is not None:
            record["sequence_id"] = image.sequence_id
        if image.metadata:
            record["metadata"] = image.metadata
        images.append(record)
    raw = {
        "classes": [{"id": i, "name": n} for i, n in sorted(annotations.classes.items())],
        "images": images,
    }
    Path(path).write_text(json.dumps(raw, indent=2), encoding="utf-8")
