"""Convert YOLO-format labels (COCO128, val2017) to annotations.json.

A YOLO label file has one line per object: class_id center_x center_y width height,
with coordinates normalised to 0-1. An image without a label file has no objects.
"""
import logging
from pathlib import Path

import yaml

from perception_eval.boxes import normalized_cxcywh_to_xyxy
from perception_eval.data.annotations import (
    ANNOTATION_FILE,
    AnnotationError,
    DatasetAnnotations,
    ImageAnnotation,
    ObjectAnnotation,
    save_annotations,
)
from perception_eval.data.loader import ImageReadError, decode_image

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def load_class_names(path: str | Path) -> dict[int, str]:
    """Read 'names' (a list or an id -> name mapping) from a YOLO dataset YAML."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise AnnotationError(f"{path} is not valid YAML: {e}") from None
    names = raw.get("names") if isinstance(raw, dict) else None
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names or not all(
        type(i) is int and isinstance(n, str) for i, n in names.items()
    ):
        raise AnnotationError(f"{path}: 'names' must list the class names")
    return names


def _parse_labels(path: Path, classes: dict[int, str], width: int, height: int):
    objects = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        where = f"{path}:{number}"
        if len(parts) != 5:
            raise AnnotationError(f"{where}: expected 5 values (detection labels), got {len(parts)}")
        try:
            class_id = int(parts[0])
            values = [float(v) for v in parts[1:]]
        except ValueError:
            raise AnnotationError(f"{where}: not a number in '{line}'") from None
        if class_id not in classes:
            raise AnnotationError(f"{where}: class id {class_id} has no name")
        box = normalized_cxcywh_to_xyxy(values, width, height)
        # Rounding to 3 decimals removes float noise without moving any edge visibly.
        objects.append(ObjectAnnotation(class_id, classes[class_id], tuple(round(v, 3) for v in box)))
    return tuple(objects)


def convert_yolo(
    root: str | Path, images_dir: str, labels_dir: str, classes: dict[int, str]
) -> DatasetAnnotations:
    """Write root/annotations.json. images_dir and labels_dir are relative to root.

    Images are not copied or modified. An existing annotations.json is not overwritten.
    """
    root = Path(root)
    images_path, labels_path = root / images_dir, root / labels_dir
    for folder in (images_path, labels_path):
        if not folder.is_dir():
            raise AnnotationError(f"folder not found: {folder}")
    output = root / ANNOTATION_FILE
    if output.exists():
        raise AnnotationError(f"{output} already exists; delete it to convert again")

    files = sorted(f for f in images_path.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise AnnotationError(f"no images in {images_path}")
    if len({f.stem for f in files}) != len(files):
        raise AnnotationError("two images share a file name, so their labels are ambiguous")

    records = []
    for file in files:
        image = decode_image(file.read_bytes())
        if image is None:
            raise ImageReadError(f"cannot decode {file}")
        height, width = image.shape[:2]
        label = labels_path / f"{file.stem}.txt"
        objects = _parse_labels(label, classes, width, height) if label.is_file() else ()
        records.append(ImageAnnotation(file.stem, file.relative_to(root).as_posix(), objects))

    orphans = {f.stem for f in labels_path.glob("*.txt")} - {f.stem for f in files}
    if orphans:
        log.warning("%d label files have no image, for example %s.txt", len(orphans), min(orphans))

    annotations = DatasetAnnotations(dict(classes), tuple(records))
    save_annotations(annotations, output)
    return annotations
