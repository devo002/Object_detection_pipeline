"""Check a loaded dataset and summarise it.

Every problem is collected; validation never stops at the first one. An "error"
means evaluating on this data would give wrong or incomplete results. A "warning"
is worth a look but can be legitimate (for example an image with no objects).
"""
import hashlib
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from perception_eval.data.annotations import ImageAnnotation
from perception_eval.data.loader import Dataset, decode_image

ERROR = "error"
WARNING = "warning"

IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
MIN_SIDE = 32  # pixels; smaller images are reported as unusual
MAX_ASPECT_RATIO = 4.0
BOUNDS_TOLERANCE = 0.01  # pixels; absorbs rounding from box format conversions


@dataclass(frozen=True)
class Issue:
    severity: str
    code: str
    message: str
    image_id: str | None = None


@dataclass(frozen=True)
class ValidationReport:
    issues: tuple[Issue, ...]
    summary: dict

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == WARNING]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"ok": self.ok, "summary": self.summary, "issues": [asdict(i) for i in self.issues]}


def validate_dataset(dataset: Dataset) -> ValidationReport:
    issues: list[Issue] = []

    def add(severity, code, message, image_id=None):
        issues.append(Issue(severity, code, message, image_id))

    if not len(dataset):
        add(ERROR, "empty_dataset", "the dataset lists no images")

    root = dataset.root.resolve()
    seen_ids, seen_paths, seen_hashes = set(), {}, {}
    sizes = Counter()
    for record in dataset:
        image_id = record.image_id
        if image_id in seen_ids:
            add(ERROR, "duplicate_image_id", "image_id is used more than once", image_id)
        seen_ids.add(image_id)

        size = None
        path = dataset.image_path(record).resolve()
        if not path.is_relative_to(root):
            add(ERROR, "path_outside_dataset",
                f"image_path leaves the dataset folder: {record.image_path}", image_id)
        elif path in seen_paths:
            add(ERROR, "duplicate_image_path",
                f"same file as image '{seen_paths[path]}': {record.image_path}", image_id)
            size = _check_file(path, record, add)[0]
        else:
            seen_paths[path] = image_id
            size, digest = _check_file(path, record, add)
            if digest in seen_hashes:
                add(WARNING, "duplicate_image_content",
                    f"identical to image '{seen_hashes[digest]}'", image_id)
            elif digest:
                seen_hashes[digest] = image_id

        if size:
            sizes[size] += 1
        _check_objects(record, size, dataset.classes, add)

    for file in sorted(root.rglob("*")):
        if file.suffix.lower() in IMAGE_SUFFIXES and file.is_file() and file not in seen_paths:
            add(WARNING, "unlisted_image",
                f"image file has no annotation entry: {file.relative_to(root).as_posix()}")

    used = {o.class_id for r in dataset for o in r.objects}
    for class_id, name in sorted(dataset.classes.items()):
        if class_id not in used:
            add(WARNING, "class_without_objects", f"class {class_id} '{name}' has no objects")

    return ValidationReport(tuple(issues), summarize(dataset, sizes))


def _check_file(path: Path, record: ImageAnnotation, add):
    """Return ((width, height), content hash); either is None when unavailable."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        add(ERROR, "missing_image", f"file not found: {record.image_path}", record.image_id)
        return None, None
    except OSError as e:
        add(ERROR, "unreadable_image", f"{record.image_path}: {e.strerror}", record.image_id)
        return None, None
    digest = hashlib.sha256(data).hexdigest()
    image = decode_image(data)
    if image is None:
        add(ERROR, "corrupted_image", f"cannot decode {record.image_path}", record.image_id)
        return None, digest
    height, width = image.shape[:2]
    if min(width, height) < MIN_SIDE or max(width, height) / min(width, height) > MAX_ASPECT_RATIO:
        add(WARNING, "unusual_dimensions", f"image is {width}x{height}", record.image_id)
    return (width, height), digest


def _check_objects(record: ImageAnnotation, size, classes: dict[int, str], add):
    image_id = record.image_id
    if not record.objects:
        add(WARNING, "no_objects", "image has no annotated objects", image_id)
    seen = set()
    for index, obj in enumerate(record.objects):
        where = f"objects[{index}]"
        if obj.class_id not in classes:
            add(ERROR, "unknown_class", f"{where}: class_id {obj.class_id} is not declared", image_id)
        elif classes[obj.class_id] != obj.class_name:
            add(ERROR, "class_name_mismatch",
                f"{where}: class_id {obj.class_id} is '{classes[obj.class_id]}', "
                f"not '{obj.class_name}'", image_id)

        x1, y1, x2, y2 = obj.bbox
        box = list(obj.bbox)
        if not all(math.isfinite(v) for v in obj.bbox):
            add(ERROR, "invalid_box", f"{where}: box {box} has a non-finite value", image_id)
            continue
        if x2 <= x1 or y2 <= y1:
            add(ERROR, "invalid_box",
                f"{where}: box {box} needs x_max > x_min and y_max > y_min", image_id)
        elif size:
            width, height = size
            low = -BOUNDS_TOLERANCE
            if x1 < low or y1 < low or x2 > width + BOUNDS_TOLERANCE or y2 > height + BOUNDS_TOLERANCE:
                add(ERROR, "box_out_of_bounds",
                    f"{where}: box {box} is outside the {width}x{height} image", image_id)

        key = (obj.class_id, obj.bbox)
        if key in seen:
            add(WARNING, "duplicate_object", f"{where}: repeats an earlier box {box}", image_id)
        seen.add(key)


def summarize(dataset: Dataset, sizes: Counter) -> dict:
    """Counts as annotated, including objects that failed validation."""
    counts = Counter(o.class_id for r in dataset for o in r.objects)
    distribution = {name: counts[i] for i, name in sorted(dataset.classes.items())}
    for class_id in sorted(set(counts) - set(dataset.classes)):
        distribution[f"undeclared id {class_id}"] = counts[class_id]
    return {
        "images": len(dataset),
        "readable_images": sum(sizes.values()),
        "images_without_objects": sum(not r.objects for r in dataset),
        "objects": sum(counts.values()),
        "sequences": len({r.sequence_id for r in dataset if r.sequence_id is not None}),
        "class_distribution": distribution,
        "image_sizes": {f"{w}x{h}": n for (w, h), n in sorted(sizes.items())},
    }
