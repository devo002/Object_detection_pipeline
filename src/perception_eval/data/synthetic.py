"""Generate a small dataset of coloured shapes with exact ground truth.

It exists to test the pipeline's logic. A pretrained detector will not recognise
these shapes, so never report model performance from it.
"""
from pathlib import Path

import cv2
import numpy as np

from perception_eval.data.annotations import (
    ANNOTATION_FILE,
    DatasetAnnotations,
    ImageAnnotation,
    ObjectAnnotation,
    save_annotations,
)

CLASSES = {0: "rectangle", 1: "circle", 2: "triangle"}


def _shape_mask(class_id: int, x: int, y: int, size: int, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    end_x, end_y = x + size - 1, y + size - 1
    if CLASSES[class_id] == "rectangle":
        cv2.rectangle(mask, (x, y), (end_x, end_y), 255, thickness=-1)
    elif CLASSES[class_id] == "circle":
        radius = size // 2
        cv2.circle(mask, (x + radius, y + radius), radius, 255, thickness=-1)
    else:
        points = np.array([[x + size // 2, y], [x, end_y], [end_x, end_y]], dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)
    return mask


def generate_dataset(
    output_dir: str | Path,
    num_images: int = 20,
    width: int = 320,
    height: int = 240,
    max_objects: int = 4,
    seed: int = 42,
) -> DatasetAnnotations:
    """Write images and annotations.json to output_dir. Same seed, same dataset."""
    if num_images < 1 or max_objects < 1:
        raise ValueError("num_images and max_objects must be at least 1")
    min_size, max_size = 24, min(width, height) // 3
    if max_size < min_size:
        raise ValueError(f"images must be at least {min_size * 3} pixels on each side")

    output_dir = Path(output_dir)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    images = []
    for index in range(num_images):
        canvas = np.full((height, width, 3), rng.integers(0, 60), dtype=np.uint8)
        occupied = np.zeros((height, width), dtype=bool)
        objects = []
        wanted = int(rng.integers(1, max_objects + 1))
        for _ in range(wanted * 20):  # retry when a shape would overlap another
            if len(objects) == wanted:
                break
            class_id = int(rng.integers(len(CLASSES)))
            size = int(rng.integers(min_size, max_size + 1))
            x = int(rng.integers(0, width - size))
            y = int(rng.integers(0, height - size))
            if occupied[y:y + size, x:x + size].any():
                continue
            mask = _shape_mask(class_id, x, y, size, (height, width))
            occupied[y:y + size, x:x + size] = True
            canvas[mask > 0] = rng.integers(90, 256, size=3)
            # Measure the box from the drawn pixels so ground truth is exact.
            ys, xs = np.nonzero(mask)
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            objects.append(ObjectAnnotation(class_id, CLASSES[class_id], box))

        image_id = f"synthetic_{index:04d}"
        relative = f"images/{image_id}.png"  # PNG is lossless
        ok, encoded = cv2.imencode(".png", canvas)
        if not ok:
            raise OSError(f"could not encode {relative}")
        # write_bytes handles non-ASCII Windows paths; cv2.imwrite does not
        (output_dir / relative).write_bytes(encoded.tobytes())
        images.append(ImageAnnotation(image_id, relative, tuple(objects), metadata={"synthetic": True}))

    annotations = DatasetAnnotations(dict(CLASSES), tuple(images))
    save_annotations(annotations, output_dir / ANNOTATION_FILE)
    return annotations
