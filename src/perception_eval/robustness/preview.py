"""One sheet per image showing every condition side by side, to check the severities."""
from pathlib import Path

import cv2
import numpy as np

from perception_eval.data.loader import Dataset
from perception_eval.robustness.dataset import Condition, transformed

TILE_WIDTH = 320
LABEL_HEIGHT = 20


def _tile(image: np.ndarray, objects, label: str) -> np.ndarray:
    scale = TILE_WIDTH / image.shape[1]
    height = max(1, round(image.shape[0] * scale))
    small = cv2.resize(image, (TILE_WIDTH, height), interpolation=cv2.INTER_AREA)
    for obj in objects:
        x1, y1, x2, y2 = (round(v * scale) for v in obj.bbox)
        cv2.rectangle(small, (x1, y1), (x2, y2), (255, 255, 255), 1)
    tile = np.zeros((height + LABEL_HEIGHT, TILE_WIDTH, 3), np.uint8)
    tile[LABEL_HEIGHT:] = small
    cv2.putText(tile, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def save_previews(
    dataset: Dataset, conditions: list[Condition], seed: int, output_dir: str | Path, count: int = 3
) -> list[Path]:
    """Rows are transforms, columns severity levels; the first column is the original.

    White boxes are the ground truth.
    """
    if count < 1:
        raise ValueError("count must be at least 1")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(c.transform for c in conditions))
    columns = 1 + max(sum(c.transform == n for c in conditions) for n in names)
    paths = []
    for number, record in enumerate(dataset.annotations.images[:count], start=1):
        original = _tile(dataset.load_image(record), record.objects, "original")
        rows = []
        for name in names:
            tiles = [original] + [
                _tile(transformed(dataset, c, seed).load_image(record), record.objects, c.name)
                for c in conditions if c.transform == name
            ]
            tiles += [np.zeros_like(original)] * (columns - len(tiles))
            rows.append(np.hstack(tiles))
        ok, encoded = cv2.imencode(".png", np.vstack(rows))  # PNG adds no artefacts of its own
        if not ok:
            raise OSError(f"could not encode the preview of {record.image_id}")
        path = output_dir / f"preview_{number}.png"
        path.write_bytes(encoded.tobytes())
        paths.append(path)
    return paths
