"""Image degradations. None of them moves or resizes anything, so boxes stay valid.

Each function takes (image, objects, level, rng) and returns a new BGR uint8 image of
the same size. The input image is never modified.
"""
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from perception_eval.data.annotations import ObjectAnnotation

OCCLUDER_GREY = 114
MAX_OCCLUSION = 0.6


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def brightness(image, objects, level, rng):
    """Multiply pixel values by level (below 1 darkens, above 1 brightens)."""
    return _to_uint8(image.astype(np.float32) * level)


def contrast(image, objects, level, rng):
    """Scale the distance from the image's mean value by level."""
    mean = float(image.mean())
    return _to_uint8((image.astype(np.float32) - mean) * level + mean)


def gaussian_blur(image, objects, level, rng):
    """level is the standard deviation of the blur in pixels."""
    return cv2.GaussianBlur(image, (0, 0), sigmaX=level)


def motion_blur(image, objects, level, rng):
    """Blur along a straight line about level pixels long, in a random direction."""
    size = level | 1  # the kernel needs a centre pixel
    kernel = np.zeros((size, size), np.float32)
    centre, half = size // 2, (level - 1) / 2
    angle = rng.uniform(0, math.pi)
    dx, dy = half * math.cos(angle), half * math.sin(angle)
    cv2.line(kernel, (round(centre - dx), round(centre - dy)),
             (round(centre + dx), round(centre + dy)), 1.0)
    return cv2.filter2D(image, -1, kernel / kernel.sum())


def noise(image, objects, level, rng):
    """Add Gaussian noise; level is its standard deviation as a fraction of 255."""
    return _to_uint8(image + rng.normal(0.0, level * 255, image.shape))


def compression(image, objects, level, rng):
    """Encode as JPEG with quality level (lower is worse) and decode again."""
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(level)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def downscale(image, objects, level, rng):
    """Shrink by the factor level, then enlarge back to the original size."""
    height, width = image.shape[:2]
    small = cv2.resize(image, (max(1, round(width * level)), max(1, round(height * level))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def region(box, height: int, width: int) -> tuple[slice, slice]:
    """All pixels the box touches."""
    x1, y1, x2, y2 = box
    return (slice(max(0, math.floor(y1)), min(height, math.ceil(y2))),
            slice(max(0, math.floor(x1)), min(width, math.ceil(x2))))


def occlusion_mask(
    shape: tuple[int, int], objects: Sequence[ObjectAnnotation], level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """True where a grey patch goes.

    A patch is placed inside each object's box, aiming to cover the fraction level of
    it. Guarantee: no box ends up covered by more than level, even where boxes
    overlap. Where that is impossible the patch is made smaller or left out, so some
    objects are covered less than level.
    """
    height, width = shape
    mask = np.zeros(shape, bool)
    regions = [region(o.bbox, height, width) for o in objects]

    def too_much() -> bool:
        return any(mask[r].size and mask[r].mean() > level for r in regions)

    for obj in objects:
        x1, y1 = max(0, math.ceil(obj.bbox[0])), max(0, math.ceil(obj.bbox[1]))
        x2, y2 = min(width, math.floor(obj.bbox[2])), min(height, math.floor(obj.bbox[3]))
        scale = math.sqrt(level)
        placed = False
        while not placed:
            w, h = int((x2 - x1) * scale), int((y2 - y1) * scale)
            if w < 1 or h < 1:
                break
            for _ in range(10):
                left = int(rng.integers(x1, x2 - w + 1))
                top = int(rng.integers(y1, y2 - h + 1))
                before = mask[top:top + h, left:left + w].copy()
                mask[top:top + h, left:left + w] = True
                if not too_much():
                    placed = True
                    break
                mask[top:top + h, left:left + w] = before
            scale *= 0.75
    return mask


def occlusion(image, objects, level, rng):
    """Cover up to the fraction level of each object's box with a grey patch."""
    result = image.copy()
    result[occlusion_mask(image.shape[:2], objects, level, rng)] = OCCLUDER_GREY
    return result


@dataclass(frozen=True)
class Transform:
    function: Callable
    valid: Callable[[float], bool]
    meaning: str  # what a level is, for error messages


TRANSFORMS = {
    "brightness": Transform(brightness, lambda v: v > 0, "a factor above 0"),
    "contrast": Transform(contrast, lambda v: v > 0, "a factor above 0"),
    "gaussian_blur": Transform(gaussian_blur, lambda v: v > 0, "a sigma above 0 (pixels)"),
    "motion_blur": Transform(motion_blur, lambda v: type(v) is int and v >= 2,
                             "a whole length of at least 2 pixels"),
    "noise": Transform(noise, lambda v: 0 < v <= 1, "a fraction of 255, above 0 and at most 1"),
    "compression": Transform(compression, lambda v: type(v) is int and 1 <= v <= 100,
                             "a whole JPEG quality from 1 to 100"),
    "downscale": Transform(downscale, lambda v: 0 < v < 1, "a factor between 0 and 1"),
    "occlusion": Transform(occlusion, lambda v: 0 < v <= MAX_OCCLUSION,
                           f"a fraction above 0 and at most {MAX_OCCLUSION}"),
}


def check_levels(name: str, levels) -> None:
    if name not in TRANSFORMS:
        raise ValueError(f"unknown transform '{name}', available: {sorted(TRANSFORMS)}")
    transform = TRANSFORMS[name]
    if not isinstance(levels, list) or not levels:
        raise ValueError(f"{name}: levels must be a non-empty list")
    for level in levels:
        if type(level) not in (int, float) or not math.isfinite(level) or not transform.valid(level):
            raise ValueError(f"{name}: each level must be {transform.meaning}, got {level!r}")
    if len(set(levels)) != len(levels):
        raise ValueError(f"{name}: levels must not repeat")


def apply_transform(
    name: str, image: np.ndarray, objects: Sequence[ObjectAnnotation], level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    check_levels(name, [level])
    return TRANSFORMS[name].function(image, objects, level, rng)
