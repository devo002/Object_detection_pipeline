"""Write metrics to files and format them for the terminal."""
import csv
import json
from pathlib import Path

METRICS_FILE = "metrics.json"
PER_CLASS_FILE = "per_class.csv"


def write_metrics(metrics: dict, run_dir: str | Path) -> None:
    """Undefined values are null in the JSON and empty in the CSV."""
    run_dir = Path(run_dir)
    (run_dir / METRICS_FILE).write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    rows = metrics["per_class"]
    if rows:
        with open(run_dir / PER_CLASS_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_summary(metrics: dict) -> str:
    overall, counts, settings = metrics["overall"], metrics["counts"], metrics["settings"]
    lines = [
        f"{counts['images_evaluated']} images, {counts['objects']} objects, "
        f"{metrics['classes_with_objects']} classes with objects",
        f"AP50 {_number(overall['ap50'])}   AP75 {_number(overall['ap75'])}   "
        f"mAP50-95 {_number(overall['ap50_95'])}",
        f"at confidence {settings['confidence_threshold']}, IoU {settings['iou_threshold']}:",
        f"  precision {_number(overall['precision'])}   recall {_number(overall['recall'])}   "
        f"F1 {_number(overall['f1'])}   mean IoU {_number(overall['mean_iou'])}",
        f"  TP {overall['tp']}   FP {overall['fp']}   FN {overall['fn']}",
    ]
    if speed := metrics["speed"]:
        lines.append(f"inference {speed['mean_ms']:.1f} ms mean, {speed['median_ms']:.1f} ms median, "
                     f"{speed['fps']:.1f} FPS")
    return "\n".join(lines)
