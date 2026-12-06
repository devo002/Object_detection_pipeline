# Perception evaluation pipeline

Evaluates existing object detection models on annotated data: accuracy, robustness
under difficult image conditions, failure analysis and model comparison.

![Pipeline overview: dataset, validate and load, YOLO inference, evaluate, stress and compare, analyze results](docs/object-detection-evaluation-pipeline.png)

## The two models

| Model | Weights file | COCO128 mAP50-95 | Speed |
|---|---|---|---|
| yolo26n (small, fast) | `../yolo-detect/yolo26n.pt` | 0.485 | baseline |
| yolo26s (larger) | `data/models/yolo26s.pt` | 0.562 | 2-3x slower per image on CPU |

Both are existing Ultralytics detectors trained on COCO (80 classes); nothing is trained
here. COCO128 is training data for both, so these scores are optimistic. Any other
Ultralytics `.pt` file works the same way: pass its path to `--model`.

## The three workflows

Point them at a dataset folder and a weights file. The dataset is either a folder with
`annotations.json` (see "Annotation format") or a YOLO-format folder (`images/` plus
`labels/`, with a `.yaml` giving the class names), which is converted the first time.
The model's class ids and names must match the dataset's.

**1. Run a model and see the results**

    python -m perception_eval detect --data data/downloads/coco128/coco128 --model ../yolo-detect/yolo26n.pt

Prints mAP, precision, recall and F1, and saves pictures of the boxes (most errors
first) to `outputs/<dataset>/<model>/conditions/original/overlays/`. Pictures show
correct predictions in green, false positives in red and missed objects in orange.

**2. Degrade the images, one condition at a time**

    python -m perception_eval stress --data <dataset> --model <weights> --blur 5
    python -m perception_eval stress --data <dataset> --model <weights> --brightness 0.5

Choose exactly one of `--brightness`, `--contrast`, `--blur`, `--motion-blur`, `--noise`,
`--jpeg`, `--downscale`, `--occlusion` (`--help` explains each value). It prints the
scores next to the original's with the drop, how many objects were lost (by size), and
saves pictures of the boxes on the degraded images plus original-versus-degraded side
by side (`changes/`). The original images are scored once and reused.

**3. Compare two models**

    python -m perception_eval compare --data <dataset> --model ../yolo-detect/yolo26n.pt --model data/models/yolo26s.pt
    python -m perception_eval compare --data <dataset> --model <A.pt> --model <B.pt> --blur 5

A is the baseline; deltas are B minus A. It prints both models' scores, the objects only
one of them finds, and plain findings (no single winner). Results go to
`outputs/<dataset>/comparisons/`, with side-by-side pictures in `examples/`.

Useful options: `--max-images N` (first N images only, much quicker), `--overlays N`
(pictures to save, 0 for none), `--conf` and `--iou` (thresholds), `--device 0` (GPU),
`--output`, `--seed`, `--split` and `--names` (for YOLO folders).

Saved results are reused only if the data, model file, thresholds and seed are
unchanged; otherwise the command stops and `--force` replaces them. Everything is under
`outputs/`, so deleting that folder clears all results.

## Setup (Python 3.10+)

With conda:

    conda env create -f environment.yml
    conda activate yolo

With venv and pip:

    python -m venv .venv
    .venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt   # same as: pip install -e ".[dev,yolo]"

Then check it works with `python -m pytest`. The `yolo` extra installs Ultralytics and
PyTorch (a large download); it was developed on Python 3.12 with Ultralytics 8.4 and
OpenCV 5.1, CPU only. The weights files (`*.pt`) are not in the repo: download
`yolo26n.pt` and `yolo26s.pt` yourself and point `--model` at their paths.

## What the numbers mean

- **AP50, AP75, mAP50-95:** from `pycocotools` over all saved predictions (down to
  confidence 0.001), at most 100 per image and class.
- **Precision, recall, F1:** predictions at confidence 0.25 or higher, matched one-to-one
  at IoU 0.5. Precision can hold up while recall collapses under a degradation, because
  a model that finds less also guesses less.
- **Not available** values (for example precision with no predictions) are `null`, not 0.
- Whether a difference between two models is more than chance is tested for precision,
  recall and F1 by default; `--ap-resamples 100` adds mAP, which takes many minutes.
- Timings are wall time per image on a shared CPU, so only large differences mean anything.
- Boxes are never changed by the degradations; occlusion patches stay inside object
  boxes and cover at most the given share of each box. The measured mean coverage on
  COCO128 is 7%, 23% and 40% for levels 0.1, 0.3 and 0.5.

## Annotation format

A dataset is a folder with `annotations.json` and the images it refers to:

```json
{
  "classes": [{"id": 0, "name": "person"}],
  "images": [{
    "image_id": "frame_001",
    "image_path": "images/frame_001.jpg",
    "objects": [{"class_id": 0, "class_name": "person", "bbox": [100, 120, 250, 400]}]
  }]
}
```

**Boxes are always `[x_min, y_min, x_max, y_max]` in pixels.** The workflows check the
dataset first and refuse to run if it has errors (missing or corrupted images, boxes
outside the image, undeclared classes). `python -m perception_eval validate --dataset
<folder>` lists every problem.

## Other commands

The steps the workflows are built from, for finer control: `synth` (synthetic test data,
tests the pipeline only), `validate`, `convert-yolo`, `predict`, `evaluate`, `visualize`,
`preview`, `robustness` (all conditions in one sweep from a config in `configs/`) and
`analyze` (failure categories and examples for a saved run). `--help` shows each one.

## Status

Phases 1-8 and the three workflows are done. Phase 9 (reports) and Phase 10 (end-to-end
demo) are not started. COCO128 is for development; final results should use val2017.
