# Perception evaluation pipeline

Spec: `docs/blueprint.pdf`. Build it phase by phase (section 17), starting the next
phase only after the current one works and its tests pass. Do not train a detector.
Never report metrics that did not come from an actual run.

## State (2026-12-06)

Phases 1-8 are done (`analyze` writes `<run>/analysis/`). On top of them are three
workflow commands in `workflow.py`: `detect`, `stress` (one degradation) and `compare`
(two models). Results live in `outputs/<dataset>/<model>/conditions/<condition>/` and
`outputs/<dataset>/comparisons/`. Next is Phase 9 (report generation).
The user cleared `outputs/` on 2026-12-06 and regenerated yolo26n results for COCO128
(original, blur 5) and the n-vs-s comparison under blur 5.
Second model: `data/models/yolo26s.pt`. On COCO128, s scored mAP50-95 0.562 vs n 0.485
(2-3x slower per image). The full 25-condition sweeps (`robustness` command, configs
`robustness.yaml` / `robustness_yolo26s.yaml`) were deleted with `outputs/`.
Occlusion levels are caps: mean coverage on COCO128 is 0.07 / 0.23 / 0.40 for
0.1 / 0.3 / 0.5.
Git is initialised with no commits yet.
COCO128 is converted in `data/downloads/coco128/coco128` (`configs/coco128.yaml`);
val2017 is not downloaded.
COCO128 baseline (yolo26n, 2026-12-05): AP50 0.646, mAP50-95 0.485; the Ultralytics
validator gave 0.649 and 0.477 on the same images.

## Environment

- Windows, conda env `yolo`: `C:\Users\smile\anaconda3\envs\yolo\python.exe`
- CPU only (no CUDA), so develop on 100-500 images.
- The internet connection is slow and sometimes drops: use long pip timeouts.
- `pycocotools` is installed; `pandas` is not (nothing needs it so far).
- `ultralytics` is installed; OpenCV is 5.1.0.
- The detector weights are in `../yolo-detect/yolo26n.pt`.
- COCO128 is training data (optimistic scores); report final results on val2017.

## Commands

    python -m pytest
    python -m perception_eval synth --output data/sample
    python -m perception_eval detect --data data/downloads/coco128/coco128 --model ../yolo-detect/yolo26n.pt
    python -m perception_eval stress --data <dataset> --model <weights> --blur 5
    python -m perception_eval compare --data <dataset> --model <A> --model <B> [--blur 5]

## Decisions

- Boxes are xyxy pixel edges everywhere; convert only through `boxes.py`.
- Annotation parsing checks structure only; the validator reports bad geometry.
- Synthetic shapes test pipeline logic, not model performance.
