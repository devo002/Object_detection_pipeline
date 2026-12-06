"""Command line entry point.

Everyday use: `detect` (run a model), `stress` (one degradation at a time) and
`compare` (two models). The other commands are the steps those are built from.
"""
import argparse
import json
import logging
from pathlib import Path

from perception_eval.analysis.report import ANALYSIS_DIR, analyse_run, format_analysis
from perception_eval.comparison.compare import compare_experiments, format_comparison
from perception_eval.comparison.experiments import ExperimentError, load_experiment
from perception_eval.config import load_config
from perception_eval.data.annotations import ANNOTATION_FILE
from perception_eval.data.loader import load_dataset
from perception_eval.data.synthetic import generate_dataset
from perception_eval.data.validator import ERROR, validate_dataset
from perception_eval.data.yolo_format import convert_yolo, load_class_names
from perception_eval.evaluation import evaluate_predictions
from perception_eval.evaluation.output import (
    METRICS_FILE,
    PER_CLASS_FILE,
    format_summary,
    write_metrics,
)
from perception_eval.experiment import create_run_dir, set_seed, setup_logging
from perception_eval.inference import (
    PREDICTIONS_FILE,
    load_predictions,
    run_inference,
    save_predictions,
)
from perception_eval.models import ModelError, build_adapter
from perception_eval.robustness.dataset import conditions
from perception_eval.robustness.evaluation import (
    SUMMARY_CSV,
    SUMMARY_JSON,
    format_table,
    run_robustness,
)
from perception_eval.robustness.preview import save_previews
from perception_eval.visualization import save_overlays
from perception_eval.workflow import (
    CONDITION_FLAGS,
    Settings,
    number,
    parse_condition,
    run_compare,
    run_detect,
    run_stress,
)

log = logging.getLogger("perception_eval")

MAX_LOGGED_ISSUES = 50


def _synth(args) -> int:
    annotations = generate_dataset(args.output, num_images=args.num_images, seed=args.seed)
    objects = sum(len(i.objects) for i in annotations.images)
    log.info("wrote %d images with %d objects to %s (%s)",
             len(annotations.images), objects, args.output, ANNOTATION_FILE)
    return 0


def _validate(args) -> int:
    report = validate_dataset(load_dataset(args.dataset))
    # errors first, so that many warnings cannot push them out of the log
    ordered = report.errors + report.warnings
    for issue in ordered[:MAX_LOGGED_ISSUES]:
        level = logging.ERROR if issue.severity == ERROR else logging.WARNING
        prefix = f"{issue.image_id}: " if issue.image_id else ""
        log.log(level, "[%s] %s%s", issue.code, prefix, issue.message)
    if (hidden := len(ordered) - MAX_LOGGED_ISSUES) > 0:
        log.warning("%d more issues not shown; use --output to save all of them", hidden)
    log.info("summary:\n%s", json.dumps(report.summary, indent=2))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        log.info("wrote the full report to %s", output)
    log.info("%s: %d errors, %d warnings", "PASSED" if report.ok else "FAILED",
             len(report.errors), len(report.warnings))
    return 0 if report.ok else 1


def _convert_yolo(args) -> int:
    annotations = convert_yolo(args.root, args.images, args.labels, load_class_names(args.names))
    objects = sum(len(i.objects) for i in annotations.images)
    log.info("wrote %s: %d images, %d objects, %d classes",
             Path(args.root) / ANNOTATION_FILE, len(annotations.images), objects,
             len(annotations.classes))
    return 0


def _start_run(config_path):
    """Load the config and open a new run folder with its own log file."""
    config = load_config(config_path)
    run_dir = create_run_dir(config)
    setup_logging(config.logging.level, run_dir / "run.log")
    set_seed(config.experiment.seed)
    log.info("run folder: %s", run_dir)
    return config, run_dir


def _infer(config, dataset, run_dir):
    adapter = build_adapter(config.model)
    log.info("model: %s", adapter.version)
    run = run_inference(adapter, dataset)
    save_predictions(run, run_dir / PREDICTIONS_FILE)
    log.info("%d images, %d failed; predictions saved to %s",
             len(run.predictions), len(run.failures), run_dir / PREDICTIONS_FILE)
    return run


def _predict(args) -> int:
    config, run_dir = _start_run(args.config)
    run = _infer(config, load_dataset(config.dataset.path), run_dir)
    return 1 if run.failures else 0


def _evaluate(args) -> int:
    # Read saved predictions before creating the run folder, so a bad path leaves nothing behind.
    saved = load_predictions(args.predictions) if args.predictions else None
    config, run_dir = _start_run(args.config)
    dataset = load_dataset(config.dataset.path)
    if saved is None:
        run = _infer(config, dataset, run_dir)
    else:
        run = saved
        save_predictions(run, run_dir / PREDICTIONS_FILE)  # keeps the run self-contained
        log.info("using saved predictions from %s", args.predictions)

    metrics = evaluate_predictions(dataset, run, config.evaluation.iou_threshold,
                                   config.evaluation.confidence_threshold)
    write_metrics(metrics, run_dir)
    log.info("results:\n%s", format_summary(metrics))
    log.info("wrote %s and %s to %s", METRICS_FILE, PER_CLASS_FILE, run_dir)
    if run.failures:
        log.error("%d images failed and are NOT included in the metrics", len(run.failures))
    return 1 if run.failures else 0


def _visualize(args) -> int:
    run_dir = Path(args.run_dir)
    # the run's own config.yaml gives the dataset and thresholds its metrics used
    config = load_config(run_dir / "config.yaml")
    overlays = save_overlays(
        load_dataset(config.dataset.path), load_predictions(run_dir / PREDICTIONS_FILE),
        run_dir / "overlays", config.evaluation.iou_threshold,
        config.evaluation.confidence_threshold, args.limit,
    )
    for o in overlays[:5]:
        log.info("most errors: %s (%d correct, %d false, %d missed)",
                 o.path.name, o.correct, o.false_positives, o.missed)
    log.info("wrote %d images to %s", len(overlays), run_dir / "overlays")
    return 0


def _preview(args) -> int:
    config = load_config(args.config)
    if config.robustness is None:
        raise ValueError(f"{args.config} has no 'robustness' section")
    output = Path(config.experiment.output_dir).parent / "previews" / config.experiment.name
    paths = save_previews(load_dataset(config.dataset.path), conditions(config.robustness),
                          config.experiment.seed, output, args.images)
    log.info("wrote %d preview sheets to %s", len(paths), output)
    return 0


def _robustness(args) -> int:
    if load_config(args.config).robustness is None:
        raise ValueError(f"{args.config} has no 'robustness' section")
    config, run_dir = _start_run(args.config)
    dataset = load_dataset(config.dataset.path)
    adapter = build_adapter(config.model)
    log.info("model: %s", adapter.version)
    summary = run_robustness(
        dataset, adapter, conditions(config.robustness), config.experiment.seed, run_dir,
        config.evaluation.iou_threshold, config.evaluation.confidence_threshold)
    log.info("results:\n%s", format_table(summary))
    log.info("wrote %s and %s to %s", SUMMARY_JSON, SUMMARY_CSV, run_dir)
    if summary["incomplete"]:
        log.error("incomplete conditions: %s", ", ".join(summary["incomplete"]))
    return 1 if summary["incomplete"] else 0


def _analyze(args) -> int:
    summary = analyse_run(args.run_dir, args.examples)
    log.info("analysis:\n%s", format_analysis(summary))
    log.info("wrote tables and example images to %s", Path(args.run_dir) / ANALYSIS_DIR)
    return 0


def _settings(args) -> Settings:
    return Settings(
        output=args.output, device=args.device, image_size=args.imgsz, confidence=args.conf,
        iou=args.iou, seed=args.seed, overlays=args.overlays, max_images=args.max_images,
        split=args.split, names=args.names, force=args.force)


def _condition(args):
    return parse_condition(**{flag: getattr(args, flag) for flag in CONDITION_FLAGS})


def _detect(args) -> int:
    result, overlays = run_detect(args.data, args.model, _settings(args))
    log.info("results on the original images:\n%s", format_summary(result.metrics))
    log.info("results saved in %s", result.folder)
    if overlays:
        log.info("pictures (most errors first): %s", overlays)
    return 0


def _stress(args) -> int:
    condition = _condition(args)
    if condition is None:
        raise ValueError("choose a degradation, for example --blur 5 or --brightness 0.5")
    out = run_stress(args.data, args.model, condition, _settings(args))
    log.info("%s versus the original images:\n%s", condition.name, out["table"])
    log.info("results saved in %s", out["degraded"].folder)
    for label, folder in (("pictures with boxes, on the degraded images", out["overlays"]),
                          ("original and degraded side by side", out["side_by_side"])):
        if folder:
            log.info("%s: %s", label, folder)
    return 0


def _compare_models(args) -> int:
    if len(args.model) != 2:
        raise ValueError("give --model twice: the baseline first, then the other model")
    summary, output = run_compare(
        args.data, args.model[0], args.model[1], _condition(args), _settings(args),
        args.examples, args.resamples, args.ap_resamples)
    log.info("comparison:\n%s", format_comparison(summary))
    if not args.ap_resamples:
        log.info("mAP differences are not tested against chance; add --ap-resamples 100 "
                 "to do that (slow)")
    log.info("saved in %s", output)
    return 0


def _compare(args) -> int:
    if args.model:
        if args.experiment:
            raise ValueError("use either --model or --experiment, not both")
        if not args.data:
            raise ValueError("--data is required with --model")
        return _compare_models(args)
    if len(args.experiment) != 2:
        raise ValueError("give --model twice (with --data), or --experiment twice")
    root = Path("outputs/experiments")
    a, b = (load_experiment(e, root) for e in args.experiment)
    output = a.run_dir.parent.parent / "comparisons" / f"{a.name}_vs_{b.name}"
    summary = compare_experiments(a, b, output, args.examples, args.resamples, args.ap_resamples)
    log.info("comparison:\n%s", format_comparison(summary))
    log.info("wrote comparison.json, conditions.csv, per_class.csv and examples to %s", output)
    return 0


def _workflow_options(parser, conditions: bool = False, many_models: bool = False) -> None:
    """The options shared by detect, stress and compare."""
    parser.add_argument("--data", required=not many_models,
                        help="dataset folder: annotations.json, or YOLO images/ + labels/")
    if many_models:
        parser.add_argument("--model", action="append", default=[],
                            help="weights file (.pt); give it twice, the baseline first")
    else:
        parser.add_argument("--model", required=True, help="weights file (.pt)")
    parser.add_argument("--output", default="outputs", help="where results go (default: outputs)")
    parser.add_argument("--max-images", type=int, help="use only the first N images (quicker)")
    parser.add_argument("--overlays", type=int, default=30,
                        help="pictures to save, most errors first (0 = none; default 30)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="confidence threshold for precision/recall/F1 (default 0.25)")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU for a match (default 0.5)")
    parser.add_argument("--device", default="cpu", help='"cpu" (default) or a GPU number such as 0')
    parser.add_argument("--imgsz", type=int, default=640, help="model input size (default 640)")
    parser.add_argument("--seed", type=int, default=42, help="seed for the random degradations")
    parser.add_argument("--split", help="which part of a YOLO images/ folder to use")
    parser.add_argument("--names", help="class names: a YAML file, or 'model' to use the model's own")
    parser.add_argument("--force", action="store_true",
                        help="replace saved results that were made with other settings")
    if conditions:
        group = parser.add_argument_group("degradation (one at a time)")
        for flag, kind, help_text in (
            ("brightness", number, "multiply brightness: 0.5 darker, 1.5 brighter"),
            ("contrast", number, "scale contrast: 0.5 flatter, 1.5 stronger"),
            ("blur", number, "Gaussian blur, sigma in pixels: 3"),
            ("motion_blur", int, "motion blur length in pixels: 11"),
            ("noise", number, "Gaussian noise, fraction of 255: 0.03"),
            ("jpeg", int, "JPEG quality 1-100, lower is worse: 20"),
            ("downscale", number, "shrink then enlarge, factor 0-1: 0.5"),
            ("occlusion", number, "grey patches over up to this share of each object: 0.3"),
        ):
            group.add_argument("--" + flag.replace("_", "-"), dest=flag, type=kind, help=help_text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="perception_eval", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    synth = commands.add_parser("synth", help="generate a synthetic test dataset")
    synth.add_argument("--output", default="data/sample")
    synth.add_argument("--num-images", type=int, default=20)
    synth.add_argument("--seed", type=int, default=42)
    synth.set_defaults(run=_synth)

    validate = commands.add_parser("validate", help="check a dataset and summarise it")
    validate.add_argument("--dataset", required=True, help="folder containing annotations.json")
    validate.add_argument("--output", help="also save the full report as JSON")
    validate.set_defaults(run=_validate)

    convert = commands.add_parser("convert-yolo", help="make annotations.json from YOLO labels")
    convert.add_argument("--root", required=True, help="dataset folder; annotations.json goes here")
    convert.add_argument("--images", required=True, help="image folder, relative to --root")
    convert.add_argument("--labels", required=True, help="label folder, relative to --root")
    convert.add_argument("--names", required=True, help="YAML file with the class names")
    convert.set_defaults(run=_convert_yolo)

    predict = commands.add_parser("predict", help="run the detector over a dataset")
    predict.add_argument("--config", required=True)
    predict.set_defaults(run=_predict)

    evaluate = commands.add_parser("evaluate", help="run the detector and compute metrics")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--predictions", help="score this predictions.json instead of running inference")
    evaluate.set_defaults(run=_evaluate)

    visualize = commands.add_parser("visualize", help="draw a run's boxes on the images")
    visualize.add_argument("--run", dest="run_dir", required=True, help="a run folder under outputs/experiments")
    visualize.add_argument("--limit", type=int, help="only the N images with the most errors")
    visualize.set_defaults(run=_visualize)

    preview = commands.add_parser("preview", help="show what the robustness conditions look like")
    preview.add_argument("--config", required=True, help="a config with a robustness section")
    preview.add_argument("--images", type=int, default=3, help="how many dataset images")
    preview.set_defaults(run=_preview)

    robustness = commands.add_parser("robustness", help="compare scores under degraded images")
    robustness.add_argument("--config", required=True, help="a config with a robustness section")
    robustness.set_defaults(run=_robustness)

    analyze = commands.add_parser("analyze", help="categorise a run's failures with examples")
    analyze.add_argument("--run", dest="run_dir", required=True,
                         help="the folder of an evaluate or robustness run")
    analyze.add_argument("--examples", type=int, default=5, help="images per category and condition")
    analyze.set_defaults(run=_analyze)

    detect = commands.add_parser("detect", help="run a model on a dataset and score it")
    _workflow_options(detect)
    detect.set_defaults(run=_detect)

    stress = commands.add_parser(
        "stress", help="run a model on one degraded version of a dataset (one at a time)")
    _workflow_options(stress, conditions=True)
    stress.set_defaults(run=_stress)

    compare = commands.add_parser(
        "compare", help="compare two models (--data/--model) or two saved runs (--experiment)")
    _workflow_options(compare, conditions=True, many_models=True)
    compare.add_argument("--experiment", action="append", default=[],
                         help="a saved run folder (or its name in outputs/experiments); give it "
                              "twice. Alternative to --data/--model.")
    compare.add_argument("--examples", type=int, default=5, help="images per example folder")
    compare.add_argument("--resamples", type=int, default=1000,
                         help="resamples for precision/recall/F1 noise estimates (0 = off)")
    compare.add_argument("--ap-resamples", type=int, default=0,
                         help="resamples for the mAP noise estimate (0 = off, the default; "
                              "100-200 takes many minutes)")
    compare.set_defaults(run=_compare)

    args = parser.parse_args(argv)
    setup_logging()
    try:
        return args.run(args)
    except (ValueError, OSError, ModelError, ExperimentError) as e:
        log.error("%s", e)
        return 1
