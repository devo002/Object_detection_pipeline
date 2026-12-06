"""Find what a finished run folder contains."""
import json
from dataclasses import dataclass
from pathlib import Path

from perception_eval.config import Config, load_config
from perception_eval.evaluation.output import METRICS_FILE
from perception_eval.robustness.evaluation import CONDITIONS_DIR, ORIGINAL


class ExperimentError(ValueError):
    """A run folder cannot be used for a comparison."""


@dataclass(frozen=True)
class Experiment:
    name: str
    run_dir: Path
    config: Config
    conditions: dict[str, Path]  # condition name -> folder with predictions and metrics

    def metrics(self, condition: str) -> dict:
        return json.loads((self.conditions[condition] / METRICS_FILE).read_text(encoding="utf-8"))


def load_experiment(reference: str | Path, search_in: str | Path | None = None) -> Experiment:
    """reference is a run folder, or the name of one inside search_in.

    An `evaluate` run has only the original condition; a `robustness` run has all.
    """
    path = Path(reference)
    if not path.is_dir() and search_in is not None:
        path = Path(search_in) / str(reference)
    if not path.is_dir():
        raise ExperimentError(f"experiment folder not found: {reference}")
    try:
        config = load_config(path / "config.yaml")
    except ValueError as e:
        raise ExperimentError(f"{path}: {e}") from None

    if (path / CONDITIONS_DIR).is_dir():
        folders = {p.name: p for p in (path / CONDITIONS_DIR).iterdir() if p.is_dir()}
        names = [ORIGINAL] + sorted(n for n in folders if n != ORIGINAL)
        conditions = {n: folders[n] for n in names if n in folders}
    else:
        conditions = {ORIGINAL: path}
    for folder in conditions.values():
        if not (folder / METRICS_FILE).is_file():
            raise ExperimentError(f"{folder} has no {METRICS_FILE}; evaluate it first")
    if ORIGINAL not in conditions:
        raise ExperimentError(f"{path} has no '{ORIGINAL}' condition")
    return Experiment(path.name, path.resolve(), config, conditions)
