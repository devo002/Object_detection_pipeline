"""Load and check the YAML experiment configuration."""
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from perception_eval.robustness.transforms import check_levels


class ConfigError(ValueError):
    """The configuration file is missing something or has a bad value."""


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seed: int
    output_dir: str


@dataclass(frozen=True)
class DatasetConfig:
    path: str


@dataclass(frozen=True)
class ModelConfig:
    name: str
    weights: str
    confidence: float
    adapter: str
    image_size: int
    device: str


@dataclass(frozen=True)
class EvaluationConfig:
    iou_threshold: float
    confidence_threshold: float  # for precision, recall and F1


@dataclass(frozen=True)
class LoggingConfig:
    level: str


@dataclass(frozen=True)
class Config:
    experiment: ExperimentConfig
    dataset: DatasetConfig
    model: ModelConfig
    evaluation: EvaluationConfig
    logging: LoggingConfig
    robustness: dict | None = None  # {transform: {"levels": [...]}}; optional section

    def to_dict(self) -> dict:
        values = asdict(self)
        if self.robustness is None:
            del values["robustness"]
        return values


SECTIONS = {
    "experiment": ExperimentConfig,
    "dataset": DatasetConfig,
    "model": ModelConfig,
    "evaluation": EvaluationConfig,
    "logging": LoggingConfig,
}
PATH_KEYS = [("experiment", "output_dir"), ("dataset", "path"), ("model", "weights")]


def _build_section(name: str, cls: type, values):
    if not isinstance(values, dict):
        raise ConfigError(f"section '{name}' is missing or is not a mapping")
    expected = cls.__annotations__
    unknown = set(values) - set(expected)
    missing = set(expected) - set(values)
    if unknown or missing:
        raise ConfigError(f"section '{name}': unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
    for key, kind in expected.items():
        value = values[key]
        allowed = (int, float) if kind is float else (kind,)
        if type(value) not in allowed:
            raise ConfigError(f"{name}.{key} must be {kind.__name__}, got {value!r}")
    return cls(**values)


def _check_robustness(values) -> None:
    if values is None:
        return
    if not isinstance(values, dict) or not values:
        raise ConfigError("section 'robustness' must be a non-empty mapping")
    for name, settings in values.items():
        if not isinstance(settings, dict) or set(settings) != {"levels"}:
            raise ConfigError(f"robustness.{name} must contain only 'levels'")
        try:
            check_levels(name, settings["levels"])
        except ValueError as e:
            raise ConfigError(f"robustness.{e}") from None


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping")
    if unknown := set(raw) - set(SECTIONS) - {"robustness"}:
        raise ConfigError(f"unknown sections: {sorted(map(str, unknown))}")

    for section, key in PATH_KEYS:
        values = raw.get(section)
        if isinstance(values, dict) and isinstance(values.get(key), str):
            values[key] = str((path.parent / values[key]).resolve())

    sections = {name: _build_section(name, cls, raw.get(name)) for name, cls in SECTIONS.items()}
    _check_robustness(raw.get("robustness"))
    config = Config(**sections, robustness=raw.get("robustness"))
    if not 0 <= config.model.confidence <= 1:
        raise ConfigError("model.confidence must be between 0 and 1")
    if config.model.image_size < 1:
        raise ConfigError("model.image_size must be positive")
    if not 0 < config.evaluation.iou_threshold <= 1:
        raise ConfigError("evaluation.iou_threshold must be above 0 and at most 1")
    if not config.model.confidence <= config.evaluation.confidence_threshold <= 1:
        raise ConfigError("evaluation.confidence_threshold must be between model.confidence and 1")
    if config.logging.level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
        raise ConfigError("logging.level must be DEBUG, INFO, WARNING or ERROR")
    return config
