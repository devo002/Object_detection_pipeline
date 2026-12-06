"""Reproducibility helpers: seeds, logging and per-run output folders."""
import logging
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from perception_eval.config import Config

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> None:
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level, format=LOG_FORMAT, handlers=handlers, force=True)


def create_run_dir(config: Config, now: datetime | None = None) -> Path:
    """Make a new folder for this run and save the exact configuration used.

    Existing runs are never overwritten.
    """
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    base = Path(config.experiment.output_dir)
    name = f"{config.experiment.name}-{stamp}"
    run_dir, attempt = base / name, 1
    while True:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            attempt += 1
            run_dir = base / f"{name}-{attempt}"
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8"
    )
    return run_dir
