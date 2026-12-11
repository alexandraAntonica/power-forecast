"""Versioned model folders and the ``latest`` pointer (D15).

::

    models/
    ├── 2026-12-11T19-02-33/
    │   ├── forecaster.joblib
    │   └── metadata.json
    └── latest              # one line: the folder name of the model in use

A new model becomes ``latest`` only if its test energy MAE is lower than the current one's.
"""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

logger = logging.getLogger(__name__)

FORECASTER_FILE = "forecaster.joblib"
METADATA_FILE = "metadata.json"
LATEST_FILE = "latest"


def save_model(forecaster: object, metadata: dict[str, Any], models_dir: Path, now: datetime | None = None) -> Path:
    """Write the forecaster and its metadata into a new folder named after the time."""
    created = now or datetime.now(UTC)
    folder = models_dir / created.strftime("%Y-%m-%dT%H-%M-%S")
    folder.mkdir(parents=True, exist_ok=False)
    joblib.dump(forecaster, folder / FORECASTER_FILE)
    (folder / METADATA_FILE).write_text(json.dumps({"created_at": created.isoformat(), **metadata}, indent=2))
    return folder


def read_metadata(folder: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = json.loads((folder / METADATA_FILE).read_text())
    return metadata


def latest_folder(models_dir: Path) -> Path | None:
    """The folder ``latest`` points to, or None if no model has been promoted yet."""
    pointer = models_dir / LATEST_FILE
    if not pointer.is_file():
        return None
    return models_dir / pointer.read_text().strip()


def _energy_mae(folder: Path) -> float:
    return float(read_metadata(folder)["test_metrics"]["model"]["energy"]["mae"])


def promote_if_better(models_dir: Path, candidate: Path) -> bool:
    """Point ``latest`` at ``candidate`` if there is no model yet or the candidate is more accurate."""
    current = latest_folder(models_dir)
    if current is not None and current.is_dir() and _energy_mae(candidate) >= _energy_mae(current):
        logger.info("Kept %s: %s is not more accurate", current.name, candidate.name)
        return False
    tmp = models_dir / f"{LATEST_FILE}.tmp"
    tmp.write_text(candidate.name + "\n")
    tmp.replace(models_dir / LATEST_FILE)  # one step, so readers never see a half-written pointer
    logger.info("Promoted %s to latest", candidate.name)
    return True


def load_latest(models_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Load the forecaster ``latest`` points to, with its metadata."""
    folder = latest_folder(models_dir)
    if folder is None or not (folder / FORECASTER_FILE).is_file():
        raise FileNotFoundError(f"No promoted model in {models_dir}: run the 'train' step first")
    return joblib.load(folder / FORECASTER_FILE), read_metadata(folder)
