from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from power_forecast.models.model_store import (
    LATEST_FILE,
    latest_folder,
    load_latest,
    promote_if_better,
    read_metadata,
    save_model,
)


def metadata(energy_mae: float) -> dict[str, Any]:
    return {"test_metrics": {"model": {"energy": {"mae": energy_mae}}}}


def save(models_dir: Path, energy_mae: float, second: int) -> Path:
    when = datetime(2026, 12, 11, 19, 0, second, tzinfo=UTC)
    return save_model({"model": f"mae={energy_mae}"}, metadata(energy_mae), models_dir, now=when)


def test_save_model_writes_a_versioned_folder(tmp_path: Path) -> None:
    folder = save(tmp_path, 0.42, second=0)

    assert folder.name == "2026-12-11T19-00-00"
    assert (folder / "forecaster.joblib").is_file()
    assert read_metadata(folder)["created_at"] == "2026-12-11T19:00:00+00:00"
    assert latest_folder(tmp_path) is None  # saving does not promote


def test_first_model_is_always_promoted(tmp_path: Path) -> None:
    folder = save(tmp_path, 0.42, second=0)

    assert promote_if_better(tmp_path, folder) is True
    assert latest_folder(tmp_path) == folder
    assert not (tmp_path / f"{LATEST_FILE}.tmp").exists()


def test_only_a_more_accurate_model_replaces_latest(tmp_path: Path) -> None:
    current = save(tmp_path, 0.42, second=0)
    promote_if_better(tmp_path, current)

    worse = save(tmp_path, 0.50, second=1)
    assert promote_if_better(tmp_path, worse) is False
    assert latest_folder(tmp_path) == current

    better = save(tmp_path, 0.40, second=2)
    assert promote_if_better(tmp_path, better) is True
    assert latest_folder(tmp_path) == better


def test_load_latest_returns_the_promoted_model(tmp_path: Path) -> None:
    folder = save(tmp_path, 0.42, second=0)
    promote_if_better(tmp_path, folder)

    model, meta = load_latest(tmp_path)

    assert model == {"model": "mae=0.42"}
    assert meta["test_metrics"]["model"]["energy"]["mae"] == 0.42


def test_load_latest_without_a_model_says_what_to_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="'train' step"):
        load_latest(tmp_path)
