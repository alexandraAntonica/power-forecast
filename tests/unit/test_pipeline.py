import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from power_forecast import pipeline
from power_forecast.config.settings import PathsSettings, Settings, get_settings
from power_forecast.features.feature_engineering import MAX_HORIZON
from power_forecast.models import train
from power_forecast.models.model_store import latest_folder, read_metadata
from tests.unit.test_train import TINY_CANDIDATES, synthetic_features

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
RAW_HEADER = (
    "Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;"
    "Sub_metering_1;Sub_metering_2;Sub_metering_3"
)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Settings]:
    """Test settings whose paths all point into a temporary folder."""
    monkeypatch.setenv("PF_CONFIG_DIR", str(CONFIG_DIR))
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()
    paths = PathsSettings(
        raw_zip=tmp_path / "raw" / "hpc.zip",
        raw_file=tmp_path / "raw" / "household_power_consumption.txt",
        hourly=tmp_path / "interim" / "hourly.parquet",
        features=tmp_path / "processed" / "features.parquet",
        models=tmp_path / "models",
    )
    yield get_settings().model_copy(update={"paths": paths})
    get_settings.cache_clear()


def raw_lines(hours: int) -> list[str]:
    """Minute readings for ``hours`` complete hours starting 16/12/2006 00:00."""
    return [f"16/12/2006;{h:02d}:{m:02d}:00;1.5;0.1;234.0;6.4;0.0;1.0;17.0" for h in range(hours) for m in range(60)]


def make_zip(path: Path, member: str, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(member, "\n".join([RAW_HEADER, *lines]) + "\n")
    return path


# ---------- download ----------


def test_run_download_fetches_and_unzips(settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = make_zip(tmp_path / "source.zip", "household_power_consumption.txt", raw_lines(1))
    calls: list[tuple[str, Path, str]] = []

    def fake_download(url: str, dest: Path, expected_sha256: str) -> Path:
        calls.append((url, dest, expected_sha256))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read_bytes())
        return dest

    monkeypatch.setattr(pipeline, "download_file", fake_download)

    raw_file = pipeline.run_download(settings)

    assert raw_file == settings.paths.raw_file
    assert raw_file.read_text().startswith("Date;Time")
    assert calls == [(settings.dataset.url, settings.paths.raw_zip, settings.dataset.sha256)]


def test_run_download_fails_if_the_zip_lacks_the_data_file(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = make_zip(tmp_path / "source.zip", "something_else.txt", [])
    monkeypatch.setattr(pipeline, "download_file", lambda url, dest, sha: source)

    with pytest.raises(FileNotFoundError, match=r"household_power_consumption\.txt"):
        pipeline.run_download(settings)


# ---------- Spark steps ----------


def test_steps_need_the_previous_output(settings: Settings, spark: SparkSession) -> None:
    with pytest.raises(FileNotFoundError, match="'download' step"):
        pipeline.run_preprocessing(settings, spark)
    with pytest.raises(FileNotFoundError, match="'preprocess' step"):
        pipeline.run_feature_engineering(settings, spark)


@pytest.mark.spark
def test_preprocess_then_features_write_both_tables(settings: Settings, spark: SparkSession) -> None:
    hours = 3
    settings.paths.raw_file.parent.mkdir(parents=True)
    settings.paths.raw_file.write_text("\n".join([RAW_HEADER, *raw_lines(hours)]) + "\n")

    hourly = pipeline.run_preprocessing(settings, spark)
    features = pipeline.run_feature_engineering(settings, spark)

    assert settings.paths.hourly.exists()
    assert settings.paths.features.exists()
    assert hourly.count() == hours
    assert features.count() == hours * MAX_HORIZON


# ---------- training ----------


def test_run_training_saves_and_promotes_a_model(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "CANDIDATES", TINY_CANDIDATES)
    settings.paths.features.parent.mkdir(parents=True)
    synthetic_features().to_parquet(settings.paths.features)

    folder = pipeline.run_training(settings)

    assert latest_folder(settings.paths.models) == folder
    meta = read_metadata(folder)
    assert meta["app_env"] == "test"
    assert meta["dataset_sha256"] == settings.dataset.sha256
    assert meta["best_candidate"] in TINY_CANDIDATES


def test_training_needs_the_feature_table(settings: Settings) -> None:
    with pytest.raises(FileNotFoundError, match="'features' step"):
        pipeline.run_training(settings)


# ---------- dispatch and command line ----------


def test_run_step_starts_spark_only_when_needed(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[str] = []
    monkeypatch.setattr(pipeline, "run_download", lambda s: ran.append("download"))
    monkeypatch.setattr(pipeline, "run_preprocessing", lambda s, spark: ran.append(f"preprocess:{spark}"))
    monkeypatch.setattr(pipeline, "run_feature_engineering", lambda s, spark: ran.append(f"features:{spark}"))
    monkeypatch.setattr(pipeline, "run_training", lambda s: ran.append("train"))
    started: list[str] = []

    def spark_factory() -> str:
        started.append("spark")
        return "session"

    for step in pipeline.STEPS:
        pipeline.run_step(step, settings, spark_factory)  # type: ignore[arg-type]

    assert ran == ["download", "preprocess:session", "features:session", "train"]
    assert started == ["spark", "spark"]  # not for download or train


def test_run_step_rejects_unknown_steps(settings: Settings) -> None:
    with pytest.raises(ValueError, match="Unknown step"):
        pipeline.run_step("deploy", settings, lambda: None)  # type: ignore[arg-type,return-value]


@pytest.mark.parametrize(("argument", "expected"), [("features", ["features"]), ("all", list(pipeline.STEPS))])
def test_main_runs_the_requested_steps(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, argument: str, expected: list[str]
) -> None:
    ran: list[str] = []
    monkeypatch.setattr(pipeline, "run_step", lambda step, s, factory: ran.append(step))

    assert pipeline.main([argument]) == 0
    assert ran == expected


def test_main_passes_a_working_spark_factory(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    sessions: list[object] = []
    monkeypatch.setattr(pipeline, "get_spark", lambda spark_settings, name: f"spark:{spark_settings.master}")
    monkeypatch.setattr(pipeline, "run_step", lambda step, s, factory: sessions.append(factory()))

    pipeline.main(["preprocess"])

    assert sessions == ["spark:local[1]"]  # from config/test.yaml


def test_main_rejects_unknown_steps(settings: Settings) -> None:
    with pytest.raises(SystemExit):
        pipeline.main(["deploy"])
