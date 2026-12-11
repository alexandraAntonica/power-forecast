"""Run the data pipeline one step at a time: ``python -m power_forecast.pipeline <step>``.

Steps, in order: ``download`` -> ``preprocess`` -> ``features`` (or ``all``). Each step reads the
previous step's output from disk and writes its own, so a failed step can be rerun on its own.
All paths come from the settings of the current ``APP_ENV``. Airflow runs each step as one task
in the trainer image; locally, ``make dataset`` runs them all.
"""

import argparse
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from power_forecast.cleaning.preprocessing import preprocess
from power_forecast.config.settings import Settings, get_settings
from power_forecast.features.feature_engineering import build_features
from power_forecast.io.download import download_file, extract_zip
from power_forecast.spark import get_spark

logger = logging.getLogger(__name__)

STEPS = ("download", "preprocess", "features")


def _require(path: Path, step: str) -> None:
    """Fail early with a clear message when the previous step's output is missing."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the '{step}' step first")


def run_download(settings: Settings) -> Path:
    """Download the dataset (with checksum and retries) and unzip it next to the raw file path."""
    paths = settings.paths
    archive = download_file(settings.dataset.url, paths.raw_zip, settings.dataset.sha256)
    extract_zip(archive, paths.raw_file.parent)
    if not paths.raw_file.is_file():
        raise FileNotFoundError(f"{paths.raw_file.name} was not found in {archive}")
    return paths.raw_file


def run_preprocessing(settings: Settings, spark: SparkSession) -> DataFrame:
    """Raw minute file -> complete hourly table (Parquet)."""
    _require(settings.paths.raw_file, "download")
    return preprocess(spark, settings.paths.raw_file, settings.paths.hourly)


def run_feature_engineering(settings: Settings, spark: SparkSession) -> DataFrame:
    """Hourly table -> training feature table with targets (Parquet)."""
    paths = settings.paths
    _require(paths.hourly, "preprocess")
    features = build_features(spark.read.parquet(str(paths.hourly)), training=True)
    features.write.mode("overwrite").parquet(str(paths.features))
    logger.info("Wrote feature table to %s", paths.features)
    return spark.read.parquet(str(paths.features))


def run_step(step: str, settings: Settings, spark_factory: Callable[[], SparkSession]) -> None:
    """Run one step. Spark is only started for the steps that need it."""
    if step == "download":
        run_download(settings)
    elif step == "preprocess":
        run_preprocessing(settings, spark_factory())
    elif step == "features":
        run_feature_engineering(settings, spark_factory())
    else:
        raise ValueError(f"Unknown step {step!r}; expected one of {STEPS}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m power_forecast.pipeline", description=__doc__)
    parser.add_argument("step", choices=[*STEPS, "all"], help="the step to run, or 'all' for every step in order")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    for step in STEPS if args.step == "all" else (args.step,):
        logger.info("Running step '%s' (APP_ENV=%s)", step, settings.env)
        run_step(step, settings, lambda: get_spark(settings.spark, "power-forecast-pipeline"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
