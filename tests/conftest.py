"""Shared pytest fixtures."""

import os
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from power_forecast.config.settings import Settings, SparkSettings, get_settings
from power_forecast.spark import get_spark

# PySpark converts Python datetimes using the machine's local time zone. Forcing UTC here
# keeps test timestamps identical on every machine.
os.environ["TZ"] = "UTC"
time.tzset()

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture(scope="session")  # share one spark session for all tests (no config needed, e.g. feature tests)
def spark() -> Iterator[SparkSession]:
    """One local Spark session shared by all tests."""
    session = get_spark(
        SparkSettings(master="local[1]", driver_memory="1g", shuffle_partitions=1), "power-forecast-tests"
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    """The test env settings (config/test.yaml). Tests that need the configs but no Spark. e.g. advice tests."""
    # monkeypatch is a pytest fixture that allows modifying environment
    # variables, attributes, etc., only for the duration of the test
    monkeypatch.setenv("PF_CONFIG_DIR", str(CONFIG_DIR))
    monkeypatch.setenv("APP_ENV", "test")  # to load config/test.yaml,
    # if we don't use monkeypatch, the environment variables would affect the whole test session
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()


# Why not one combined fixture? Then every test needing
# just the config would also start Spark, which is slow and unnecessary,
# given that not all tests require Spark, it's more efficient to keep the fixtures separate.
