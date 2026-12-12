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


@pytest.fixture(scope="session")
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
    """The test env settings (config/test.yaml)."""
    monkeypatch.setenv("PF_CONFIG_DIR", str(CONFIG_DIR))
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()
