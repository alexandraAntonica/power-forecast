"""Shared pytest fixtures."""

import os
import time
from collections.abc import Iterator

import pytest
from pyspark.sql import SparkSession

from power_forecast.config.settings import SparkSettings
from power_forecast.spark import get_spark

# PySpark converts Python datetimes using the machine's local time zone. Forcing UTC here
# keeps test timestamps identical on every machine (a laptop in CET, a CI runner in UTC).
os.environ["TZ"] = "UTC"
time.tzset()


@pytest.fixture(scope="session")
def spark() -> Iterator[SparkSession]:
    """One local Spark session shared by all tests (starting Spark takes a few seconds)."""
    session = get_spark(
        SparkSettings(master="local[1]", driver_memory="1g", shuffle_partitions=1), "power-forecast-tests"
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()
