"""Shared pytest fixtures."""

import os
import time
from collections.abc import Iterator

import pytest
from pyspark.sql import SparkSession

# PySpark converts Python datetimes using the machine's local time zone. Forcing UTC here
# keeps test timestamps identical on every machine (a laptop in CET, a CI runner in UTC).
os.environ["TZ"] = "UTC"
time.tzset()


@pytest.fixture(scope="session")
def spark() -> Iterator[SparkSession]:
    """One local Spark session shared by all tests (starting Spark takes a few seconds)."""
    session = (
        SparkSession.builder.master("local[1]")
        .appName("power-forecast-tests")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()
