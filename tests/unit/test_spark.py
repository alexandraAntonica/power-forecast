import pytest
from pyspark.sql import SparkSession

from power_forecast.config.settings import SparkSettings
from power_forecast.spark import get_spark

pytestmark = pytest.mark.spark


def test_get_spark_always_uses_utc(spark: SparkSession) -> None:
    session = get_spark(SparkSettings(master="local[1]", shuffle_partitions=1))

    assert session.conf.get("spark.sql.session.timeZone") == "UTC"
    assert session.conf.get("spark.sql.shuffle.partitions") == "1"
