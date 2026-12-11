from pyspark.sql import SparkSession

from power_forecast.config.settings import SparkSettings


def get_spark(settings: SparkSettings, app_name: str = "power-forecast") -> SparkSession:
    """Create a local Spark session."""
    return (
        SparkSession.builder.master(settings.master)
        .appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.driver.memory", settings.driver_memory)
        .config("spark.sql.shuffle.partitions", str(settings.shuffle_partitions))
        .config("spark.ui.enabled", str(settings.ui_enabled).lower())
        .getOrCreate()
    )
