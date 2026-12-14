"""Build model features from the complete hourly table made by preprocessing.

Time words used here:

* 'ts' - start of the most recent complete hour. The forecast is made at the end of
  that hour ("now"), so everything up to and including hour 'ts' is known.
* 'target_ts' - start of the hour being forecast: 'ts + horizon' hours, horizon 1-24.

Recent features look back from 'ts'; calendar features and the seasonal lag look at
'target_ts'. Because the horizon is at most 24 hours, 'target_ts - 24 h' is never
later than 'ts', so no feature uses information from after "now".

The same code runs in training (every hour of history) and in the API (only the latest
hour of the request). The rolling windows count rows, which equals hours only because
preprocessing returns a timeline with every hour present.
"""

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.window import WindowSpec

MAX_HORIZON = 24
ROLLING_HOURS = 24
SECONDS_PER_HOUR = 3600

CALENDAR_FEATURES = ("hour", "day_of_week", "is_weekend", "month")
RECENT_FEATURES = (
    "energy_lag_1h",
    "energy_lag_2h",
    "energy_lag_3h",
    "peak_lag_1h",
    "energy_mean_24h",
    "energy_std_24h",
    "peak_max_24h",
    "kitchen_wh_24h",
    "laundry_wh_24h",
    "heater_wh_24h",
    "unmetered_wh_24h",
    "power_factor_mean_24h",
    "voltage_mean_24h",
)
SEASONAL_FEATURES = ("energy_same_hour_yesterday", "peak_same_hour_yesterday")
FEATURE_COLUMNS = ("horizon", *CALENDAR_FEATURES, *RECENT_FEATURES, *SEASONAL_FEATURES)
TARGET_COLUMNS = ("target_energy_kwh", "target_peak_kw")


def _hours_later(ts: str, hours: Column | int) -> Column:
    """Timestamp 'hours' after 'ts', computed on unix time."""
    return F.timestamp_seconds(F.unix_seconds(F.col(ts)) + F.lit(hours) * SECONDS_PER_HOUR)


def _per_24h(name: str, window: WindowSpec) -> Column:
    """Average consumption per hour over the window scaled to 24 hours, so missing hours don't lower the total."""
    return F.avg(name).over(window) * ROLLING_HOURS  # possible because avg() from Spark ignores nulls


def add_recent_features(hourly: DataFrame) -> DataFrame:
    """Add features that look back from each hour 'ts': lags, 24 h statistics, appliances."""
    by_time = Window.orderBy("ts")
    last_24h = by_time.rowsBetween(-(ROLLING_HOURS - 1), Window.currentRow)
    return (
        hourly.withColumn("energy_lag_1h", F.col("energy_kwh"))  # energy used in the hour that just ended
        # energy used one and two hours ago
        .withColumn("energy_lag_2h", F.lag("energy_kwh", 1).over(by_time))
        .withColumn("energy_lag_3h", F.lag("energy_kwh", 2).over(by_time))
        # Peak power in the hour that just ended
        .withColumn("peak_lag_1h", F.col("peak_kw"))
        # average of hourly energy in the last 24h
        .withColumn("energy_mean_24h", F.avg("energy_kwh").over(last_24h))
        # how much hourly energy varied in the last 24h (standard deviation)
        .withColumn("energy_std_24h", F.stddev_pop("energy_kwh").over(last_24h))
        # peak power in the last 24h
        .withColumn("peak_max_24h", F.max("peak_kw").over(last_24h))
        # energy used by kitchen in the last 24h scaled to 24h (sub_meter 1)
        .withColumn("kitchen_wh_24h", _per_24h("kitchen_wh", last_24h))
        # energy used by laundry room in the last 24h scaled to 24h (sub_meter 2)
        .withColumn("laundry_wh_24h", _per_24h("laundry_wh", last_24h))
        # energy used by water heater + AC in the last 24h scaled to 24h (sub_meter 3)
        .withColumn("heater_wh_24h", _per_24h("heater_wh", last_24h))
        # energy used by unmetered devices in the last 24h scaled to 24h (rest of the house)
        .withColumn("unmetered_wh_24h", _per_24h("unmetered_wh", last_24h))
        # average power factor in the last 24h
        .withColumn("power_factor_mean_24h", F.avg("power_factor_mean").over(last_24h))
        # average grid voltage in the last 24h (V)
        .withColumn("voltage_mean_24h", F.avg("voltage_mean").over(last_24h))
    )


def latest_hour(df: DataFrame) -> DataFrame:
    """Keep only the most recent hour because the API forecasts the next 24 hours from the end of the newest reading."""
    return df.orderBy(F.col("ts").desc()).limit(1)


def expand_horizons(df: DataFrame, max_horizon: int = MAX_HORIZON) -> DataFrame:
    """Turn each hour 'ts' into 'max_horizon' rows, one per hour ahead, with 'target_ts'."""
    horizons = df.sparkSession.range(1, max_horizon + 1).select(F.col("id").cast("int").alias("horizon"))
    return df.crossJoin(horizons).withColumn("target_ts", _hours_later("ts", F.col("horizon")))


def add_calendar_features(df: DataFrame) -> DataFrame:
    """Add hour, day of week (0 = Monday), weekend flag and month of 'target_ts'."""
    day_of_week = (F.dayofweek("target_ts") + 5) % 7  # Spark: 1 = Sunday ... 7 = Saturday
    return (
        df.withColumn("hour", F.hour("target_ts"))
        .withColumn("day_of_week", day_of_week)
        .withColumn("is_weekend", (day_of_week >= 5).cast("int"))
        .withColumn("month", F.month("target_ts"))
    )


def add_seasonal_lags(df: DataFrame, hourly: DataFrame) -> DataFrame:
    """Add energy and peak of the same hour one day before 'target_ts'."""
    yesterday = hourly.select(
        F.col("ts").alias("_yesterday_ts"),
        F.col("energy_kwh").alias("energy_same_hour_yesterday"),
        F.col("peak_kw").alias("peak_same_hour_yesterday"),
    )
    with_key = df.withColumn("_yesterday_ts", _hours_later("target_ts", -24))
    return with_key.join(yesterday, on="_yesterday_ts", how="left").drop("_yesterday_ts")


def add_targets(df: DataFrame, hourly: DataFrame) -> DataFrame:
    """Set the targets for training: add energy and peak of 'target_ts'. Missing hours stay null."""
    actuals = hourly.select(
        F.col("ts").alias("target_ts"),
        F.col("energy_kwh").alias("target_energy_kwh"),
        F.col("peak_kw").alias("target_peak_kw"),
    )
    return df.join(actuals, on="target_ts", how="left")


def build_features(hourly: DataFrame, training: bool, max_horizon: int = MAX_HORIZON) -> DataFrame:
    """Build one row per ('ts', horizon).

    Training: every hour of history, with targets. API (``training=False``): only the
    latest hour of the input, without targets.
    """
    df = add_recent_features(hourly).select("ts", *RECENT_FEATURES)
    if not training:
        df = latest_hour(df)
    df = expand_horizons(df, max_horizon)
    df = add_calendar_features(df)
    df = add_seasonal_lags(df, hourly)
    columns = ["ts", "target_ts", *FEATURE_COLUMNS]
    if training:
        df = add_targets(df, hourly)
        columns += TARGET_COLUMNS
    return df.select(*columns).orderBy("ts", "horizon")
