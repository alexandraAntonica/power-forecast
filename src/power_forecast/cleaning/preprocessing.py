"""Turn the raw minute-level UCI file into a complete hourly table.

Pipeline:

1. read_raw                   read the ';'-separated file; '?' becomes null
2. parse_timestamps           join 'Date' + 'Time' into one 'ts' column
3. validate                   drop duplicate timestamps, null impossible values
4. add_minute_columns         unmetered load and power factor
5. aggregate_hourly           minute -> hour
6. apply_min_valid_minutes    empty the values of hours with too little data
7. complete_hourly_timeline   add a row for every missing hour
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

logger = logging.getLogger(__name__)

RAW_TIMESTAMP_FORMAT = "d/M/yyyy HH:mm:ss"
MINUTES_PER_HOUR = 60
WH_PER_KW_MINUTE = 1000 / MINUTES_PER_HOUR  # running 1 kW for one minute produces 1000/60 Wh

ACTIVE_POWER = "Global_active_power"  # kW, averaged over the minute
REACTIVE_POWER = "Global_reactive_power"  # kVAr
VOLTAGE = "Voltage"  # V
INTENSITY = "Global_intensity"  # A
KITCHEN = "Sub_metering_1"  # Wh in the minute
LAUNDRY = "Sub_metering_2"  # Wh in the minute
HEATER = "Sub_metering_3"  # Wh in the minute (water heater + air conditioner)

MEASUREMENT_COLUMNS = (ACTIVE_POWER, REACTIVE_POWER, VOLTAGE, INTENSITY, KITCHEN, LAUNDRY, HEATER)
NON_NEGATIVE_COLUMNS = (ACTIVE_POWER, REACTIVE_POWER, INTENSITY, KITCHEN, LAUNDRY, HEATER)

RAW_SCHEMA = T.StructType(
    [
        T.StructField("Date", T.StringType()),
        T.StructField("Time", T.StringType()),
        *[T.StructField(name, T.DoubleType()) for name in MEASUREMENT_COLUMNS],
    ]
)

HOURLY_VALUE_COLUMNS = (
    "energy_kwh",
    "peak_kw",
    "kitchen_wh",
    "laundry_wh",
    "heater_wh",
    "unmetered_wh",
    "power_factor_mean",
    "voltage_mean",
)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Settings for preprocessing."""

    min_valid_minutes: int = 45
    min_voltage: float = 180.0
    max_voltage: float = 260.0


def read_raw(spark: SparkSession, path: Path | str) -> DataFrame:
    """Read the raw UCI file with an explicit schema; `?` markers become null."""
    return spark.read.csv(str(path), sep=";", header=True, schema=RAW_SCHEMA, nullValue="?")


def parse_timestamps(df: DataFrame) -> DataFrame:
    """Replace `Date` and `Time` with one `ts` timestamp; drop rows that don't parse."""
    ts = F.try_to_timestamp(F.concat_ws(" ", F.col("Date"), F.col("Time")), F.lit(RAW_TIMESTAMP_FORMAT))
    return df.withColumn("ts", ts).drop("Date", "Time").filter(F.col("ts").isNotNull())


def keep_fullest_row(df: DataFrame) -> DataFrame:
    """Keep one row per timestamp: the one with the most filled-in values (ties: highest active power)."""
    # Count the measurements each row has
    filled_count = F.lit(0)
    for name in MEASUREMENT_COLUMNS:
        filled_count = filled_count + F.col(name).isNotNull().cast("int")

    # Within each timestamp, number the rows from best to worst and keep number 1.
    best_first = Window.partitionBy("ts").orderBy(filled_count.desc(), F.col(ACTIVE_POWER).desc_nulls_last())
    ranked = df.withColumn("rank", F.row_number().over(best_first))
    return ranked.filter(F.col("rank") == 1).drop("rank")


def null_impossible_values(df: DataFrame, config: PreprocessingConfig) -> DataFrame:
    """Set physically impossible values to null: negative readings, and voltage outside the allowed range."""
    columns = [F.col("ts")]
    for name in NON_NEGATIVE_COLUMNS:
        # F.when without .otherwise() gives null when the condition is false.
        columns.append(F.when(F.col(name) >= 0, F.col(name)).alias(name))

    plausible_voltage = F.col(VOLTAGE).between(config.min_voltage, config.max_voltage)
    columns.append(F.when(plausible_voltage, F.col(VOLTAGE)).alias(VOLTAGE))
    return df.select(*columns)


def validate(df: DataFrame, config: PreprocessingConfig) -> DataFrame:
    """Keep one row per timestamp and set physically impossible values to null."""
    return null_impossible_values(keep_fullest_row(df), config)


def add_minute_columns(df: DataFrame) -> DataFrame:
    """Add per-minute columns that can only be computed before aggregating to hours."""
    active, reactive = F.col(ACTIVE_POWER), F.col(REACTIVE_POWER)
    apparent = F.sqrt(active * active + reactive * reactive)
    metered_wh = F.col(KITCHEN) + F.col(LAUNDRY) + F.col(HEATER)
    return df.withColumn("unmetered_wh", active * WH_PER_KW_MINUTE - metered_wh).withColumn(
        "power_factor",
        F.when(apparent > 0, active / apparent),
        # the power factor is the share of useful power (active) over total power (apparent)
    )


def _wh_per_hour(name: str) -> Column:
    """Mean per-minute Wh scaled to a full hour, so missing minutes don't lower the total."""
    return F.avg(name) * MINUTES_PER_HOUR


def aggregate_hourly(df: DataFrame) -> DataFrame:
    """Aggregate minutes to hours. Energy is mean kW x 1 h."""
    return df.groupBy(F.date_trunc("hour", F.col("ts")).alias("ts")).agg(
        F.avg(ACTIVE_POWER).alias("energy_kwh"),  # energy used in one hour
        F.max(ACTIVE_POWER).alias("peak_kw"),  # peak power in the hour
        F.count(ACTIVE_POWER).alias("valid_minutes"),  # how many minutes have a value
        _wh_per_hour(KITCHEN).alias("kitchen_wh"),  # kitchen energy in Wh
        _wh_per_hour(LAUNDRY).alias("laundry_wh"),  # laundry energy in Wh
        _wh_per_hour(HEATER).alias("heater_wh"),  # heater energy in Wh
        _wh_per_hour("unmetered_wh").alias("unmetered_wh"),  # rest of the house energy in Wh
        F.avg("power_factor").alias("power_factor_mean"),  # mean power factor in the hour
        F.avg(VOLTAGE).alias("voltage_mean"),  # mean voltage in the hour
    )


def apply_min_valid_minutes(df: DataFrame, minimum: int) -> DataFrame:
    """Set every value of an hour with fewer than 'minimum' valid minutes to null."""
    enough = F.col("valid_minutes") >= minimum
    values = [F.when(enough, F.col(name)).alias(name) for name in HOURLY_VALUE_COLUMNS]
    return df.select("ts", "valid_minutes", *values)


def complete_hourly_timeline(df: DataFrame) -> DataFrame:
    """Add an empty row for every missing hour between the first and last hour.
    Need this to ensure that the hourly timeline is continuous, even if some hours have no data.
    """
    bounds = df.agg(F.min("ts").alias("first_hour"), F.max("ts").alias("last_hour"))
    every_hour = bounds.select(F.explode(F.sequence("first_hour", "last_hour", F.expr("INTERVAL 1 HOUR"))).alias("ts"))
    return every_hour.join(df, on="ts", how="left").fillna(0, subset=["valid_minutes"]).orderBy("ts")


def minutes_to_hourly(df: DataFrame, config: PreprocessingConfig | None = None) -> DataFrame:
    """Run steps 3-7: minute rows with a `ts` column in, complete hourly table out."""
    config = config or PreprocessingConfig()
    df = validate(df, config)
    df = add_minute_columns(df)
    df = aggregate_hourly(df)
    df = apply_min_valid_minutes(df, config.min_valid_minutes)
    return complete_hourly_timeline(df)


def preprocess(
    spark: SparkSession,
    raw_path: Path | str,
    output_path: Path | str,
    config: PreprocessingConfig | None = None,
) -> DataFrame:
    """Read the raw file, build the hourly table, write it as Parquet and return it."""
    hourly = minutes_to_hourly(parse_timestamps(read_raw(spark, raw_path)), config)
    hourly.write.mode("overwrite").parquet(str(output_path))
    logger.info("Wrote hourly table to %s", output_path)
    return hourly
