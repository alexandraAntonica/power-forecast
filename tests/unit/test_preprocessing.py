from datetime import datetime, timedelta
from pathlib import Path

import pytest
from pyspark.sql import DataFrame, SparkSession

from power_forecast.cleaning.preprocessing import (
    ACTIVE_POWER,
    HOURLY_VALUE_COLUMNS,
    LAUNDRY,
    VOLTAGE,
    PreprocessingConfig,
    add_minute_columns,
    aggregate_hourly,
    apply_min_valid_minutes,
    complete_hourly_timeline,
    minutes_to_hourly,
    parse_timestamps,
    preprocess,
    read_raw,
    validate,
)

pytestmark = pytest.mark.spark

CONFIG = PreprocessingConfig()
T0 = datetime(2007, 1, 1, 10, 0)
MINUTE_SCHEMA = (
    "ts timestamp, Global_active_power double, Global_reactive_power double, Voltage double, "
    "Global_intensity double, Sub_metering_1 double, Sub_metering_2 double, Sub_metering_3 double"
)
HOURLY_SCHEMA = "ts timestamp, valid_minutes long, " + ", ".join(f"{name} double" for name in HOURLY_VALUE_COLUMNS)
RAW_HEADER = (
    "Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;"
    "Sub_metering_1;Sub_metering_2;Sub_metering_3"
)


def at(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


def minute(
    ts: datetime,
    power: float | None = 1.0,
    reactive: float | None = 0.0,
    voltage: float | None = 230.0,
    kitchen: float | None = 0.0,
    laundry: float | None = 0.0,
    heater: float | None = 0.0,
) -> tuple[datetime, float | None, float | None, float | None, float | None, float | None, float | None, float | None]:
    return (ts, power, reactive, voltage, 5.0, kitchen, laundry, heater)


def minutes_df(spark: SparkSession, rows: list[tuple[object, ...]]) -> DataFrame:
    return spark.createDataFrame(rows, MINUTE_SCHEMA)


def hourly_from(spark: SparkSession, rows: list[tuple[object, ...]]) -> DataFrame:
    """Steps 3-5 on minute rows, for tests of the hourly aggregation."""
    return aggregate_hourly(add_minute_columns(validate(minutes_df(spark, rows), CONFIG)))


def write_raw(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join([RAW_HEADER, *lines]) + "\n")
    return path


# ---------- reading and parsing ----------


def test_read_raw_turns_question_marks_into_nulls(spark: SparkSession, tmp_path: Path) -> None:
    raw = write_raw(
        tmp_path / "raw.txt",
        ["16/12/2006;17:24:00;4.216;0.418;234.840;18.400;0.000;1.000;17.000", "16/12/2006;17:25:00;?;?;?;?;?;?;?"],
    )

    rows = read_raw(spark, raw).collect()

    assert rows[0][ACTIVE_POWER] == pytest.approx(4.216)
    assert rows[1][ACTIVE_POWER] is None
    assert rows[1][VOLTAGE] is None


def test_parse_timestamps_reads_day_first_and_drops_bad_rows(spark: SparkSession) -> None:
    df = spark.createDataFrame(
        [("16/12/2006", "17:24:00", 1.0), ("1/2/2007", "00:00:00", 2.0), ("not a date", "17:24:00", 3.0)],
        "Date string, Time string, Global_active_power double",
    )

    out = parse_timestamps(df).orderBy("ts")
    rows = out.collect()

    assert [row["ts"] for row in rows] == [datetime(2006, 12, 16, 17, 24), datetime(2007, 2, 1, 0, 0)]
    assert "Date" not in out.columns
    assert "Time" not in out.columns


# ---------- validation ----------


def test_validate_keeps_the_fullest_duplicate(spark: SparkSession) -> None:
    empty_row = (at(0), None, None, None, None, None, None, None)
    df = minutes_df(spark, [empty_row, minute(at(0), power=2.0)])

    rows = validate(df, CONFIG).collect()

    assert len(rows) == 1
    assert rows[0][ACTIVE_POWER] == 2.0


def test_validate_nulls_impossible_values(spark: SparkSession) -> None:
    df = minutes_df(spark, [minute(at(0), power=-1.0, voltage=999.0, laundry=-3.0), minute(at(1), voltage=230.0)])

    rows = validate(df, CONFIG).orderBy("ts").collect()

    assert rows[0][ACTIVE_POWER] is None
    assert rows[0][VOLTAGE] is None
    assert rows[0][LAUNDRY] is None
    assert rows[1][VOLTAGE] == 230.0


# ---------- per-minute columns ----------


def test_add_minute_columns_computes_unmetered_load_and_power_factor(spark: SparkSession) -> None:
    # 3 kW for one minute = 50 Wh; the sub-meters account for 30 Wh, so 20 Wh is unmetered.
    df = minutes_df(
        spark,
        [
            minute(at(0), power=3.0, reactive=4.0, kitchen=10.0, laundry=5.0, heater=15.0),
            minute(at(1), power=0.0, reactive=0.0),
        ],
    )

    rows = add_minute_columns(df).orderBy("ts").collect()

    assert rows[0]["unmetered_wh"] == pytest.approx(20.0)
    assert rows[0]["power_factor"] == pytest.approx(0.6)  # 3 / sqrt(3² + 4²)
    assert rows[1]["power_factor"] is None  # no power at all: undefined, not a division by zero


# ---------- hourly aggregation ----------


def test_hourly_energy_is_mean_power_times_one_hour(spark: SparkSession) -> None:
    rows = [minute(at(i), power=2.0) for i in range(60)]

    hour = hourly_from(spark, rows).collect()[0]

    assert hour["ts"] == T0
    assert hour["energy_kwh"] == pytest.approx(2.0)
    assert hour["valid_minutes"] == 60


def test_missing_minutes_do_not_lower_hourly_totals(spark: SparkSession) -> None:
    rows = [minute(at(i), power=2.0, kitchen=1.0) for i in range(30)]
    rows.append(minute(at(30), power=5.0, kitchen=1.0))

    hour = hourly_from(spark, rows).collect()[0]

    assert hour["valid_minutes"] == 31
    assert hour["energy_kwh"] == pytest.approx((30 * 2.0 + 5.0) / 31)
    assert hour["peak_kw"] == 5.0
    assert hour["kitchen_wh"] == pytest.approx(60.0)  # 1 Wh per minute -> 60 Wh per hour, not 31


# ---------- 45-minute rule and timeline ----------


def test_apply_min_valid_minutes_empties_hours_with_too_little_data(spark: SparkSession) -> None:
    values = [1.0] * len(HOURLY_VALUE_COLUMNS)
    df = spark.createDataFrame([(T0, 50, *values), (T0 + timedelta(hours=1), 40, *values)], HOURLY_SCHEMA)

    rows = apply_min_valid_minutes(df, minimum=45).orderBy("ts").collect()

    assert all(rows[0][name] == 1.0 for name in HOURLY_VALUE_COLUMNS)
    assert all(rows[1][name] is None for name in HOURLY_VALUE_COLUMNS)
    assert rows[1]["valid_minutes"] == 40  # the count itself is kept


def test_complete_hourly_timeline_adds_missing_hours(spark: SparkSession) -> None:
    values = [1.0] * len(HOURLY_VALUE_COLUMNS)
    df = spark.createDataFrame([(T0, 60, *values), (T0 + timedelta(hours=3), 60, *values)], HOURLY_SCHEMA)

    rows = complete_hourly_timeline(df).collect()

    assert [row["ts"] for row in rows] == [T0 + timedelta(hours=h) for h in range(4)]
    assert rows[1]["valid_minutes"] == 0
    assert rows[1]["energy_kwh"] is None


def test_complete_hourly_timeline_handles_empty_input(spark: SparkSession) -> None:
    df = spark.createDataFrame([], HOURLY_SCHEMA)

    assert complete_hourly_timeline(df).count() == 0


# ---------- whole pipeline ----------


def test_minutes_to_hourly_end_to_end(spark: SparkSession) -> None:
    rows = [minute(at(i), power=1.0) for i in range(60)]  # 10:00 complete
    rows += [minute(at(60 + i), power=1.0) for i in range(40)]  # 11:00 only 40 minutes
    rows += [minute(at(180 + i), power=3.0) for i in range(60)]  # 12:00 missing, 13:00 complete

    hours = minutes_to_hourly(minutes_df(spark, rows)).collect()  # default config: 45-minute rule

    assert [row["valid_minutes"] for row in hours] == [60, 40, 0, 60]
    assert [row["energy_kwh"] for row in hours] == [pytest.approx(1.0), None, None, pytest.approx(3.0)]


def test_preprocess_writes_parquet_and_returns_it(spark: SparkSession, tmp_path: Path) -> None:
    raw = write_raw(
        tmp_path / "raw.txt",
        [f"16/12/2006;17:{m:02d}:00;2.0;0.1;234.0;9.0;0.0;1.0;17.0" for m in range(50)],
    )
    output = tmp_path / "hourly.parquet"

    hourly = preprocess(spark, raw, output, CONFIG)

    assert output.exists()
    rows = hourly.collect()
    assert len(rows) == 1
    assert rows[0]["energy_kwh"] == pytest.approx(2.0)


def test_config_defaults_are_the_project_decisions() -> None:
    config = PreprocessingConfig()

    assert config.min_valid_minutes == 45
    assert (config.min_voltage, config.max_voltage) == (180.0, 260.0)
