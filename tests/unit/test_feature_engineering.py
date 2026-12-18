from datetime import datetime, timedelta

import pytest
from pyspark.sql import DataFrame, Row, SparkSession

from power_forecast.cleaning.preprocessing import HOURLY_VALUE_COLUMNS
from power_forecast.features.feature_engineering import (
    FEATURE_COLUMNS,
    MAX_HORIZON,
    TARGET_COLUMNS,
    add_calendar_features,
    add_recent_features,
    build_features,
    expand_horizons,
)

pytestmark = pytest.mark.spark

T0 = datetime(2007, 1, 1, 0, 0)  # a Monday
HOURLY_SCHEMA = "ts timestamp, valid_minutes long, " + ", ".join(f"{name} double" for name in HOURLY_VALUE_COLUMNS)


def hour(index: int) -> datetime:
    return T0 + timedelta(hours=index)


def hourly_df(spark: SparkSession, hours: int, **overrides: dict[int, float | None]) -> DataFrame:
    """Hourly table like preprocessing makes. Energy = hour index, peak = 2 x index, others 1.0.

    ``overrides`` maps a column to {hour index: value}, e.g. ``energy_kwh={5: None}``.
    """
    rows = []
    for i in range(hours):
        values: dict[str, float | None] = dict.fromkeys(HOURLY_VALUE_COLUMNS, 1.0)
        values.update(energy_kwh=float(i), peak_kw=2.0 * i)
        for column, by_index in overrides.items():
            if i in by_index:
                values[column] = by_index[i]
        rows.append((hour(i), 60, *(values[name] for name in HOURLY_VALUE_COLUMNS)))
    return spark.createDataFrame(rows, HOURLY_SCHEMA)


def row_at(df: DataFrame, index: int) -> Row:
    return df.filter(df.ts == hour(index)).collect()[0]


# ---------- recent features ----------


def test_lags_look_back_from_the_current_hour(spark: SparkSession) -> None:
    row = row_at(add_recent_features(hourly_df(spark, 10)), 4)

    assert (row["energy_lag_1h"], row["energy_lag_2h"], row["energy_lag_3h"]) == (4.0, 3.0, 2.0)
    assert row["peak_lag_1h"] == 8.0


def test_rolling_statistics_cover_the_last_24_hours(spark: SparkSession) -> None:
    row = row_at(add_recent_features(hourly_df(spark, 30)), 29)  # window = hours 6..29

    assert row["energy_mean_24h"] == pytest.approx(sum(range(6, 30)) / 24)
    assert row["peak_max_24h"] == 58.0


def test_constant_series_has_zero_spread(spark: SparkSession) -> None:
    # checks the rolling 24-hour features on the simplest possible input: a household that uses exactly
    # the same energy every hour
    # a constant series should have zero standard deviation over the rolling window
    df = hourly_df(spark, 24, energy_kwh=dict.fromkeys(range(24), 1.5))

    row = row_at(add_recent_features(df), 23)

    assert row["energy_mean_24h"] == pytest.approx(1.5)
    assert row["energy_std_24h"] == pytest.approx(0.0)


def test_missing_hours_do_not_lower_24h_totals(spark: SparkSession) -> None:
    # 1 Wh every hour, but 12 of the 24 hours are missing: the total still counts as 24 Wh.
    df = hourly_df(spark, 24, kitchen_wh=dict.fromkeys(range(0, 24, 2), None))

    row = row_at(add_recent_features(df), 23)

    assert row["kitchen_wh_24h"] == pytest.approx(24.0)


def test_lag_pointing_at_a_missing_hour_is_null(spark: SparkSession) -> None:
    df = hourly_df(spark, 10, energy_kwh={3: None})

    assert row_at(add_recent_features(df), 4)["energy_lag_2h"] is None


# ---------- horizons and calendar ----------


def test_expand_horizons_makes_one_row_per_hour_ahead(spark: SparkSession) -> None:
    df = spark.createDataFrame([(T0,)], "ts timestamp")

    rows = expand_horizons(df).orderBy("horizon").collect()

    assert [r["horizon"] for r in rows] == list(range(1, MAX_HORIZON + 1))
    assert [r["target_ts"] for r in rows] == [hour(h) for h in range(1, MAX_HORIZON + 1)]


def test_calendar_features_describe_the_target_hour(spark: SparkSession) -> None:
    monday_8 = datetime(2007, 1, 1, 8)
    saturday_23 = datetime(2007, 1, 6, 23)
    df = spark.createDataFrame([(monday_8,), (saturday_23,)], "target_ts timestamp")

    rows = add_calendar_features(df).orderBy("target_ts").collect()

    assert (rows[0]["hour"], rows[0]["day_of_week"], rows[0]["is_weekend"], rows[0]["month"]) == (8, 0, 0, 1)
    assert (rows[1]["hour"], rows[1]["day_of_week"], rows[1]["is_weekend"]) == (23, 5, 1)


# ---------- whole build ----------


def test_training_build_has_features_targets_and_seasonal_lag(spark: SparkSession) -> None:
    features = build_features(hourly_df(spark, 72), training=True)
    row = features.filter((features.ts == hour(30)) & (features.horizon == 5)).collect()[0]

    assert features.columns == ["ts", "target_ts", *FEATURE_COLUMNS, *TARGET_COLUMNS]
    assert row["target_ts"] == hour(35)
    assert row["target_energy_kwh"] == 35.0
    assert row["energy_same_hour_yesterday"] == 11.0  # hour 35 - 24
    assert row["peak_same_hour_yesterday"] == 22.0


def test_target_of_a_missing_hour_is_null(spark: SparkSession) -> None:
    features = build_features(hourly_df(spark, 48, energy_kwh={30: None}), training=True)
    row = features.filter((features.ts == hour(29)) & (features.horizon == 1)).collect()[0]

    assert row["target_energy_kwh"] is None


def test_inference_build_forecasts_from_the_latest_hour_only(spark: SparkSession) -> None:
    features = build_features(hourly_df(spark, 26), training=False)
    rows = features.collect()

    assert len(rows) == MAX_HORIZON
    assert {r["ts"] for r in rows} == {hour(25)}
    assert not set(TARGET_COLUMNS) & set(features.columns)


def test_no_leakage_and_same_features_in_training_and_api(spark: SparkSession) -> None:
    """Features at hour 40 must not depend on anything after hour 40.

    The API sees data only up to hour 40; training sees 30 more hours with different values.
    Both must produce identical features for hour 40.
    """
    full_history = hourly_df(spark, 72, energy_kwh={i: 100.0 + i for i in range(41, 72)})
    api_input = full_history.filter(full_history.ts <= hour(40))

    training = build_features(full_history, training=True).filter(f"ts = '{hour(40)}'")
    api = build_features(api_input, training=False)

    assert training.select(*FEATURE_COLUMNS).collect() == api.select(*FEATURE_COLUMNS).collect()
