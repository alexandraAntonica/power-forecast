from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from pyspark.sql import SparkSession

from power_forecast.api.service import (
    BASELINE,
    ForecastService,
    InsufficientDataError,
    baseline_forecast,
    complete_hours_end,
)
from power_forecast.config.settings import Settings
from power_forecast.features.feature_engineering import MAX_HORIZON
from power_forecast.models.model_store import promote_if_better, save_model
from power_forecast.schemas.api import Reading

T0 = datetime(2010, 3, 1, 16, 0)
COLUMNS = [f"{t}_{q}" for t in ("energy", "peak") for q in ("p10", "p50", "p90")]


def readings(minutes: int, power: float = 1.2) -> list[Reading]:
    return [
        Reading(
            ts=T0 + timedelta(minutes=i),
            global_active_power=power,
            global_reactive_power=0.1,
            voltage=235.0,
            global_intensity=5.0,
            sub_metering_1=0.0,
            sub_metering_2=1.0,
            sub_metering_3=0.0,
        )
        for i in range(minutes)
    ]


class FixedModel:
    """Stands in for the trained forecaster: the same value everywhere."""

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(dict.fromkeys(COLUMNS, 9.0), index=features.index)


class BrokenModel:
    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        raise RuntimeError("model file is corrupt")


# ---------- helpers ----------


def test_complete_hours_end() -> None:
    assert complete_hours_end(readings(120)) == datetime(2010, 3, 1, 18, 0)  # up to 17:59
    assert complete_hours_end(readings(90)) == datetime(2010, 3, 1, 17, 0)  # up to 17:29: 17:00 incomplete


def test_baseline_forecast_has_the_model_columns_and_a_cautious_peak_p90() -> None:
    features = pd.DataFrame(
        {
            "energy_same_hour_yesterday": [1.0],
            "peak_same_hour_yesterday": [2.0],
            "energy_mean_24h": [0.8],
            "peak_max_24h": [5.0],
        }
    )

    frame = baseline_forecast(features)

    assert list(frame.columns) == COLUMNS
    assert frame.loc[0, "energy_p10"] == frame.loc[0, "energy_p90"] == 1.0
    assert frame.loc[0, "peak_p50"] == 2.0
    assert frame.loc[0, "peak_p90"] == 5.0  # highest peak of the last 24 h


# ---------- forecasting ----------


@pytest.mark.spark
def test_forecast_with_a_model(spark: SparkSession) -> None:
    result = ForecastService(spark, FixedModel(), "2026-12-11T19-00-00").forecast(readings(26 * 60))

    assert result.model == "2026-12-11T19-00-00"
    assert result.forecast_from == datetime(2010, 3, 2, 18, 0)
    assert len(result.frame) == MAX_HORIZON
    assert list(result.frame.columns) == ["target_ts", *COLUMNS]
    assert result.frame["target_ts"].iloc[0] == pd.Timestamp("2010-03-02 18:00:00")
    assert (result.frame["energy_p50"] == 9.0).all()


@pytest.mark.spark
def test_forecast_without_a_model_uses_the_baseline(spark: SparkSession) -> None:
    result = ForecastService(spark, None).forecast(readings(26 * 60, power=1.2))

    assert result.model == BASELINE
    # Same hour yesterday: every hour used 1.2 kW, so every forecast is 1.2 kWh.
    assert result.frame["energy_p50"].tolist() == pytest.approx([1.2] * MAX_HORIZON)


@pytest.mark.spark
def test_failing_model_falls_back_to_the_baseline(spark: SparkSession) -> None:
    result = ForecastService(spark, BrokenModel(), "broken").forecast(readings(26 * 60))

    assert result.model == BASELINE


@pytest.mark.spark
def test_trailing_incomplete_hour_is_ignored(spark: SparkSession) -> None:
    result = ForecastService(spark, FixedModel(), "m").forecast(readings(26 * 60 + 30))

    assert result.forecast_from == datetime(2010, 3, 2, 18, 0)


def test_less_than_one_complete_hour_is_refused(spark: SparkSession) -> None:
    only_part_of_an_hour = [r.model_copy(update={"ts": r.ts + timedelta(minutes=10)}) for r in readings(30)]

    with pytest.raises(InsufficientDataError):
        ForecastService(spark, None).forecast(only_part_of_an_hour)


# ---------- loading ----------


@pytest.fixture
def settings_with_models(settings: Settings, tmp_path: Path) -> Settings:
    paths = settings.paths.model_copy(update={"models": tmp_path / "models"})
    return settings.model_copy(update={"paths": paths})


def test_from_settings_loads_the_latest_model(settings_with_models: Settings, spark: SparkSession) -> None:
    models = settings_with_models.paths.models
    folder = save_model(FixedModel(), {"test_metrics": {"model": {"energy": {"mae": 0.4}}}}, models)
    promote_if_better(models, folder)

    service = ForecastService.from_settings(settings_with_models, spark)

    assert service.model_name == folder.name
    assert isinstance(service.forecaster, FixedModel)


def test_from_settings_without_a_model_serves_the_baseline(settings_with_models: Settings, spark: SparkSession) -> None:
    service = ForecastService.from_settings(settings_with_models, spark)

    assert service.forecaster is None
    assert service.model_name == BASELINE
