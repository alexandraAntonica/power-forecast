"""Turn minute readings from a request into 24 hourly forecasts.
There is a fallback to the naive baseline when the model fails or is not available.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from power_forecast.cleaning.preprocessing import minutes_to_hourly
from power_forecast.config.settings import Settings
from power_forecast.features.feature_engineering import build_features
from power_forecast.models.baseline import seasonal_naive
from power_forecast.models.model_store import latest_folder, load_latest
from power_forecast.schemas.api import Reading

logger = logging.getLogger(__name__)

BASELINE = "baseline"
_TS_FORMAT = "yyyy-MM-dd HH:mm:ss"
_READING_SCHEMA = (
    "ts string, Global_active_power double, Global_reactive_power double, Voltage double, "
    "Global_intensity double, Sub_metering_1 double, Sub_metering_2 double, Sub_metering_3 double"
)


class InsufficientDataError(ValueError):
    """The request does not contain a complete hour of readings."""


@dataclass(frozen=True)
class Forecast:
    frame: pd.DataFrame  # target_ts plus energy_p10 ... peak_p90, one row per hour ahead
    forecast_from: datetime
    model: str


def baseline_forecast(features: pd.DataFrame) -> pd.DataFrame:
    """Fallback forecasts in the model's format.

    The baseline gives one value, used for P10, P50 and P90; only the peak P90 is raised to the
    highest peak of the last 24 hours, so the breaker check stays cautious without a model.
    """
    point = seasonal_naive(features)
    frame = pd.DataFrame(index=features.index)
    for q in ("p10", "p50", "p90"):
        frame[f"energy_{q}"] = point["energy_kwh"]
        frame[f"peak_{q}"] = point["peak_kw"]
    frame["peak_p90"] = point["peak_kw"].combine(features["peak_max_24h"], max)
    return frame[[f"{t}_{q}" for t in ("energy", "peak") for q in ("p10", "p50", "p90")]]


def complete_hours_end(readings: list[Reading]) -> datetime:
    """End of the last complete hour: readings up to 17:59 give 18:00; up to 17:30 give 17:00."""
    last = max(reading.ts for reading in readings) + timedelta(minutes=1)
    return last.replace(minute=0, second=0, microsecond=0)


class ForecastService:
    def __init__(self, spark: SparkSession, forecaster: Any | None, model_name: str = BASELINE) -> None:
        self.spark = spark
        self.forecaster = forecaster
        self.model_name = model_name if forecaster is not None else BASELINE

    @classmethod
    def from_settings(cls, settings: Settings, spark: SparkSession) -> "ForecastService":
        """Load the latest promoted model; without one, serve the baseline instead of failing."""
        try:
            forecaster, _ = load_latest(settings.paths.models)
        except FileNotFoundError:
            logger.warning("No trained model in %s: serving the baseline", settings.paths.models)
            return cls(spark, None)
        folder = latest_folder(settings.paths.models)
        name = folder.name if folder is not None else "unknown"
        logger.info("Loaded model %s", name)
        return cls(spark, forecaster, name)

    def forecast(self, readings: list[Reading]) -> Forecast:
        end = complete_hours_end(readings)
        kept = [r for r in readings if r.ts < end]
        if not kept:
            raise InsufficientDataError("the readings must contain at least one complete hour")
        features = self._features(kept)
        frame, model = self._predict(features)
        frame.insert(0, "target_ts", features["target_ts"])
        return Forecast(frame.reset_index(drop=True), end, model)

    def _features(self, readings: list[Reading]) -> pd.DataFrame:
        rows = [
            (
                r.ts.strftime("%Y-%m-%d %H:%M:%S"),
                r.global_active_power,
                r.global_reactive_power,
                r.voltage,
                r.global_intensity,
                r.sub_metering_1,
                r.sub_metering_2,
                r.sub_metering_3,
            )
            for r in readings
        ]
        # Timestamps travel as text: Spark parses them in its UTC session, so the machine's
        # time zone can never shift an hour.
        minutes = self.spark.createDataFrame(rows, _READING_SCHEMA).withColumn("ts", F.to_timestamp("ts", _TS_FORMAT))
        features = build_features(minutes_to_hourly(minutes), training=False)
        text_times = features.withColumn("ts", F.date_format("ts", _TS_FORMAT)).withColumn(
            "target_ts", F.date_format("target_ts", _TS_FORMAT)
        )
        frame = text_times.toPandas()
        frame["ts"] = pd.to_datetime(frame["ts"])
        frame["target_ts"] = pd.to_datetime(frame["target_ts"])
        return frame

    def _predict(self, features: pd.DataFrame) -> tuple[pd.DataFrame, str]:
        if self.forecaster is not None:
            try:
                return self.forecaster.predict(features), self.model_name
            except Exception:
                logger.exception("Model %s failed: answering with the baseline", self.model_name)
        return baseline_forecast(features), BASELINE
