"""Request and response bodies of the HTTP API, validated with Pydantic."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, field_validator

MIN_READINGS = 60  # at least one complete hour
MAX_READINGS = 3 * 24 * 60  # three days


def _no_time_zone(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is not None:
        raise ValueError("timestamps must be clock time without a time zone, e.g. 2010-03-02T17:59:00")
    return value


class Reading(BaseModel):
    """One minute of meter data, with the same measurements as the dataset. Missing values are null."""

    model_config = ConfigDict(extra="forbid")
    # configDict is a dict with fixed set of allowed keys; here it forbids extra fields not defined in the model

    ts: datetime
    global_active_power: NonNegativeFloat | None = None  # kW
    global_reactive_power: NonNegativeFloat | None = None  # kVAr
    voltage: float | None = None  # V; implausible values are dropped in preprocessing
    global_intensity: NonNegativeFloat | None = None  # A
    sub_metering_1: NonNegativeFloat | None = None  # Wh in the minute, kitchen
    sub_metering_2: NonNegativeFloat | None = None  # Wh in the minute, laundry room
    sub_metering_3: NonNegativeFloat | None = None  # Wh in the minute, water heater + air conditioner

    _check_ts = field_validator("ts")(_no_time_zone)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # don't allow the user to send extra fields

    readings: list[Reading] = Field(min_length=MIN_READINGS, max_length=MAX_READINGS)


class AdviseRequest(ForecastRequest):
    """Which appliance to schedule; the optional fields override the configured values for this request."""

    appliance: str
    hours: float | None = None
    power_kw: float | None = None
    deadline: datetime | None = None
    subscribed_kva: int | None = None

    _check_deadline = field_validator("deadline")(_no_time_zone)


class Quantiles(BaseModel):
    """Null when there is no forecast for the hour (e.g. a gap in the data and no model)."""

    p10: float | None
    p50: float | None
    p90: float | None


class HourForecast(BaseModel):
    hour: datetime  # start of the forecast hour
    energy_kwh: Quantiles
    peak_kw: Quantiles


class ForecastResponse(BaseModel):
    forecast_from: datetime  # end of the last complete hour in the request
    model: str  # model folder name, or "baseline" when the fallback was used
    hours: list[HourForecast]


class RejectedStart(BaseModel):
    start: datetime
    reason: str


class AdviseResponse(BaseModel):
    appliance: str
    start: datetime | None
    end: datetime | None
    cost_eur: float | None
    cost_if_now_eur: float | None
    saving_eur: float | None
    reason: str | None  # why there is no recommendation
    rejected: list[RejectedStart]
    forecast_from: datetime
    model: str
