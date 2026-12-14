"""Flask API: ``/forecast``, ``/advise``, ``/health`` and ``/ready``.

Run with gunicorn: ``gunicorn "power_forecast.api.app:create_app()" --bind 0.0.0.0:8000``.
Every request body is validated with Pydantic; invalid input gets a 422 with the reasons,
never a crash (fault tolerance). Prometheus metrics are served at ``/metrics``.
"""

import logging
import math
from typing import Any

from flask import Flask, request
from flask.typing import ResponseReturnValue
from prometheus_client import CollectorRegistry, Counter
from prometheus_flask_exporter import PrometheusMetrics
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException

from power_forecast.api.service import BASELINE, Forecast, ForecastService, InsufficientDataError
from power_forecast.config.settings import ApplianceSettings, HouseholdSettings, Settings, get_settings
from power_forecast.scheduler.advise import advise
from power_forecast.schemas.api import (
    AdviseRequest,
    AdviseResponse,
    ForecastRequest,
    ForecastResponse,
    HourForecast,
    Quantiles,
    Reading,
    RejectedStart,
)
from power_forecast.spark import get_spark

logger = logging.getLogger(__name__)


class UnknownApplianceError(ValueError):
    pass


def _json_body() -> Any:
    body = request.get_json(silent=True)
    if body is None:
        raise ValueError("the request body must be JSON")
    return body


def _value(number: float) -> float | None:
    """NaN is not valid JSON: an hour without a forecast is sent as null."""
    return None if math.isnan(number) else float(number)


def _quantiles(row: Any, target: str) -> Quantiles:
    return Quantiles(**{q: _value(getattr(row, f"{target}_{q}")) for q in ("p10", "p50", "p90")})


def _hours(forecast: Forecast) -> list[HourForecast]:
    return [
        HourForecast(hour=row.target_ts, energy_kwh=_quantiles(row, "energy"), peak_kw=_quantiles(row, "peak"))
        for row in forecast.frame.itertuples(index=False)
    ]


def _appliance(body: AdviseRequest, settings: Settings) -> ApplianceSettings:
    configured = settings.appliances.get(body.appliance)
    if configured is None:
        known = ", ".join(sorted(settings.appliances))
        raise UnknownApplianceError(f"unknown appliance {body.appliance!r}; known: {known}")
    overrides = {k: v for k, v in {"hours": body.hours, "power_kw": body.power_kw}.items() if v is not None}
    return ApplianceSettings.model_validate({**configured.model_dump(), **overrides})


def _household(body: AdviseRequest, settings: Settings) -> HouseholdSettings:
    if body.subscribed_kva is None:
        return settings.household
    return HouseholdSettings.model_validate({**settings.household.model_dump(), "subscribed_kva": body.subscribed_kva})


def create_app(service: ForecastService | None = None, settings: Settings | None = None) -> Flask:
    """Build the app. Tests pass their own service; gunicorn calls it with no arguments."""
    settings = settings or get_settings()
    if service is None:
        service = ForecastService.from_settings(settings, get_spark(settings.spark, "power-forecast-api"))
    app = Flask(__name__)

    # Metrics: one registry per app, so tests can build several apps. Probes and the browser's
    # automatic /favicon.ico request are not counted.
    registry = CollectorRegistry()
    metrics = PrometheusMetrics(
        app, registry=registry, defaults_prefix="power_forecast", excluded_paths=["/health", "/ready", "/favicon.ico"]
    )
    metrics.info("power_forecast_model_info", "Model that answers forecasts", model=service.model_name)
    baseline_forecasts = Counter(
        "power_forecast_baseline_forecasts", "Forecasts answered by the baseline instead of a model", registry=registry
    )
    advice_outcomes = Counter("power_forecast_advice", "Advice requests by outcome", ["outcome"], registry=registry)
    estimated_savings = Counter(
        "power_forecast_estimated_savings_eur",
        "Estimated euros saved by starting at the advised time instead of now",
        registry=registry,
    )

    def run_forecast(readings: list[Reading]) -> Forecast:
        result = service.forecast(readings)
        if result.model == BASELINE:
            baseline_forecasts.inc()
        return result

    @app.get("/health")
    def health() -> ResponseReturnValue:
        """Liveness: the process is up."""
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> ResponseReturnValue:
        """Readiness: requests can be answered, by the model or by the baseline."""
        return {"status": "ready", "model": service.model_name}

    @app.post("/forecast")
    def forecast() -> ResponseReturnValue:
        body = ForecastRequest.model_validate(_json_body())
        result = run_forecast(body.readings)
        response = ForecastResponse(forecast_from=result.forecast_from, model=result.model, hours=_hours(result))
        return response.model_dump(mode="json")

    @app.post("/advise")
    def advise_endpoint() -> ResponseReturnValue:
        body = AdviseRequest.model_validate(_json_body())
        appliance, household = _appliance(body, settings), _household(body, settings)
        result = run_forecast(body.readings)
        advice = advise(result.frame[["target_ts", "peak_p90"]], appliance, household, body.deadline)
        advice_outcomes.labels(outcome="recommended" if advice.start else "no_safe_start").inc()
        # A counter only goes up; the saving is negative when starting now would overload the breaker.
        if advice.saving_eur is not None and advice.saving_eur > 0:
            estimated_savings.inc(advice.saving_eur)
        response = AdviseResponse(
            appliance=body.appliance,
            start=advice.start,
            end=advice.end,
            cost_eur=advice.cost_eur,
            cost_if_now_eur=advice.cost_if_now_eur,
            saving_eur=advice.saving_eur,
            reason=advice.reason,
            rejected=[RejectedStart(start=r.start, reason=r.reason) for r in advice.rejected],
            forecast_from=result.forecast_from,
            model=result.model,
        )
        return response.model_dump(mode="json")

    @app.errorhandler(ValidationError)
    def invalid_request(error: ValidationError) -> ResponseReturnValue:
        details = error.errors(include_url=False, include_context=False, include_input=False)
        return {"error": "invalid request", "details": details}, 422

    @app.errorhandler(InsufficientDataError)
    @app.errorhandler(UnknownApplianceError)
    def unusable_request(error: ValueError) -> ResponseReturnValue:
        return {"error": str(error)}, 422

    @app.errorhandler(ValueError)
    def bad_request(error: ValueError) -> ResponseReturnValue:
        return {"error": str(error)}, 400

    @app.errorhandler(Exception)
    def internal_error(error: Exception) -> ResponseReturnValue:
        if isinstance(error, HTTPException):
            return error
        logger.exception("Unhandled error")
        return {"error": "internal error"}, 500

    return app
