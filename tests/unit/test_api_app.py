from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import pytest
from flask.testing import FlaskClient

from power_forecast.api import app as api_module
from power_forecast.api.app import create_app
from power_forecast.api.service import BASELINE, Forecast, InsufficientDataError
from power_forecast.config.settings import Settings
from power_forecast.schemas.api import Reading

FROM = datetime(2010, 3, 2, 18, 0)
COLUMNS = [f"{t}_{q}" for t in ("energy", "peak") for q in ("p10", "p50", "p90")]


class FakeService:
    """Returns a fixed 24-hour forecast; records what it was asked."""

    model_name = "2026-12-11T19-00-00"

    def __init__(self, peak_p90: float = 2.0, error: Exception | None = None) -> None:
        self.peak_p90 = peak_p90
        self.error = error
        self.calls: list[list[Reading]] = []

    def forecast(self, readings: list[Reading]) -> Forecast:
        self.calls.append(readings)
        if self.error:
            raise self.error
        frame = pd.DataFrame({"target_ts": [FROM + timedelta(hours=h) for h in range(24)]})
        for name in COLUMNS:
            frame[name] = 1.0
        frame["peak_p90"] = self.peak_p90
        frame.loc[0, "energy_p10"] = float("nan")  # an hour without forecast must become null
        return Forecast(frame, FROM, self.model_name)


def body(**extra: Any) -> dict[str, Any]:
    start = FROM - timedelta(hours=26)
    readings = [{"ts": (start + timedelta(minutes=i)).isoformat(), "global_active_power": 1.0} for i in range(60)]
    return {"readings": readings, **extra}


@pytest.fixture
def service() -> FakeService:
    return FakeService()


@pytest.fixture
def client(settings: Settings, service: FakeService) -> FlaskClient:
    return create_app(service, settings).test_client()  # type: ignore[arg-type]


def test_health_and_ready(client: FlaskClient) -> None:
    assert client.get("/health").json == {"status": "ok"}
    assert client.get("/ready").json == {"status": "ready", "model": "2026-12-11T19-00-00"}


def test_forecast_returns_24_hours(client: FlaskClient, service: FakeService) -> None:
    response = client.post("/forecast", json=body())

    assert response.status_code == 200
    data = response.json
    assert data["forecast_from"] == "2010-03-02T18:00:00"
    assert data["model"] == "2026-12-11T19-00-00"
    assert len(data["hours"]) == 24
    assert data["hours"][0]["hour"] == "2010-03-02T18:00:00"
    assert data["hours"][0]["energy_kwh"] == {"p10": None, "p50": 1.0, "p90": 1.0}
    assert len(service.calls[0]) == 60


def test_advise_returns_the_cheapest_safe_start(client: FlaskClient) -> None:
    response = client.post("/advise", json=body(appliance="tumble_dryer"))

    assert response.status_code == 200
    data = response.json
    assert data["start"] == "2010-03-02T22:00:00"  # first off-peak hour in config/test.yaml
    assert data["saving_eur"] > 0
    assert data["rejected"] == []
    assert data["reason"] is None


def test_advise_overrides_are_applied(client: FlaskClient) -> None:
    response = client.post("/advise", json=body(appliance="tumble_dryer", hours=1, deadline="2010-03-02T20:00:00"))

    assert response.json["start"] == "2010-03-02T18:00:00"
    assert response.json["end"] == "2010-03-02T19:00:00"


def test_advise_with_no_safe_start_explains_why(settings: Settings) -> None:
    client = create_app(FakeService(peak_p90=5.5), settings).test_client()  # type: ignore[arg-type]

    data = client.post("/advise", json=body(appliance="tumble_dryer")).json

    assert data["start"] is None
    assert data["reason"] == "every possible start would exceed the subscribed power"
    assert len(data["rejected"]) > 0


def test_unknown_appliance_is_a_422(client: FlaskClient) -> None:
    response = client.post("/advise", json=body(appliance="sauna"))

    assert response.status_code == 422
    assert "known: air_conditioner" in response.json["error"]


@pytest.mark.parametrize(
    "payload",
    [
        {"readings": []},
        body(appliance="tumble_dryer", subscribed_kva=7),  # not a French subscription level
        body(appliance="tumble_dryer", hours=0),
    ],
)
def test_invalid_requests_are_a_422_with_details(client: FlaskClient, payload: dict[str, Any]) -> None:
    path = "/advise" if "appliance" in payload else "/forecast"

    response = client.post(path, json=payload)

    assert response.status_code == 422
    assert response.json["error"] == "invalid request"
    assert response.json["details"]


def test_not_enough_data_is_a_422(settings: Settings) -> None:
    error = InsufficientDataError("the readings must contain at least one complete hour")
    client = create_app(FakeService(error=error), settings).test_client()  # type: ignore[arg-type]

    response = client.post("/forecast", json=body())

    assert response.status_code == 422
    assert "complete hour" in response.json["error"]


def test_body_that_is_not_json_is_a_400(client: FlaskClient) -> None:
    response = client.post("/forecast", data="not json")

    assert response.status_code == 400
    assert response.json == {"error": "the request body must be JSON"}


def test_unexpected_error_is_a_500_without_details(settings: Settings) -> None:
    client = create_app(FakeService(error=RuntimeError("secret detail")), settings).test_client()  # type: ignore[arg-type]

    response = client.post("/forecast", json=body())

    assert response.status_code == 500
    assert response.json == {"error": "internal error"}


def test_unknown_path_is_still_a_404(client: FlaskClient) -> None:
    assert client.get("/nothing").status_code == 404


def test_create_app_without_a_service_builds_one_from_the_settings(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[object] = []
    monkeypatch.setattr(api_module, "get_spark", lambda spark_settings, name: "spark-session")
    monkeypatch.setattr(
        api_module.ForecastService,
        "from_settings",
        classmethod(lambda cls, s, spark: built.append(spark) or FakeService()),
    )

    create_app(settings=settings)

    assert built == ["spark-session"]


# ---------- metrics ----------


def metrics_text(client: FlaskClient) -> str:
    response = client.get("/metrics")
    assert response.status_code == 200
    return response.get_data(as_text=True)


def test_metrics_count_requests_but_not_probes(client: FlaskClient) -> None:
    client.post("/forecast", json=body())
    client.get("/health")
    client.get("/ready")
    client.get("/favicon.ico")

    text = metrics_text(client)

    assert 'power_forecast_http_request_total{method="POST",status="200"} 1.0' in text
    assert 'path="/forecast"' in text
    assert 'path="/health"' not in text
    assert 'path="/ready"' not in text
    assert 'path="/favicon.ico"' not in text
    assert 'power_forecast_model_info{model="2026-12-11T19-00-00"} 1.0' in text
    assert "power_forecast_baseline_forecasts_total 0.0" in text


def test_metrics_count_baseline_forecasts(settings: Settings) -> None:
    service = FakeService()
    service.model_name = BASELINE
    client = create_app(service, settings).test_client()  # type: ignore[arg-type]

    client.post("/forecast", json=body())
    client.post("/advise", json=body(appliance="tumble_dryer"))

    assert "power_forecast_baseline_forecasts_total 2.0" in metrics_text(client)


def test_metrics_count_advice_outcomes(settings: Settings) -> None:
    safe = create_app(FakeService(), settings).test_client()  # type: ignore[arg-type]
    unsafe = create_app(FakeService(peak_p90=5.5), settings).test_client()  # type: ignore[arg-type]

    safe.post("/advise", json=body(appliance="tumble_dryer"))
    unsafe.post("/advise", json=body(appliance="tumble_dryer"))

    assert 'power_forecast_advice_total{outcome="recommended"} 1.0' in metrics_text(safe)
    assert 'power_forecast_advice_total{outcome="no_safe_start"} 1.0' in metrics_text(unsafe)


def test_metrics_add_up_the_estimated_savings(client: FlaskClient) -> None:
    first = client.post("/advise", json=body(appliance="tumble_dryer")).json
    second = client.post("/advise", json=body(appliance="dishwasher")).json

    text = metrics_text(client)

    expected = first["saving_eur"] + second["saving_eur"]
    line = next(line for line in text.splitlines() if line.startswith("power_forecast_estimated_savings_eur_total "))
    assert float(line.split()[1]) == pytest.approx(expected)
    assert expected > 0


def test_metrics_ignore_negative_or_missing_savings(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    from power_forecast.scheduler.advise import Advice

    client = create_app(FakeService(), settings).test_client()  # type: ignore[arg-type]
    costs_more_than_now = Advice(FROM, FROM + timedelta(hours=2), cost_eur=0.9, cost_if_now_eur=0.6)
    monkeypatch.setattr(api_module, "advise", lambda *args: costs_more_than_now)

    response = client.post("/advise", json=body(appliance="tumble_dryer"))

    assert response.status_code == 200
    assert response.json["saving_eur"] == pytest.approx(-0.3)
    assert "power_forecast_estimated_savings_eur_total 0.0" in metrics_text(client)
