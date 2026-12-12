"""Integration tests: the API running in Docker Compose, called over HTTP.

Start the stack first:  docker compose up -d --build
Then run:               uv run pytest -m integration
"""

import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from typing import Any

import pytest

pytestmark = pytest.mark.integration

API_URL = os.environ.get("API_URL", "http://localhost:8000")
START = datetime(2010, 3, 1, 16, 0)


def call(path: str, body: Any = None, raw: bytes | None = None) -> tuple[int, Any]:
    """Send a GET (no body) or POST request; return the status code and the parsed JSON answer."""
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    request = urllib.request.Request(f"{API_URL}{path}", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def readings(hours: int = 26) -> list[dict[str, Any]]:
    return [
        {
            "ts": (START + timedelta(minutes=i)).isoformat(),
            "global_active_power": 1.0 + (i // 60 % 24) / 24,
            "global_reactive_power": 0.1,
            "voltage": 235.0,
            "global_intensity": 5.0,
            "sub_metering_1": 0.0,
            "sub_metering_2": 1.0,
            "sub_metering_3": 0.0,
        }
        for i in range(hours * 60)
    ]


@pytest.fixture(scope="module", autouse=True)
def api_is_up() -> None:
    """Wait up to a minute for the API (Spark takes a few seconds to start)."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            if call("/health")[0] == 200:
                return
        except OSError:
            pass
        time.sleep(2)
    pytest.fail(f"No API at {API_URL}: start it with 'docker compose up -d --build'")


def test_health() -> None:
    assert call("/health") == (200, {"status": "ok"})


def test_ready_names_the_model() -> None:
    status, body = call("/ready")

    assert status == 200
    assert body["status"] == "ready"
    assert body["model"]  # a model folder name, or "baseline" if ./models is empty


def test_forecast_returns_24_hours() -> None:
    status, body = call("/forecast", {"readings": readings()})

    assert status == 200
    assert body["forecast_from"] == "2010-03-02T18:00:00"
    assert len(body["hours"]) == 24
    first = body["hours"][0]
    assert first["hour"] == "2010-03-02T18:00:00"
    assert first["energy_kwh"]["p10"] <= first["energy_kwh"]["p50"] <= first["energy_kwh"]["p90"]


def test_advise_answers_for_a_configured_appliance() -> None:
    status, body = call("/advise", {"readings": readings(), "appliance": "tumble_dryer"})

    assert status == 200
    assert body["appliance"] == "tumble_dryer"
    assert (body["start"] is None) == (body["reason"] is not None)  # a start, or a reason why not


def test_invalid_request_is_a_422() -> None:
    status, body = call("/advise", {"readings": readings(), "appliance": "sauna"})

    assert status == 422
    assert "unknown appliance" in body["error"]


def test_body_that_is_not_json_is_a_400() -> None:
    status, body = call("/forecast", raw=b"not json")

    assert status == 400
    assert body == {"error": "the request body must be JSON"}
