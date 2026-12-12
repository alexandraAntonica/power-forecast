from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from power_forecast.schemas.api import MAX_READINGS, AdviseRequest, ForecastRequest, Reading

T0 = datetime(2010, 3, 2, 17, 0)


def readings(count: int, start: datetime = T0) -> list[dict[str, object]]:
    return [{"ts": (start + timedelta(minutes=i)).isoformat(), "global_active_power": 1.0} for i in range(count)]


def test_a_reading_may_have_missing_values() -> None:
    reading = Reading.model_validate({"ts": "2010-03-02T17:00:00", "global_active_power": None})

    assert reading.ts == T0
    assert reading.voltage is None


def test_negative_power_is_rejected() -> None:
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        Reading.model_validate({"ts": "2010-03-02T17:00:00", "global_active_power": -1.0})


def test_timestamps_with_a_time_zone_are_rejected() -> None:
    with pytest.raises(ValidationError, match="without a time zone"):
        Reading(ts=datetime(2010, 3, 2, 17, 0, tzinfo=UTC))


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        Reading.model_validate({"ts": "2010-03-02T17:00:00", "temperature": 21})


@pytest.mark.parametrize("count", [59, MAX_READINGS + 1])
def test_request_size_is_limited(count: int) -> None:
    with pytest.raises(ValidationError):
        ForecastRequest.model_validate({"readings": readings(count)})


def test_advise_request_with_overrides() -> None:
    body = AdviseRequest.model_validate(
        {"readings": readings(60), "appliance": "tumble_dryer", "hours": 1.5, "deadline": "2010-03-03T07:00:00"}
    )

    assert body.hours == 1.5
    assert body.deadline == datetime(2010, 3, 3, 7, 0)
    assert body.subscribed_kva is None


def test_advise_deadline_with_a_time_zone_is_rejected() -> None:
    with pytest.raises(ValidationError, match="without a time zone"):
        AdviseRequest.model_validate(
            {"readings": readings(60), "appliance": "tumble_dryer", "deadline": "2010-03-03T07:00:00+01:00"}
        )
