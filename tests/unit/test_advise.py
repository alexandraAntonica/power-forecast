from datetime import datetime, time, timedelta

import pandas as pd
import pytest

from power_forecast.config.settings import ApplianceSettings, HouseholdSettings, OffPeakWindow, Prices
from power_forecast.scheduler.advise import (
    advise,
    hours_touched,
    is_offpeak,
    price_eur_per_kwh,
    run_cost,
)

PEAK, OFFPEAK = 0.20, 0.10
HOUSEHOLD = HouseholdSettings(
    subscribed_kva=6,
    offpeak=OffPeakWindow(start=time(22, 0), end=time(6, 0)),
    price_eur_per_kwh=Prices(peak=PEAK, offpeak=OFFPEAK),
)
DRYER = ApplianceSettings(power_kw=2.0, hours=2)
NOW = datetime(2010, 3, 2, 18, 0)  # first forecast hour: 18:00


def forecast(peaks: list[float | None], first: datetime = NOW) -> pd.DataFrame:
    """Hourly P90 peak forecasts starting at ``first``."""
    return pd.DataFrame({"target_ts": [first + timedelta(hours=i) for i in range(len(peaks))], "peak_p90": peaks})


def quiet(hours: int = 24) -> pd.DataFrame:
    return forecast([1.0] * hours)


# ---------- building blocks ----------


@pytest.mark.parametrize(
    ("moment", "expected"),
    [(time(21, 59), False), (time(22, 0), True), (time(3, 0), True), (time(5, 59), True), (time(6, 0), False)],
)
def test_offpeak_window_crossing_midnight(moment: time, expected: bool) -> None:
    assert is_offpeak(moment, HOUSEHOLD.offpeak) is expected


def test_offpeak_window_within_one_day() -> None:
    afternoon = OffPeakWindow(start=time(13, 0), end=time(16, 0))

    assert is_offpeak(time(14, 0), afternoon)
    assert not is_offpeak(time(16, 0), afternoon)


def test_price_follows_the_hour_start() -> None:
    assert price_eur_per_kwh(datetime(2010, 3, 2, 21, 0), HOUSEHOLD) == PEAK
    assert price_eur_per_kwh(datetime(2010, 3, 2, 22, 0), HOUSEHOLD) == OFFPEAK


def test_fractional_run_touches_every_started_hour() -> None:
    assert hours_touched(datetime(2010, 3, 2, 22, 0), 1.5) == [datetime(2010, 3, 2, 22), datetime(2010, 3, 2, 23)]


def test_run_cost_charges_the_last_partial_hour_pro_rata() -> None:
    washer = ApplianceSettings(power_kw=2.0, hours=1.5)

    # 21:00 is peak (1 h x 2 kW x 0.20), 22:00 is off-peak (0.5 h x 2 kW x 0.10).
    assert run_cost(datetime(2010, 3, 2, 21, 0), washer, HOUSEHOLD) == pytest.approx(0.4 + 0.1)


# ---------- advice ----------


def test_cheapest_is_the_earliest_offpeak_start() -> None:
    advice = advise(quiet(), DRYER, HOUSEHOLD)

    assert advice.start == datetime(2010, 3, 2, 22, 0)
    assert advice.end == datetime(2010, 3, 3, 0, 0)
    assert advice.cost_eur == pytest.approx(2 * 2.0 * OFFPEAK)
    assert advice.cost_if_now_eur == pytest.approx(2 * 2.0 * PEAK)
    assert advice.saving_eur == pytest.approx(0.4)
    assert advice.rejected == []


def test_unsafe_cheap_hour_moves_the_start_to_the_next_safe_one() -> None:
    peaks = [1.0] * 24
    peaks[4] = 5.0  # 22:00: 5 kW + 2 kW dryer > 6 kVA
    advice = advise(forecast(peaks), DRYER, HOUSEHOLD)

    assert advice.start == datetime(2010, 3, 2, 23, 0)
    assert [r.start.hour for r in advice.rejected] == [21, 22]  # both runs that touch 22:00
    assert "> 6 kVA" in advice.rejected[0].reason


def test_a_run_is_unsafe_if_any_hour_it_touches_is_unsafe() -> None:
    peaks = [1.0, 4.5, 1.0, 1.0]  # 19:00 too busy; a 2 h run from 18:00 touches it
    advice = advise(forecast(peaks), DRYER, HOUSEHOLD)

    assert advice.start == datetime(2010, 3, 2, 20, 0)
    assert {r.start.hour for r in advice.rejected} == {18, 19}


def test_deadline_limits_the_starts() -> None:
    advice = advise(quiet(), DRYER, HOUSEHOLD, deadline=datetime(2010, 3, 2, 21, 0))

    assert advice.start == datetime(2010, 3, 2, 18, 0)  # only peak hours fit: earliest wins the tie
    assert advice.end is not None
    assert advice.end <= datetime(2010, 3, 2, 21, 0)


def test_deadline_beyond_the_forecast_is_capped() -> None:
    advice = advise(quiet(6), DRYER, HOUSEHOLD, deadline=datetime(2010, 3, 5, 0, 0))  # forecast: 18:00-00:00

    assert advice.start == datetime(2010, 3, 2, 22, 0)  # the last start that ends within the forecast
    assert advice.end == datetime(2010, 3, 3, 0, 0)


def test_deadline_too_tight_gives_no_recommendation() -> None:
    advice = advise(quiet(), DRYER, HOUSEHOLD, deadline=datetime(2010, 3, 2, 19, 0))

    assert advice.start is None
    assert advice.reason == "a 2 h run cannot finish by 19:00"


def test_no_safe_start_gives_no_recommendation_with_reasons() -> None:
    advice = advise(forecast([5.5] * 6), DRYER, HOUSEHOLD)

    assert advice.start is None
    assert advice.saving_eur is None
    assert advice.reason == "every possible start would exceed the subscribed power"
    assert len(advice.rejected) == 5


def test_hour_without_forecast_is_treated_as_unsafe() -> None:
    advice = advise(forecast([None, 1.0, 1.0, 1.0]), DRYER, HOUSEHOLD)

    assert advice.start == datetime(2010, 3, 2, 19, 0)
    assert advice.rejected[0].reason == "18:00: no forecast for this hour"


def test_empty_forecast() -> None:
    advice = advise(forecast([]), DRYER, HOUSEHOLD)

    assert advice.reason == "no forecast available"
