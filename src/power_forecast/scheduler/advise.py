"""Recommend when to run an appliance.

For every whole hour in the forecast where the run fits before the (optional) deadline:

1. Breaker check - in every hour the run touches, the forecast P90 peak of the house plus the
   appliance's power must stay within the subscribed power (kVA taken as kW, power factor ~1).
2. Cost - appliance power x run length, priced hour by hour: off-peak or peak, by the hour's start.

The safe start with the lowest cost wins. Ties go to the earliest start.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta

import pandas as pd

from power_forecast.config.settings import ApplianceSettings, HouseholdSettings, OffPeakWindow

ONE_HOUR = timedelta(hours=1)


@dataclass(frozen=True)  # a class that holds data and is immutable - doesn't allow modification after creation
class Rejection:
    start: datetime
    reason: str


@dataclass(frozen=True)
class Advice:
    start: datetime | None
    end: datetime | None
    cost_eur: float | None
    cost_if_now_eur: float | None
    rejected: list[Rejection] = field(default_factory=list)
    # field because each instance needs one separate list to avoid sharing a mutable default across instances
    reason: str | None = None  # why there is no recommendation

    @property  # allow saving_eur to be accessed like an attribute rather than a method, e.g. advice.saving_eur
    def saving_eur(self) -> float | None:
        if self.cost_eur is None or self.cost_if_now_eur is None:
            return None
        return self.cost_if_now_eur - self.cost_eur


def is_offpeak(moment: time, window: OffPeakWindow) -> bool:
    """True inside the off-peak window; handles windows that cross midnight (22:00-06:00)."""
    if window.start < window.end:
        return window.start <= moment < window.end
    return moment >= window.start or moment < window.end


def price_eur_per_kwh(hour_start: datetime, household: HouseholdSettings) -> float:
    """Determine the electricity price for the given hour based on off-peak and peak rates."""
    prices = household.price_eur_per_kwh
    return prices.offpeak if is_offpeak(hour_start.time(), household.offpeak) else prices.peak


def hours_touched(start: datetime, run_hours: float) -> list[datetime]:
    """Start of every hour the run touches: a 1.5 h run from 22:00 touches 22:00 and 23:00."""
    return [start + i * ONE_HOUR for i in range(math.ceil(run_hours))]


def run_cost(start: datetime, appliance: ApplianceSettings, household: HouseholdSettings) -> float:
    """Power x time, priced per hour; the last hour of a fractional run is charged pro rata."""
    cost = 0.0
    for i, hour in enumerate(hours_touched(start, appliance.hours)):
        share_of_hour = min(1.0, appliance.hours - i)
        cost += appliance.power_kw * share_of_hour * price_eur_per_kwh(hour, household)
    return cost


def breaker_problem(
    start: datetime, peak_p90: pd.Series, appliance: ApplianceSettings, household: HouseholdSettings
) -> str | None:
    """Why this start is unsafe, or None if every hour of the run stays within the subscribed power."""
    for hour in hours_touched(start, appliance.hours):
        peak = peak_p90.get(hour)  # lookup the peak for this hour
        if peak is None or pd.isna(peak):
            return f"{hour:%H:%M}: no forecast for this hour"
        if peak + appliance.power_kw > household.subscribed_kva:
            return (
                f"{hour:%H:%M}: P90 house peak {peak:.1f} kW + appliance {appliance.power_kw:.1f} kW "
                f"> {household.subscribed_kva} kVA"
            )
    return None


def advise(
    forecast: pd.DataFrame,
    appliance: ApplianceSettings,
    household: HouseholdSettings,
    deadline: datetime | None = None,
) -> Advice:
    """Best start for ``appliance`` given hourly forecasts (columns ``target_ts`` and ``peak_p90``)."""
    peak_p90 = forecast.set_index("target_ts")["peak_p90"].sort_index()
    if peak_p90.empty:
        return Advice(None, None, None, None, reason="no forecast available")
    first_hour = peak_p90.index[0].to_pydatetime()
    forecast_end = peak_p90.index[-1].to_pydatetime() + ONE_HOUR
    finish_by = forecast_end if deadline is None else min(deadline, forecast_end)
    run = timedelta(hours=appliance.hours)

    starts = [ts.to_pydatetime() for ts in peak_p90.index if ts.to_pydatetime() + run <= finish_by]
    if not starts:
        return Advice(None, None, None, None, reason=f"a {appliance.hours:g} h run cannot finish by {finish_by:%H:%M}")

    rejected: list[Rejection] = []
    safe: list[tuple[float, datetime]] = []
    for start in starts:
        problem = breaker_problem(start, peak_p90, appliance, household)
        if problem:
            rejected.append(Rejection(start, problem))
        else:
            safe.append((round(run_cost(start, appliance, household), 9), start))  # round: stable ties

    cost_if_now = run_cost(first_hour, appliance, household) if first_hour + run <= forecast_end else None
    if not safe:
        return Advice(None, None, None, cost_if_now, rejected, "every possible start would exceed the subscribed power")
    cost, start = min(safe)  # lowest cost, then earliest start
    return Advice(start, start + run, cost, cost_if_now, rejected)
