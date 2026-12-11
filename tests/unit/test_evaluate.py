import math

import pandas as pd
import pytest

from power_forecast.models.evaluate import (
    column,
    coverage,
    evaluate_forecast,
    evaluate_point_forecast,
    mae,
    mae_by_horizon,
    mean_pinball,
    pinball_loss,
)

ACTUALS = pd.DataFrame({"target_energy_kwh": [1.0, 2.0, 3.0, 4.0], "target_peak_kw": [2.0, 2.0, 2.0, 2.0]})


def forecast_from(energy: list[float], peak: list[float]) -> pd.DataFrame:
    """Same value at every quantile: enough to check how metrics are wired."""
    data = {}
    for q in ("p10", "p50", "p90"):
        data[f"energy_{q}"] = energy
        data[f"peak_{q}"] = peak
    return pd.DataFrame(data)


def test_column_names() -> None:
    assert [column("energy", q) for q in (0.1, 0.5, 0.9)] == ["energy_p10", "energy_p50", "energy_p90"]


def test_mae_ignores_rows_without_a_forecast() -> None:
    assert mae(pd.Series([1.0, 2.0, 3.0]), pd.Series([2.0, float("nan"), 1.0])) == pytest.approx(1.5)


def test_pinball_loss_weights_under_and_over_forecasts() -> None:
    actual = pd.Series([10.0])
    # P90: forecasting too low costs 0.9 per unit, too high 0.1 per unit.
    assert pinball_loss(actual, pd.Series([8.0]), 0.9) == pytest.approx(1.8)
    assert pinball_loss(actual, pd.Series([12.0]), 0.9) == pytest.approx(0.2)
    # P50 is half the absolute error.
    assert pinball_loss(actual, pd.Series([8.0]), 0.5) == pytest.approx(1.0)


def test_coverage_counts_values_inside_the_range() -> None:
    actual = pd.Series([1.0, 5.0, 9.0, 3.0])
    assert coverage(actual, pd.Series([0.0] * 4), pd.Series([4.0] * 4)) == pytest.approx(0.5)


def test_evaluate_forecast_reports_every_metric_per_target() -> None:
    report = evaluate_forecast(forecast_from([1.0, 2.0, 3.0, 5.0], [2.0] * 4), ACTUALS)

    assert set(report) == {"energy", "peak"}
    assert set(report["energy"]) == {"mae", "pinball_p10", "pinball_p50", "pinball_p90", "coverage_p10_p90"}
    assert report["energy"]["mae"] == pytest.approx(0.25)
    assert report["peak"]["mae"] == 0.0
    assert report["peak"]["coverage_p10_p90"] == 1.0


def test_mean_pinball_is_zero_for_a_perfect_forecast() -> None:
    assert mean_pinball(forecast_from([1.0, 2.0, 3.0, 4.0], [2.0] * 4), ACTUALS) == 0.0


def test_evaluate_point_forecast_for_the_baseline() -> None:
    predicted = pd.DataFrame({"energy_kwh": [1.0, 2.0, 3.0, 6.0], "peak_kw": [3.0] * 4})

    report = evaluate_point_forecast(predicted, ACTUALS)

    assert report == {"energy": {"mae": 0.5}, "peak": {"mae": 1.0}}


def test_mae_by_horizon_groups_and_sorts() -> None:
    result = mae_by_horizon(pd.Series([1.0, 1.0, 1.0]), pd.Series([2.0, 4.0, 1.0]), pd.Series([2, 1, 2]))

    assert list(result) == ["1", "2"]
    assert result["1"] == 3.0
    assert math.isclose(result["2"], 0.5)
