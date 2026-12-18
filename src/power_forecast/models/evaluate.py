"""Metrics for quantile forecasts, used for model selection, the test report and the baseline comparison.

Forecast columns are named ``<target>_p10``, ``<target>_p50``, ``<target>_p90``; targets are
``energy`` (kWh) and ``peak`` (kW). Every function returns plain floats, so the results can go
straight into ``metadata.json``.
"""

import numpy as np
import pandas as pd

QUANTILES = (0.1, 0.5, 0.9)
TARGETS = {"energy": "target_energy_kwh", "peak": "target_peak_kw"}


def column(target: str, quantile: float) -> str:
    """Name of the forecast column, e.g. ``energy_p90``."""
    return f"{target}_p{round(quantile * 100)}"


def mae(actual: pd.Series, predicted: pd.Series) -> float:
    """Mean absolute error over the rows that have a forecast (the baseline can be empty in gaps)."""
    errors = np.abs(actual.to_numpy() - predicted.to_numpy())
    return float(np.mean(errors[~np.isnan(errors)]))


def pinball_loss(actual: pd.Series, predicted: pd.Series, quantile: float) -> float:
    """Average quantile (pinball) loss: under-forecasts cost ``quantile``, over-forecasts ``1 - quantile``."""
    diff = actual.to_numpy() - predicted.to_numpy()
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def coverage(actual: pd.Series, low: pd.Series, high: pd.Series) -> float:
    """Share of actual values inside [low, high]; about 0.8 for a good P10-P90 range."""
    a = actual.to_numpy()
    return float(np.mean((a >= low.to_numpy()) & (a <= high.to_numpy())))


def evaluate_forecast(forecast: pd.DataFrame, actuals: pd.DataFrame) -> dict[str, dict[str, float]]:
    """MAE of P50, pinball loss per quantile and P10-P90 coverage, per target."""
    report: dict[str, dict[str, float]] = {}
    for target, target_column in TARGETS.items():
        actual = actuals[target_column]
        scores = {"mae": mae(actual, forecast[column(target, 0.5)])}
        for q in QUANTILES:
            scores[f"pinball_p{round(q * 100)}"] = pinball_loss(actual, forecast[column(target, q)], q)
        scores["coverage_p10_p90"] = coverage(actual, forecast[column(target, 0.1)], forecast[column(target, 0.9)])
        report[target] = scores
    return report


def mean_pinball(forecast: pd.DataFrame, actuals: pd.DataFrame) -> float:
    """One number to rank candidate models: pinball loss averaged over both targets and all quantiles."""
    losses = [
        pinball_loss(actuals[target_column], forecast[column(target, q)], q)
        for target, target_column in TARGETS.items()
        for q in QUANTILES
    ]
    return float(np.mean(losses))


def evaluate_point_forecast(predicted: pd.DataFrame, actuals: pd.DataFrame) -> dict[str, dict[str, float]]:
    """MAE per target for a point forecast with columns ``energy_kwh`` and ``peak_kw`` (the baseline)."""
    return {
        "energy": {"mae": mae(actuals["target_energy_kwh"], predicted["energy_kwh"])},
        "peak": {"mae": mae(actuals["target_peak_kw"], predicted["peak_kw"])},
    }


def mae_by_horizon(actual: pd.Series, predicted: pd.Series, horizon: pd.Series) -> dict[str, float]:
    """MAE for each horizon (keys are strings so the result is valid JSON)."""
    # calculate absolute errors for each test row grouped by horizon
    errors = pd.Series(np.abs(actual.to_numpy() - predicted.to_numpy()), index=horizon.to_numpy())
    # return a dict mapping each horizon to its mean absolute error
    return {str(h): float(e) for h, e in errors.groupby(level=0).mean().sort_index().items()}
