"""Naive baseline: the forecast for each hour is the same hour one day earlier.
This baseline also serves as the API's fallback when no trained model can be loaded.

When the same hour yesterday is missing, it falls back to the last 24 hours by choosing
their average for energy and their highest value for peak power
"""

import pandas as pd

PREDICTION_COLUMNS = ("energy_kwh", "peak_kw")


def seasonal_naive(features: pd.DataFrame) -> pd.DataFrame:
    """Point forecasts of energy (kWh) and peak power (kW) for each feature row, same index."""
    energy = features["energy_same_hour_yesterday"].fillna(features["energy_mean_24h"])
    peak = features["peak_same_hour_yesterday"].fillna(features["peak_max_24h"])
    return pd.DataFrame({"energy_kwh": energy, "peak_kw": peak}, index=features.index)
