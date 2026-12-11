import math

import pandas as pd

from power_forecast.models.baseline import PREDICTION_COLUMNS, seasonal_naive


def features(**columns: list[float | None]) -> pd.DataFrame:
    base: dict[str, list[float | None]] = {
        "energy_same_hour_yesterday": [1.2, 0.4],
        "peak_same_hour_yesterday": [3.0, 1.1],
        "energy_mean_24h": [0.9, 0.9],
        "peak_max_24h": [5.5, 5.5],
    }
    base.update(columns)
    return pd.DataFrame(base, index=[10, 11])


def test_forecast_is_the_same_hour_yesterday() -> None:
    forecast = seasonal_naive(features())

    assert list(forecast.columns) == list(PREDICTION_COLUMNS)
    assert forecast["energy_kwh"].tolist() == [1.2, 0.4]
    assert forecast["peak_kw"].tolist() == [3.0, 1.1]


def test_missing_yesterday_falls_back_to_the_last_24_hours() -> None:
    forecast = seasonal_naive(features(energy_same_hour_yesterday=[None, 0.4], peak_same_hour_yesterday=[3.0, None]))

    assert forecast["energy_kwh"].tolist() == [0.9, 0.4]  # 24 h average
    assert forecast["peak_kw"].tolist() == [3.0, 5.5]  # 24 h maximum: the cautious value


def test_no_data_at_all_gives_no_forecast() -> None:
    forecast = seasonal_naive(features(energy_same_hour_yesterday=[None, 0.4], energy_mean_24h=[None, 0.9]))

    assert math.isnan(forecast["energy_kwh"].iloc[0])


def test_keeps_the_row_index_and_leaves_the_input_unchanged() -> None:
    data = features()
    before = data.copy()

    forecast = seasonal_naive(data)

    assert forecast.index.tolist() == [10, 11]
    pd.testing.assert_frame_equal(data, before)
