from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest

from power_forecast.config.settings import TrainingSettings
from power_forecast.features.feature_engineering import FEATURE_COLUMNS
from power_forecast.models import train
from power_forecast.models.train import QuantileForecaster, split_by_time, train_and_evaluate

TINY_CANDIDATES: dict[str, dict[str, Any]] = {
    "tiny": {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 5},
    "less_tiny": {"n_estimators": 10, "num_leaves": 4, "min_child_samples": 5},
}
SPLIT = TrainingSettings(train_end=date(2009, 1, 1), validation_end=date(2010, 1, 1))


def synthetic_features(rows: int = 900, seed: int = 0) -> pd.DataFrame:
    """Feature rows from mid-2008 to mid-2010 whose targets follow a simple rule plus noise."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({name: rng.uniform(0, 3, rows) for name in FEATURE_COLUMNS})
    data["horizon"] = rng.integers(1, 25, rows)
    data["target_ts"] = pd.date_range("2008-07-01", "2010-06-30", periods=rows)
    data["ts"] = data["target_ts"] - pd.to_timedelta(data["horizon"], unit="h")
    data["target_energy_kwh"] = data["energy_same_hour_yesterday"] + rng.normal(0, 0.2, rows)
    data["target_peak_kw"] = 2 * data["peak_same_hour_yesterday"] + rng.normal(0, 0.4, rows)
    return data


@pytest.fixture(autouse=True)
def tiny_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the tests fast: a few small trees instead of the real candidates."""
    monkeypatch.setattr(train, "CANDIDATES", TINY_CANDIDATES)


def test_split_by_time_uses_the_target_hour_and_drops_missing_targets() -> None:
    data = synthetic_features()
    data.loc[0, "target_energy_kwh"] = None

    training, validation, test = split_by_time(data, SPLIT.train_end, SPLIT.validation_end)

    assert training["target_ts"].max() < pd.Timestamp("2009-01-01")
    assert validation["target_ts"].min() >= pd.Timestamp("2009-01-01")
    assert validation["target_ts"].max() < pd.Timestamp("2010-01-01")
    assert test["target_ts"].min() >= pd.Timestamp("2010-01-01")
    assert len(training) + len(validation) + len(test) == len(data) - 1


def test_forecaster_predicts_six_ordered_columns() -> None:
    data = synthetic_features()

    forecast = QuantileForecaster(TINY_CANDIDATES["tiny"]).fit(data).predict(data)

    assert list(forecast.columns) == [f"{t}_p{q}" for t in ("energy", "peak") for q in (10, 50, 90)]
    assert forecast.index.equals(data.index)
    for target in ("energy", "peak"):
        assert (forecast[f"{target}_p10"] <= forecast[f"{target}_p50"]).all()
        assert (forecast[f"{target}_p50"] <= forecast[f"{target}_p90"]).all()


def test_train_and_evaluate_selects_on_validation_and_reports_on_test() -> None:
    result = train_and_evaluate(synthetic_features(), SPLIT)

    assert result.best_candidate == min(result.validation_scores, key=result.validation_scores.__getitem__)
    assert set(result.validation_scores) == set(TINY_CANDIDATES)
    assert result.forecaster.params == TINY_CANDIDATES[result.best_candidate]
    assert set(result.test_metrics) == {"model", "baseline", "mae_by_horizon"}
    assert set(result.rows) == {"train", "validation", "test"}
    assert all(count > 0 for count in result.rows.values())


def test_train_and_evaluate_refuses_an_empty_split() -> None:
    data = synthetic_features()
    early_only = data[data["target_ts"] < pd.Timestamp("2009-01-01")]

    with pytest.raises(ValueError, match="Empty split"):
        train_and_evaluate(early_only, SPLIT)
