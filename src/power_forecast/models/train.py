"""Train, select and evaluate the quantile forecaster (D26).

1. Split the feature table by target hour: training before ``train_end``, validation until
   ``validation_end``, test after. Rows without a target are dropped.
2. Train each candidate setting on the training years and score it on the validation year.
3. Retrain the best setting on training + validation and evaluate it once on the test year,
   next to the seasonal-naive baseline.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Self

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from power_forecast.config.settings import TrainingSettings
from power_forecast.features.feature_engineering import FEATURE_COLUMNS
from power_forecast.models.baseline import seasonal_naive
from power_forecast.models.evaluate import (
    QUANTILES,
    TARGETS,
    column,
    evaluate_forecast,
    evaluate_point_forecast,
    mae_by_horizon,
    mean_pinball,
)

# Small variations around LightGBM's defaults
CANDIDATES: dict[str, dict[str, Any]] = {
    "small": {"n_estimators": 200, "num_leaves": 15, "learning_rate": 0.1, "min_child_samples": 100},
    "medium": {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 100},
    "large": {"n_estimators": 400, "num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 200},
}
COMMON_PARAMS: dict[str, Any] = {"objective": "quantile", "random_state": 42, "n_jobs": -1, "verbosity": -1}


class QuantileForecaster:
    """Six LightGBM models: energy and peak, each at P10, P50 and P90."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.features = list(FEATURE_COLUMNS)
        self.models: dict[str, LGBMRegressor] = {}

    def fit(self, rows: pd.DataFrame) -> Self:
        x = rows[self.features]
        for target, target_column in TARGETS.items():
            for q in QUANTILES:
                model = LGBMRegressor(**COMMON_PARAMS, **self.params, alpha=q)
                self.models[column(target, q)] = model.fit(x, rows[target_column])
        return self

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Forecasts with P10 <= P50 <= P90 in every row (sorting fixes quantile crossing)."""
        x = rows[self.features]
        forecast = pd.DataFrame(index=rows.index)
        for target in TARGETS:
            names = [column(target, q) for q in QUANTILES]
            values = np.sort(np.column_stack([self.models[name].predict(x) for name in names]), axis=1)
            forecast[names] = values
        return forecast


@dataclass
class TrainingResult:
    forecaster: QuantileForecaster
    best_candidate: str
    validation_scores: dict[str, float]
    test_metrics: dict[str, Any]
    rows: dict[str, int] = field(default_factory=dict)


def split_by_time(
    features: pd.DataFrame, train_end: date, validation_end: date
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Training, validation and test rows by target hour; rows without both targets are dropped."""
    rows = features.dropna(subset=list(TARGETS.values()))
    target_ts = pd.to_datetime(rows["target_ts"])
    train_cut, validation_cut = pd.Timestamp(train_end), pd.Timestamp(validation_end)
    train = rows[target_ts < train_cut]
    validation = rows[(target_ts >= train_cut) & (target_ts < validation_cut)]
    test = rows[target_ts >= validation_cut]
    return train, validation, test


def report_on_test_set(forecaster: QuantileForecaster, test: pd.DataFrame) -> dict[str, Any]:
    """Everything reported for the test year: model metrics, baseline MAE, MAE per horizon."""
    forecast = forecaster.predict(test)
    return {
        "model": evaluate_forecast(forecast, test),
        "baseline": evaluate_point_forecast(seasonal_naive(test), test),
        "mae_by_horizon": {
            target: mae_by_horizon(test[target_column], forecast[column(target, 0.5)], test["horizon"])
            for target, target_column in TARGETS.items()
        },
    }


def train_and_evaluate(features: pd.DataFrame, settings: TrainingSettings) -> TrainingResult:
    train, validation, test = split_by_time(features, settings.train_end, settings.validation_end)
    if train.empty or validation.empty or test.empty:
        raise ValueError(f"Empty split: train={len(train)}, validation={len(validation)}, test={len(test)} rows")

    scores = {
        name: mean_pinball(QuantileForecaster(params).fit(train).predict(validation), validation)
        for name, params in CANDIDATES.items()
    }
    best = min(scores, key=scores.__getitem__)
    final = QuantileForecaster(CANDIDATES[best]).fit(pd.concat([train, validation]))
    return TrainingResult(
        forecaster=final,
        best_candidate=best,
        validation_scores=scores,
        test_metrics=report_on_test_set(final, test),
        rows={"train": len(train), "validation": len(validation), "test": len(test)},
    )
