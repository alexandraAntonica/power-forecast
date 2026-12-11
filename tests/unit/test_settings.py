from collections.abc import Iterator
from datetime import date, time
from pathlib import Path

import pytest
from pydantic import ValidationError

from power_forecast.config.settings import (
    OffPeakWindow,
    Settings,
    TrainingSettings,
    config_file,
    get_settings,
)

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


@pytest.fixture(autouse=True)
def config_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point every test at the repo's config folder, in the dev environment, with a fresh cache."""
    monkeypatch.setenv("PF_CONFIG_DIR", str(CONFIG_DIR))
    monkeypatch.setenv("APP_ENV", "dev")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize("env", ["dev", "test", "acc", "prod"])
def test_every_environment_file_is_valid(monkeypatch: pytest.MonkeyPatch, env: str) -> None:
    monkeypatch.setenv("APP_ENV", env)

    settings = Settings()

    assert settings.env == env
    assert settings.appliances["washing_machine"].power_kw > 0


def test_dev_settings_hold_the_household_contract() -> None:
    settings = get_settings()

    assert settings.household.subscribed_kva == 6
    assert settings.household.offpeak == OffPeakWindow(start=time(22, 0), end=time(6, 0))
    assert set(settings.appliances) == {"washing_machine", "tumble_dryer", "dishwasher", "air_conditioner"}
    assert settings.training.train_end == date(2009, 1, 1)


def test_environment_variables_override_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PF_HOUSEHOLD__SUBSCRIBED_KVA", "9")
    monkeypatch.setenv("PF_SPARK__MASTER", "local[2]")

    settings = Settings()

    assert settings.household.subscribed_kva == 9
    assert settings.spark.master == "local[2]"


def test_invalid_value_stops_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PF_HOUSEHOLD__SUBSCRIBED_KVA", "7")  # not a French subscription level

    with pytest.raises(ValidationError):
        Settings()


def test_missing_config_file_names_the_expected_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PF_CONFIG_DIR", str(tmp_path))

    with pytest.raises(FileNotFoundError, match=r"dev\.yaml"):
        Settings()


def test_config_file_follows_app_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "prod")

    assert config_file() == CONFIG_DIR / "prod.yaml"


def test_get_settings_loads_once() -> None:
    assert get_settings() is get_settings()


def test_offpeak_window_may_cross_midnight_but_not_be_empty() -> None:
    OffPeakWindow(start=time(22, 0), end=time(6, 0))  # valid

    with pytest.raises(ValidationError, match="must differ"):
        OffPeakWindow(start=time(22, 0), end=time(22, 0))


def test_training_split_dates_must_be_in_order() -> None:
    with pytest.raises(ValidationError, match="before validation_end"):
        TrainingSettings(train_end=date(2010, 1, 1), validation_end=date(2009, 1, 1))
