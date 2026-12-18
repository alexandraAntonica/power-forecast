"""Settings for every environment (dev / test / acc / prod), validated at startup.

Values are read, from highest to lowest priority, from:

1. environment variables prefixed ``PF_``, with ``__`` between nested names,
   e.g. ``PF_HOUSEHOLD__SUBSCRIBED_KVA=9`` or ``PF_SPARK__MASTER=local[2]``;
2. the YAML file ``<config dir>/<APP_ENV>.yaml``.

``APP_ENV`` picks the environment (default ``dev``); ``PF_CONFIG_DIR`` picks the folder
(default ``config``). A missing file or an invalid value stops the program with a clear error.
"""

import os
from datetime import date, time
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, PositiveFloat, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

Environment = Literal["dev", "test", "acc", "prod"]
# Subscribed power levels offered to French households (kVA).
SUBSCRIBED_KVA_LEVELS = (3, 6, 9, 12, 15, 18, 24, 30, 36)


class DatasetSettings(BaseModel):
    url: str
    sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")


class PathsSettings(BaseModel):
    raw_zip: Path
    raw_file: Path
    hourly: Path
    features: Path
    models: Path


class SparkSettings(BaseModel):
    master: str = "local[*]"
    driver_memory: str = "4g"
    shuffle_partitions: int = Field(default=8, ge=1)
    ui_enabled: bool = False


class OffPeakWindow(BaseModel):
    """The household's daily off-peak hours; the window may cross midnight (22:00-06:00)."""

    start: time
    end: time

    @model_validator(mode="after")
    def _not_empty(self) -> Self:
        if self.start == self.end:
            raise ValueError("off-peak start and end must differ")
        return self


class Prices(BaseModel):
    peak: PositiveFloat
    offpeak: PositiveFloat


class HouseholdSettings(BaseModel):
    subscribed_kva: int
    offpeak: OffPeakWindow
    price_eur_per_kwh: Prices

    @field_validator("subscribed_kva")
    @classmethod
    def _standard_level(cls, value: int) -> int:
        if value not in SUBSCRIBED_KVA_LEVELS:
            raise ValueError(f"subscribed_kva must be one of {SUBSCRIBED_KVA_LEVELS}")
        return value


class ApplianceSettings(BaseModel):
    """A schedulable appliance. ``hours`` may be fractional (1.5 = 90 minutes): the cost uses it as is,
    the breaker check covers every whole hour the run touches."""

    power_kw: PositiveFloat
    hours: float = Field(gt=0, le=24)


class TrainingSettings(BaseModel):
    """Time-based split: train before ``train_end``, validate until ``validation_end``, test after."""

    train_end: date
    validation_end: date

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.train_end >= self.validation_end:
            raise ValueError("train_end must be before validation_end")
        return self


def _environment() -> str:
    return os.environ.get("APP_ENV", "dev")


def config_file() -> Path:
    """The YAML file for the current ``APP_ENV``."""
    return Path(os.environ.get("PF_CONFIG_DIR", "config")) / f"{_environment()}.yaml"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PF_", env_nested_delimiter="__", extra="forbid")

    env: Environment = Field(default_factory=_environment)  # type: ignore[arg-type]
    dataset: DatasetSettings
    paths: PathsSettings
    spark: SparkSettings = SparkSettings()
    household: HouseholdSettings
    appliances: dict[str, ApplianceSettings] = Field(min_length=1)
    training: TrainingSettings

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        path = config_file()
        if not path.is_file():
            raise FileNotFoundError(f"No config file for APP_ENV={_environment()!r}: expected {path}")
        return init_settings, env_settings, YamlConfigSettingsSource(settings_cls, yaml_file=path)


@lru_cache(
    maxsize=1
)  # "LRU" means Least Recently Used: when the cache is full, the oldest unused result is thrown out.
def get_settings() -> Settings:
    """Load and validate the settings once per process."""
    return Settings()
