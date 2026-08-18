"""Tests for central configuration precedence and secret handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from qnova.config import load_config
from qnova.models import TariffSlab

CONFIG_ENVIRONMENT = (
    "QNOVA_CONFIG",
    "QNOVA_TIMEZONE",
    "QNOVA_DB_PATH",
    "QNOVA_DB_BUSY_MS",
    "QNOVA_DB_RETRIES",
    "QNOVA_POLL_INTERVAL_S",
    "QNOVA_STALE_S",
    "QNOVA_WARN_PPM",
    "QNOVA_ALARM_PPM",
    "QNOVA_CLEAR_PPM",
    "QNOVA_CLEAR_HOLD_S",
    "QNOVA_MQ_WARMUP_S",
    "QNOVA_NOMINAL_VOLTS",
    "QNOVA_MAX_GAP_S",
    "QNOVA_CYCLE_DAYS",
    "QNOVA_DEVICE_WATTS",
    "QNOVA_TARIFF_SLABS",
    "QNOVA_STANDBY_HOURS",
    "QNOVA_PROJECTION_MIN_DAYS",
    "QNOVA_WEIGHTED_MIN_DAYS",
    "QNOVA_TOP_REDUCTION_PCT",
    "QNOVA_STANDBY_REDUCTION_PCT",
    "QNOVA_NIGHT_REDUCTION_PCT",
    "QNOVA_SLAB_PROXIMITY_PCT",
    "QNOVA_NIGHT_RUNTIME_DAYS",
    "QNOVA_RISING_TREND_PCT",
    "QNOVA_AC_WATTS",
    "QNOVA_AC_AVOIDED_HOURS",
    "QNOVA_COMFORT_MIN_C",
    "QNOVA_COMFORT_MAX_C",
    "QNOVA_VENT_DELTA_C",
    "QNOVA_VENT_MAX_C",
    "QNOVA_FORECAST_HOURS",
    "QNOVA_LATITUDE",
    "QNOVA_LONGITUDE",
    "QNOVA_WEATHER_CACHE_S",
    "QNOVA_WEATHER_TIMEOUT_S",
    "QNOVA_LLM_MODEL",
    "QNOVA_LLM_TIMEOUT_S",
    "QNOVA_LLM_RETRIES",
    "QNOVA_LLM_TEMPERATURE",
    "QNOVA_MAX_TOOL_ITERATIONS",
    "OPENAI_API_KEY",
    "OPENWEATHER_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_configuration_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep host environment configuration from leaking into deterministic tests."""

    for name in CONFIG_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)


def _write_config(path: Path) -> None:
    path.write_text(
        """
timezone = "UTC"

[database]
path = "from-toml.db"
busy_timeout_ms = 1234
write_retries = 2

[sensors]
poll_interval_s = 7.5
stale_s = 45
warn_ppm = 410

[energy]
nominal_volts = 220
cycle_days = 30
device_watts = [10, 20, 30, 40]
tariff_slabs = [[100, 1.5], [200, 3.0], ["unbounded", 5.0]]

[comfort]
comfort_max_c = 28
vent_delta_c = 1.5

[weather]
latitude = 11.5
longitude = 77.25
cache_s = 600
api_key = "toml-weather-secret-must-be-ignored"

[llm]
model = "toml-model"
max_tool_iterations = 4
api_key = "toml-openai-secret-must-be-ignored"
""".strip(),
        encoding="utf-8",
    )


def test_toml_values_load_and_environment_overrides_take_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A checked-in TOML can set tunables while deployment environment wins."""

    path = tmp_path / "qnova.toml"
    _write_config(path)
    environment_db = tmp_path / "from-environment.db"
    monkeypatch.setenv("QNOVA_TIMEZONE", "Asia/Kolkata")
    monkeypatch.setenv("QNOVA_DB_PATH", str(environment_db))
    monkeypatch.setenv("QNOVA_WARN_PPM", "512.5")
    monkeypatch.setenv("QNOVA_DEVICE_WATTS", "[11, 22, 33, 44]")
    monkeypatch.setenv("QNOVA_LLM_MODEL", "environment-model")

    config = load_config(path)

    assert config.timezone == "Asia/Kolkata"
    assert config.database.path == environment_db
    assert config.database.busy_timeout_ms == 1234
    assert config.database.write_retries == 2
    assert config.sensors.poll_interval_s == 7.5
    assert config.sensors.stale_s == 45.0
    assert config.sensors.warn_ppm == 512.5
    assert config.energy.nominal_volts == 220.0
    assert config.energy.cycle_days == 30
    assert config.energy.device_watts == (11.0, 22.0, 33.0, 44.0)
    assert config.energy.tariff_slabs == (
        TariffSlab(100.0, 1.5),
        TariffSlab(200.0, 3.0),
        TariffSlab(None, 5.0),
    )
    assert config.comfort.comfort_max_c == 28.0
    assert config.comfort.vent_delta_c == 1.5
    assert config.weather.latitude == 11.5
    assert config.weather.longitude == 77.25
    assert config.weather.cache_s == 600
    assert config.llm.model == "environment-model"
    assert config.llm.max_tool_iterations == 4


def test_config_path_can_come_from_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default loader honors QNOVA_CONFIG without changing process cwd."""

    path = tmp_path / "custom.toml"
    _write_config(path)
    monkeypatch.setenv("QNOVA_CONFIG", str(path))

    assert load_config().sensors.poll_interval_s == 7.5


def test_api_secrets_are_loaded_from_environment_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TOML secret-shaped keys are ignored and actual keys are redacted from repr."""

    path = tmp_path / "qnova.toml"
    _write_config(path)

    without_environment = load_config(path)
    assert without_environment.llm.api_key is None
    assert without_environment.weather.api_key is None
    assert "toml-openai-secret" not in repr(without_environment)
    assert "toml-weather-secret" not in repr(without_environment)

    monkeypatch.setenv("OPENAI_API_KEY", "environment-openai-secret")
    monkeypatch.setenv("OPENWEATHER_API_KEY", "environment-weather-secret")
    with_environment = load_config(path)

    assert with_environment.llm.api_key == "environment-openai-secret"
    assert with_environment.weather.api_key == "environment-weather-secret"
    assert "environment-openai-secret" not in repr(with_environment)
    assert "environment-weather-secret" not in repr(with_environment)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("[sensors]\nclear_ppm=500\nwarn_ppm=400\nalarm_ppm=800", "gas thresholds"),
        ("[weather]\nlatitude=12.0", "configured together"),
        (
            '[energy]\ntariff_slabs=[[100,1.0],["unbounded",2.0],[200,3.0]]',
            "tariff slabs",
        ),
    ],
)
def test_invalid_configuration_is_rejected_early(
    tmp_path: Path, body: str, message: str
) -> None:
    path = tmp_path / "invalid.toml"
    path.write_text(body, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_config(path)
