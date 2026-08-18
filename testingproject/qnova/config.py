"""Central configuration with TOML and environment overrides, excluding secrets."""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from qnova.models import TariffSlab


@dataclass(frozen=True, slots=True)
class DatabaseConfig:
    """SQLite storage and contention settings."""

    path: Path = Path.home() / "ArduinoApps" / "QNova" / "data" / "qnova.db"
    busy_timeout_ms: int = 5_000
    write_retries: int = 3


@dataclass(frozen=True, slots=True)
class SensorConfig:
    """Polling, staleness, and deterministic gas thresholds."""

    poll_interval_s: float = 5.0
    stale_s: float = 20.0
    warn_ppm: float = 400.0
    alarm_ppm: float = 800.0
    clear_ppm: float = 300.0
    clear_hold_s: int = 30
    mq_warmup_s: int = 180


def _default_slabs() -> tuple[TariffSlab, ...]:
    return (
        TariffSlab(100.0, 0.0),
        TariffSlab(200.0, 2.35),
        TariffSlab(400.0, 4.70),
        TariffSlab(500.0, 6.30),
        TariffSlab(600.0, 8.40),
        TariffSlab(800.0, 9.45),
        TariffSlab(1_000.0, 10.50),
        TariffSlab(None, 11.55),
    )


@dataclass(frozen=True, slots=True)
class EnergyConfig:
    """Electrical assumptions, billing settings, and deterministic advice thresholds."""

    nominal_volts: float = 230.0
    max_gap_s: int = 30
    cycle_days: int = 60
    device_watts: tuple[float, ...] = (12.0, 10.0, 8.0, 9.0)
    device_names: tuple[str, ...] = (
        "room light",
        "back light",
        "pc back light",
        "lamp",
    )
    tariff_slabs: tuple[TariffSlab, ...] = field(default_factory=_default_slabs)
    standby_hours_per_day: float = 8.0
    projection_min_days: int = 3
    weighted_projection_min_days: int = 14
    top_consumer_reduction_pct: float = 10.0
    standby_reduction_pct: float = 75.0
    night_reduction_pct: float = 75.0
    slab_proximity_pct: float = 15.0
    night_runtime_days: int = 3
    rising_trend_pct: float = 20.0
    ac_watts: float = 1_500.0
    ac_avoided_hours: float = 2.0


@dataclass(frozen=True, slots=True)
class ComfortConfig:
    """Comfort band and natural-ventilation decision thresholds."""

    comfort_min_c: float = 23.0
    comfort_max_c: float = 29.0
    vent_delta_c: float = 2.0
    vent_max_c: float = 30.0
    forecast_hours: int = 12


@dataclass(frozen=True, slots=True)
class WeatherConfig:
    """OpenWeather location, caching, and network limits; the key stays in the environment."""

    latitude: float | None = None
    longitude: float | None = None
    cache_s: int = 900
    timeout_s: float = 10.0
    api_key: str | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """OpenAI model and bounded-call settings; the key stays in the environment."""

    model: str = "gpt-5.6-luna"
    timeout_s: float = 10.0
    max_retries: int = 1
    temperature: float = 0.3
    max_tool_iterations: int = 6
    api_key: str | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Complete immutable application configuration."""

    timezone: str = "Asia/Kolkata"
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    comfort: ComfortConfig = field(default_factory=ComfortConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)


def _read_toml(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        return cast(dict[str, object], tomllib.load(handle))


def _section(data: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = data.get(name, {})
    return cast(Mapping[str, object], value) if isinstance(value, dict) else {}


def _pick(section: Mapping[str, object], key: str, env: str, default: object) -> object:
    raw = os.getenv(env)
    if raw is not None:
        return raw
    return section.get(key, default)


def _number(value: object, target: type[float] | type[int]) -> float | int:
    return target(str(value))


def _optional_float(value: object) -> float | None:
    """Parse an optional coordinate without inventing a default household location."""

    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return float(_number(value, float))


def _float_tuple(value: object, default: tuple[float, ...]) -> tuple[float, ...]:
    if value is default:
        return default
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("device_watts must be a JSON/TOML array")
    return tuple(float(item) for item in parsed)


def _slabs(value: object, default: tuple[TariffSlab, ...]) -> tuple[TariffSlab, ...]:
    if value is default:
        return default
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, list):
        raise ValueError("tariff_slabs must be an array of [limit, rate] pairs")
    result: list[TariffSlab] = []
    for pair in parsed:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("each tariff slab must contain [limit, rate]")
        raw_limit = pair[0]
        unbounded = raw_limit is None or (
            isinstance(raw_limit, str)
            and raw_limit.strip().lower() in {"none", "inf", "unbounded"}
        )
        limit = None if unbounded else float(raw_limit)
        result.append(TariffSlab(limit, float(pair[1])))
    return tuple(result)


def _database_config(data: Mapping[str, object]) -> DatabaseConfig:
    section = _section(data, "database")
    defaults = DatabaseConfig()
    return DatabaseConfig(
        path=Path(str(_pick(section, "path", "QNOVA_DB_PATH", defaults.path))).expanduser(),
        busy_timeout_ms=int(_number(_pick(section, "busy_timeout_ms", "QNOVA_DB_BUSY_MS", defaults.busy_timeout_ms), int)),
        write_retries=int(_number(_pick(section, "write_retries", "QNOVA_DB_RETRIES", defaults.write_retries), int)),
    )


def _sensor_config(data: Mapping[str, object]) -> SensorConfig:
    section, defaults = _section(data, "sensors"), SensorConfig()
    return SensorConfig(
        poll_interval_s=float(_number(_pick(section, "poll_interval_s", "QNOVA_POLL_INTERVAL_S", defaults.poll_interval_s), float)),
        stale_s=float(_number(_pick(section, "stale_s", "QNOVA_STALE_S", defaults.stale_s), float)),
        warn_ppm=float(_number(_pick(section, "warn_ppm", "QNOVA_WARN_PPM", defaults.warn_ppm), float)),
        alarm_ppm=float(_number(_pick(section, "alarm_ppm", "QNOVA_ALARM_PPM", defaults.alarm_ppm), float)),
        clear_ppm=float(_number(_pick(section, "clear_ppm", "QNOVA_CLEAR_PPM", defaults.clear_ppm), float)),
        clear_hold_s=int(_number(_pick(section, "clear_hold_s", "QNOVA_CLEAR_HOLD_S", defaults.clear_hold_s), int)),
        mq_warmup_s=int(_number(_pick(section, "mq_warmup_s", "QNOVA_MQ_WARMUP_S", defaults.mq_warmup_s), int)),
    )


def _energy_config(data: Mapping[str, object]) -> EnergyConfig:
    section, defaults = _section(data, "energy"), EnergyConfig()
    watts = _float_tuple(_pick(section, "device_watts", "QNOVA_DEVICE_WATTS", defaults.device_watts), defaults.device_watts)
    slabs = _slabs(_pick(section, "tariff_slabs", "QNOVA_TARIFF_SLABS", defaults.tariff_slabs), defaults.tariff_slabs)
    if len(watts) != 4:
        raise ValueError("exactly four relay device wattages are required")
    return EnergyConfig(
        nominal_volts=float(_number(_pick(section, "nominal_volts", "QNOVA_NOMINAL_VOLTS", defaults.nominal_volts), float)),
        max_gap_s=int(_number(_pick(section, "max_gap_s", "QNOVA_MAX_GAP_S", defaults.max_gap_s), int)),
        cycle_days=int(_number(_pick(section, "cycle_days", "QNOVA_CYCLE_DAYS", defaults.cycle_days), int)),
        device_watts=watts,
        tariff_slabs=slabs,
        standby_hours_per_day=float(_number(_pick(section, "standby_hours_per_day", "QNOVA_STANDBY_HOURS", defaults.standby_hours_per_day), float)),
        projection_min_days=int(_number(_pick(section, "projection_min_days", "QNOVA_PROJECTION_MIN_DAYS", defaults.projection_min_days), int)),
        weighted_projection_min_days=int(_number(_pick(section, "weighted_projection_min_days", "QNOVA_WEIGHTED_MIN_DAYS", defaults.weighted_projection_min_days), int)),
        top_consumer_reduction_pct=float(_number(_pick(section, "top_consumer_reduction_pct", "QNOVA_TOP_REDUCTION_PCT", defaults.top_consumer_reduction_pct), float)),
        standby_reduction_pct=float(_number(_pick(section, "standby_reduction_pct", "QNOVA_STANDBY_REDUCTION_PCT", defaults.standby_reduction_pct), float)),
        night_reduction_pct=float(_number(_pick(section, "night_reduction_pct", "QNOVA_NIGHT_REDUCTION_PCT", defaults.night_reduction_pct), float)),
        slab_proximity_pct=float(_number(_pick(section, "slab_proximity_pct", "QNOVA_SLAB_PROXIMITY_PCT", defaults.slab_proximity_pct), float)),
        night_runtime_days=int(_number(_pick(section, "night_runtime_days", "QNOVA_NIGHT_RUNTIME_DAYS", defaults.night_runtime_days), int)),
        rising_trend_pct=float(_number(_pick(section, "rising_trend_pct", "QNOVA_RISING_TREND_PCT", defaults.rising_trend_pct), float)),
        ac_watts=float(_number(_pick(section, "ac_watts", "QNOVA_AC_WATTS", defaults.ac_watts), float)),
        ac_avoided_hours=float(_number(_pick(section, "ac_avoided_hours", "QNOVA_AC_AVOIDED_HOURS", defaults.ac_avoided_hours), float)),
    )


def _comfort_config(data: Mapping[str, object]) -> ComfortConfig:
    section, defaults = _section(data, "comfort"), ComfortConfig()
    return ComfortConfig(
        comfort_min_c=float(_number(_pick(section, "comfort_min_c", "QNOVA_COMFORT_MIN_C", defaults.comfort_min_c), float)),
        comfort_max_c=float(_number(_pick(section, "comfort_max_c", "QNOVA_COMFORT_MAX_C", defaults.comfort_max_c), float)),
        vent_delta_c=float(_number(_pick(section, "vent_delta_c", "QNOVA_VENT_DELTA_C", defaults.vent_delta_c), float)),
        vent_max_c=float(_number(_pick(section, "vent_max_c", "QNOVA_VENT_MAX_C", defaults.vent_max_c), float)),
        forecast_hours=int(_number(_pick(section, "forecast_hours", "QNOVA_FORECAST_HOURS", defaults.forecast_hours), int)),
    )


def _network_configs(data: Mapping[str, object]) -> tuple[WeatherConfig, LLMConfig]:
    weather, w = _section(data, "weather"), WeatherConfig()
    llm, model = _section(data, "llm"), LLMConfig()
    return (
        WeatherConfig(
            latitude=_optional_float(
                _pick(weather, "latitude", "QNOVA_LATITUDE", w.latitude)
            ),
            longitude=_optional_float(
                _pick(weather, "longitude", "QNOVA_LONGITUDE", w.longitude)
            ),
            cache_s=int(_number(_pick(weather, "cache_s", "QNOVA_WEATHER_CACHE_S", w.cache_s), int)),
            timeout_s=float(_number(_pick(weather, "timeout_s", "QNOVA_WEATHER_TIMEOUT_S", w.timeout_s), float)),
            api_key=os.getenv("OPENWEATHER_API_KEY"),
        ),
        LLMConfig(
            model=str(_pick(llm, "model", "QNOVA_LLM_MODEL", model.model)),
            timeout_s=float(_number(_pick(llm, "timeout_s", "QNOVA_LLM_TIMEOUT_S", model.timeout_s), float)),
            max_retries=int(_number(_pick(llm, "max_retries", "QNOVA_LLM_RETRIES", model.max_retries), int)),
            temperature=float(_number(_pick(llm, "temperature", "QNOVA_LLM_TEMPERATURE", model.temperature), float)),
            max_tool_iterations=int(_number(_pick(llm, "max_tool_iterations", "QNOVA_MAX_TOOL_ITERATIONS", model.max_tool_iterations), int)),
            api_key=os.getenv("OPENAI_API_KEY"),
        ),
    )


def load_config(path: Path | None = None) -> AppConfig:
    """Load immutable settings from ``qnova.toml`` and then environment overrides."""

    config_path = path or Path(os.getenv("QNOVA_CONFIG", "qnova.toml"))
    data = _read_toml(config_path)
    weather, llm = _network_configs(data)
    timezone = str(_pick(data, "timezone", "QNOVA_TIMEZONE", "Asia/Kolkata"))
    config = AppConfig(
        timezone=timezone,
        database=_database_config(data),
        sensors=_sensor_config(data),
        energy=_energy_config(data),
        comfort=_comfort_config(data),
        weather=weather,
        llm=llm,
    )
    _validate_config(config)
    return config


def _validate_config(config: AppConfig) -> None:
    """Reject unsafe or internally inconsistent settings before any I/O starts."""

    sensors, energy = config.sensors, config.energy
    if sensors.poll_interval_s <= 0 or sensors.stale_s < 0:
        raise ValueError("poll_interval_s must be positive and stale_s non-negative")
    if not sensors.clear_ppm < sensors.warn_ppm < sensors.alarm_ppm:
        raise ValueError("gas thresholds must satisfy clear_ppm < warn_ppm < alarm_ppm")
    if sensors.clear_hold_s < 0 or sensors.mq_warmup_s < 0:
        raise ValueError("gas timing values must be non-negative")
    if energy.nominal_volts <= 0 or energy.max_gap_s <= 0 or energy.cycle_days <= 0:
        raise ValueError("energy voltage, max gap, and cycle length must be positive")
    if len(energy.device_watts) != 4 or any(value < 0 for value in energy.device_watts):
        raise ValueError("exactly four non-negative device wattages are required")
    limits = [slab.upto_units for slab in energy.tariff_slabs]
    finite = [value for value in limits if value is not None]
    if (
        not limits
        or limits[-1] is not None
        or any(value is None for value in limits[:-1])
        or finite != sorted(set(finite))
    ):
        raise ValueError("tariff slabs must increase and end with an unbounded slab")
    if any(slab.rate_per_unit < 0 for slab in energy.tariff_slabs):
        raise ValueError("tariff rates must be non-negative")
    percentages = (
        energy.top_consumer_reduction_pct,
        energy.standby_reduction_pct,
        energy.night_reduction_pct,
        energy.slab_proximity_pct,
        energy.rising_trend_pct,
    )
    if any(not 0 <= value <= 100 for value in percentages):
        raise ValueError("energy advice percentages must be between 0 and 100")
    if not 0 <= energy.night_runtime_days <= 7:
        raise ValueError("night_runtime_days must be between 0 and 7")
    if config.comfort.comfort_min_c >= config.comfort.comfort_max_c:
        raise ValueError("comfort_min_c must be lower than comfort_max_c")
    weather = config.weather
    if (weather.latitude is None) != (weather.longitude is None):
        raise ValueError("weather latitude and longitude must be configured together")
    if weather.latitude is not None and not -90 <= weather.latitude <= 90:
        raise ValueError("weather latitude must be between -90 and 90")
    if weather.longitude is not None and not -180 <= weather.longitude <= 180:
        raise ValueError("weather longitude must be between -180 and 180")
    if config.llm.max_tool_iterations < 1 or config.llm.max_retries < 0:
        raise ValueError("LLM iteration cap must be positive and retries non-negative")
    if config.weather.cache_s <= 0 or config.weather.timeout_s <= 0:
        raise ValueError("weather cache and timeout must be positive")
    if config.llm.timeout_s <= 0 or not config.llm.model.strip():
        raise ValueError("LLM timeout must be positive and model must be non-empty")
    try:
        ZoneInfo(config.timezone)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"unknown timezone: {config.timezone}") from exc
