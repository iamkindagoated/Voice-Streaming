"""OpenWeather current/forecast retrieval with a resilient SQLite cache."""

from __future__ import annotations

import json
import logging
import math
import random
import re
import sqlite3
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import cast

import httpx

from qnova.config import AppConfig
from qnova.db import Database
from qnova.models import WeatherPoint, WeatherSnapshot

LOGGER = logging.getLogger(__name__)

ONE_CALL_URL = "https://api.openweathermap.org/data/3.0/onecall"
_UNITS = "metric"
_ATTEMPTS = 2

Clock = Callable[[], float]
Sleeper = Callable[[float], None]
Jitter = Callable[[float, float], float]


def weather_cache_key(latitude: float, longitude: float) -> str:
    """Return the stable cache identity for one configured household location."""

    return (
        f"openweather-onecall-v3:lat={latitude:.6f}:"
        f"lon={longitude:.6f}:units={_UNITS}"
    )


class _OpenWeatherSecretFilter(logging.Filter):
    """Redact OpenWeather's query-string credential from dependency logs."""

    _pattern = re.compile(r"([?&]appid=)[^&\s\"]+", re.IGNORECASE)

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        record.msg = self._pattern.sub(r"\1<redacted>", message)
        record.args = ()
        return True


def _install_httpx_secret_filter() -> None:
    """Protect keys when an application enables HTTPX's full-URL INFO logging."""

    logger = logging.getLogger("httpx")
    if not any(isinstance(item, _OpenWeatherSecretFilter) for item in logger.filters):
        logger.addFilter(_OpenWeatherSecretFilter())


_install_httpx_secret_filter()


class WeatherError(RuntimeError):
    """Base class for weather failures that callers may handle with a fallback."""


class WeatherConfigurationError(WeatherError):
    """Raised when the household location has not been configured."""


class MissingWeatherAPIKeyError(WeatherError):
    """Raised when no API key or usable cached observation is available."""


class WeatherUnavailableError(WeatherError):
    """Raised when OpenWeather is unavailable and there is no usable cache."""


class WeatherResponseError(WeatherError):
    """Raised when OpenWeather returns no valid current observation."""


@dataclass(frozen=True, slots=True)
class _CachedPayload:
    fetched_ts: int
    payload: Mapping[str, object]


class WeatherClient:
    """Fetch and cache metric OpenWeather data without ever persisting the API key."""

    def __init__(
        self,
        config: AppConfig,
        database: Database,
        *,
        clock: Clock = time.time,
        http_client: httpx.Client | None = None,
        sleeper: Sleeper = time.sleep,
        jitter: Jitter = random.uniform,
    ) -> None:
        self._config = config
        self._database = database
        self._clock = clock
        self._http_client = http_client
        self._sleeper = sleeper
        self._jitter = jitter

    def get_weather(self) -> WeatherSnapshot:
        """Return fresh cache or live weather, allowing valid stale cache on failure."""

        now = int(self._clock())
        cached = self._read_cache()
        cached_snapshot = self._snapshot_from_cache(cached, now)
        if cached_snapshot is not None and self._is_fresh(cached_snapshot, now):
            return cached_snapshot

        api_key = self._config.weather.api_key
        if not api_key:
            if cached_snapshot is not None:
                LOGGER.warning("Weather API key is absent; using stale cached weather")
                return cached_snapshot
            raise MissingWeatherAPIKeyError(
                "OPENWEATHER_API_KEY is not set and no usable cached weather is available"
            )

        try:
            return self._fetch_with_retry(api_key, now)
        except WeatherError as exc:
            if cached_snapshot is None:
                raise
            LOGGER.warning(
                "OpenWeather fetch failed after retry; using stale cached weather (%s)",
                type(exc).__name__,
            )
            return cached_snapshot

    def _fetch_with_retry(self, api_key: str, now: int) -> WeatherSnapshot:
        last_error: Exception | None = None
        for attempt in range(_ATTEMPTS):
            try:
                payload = _normalise_payload(self._request(api_key))
                snapshot = _snapshot(payload, now, False, now, self._forecast_hours)
                self._write_cache(payload, now)
                return snapshot
            except (httpx.HTTPError, ValueError, WeatherResponseError) as exc:
                last_error = exc
                if attempt + 1 < _ATTEMPTS:
                    base_delay = 0.25 * (2**attempt)
                    self._sleeper(base_delay + self._jitter(0.0, base_delay))

        if isinstance(last_error, (ValueError, WeatherResponseError)):
            raise WeatherResponseError(
                "OpenWeather returned malformed data after one retry"
            ) from None
        raise WeatherUnavailableError(
            "OpenWeather request failed after one retry"
        ) from None

    def _request(self, api_key: str) -> object:
        latitude, longitude = self._coordinates
        params: dict[str, str | float] = {
            "lat": latitude,
            "lon": longitude,
            "appid": api_key,
            "units": _UNITS,
            "exclude": "minutely,daily,alerts",
        }
        if self._http_client is not None:
            response = self._http_client.get(
                ONE_CALL_URL,
                params=params,
                timeout=self._config.weather.timeout_s,
            )
        else:
            with httpx.Client() as client:
                response = client.get(
                    ONE_CALL_URL,
                    params=params,
                    timeout=self._config.weather.timeout_s,
                )
        response.raise_for_status()
        return cast(object, response.json())

    @property
    def _forecast_hours(self) -> int:
        return max(0, int(self._config.comfort.forecast_hours))

    @property
    def _cache_key(self) -> str:
        latitude, longitude = self._coordinates
        return weather_cache_key(latitude, longitude)

    @property
    def _coordinates(self) -> tuple[float, float]:
        weather = self._config.weather
        if weather.latitude is None or weather.longitude is None:
            raise WeatherConfigurationError(
                "Set QNOVA_LATITUDE and QNOVA_LONGITUDE before requesting weather"
            )
        return weather.latitude, weather.longitude

    def _read_cache(self) -> _CachedPayload | None:
        try:
            rows = self._database.query(
                "SELECT fetched_ts,payload_json FROM weather_cache WHERE cache_key=?",
                (self._cache_key,),
            )
        except sqlite3.Error as exc:
            LOGGER.warning("Unable to read weather cache (%s)", type(exc).__name__)
            return None
        if not rows:
            return None
        try:
            raw = cast(object, json.loads(str(rows[0]["payload_json"])))
            payload = _normalise_payload(raw)
        except (ValueError, WeatherResponseError):
            LOGGER.warning("Ignoring malformed cached weather for configured location")
            return None
        return _CachedPayload(int(rows[0]["fetched_ts"]), payload)

    def _write_cache(self, payload: Mapping[str, object], fetched_ts: int) -> None:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        try:
            self._database.execute(
                "INSERT INTO weather_cache(cache_key,fetched_ts,payload_json) VALUES (?,?,?) "
                "ON CONFLICT(cache_key) DO UPDATE SET "
                "fetched_ts=excluded.fetched_ts,payload_json=excluded.payload_json",
                (self._cache_key, fetched_ts, encoded),
            )
        except sqlite3.Error as exc:
            # Live weather remains useful if cache persistence is temporarily unavailable.
            LOGGER.warning("Unable to update weather cache (%s)", type(exc).__name__)

    def _snapshot_from_cache(
        self, cached: _CachedPayload | None, now: int
    ) -> WeatherSnapshot | None:
        if cached is None:
            return None
        try:
            return _snapshot(
                cached.payload,
                cached.fetched_ts,
                True,
                now,
                self._forecast_hours,
            )
        except WeatherResponseError:
            LOGGER.warning("Ignoring cached weather with no valid current observation")
            return None

    def _is_fresh(self, snapshot: WeatherSnapshot, now: int) -> bool:
        age_s = max(
            0,
            now - int(snapshot.fetched_ts),
            now - int(snapshot.current.ts),
        )
        return age_s <= float(self._config.weather.cache_s)


def get_weather(
    config: AppConfig,
    database: Database,
    *,
    clock: Clock = time.time,
    http_client: httpx.Client | None = None,
    sleeper: Sleeper = time.sleep,
    jitter: Jitter = random.uniform,
) -> WeatherSnapshot:
    """Convenience wrapper for one cached OpenWeather lookup."""

    return WeatherClient(
        config,
        database,
        clock=clock,
        http_client=http_client,
        sleeper=sleeper,
        jitter=jitter,
    ).get_weather()


def _normalise_payload(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise WeatherResponseError("weather payload is not an object")
    current_raw = payload.get("current")
    hourly_raw = payload.get("hourly")
    if not isinstance(current_raw, dict) or not isinstance(hourly_raw, list):
        raise WeatherResponseError("weather payload lacks current or hourly data")

    current = _point_from_mapping(current_raw)
    hourly: list[dict[str, object]] = []
    for index, item in enumerate(hourly_raw):
        if not isinstance(item, dict):
            LOGGER.warning("Skipping malformed hourly weather point at index %d", index)
            continue
        try:
            hourly.append(_point_as_mapping(_point_from_mapping(item)))
        except WeatherResponseError:
            LOGGER.warning("Skipping malformed hourly weather point at index %d", index)
    return {"current": _point_as_mapping(current), "hourly": hourly}


def _point_from_mapping(value: Mapping[str, object]) -> WeatherPoint:
    timestamp = _timestamp(value, "dt")
    temperature = _finite_number(value, "temp")
    humidity = _finite_number(value, "humidity")
    wind = _finite_number(value, "wind_speed")
    if not 0.0 <= humidity <= 100.0 or wind < 0.0:
        raise WeatherResponseError("weather point contains an invalid humidity or wind")
    return WeatherPoint(timestamp, temperature, humidity, wind)


def _finite_number(value: Mapping[str, object], key: str) -> float:
    raw = value.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise WeatherResponseError(f"weather point lacks numeric {key}")
    result = float(raw)
    if not math.isfinite(result):
        raise WeatherResponseError(f"weather point contains non-finite {key}")
    return result


def _timestamp(value: Mapping[str, object], key: str) -> int:
    result = _finite_number(value, key)
    if result <= 0.0 or not result.is_integer():
        raise WeatherResponseError("weather point contains an invalid timestamp")
    return int(result)


def _point_as_mapping(point: WeatherPoint) -> dict[str, object]:
    return {
        "dt": point.ts,
        "temp": point.temp_c,
        "humidity": point.humidity_pct,
        "wind_speed": point.wind_mps,
    }


def _snapshot(
    payload: Mapping[str, object],
    fetched_ts: int,
    from_cache: bool,
    now: int,
    forecast_hours: int,
) -> WeatherSnapshot:
    current_raw = payload.get("current")
    hourly_raw = payload.get("hourly")
    if not isinstance(current_raw, dict) or not isinstance(hourly_raw, list):
        raise WeatherResponseError("normalised weather payload is incomplete")
    current = _point_from_mapping(current_raw)
    horizon_ts = now + forecast_hours * 3_600
    forecast = sorted(
        (
            _point_from_mapping(item)
            for item in hourly_raw
            if isinstance(item, dict)
        ),
        key=lambda point: point.ts,
    )
    future = tuple(point for point in forecast if now < point.ts <= horizon_ts)
    return WeatherSnapshot(current, future, fetched_ts, from_cache)
