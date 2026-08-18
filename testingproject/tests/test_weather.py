"""Tests for OpenWeather retrieval, bounded retries, parsing, and cache fallback."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable

import httpx
import pytest
from conftest import FrozenClock

from qnova.config import AppConfig, ComfortConfig, WeatherConfig
from qnova.db import Database
from qnova.models import WeatherPoint, WeatherSnapshot
from qnova.weather import (
    MissingWeatherAPIKeyError,
    WeatherClient,
    WeatherConfigurationError,
    WeatherResponseError,
    WeatherUnavailableError,
)


def _config(
    *,
    api_key: str | None = "weather-secret",
    cache_s: int = 900,
    timeout_s: float = 10.0,
    latitude: float = 13.0827,
    longitude: float = 80.2707,
    forecast_hours: int = 2,
) -> AppConfig:
    return AppConfig(
        weather=WeatherConfig(
            latitude=latitude,
            longitude=longitude,
            cache_s=cache_s,
            timeout_s=timeout_s,
            api_key=api_key,
        ),
        comfort=ComfortConfig(forecast_hours=forecast_hours),
    )


def _payload(now: int) -> dict[str, object]:
    return {
        "lat": 13.0827,
        "appid": "server-echo-must-not-be-cached",
        "current": {
            "dt": now - 15,
            "temp": 31.5,
            "humidity": 68,
            "wind_speed": 2.25,
            "pressure": 1008,
        },
        "hourly": [
            {"dt": now, "temp": 31.0, "humidity": 67, "wind_speed": 2.0},
            {"dt": now + 3_600, "temp": 30.0, "humidity": 70, "wind_speed": 1.5},
            {"dt": now + 7_200, "temp": 29.0, "humidity": 72, "wind_speed": 1.0},
            {"dt": now + 10_800, "temp": 28.0, "humidity": 75, "wind_speed": 0.5},
        ],
    }


def _seed_cache(
    db: Database,
    config: AppConfig,
    fetched_ts: int,
    payload: dict[str, object],
) -> None:
    key = (
        "openweather-onecall-v3:"
        f"lat={config.weather.latitude:.6f}:lon={config.weather.longitude:.6f}:units=metric"
    )
    db.execute(
        "INSERT INTO weather_cache(cache_key,fetched_ts,payload_json) VALUES (?,?,?)",
        (key, fetched_ts, json.dumps(payload)),
    )


def _client(
    handler: Callable[[httpx.Request], httpx.Response],
) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_live_response_uses_metric_one_call_timeout_and_sanitised_cache(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    """A live response preserves reported zeroes and never persists secrets or extras."""

    now = int(frozen_clock())
    observed: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append(request)
        return httpx.Response(200, json=_payload(now))

    config = _config(timeout_s=7.5)
    with _client(handler) as http_client:
        result = WeatherClient(
            config,
            db,
            clock=frozen_clock,
            http_client=http_client,
        ).get_weather()

    assert result == WeatherSnapshot(
        current=WeatherPoint(now - 15, 31.5, 68.0, 2.25),
        forecast=(
            WeatherPoint(now + 3_600, 30.0, 70.0, 1.5),
            WeatherPoint(now + 7_200, 29.0, 72.0, 1.0),
        ),
        fetched_ts=now,
        from_cache=False,
    )
    assert len(observed) == 1
    request = observed[0]
    assert request.url.path == "/data/3.0/onecall"
    assert request.url.params["lat"] == "13.0827"
    assert request.url.params["lon"] == "80.2707"
    assert request.url.params["units"] == "metric"
    assert request.url.params["appid"] == "weather-secret"
    assert set(request.extensions["timeout"].values()) == {7.5}

    cached = str(db.query("SELECT payload_json FROM weather_cache")[0]["payload_json"])
    assert "weather-secret" not in cached
    assert "server-echo-must-not-be-cached" not in cached
    assert "pressure" not in cached


def test_dependency_http_logging_redacts_the_api_key(
    db: Database,
    frozen_clock: FrozenClock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Enabling HTTPX INFO logs cannot expose the required query-string secret."""

    secret = "never-print-this-key"
    caplog.set_level(logging.INFO, logger="httpx")
    with _client(lambda _: httpx.Response(200, json=_payload(int(frozen_clock())))) as client:
        WeatherClient(
            _config(api_key=secret),
            db,
            clock=frozen_clock,
            http_client=client,
        ).get_weather()

    assert secret not in caplog.text
    assert "appid=<redacted>" in caplog.text


def test_fresh_cache_is_preferred_without_an_api_key(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    """Fresh cached observations avoid the network, including during key-free demos."""

    now = int(frozen_clock())
    config = _config(api_key=None)
    _seed_cache(db, config, now - 100, _payload(now))

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected network request: {request.url.host}")

    with _client(handler) as http_client:
        result = WeatherClient(
            config,
            db,
            clock=frozen_clock,
            http_client=http_client,
        ).get_weather()

    assert result.from_cache
    assert result.fetched_ts == now - 100
    assert [point.ts for point in result.forecast] == [now + 3_600, now + 7_200]


def test_cache_key_is_scoped_to_coordinates(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    """Weather from one configured location is never reused for another location."""

    now = int(frozen_clock())
    chennai = _config(api_key=None)
    _seed_cache(db, chennai, now, _payload(now))
    bengaluru = _config(api_key=None, latitude=12.9716, longitude=77.5946)

    with pytest.raises(MissingWeatherAPIKeyError, match="OPENWEATHER_API_KEY"):
        WeatherClient(bengaluru, db, clock=frozen_clock).get_weather()


def test_network_failure_retries_once_then_uses_stale_cache(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    """A stale real response remains usable after two bounded network attempts."""

    now = int(frozen_clock())
    config = _config(cache_s=60)
    _seed_cache(db, config, now - 600, _payload(now))
    calls = 0
    sleeps: list[float] = []
    jitter_bounds: list[tuple[float, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectTimeout("offline", request=request)

    def jitter(lower: float, upper: float) -> float:
        jitter_bounds.append((lower, upper))
        return 0.125

    with _client(handler) as http_client:
        result = WeatherClient(
            config,
            db,
            clock=frozen_clock,
            http_client=http_client,
            sleeper=sleeps.append,
            jitter=jitter,
        ).get_weather()

    assert calls == 2
    assert sleeps == [0.375]
    assert jitter_bounds == [(0.0, 0.25)]
    assert result.from_cache
    assert result.fetched_ts == now - 600


def test_retry_can_recover_and_replace_stale_cache(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    """A successful retry is returned live and atomically refreshes the cached payload."""

    now = int(frozen_clock())
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, request=request)
        return httpx.Response(200, json=_payload(now))

    with _client(handler) as http_client:
        result = WeatherClient(
            _config(),
            db,
            clock=frozen_clock,
            http_client=http_client,
            sleeper=lambda _: None,
            jitter=lambda _low, _high: 0.0,
        ).get_weather()

    assert attempts == 2
    assert not result.from_cache
    assert db.query("SELECT fetched_ts FROM weather_cache")[0]["fetched_ts"] == now


def test_missing_key_and_unavailable_service_have_distinct_typed_errors(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    """Callers can distinguish broken configuration from a transient service outage."""

    with pytest.raises(MissingWeatherAPIKeyError):
        WeatherClient(_config(api_key=None), db, clock=frozen_clock).get_weather()

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.NetworkError("offline", request=request)

    with _client(handler) as http_client, pytest.raises(WeatherUnavailableError):
        WeatherClient(
            _config(),
            db,
            clock=frozen_clock,
            http_client=http_client,
            sleeper=lambda _: None,
            jitter=lambda _low, _high: 0.0,
        ).get_weather()
    assert calls == 2


def test_malformed_current_is_retried_and_never_fabricated(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    """A current observation missing actual wind data is rejected after one retry."""

    now = int(frozen_clock())
    malformed = _payload(now)
    current = malformed["current"]
    assert isinstance(current, dict)
    del current["wind_speed"]
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=malformed, request=request)

    with _client(handler) as http_client, pytest.raises(WeatherResponseError):
        WeatherClient(
            _config(),
            db,
            clock=frozen_clock,
            http_client=http_client,
            sleeper=lambda _: None,
            jitter=lambda _low, _high: 0.0,
        ).get_weather()

    assert calls == 2
    assert db.query("SELECT * FROM weather_cache") == []


def test_invalid_hourly_points_are_omitted_instead_of_filled_with_zero(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    """Partial forecasts contain only values OpenWeather actually supplied."""

    now = int(frozen_clock())
    payload = _payload(now)
    hourly = payload["hourly"]
    assert isinstance(hourly, list)
    hourly[1] = {"dt": now + 3_600, "temp": 30.0, "humidity": 70}
    hourly[2] = {
        "dt": now + 7_200,
        "temp": 29.0,
        "humidity": 0,
        "wind_speed": 0,
    }

    with _client(lambda _: httpx.Response(200, json=payload)) as http_client:
        result = WeatherClient(
            _config(),
            db,
            clock=frozen_clock,
            http_client=http_client,
        ).get_weather()

    assert result.forecast == (WeatherPoint(now + 7_200, 29.0, 0.0, 0.0),)


def test_missing_location_is_reported_without_network(
    db: Database, frozen_clock: FrozenClock
) -> None:
    """Weather advice must not silently assume a household location."""

    config = AppConfig(weather=WeatherConfig(api_key="present"))
    with pytest.raises(WeatherConfigurationError, match="QNOVA_LATITUDE"):
        WeatherClient(config, db, clock=frozen_clock).get_weather()
