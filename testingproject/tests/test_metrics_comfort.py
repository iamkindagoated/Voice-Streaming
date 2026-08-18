from __future__ import annotations

import pytest

from qnova.metrics.comfort import ac_recommendation, apparent_temperature_c, comfort_stats
from qnova.models import Reading, WeatherPoint


def test_apparent_temperature_matches_bom_formula() -> None:
    # At 25 C, 50% RH, still air: vapour pressure is about 15.84 hPa.
    assert apparent_temperature_c(25, 50, 0) == pytest.approx(26.23, abs=0.02)


def test_comfort_stats_preserve_missing_humidity_and_integrate_hours() -> None:
    readings = [Reading(0, "temp", 30), Reading(1_800, "temp", 28), Reading(3_600, "temp", 22)]
    result = comfort_stats(readings, comfort_min_c=23, comfort_max_c=29, max_gap_s=3_600)
    assert result.temp_min_c == 22
    assert result.temp_max_c == 30
    assert result.temp_mean_c == pytest.approx(80 / 3)
    assert result.humidity_mean_pct is None
    assert result.hours_outside_band == pytest.approx(0.5)


def test_comfort_stats_without_temperature_preserve_reported_humidity() -> None:
    readings = [
        Reading(0, "hum", 50),
        Reading(60, "hum", 70),
        Reading(120, "temp", -1),
        Reading(180, "hum", float("nan")),
    ]
    result = comfort_stats(readings, comfort_min_c=23, comfort_max_c=29)
    assert result.temp_min_c is None
    assert result.temp_max_c is None
    assert result.temp_mean_c is None
    assert result.humidity_mean_pct == 60
    assert result.hours_outside_band is None


def test_ac_unnecessary_when_already_comfortable() -> None:
    result = ac_recommendation(28, 31, 31, 50, [])
    assert result.decision == "AC_UNNECESSARY"


def test_open_windows_when_outside_is_cooler_now() -> None:
    result = ac_recommendation(32, 28, 27, 60, [])
    assert result.decision == "OPEN_WINDOWS"
    assert result.delta_c == 4


def test_wait_until_forecast_relief() -> None:
    forecast = [WeatherPoint(3_600, 26, 50, 0)]
    result = ac_recommendation(32, 31, 31, 60, forecast)
    assert result.decision == "WAIT_UNTIL"
    assert result.wait_until_ts == 3_600


def test_ac_justified_when_no_outdoor_relief() -> None:
    forecast = [WeatherPoint(3_600, 33, 70, 0)]
    result = ac_recommendation(32, 34, 33, 75, forecast)
    assert result.decision == "AC_JUSTIFIED"
    assert "humidity" in result.reason
