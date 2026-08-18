"""Pure apparent-temperature statistics and deterministic AC recommendations."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from qnova.models import ACAdvice, Reading, WeatherPoint


@dataclass(frozen=True, slots=True)
class ComfortStats:
    """Indoor temperature and humidity statistics for a requested period."""

    temp_min_c: float | None
    temp_max_c: float | None
    temp_mean_c: float | None
    humidity_mean_pct: float | None
    hours_outside_band: float | None


def apparent_temperature_c(
    temp_c: float, humidity_pct: float, wind_mps: float = 0.0
) -> float:
    """Compute Australian BOM apparent temperature from temperature, humidity, and wind."""

    vapour_pressure = humidity_pct / 100.0 * 6.105 * math.exp(17.27 * temp_c / (237.7 + temp_c))
    return temp_c + 0.33 * vapour_pressure - 0.70 * max(0.0, wind_mps) - 4.0


def comfort_stats(
    readings: Sequence[Reading],
    *,
    comfort_min_c: float,
    comfort_max_c: float,
    max_gap_s: int = 300,
) -> ComfortStats:
    """Summarize reported indoor conditions and time outside the configured band."""

    valid = [
        item
        for item in readings
        if item.value != -1.0 and math.isfinite(item.value)
    ]
    temperatures = sorted((item for item in valid if item.sensor == "temp"), key=lambda item: item.ts)
    humidities = [item.value for item in valid if item.sensor == "hum"]
    if not temperatures:
        return ComfortStats(None, None, None, None if not humidities else statistics.fmean(humidities), None)
    outside_seconds = 0.0
    for left, right in pairwise(temperatures):
        if left.value < comfort_min_c or left.value > comfort_max_c:
            outside_seconds += min(max(0, right.ts - left.ts), max_gap_s)
    values = [item.value for item in temperatures]
    return ComfortStats(
        min(values),
        max(values),
        statistics.fmean(values),
        None if not humidities else statistics.fmean(humidities),
        outside_seconds / 3_600.0,
    )


def ac_recommendation(
    indoor_apparent: float,
    outdoor_apparent: float,
    outdoor_temp: float,
    indoor_hum: float,
    forecast: Sequence[WeatherPoint],
    *,
    comfort_max_c: float = 29.0,
    vent_delta_c: float = 2.0,
    vent_max_c: float = 30.0,
) -> ACAdvice:
    """Choose ventilation, waiting, or AC from measured conditions without an LLM."""

    if indoor_apparent <= comfort_max_c:
        return ACAdvice(
            "AC_UNNECESSARY",
            "Indoor apparent temperature is already within the cooling comfort limit.",
        )
    delta = indoor_apparent - outdoor_apparent
    if delta >= vent_delta_c and outdoor_temp < vent_max_c:
        return ACAdvice(
            "OPEN_WINDOWS",
            "Outdoor air offers immediate natural cooling.",
            delta_c=delta,
        )
    crossover = _forecast_crossover(indoor_apparent, forecast, vent_delta_c, vent_max_c)
    if crossover is not None:
        point, future_apparent = crossover
        return ACAdvice(
            "WAIT_UNTIL",
            "Forecast outdoor conditions will soon offer natural cooling.",
            delta_c=indoor_apparent - future_apparent,
            wait_until_ts=point.ts,
        )
    humidity_note = " Indoor humidity is high." if indoor_hum > 70 else ""
    return ACAdvice(
        "AC_JUSTIFIED",
        f"Indoor apparent temperature is above the comfort limit and outdoor air offers no relief.{humidity_note}",
    )


def _forecast_crossover(
    indoor_apparent: float,
    forecast: Sequence[WeatherPoint],
    vent_delta_c: float,
    vent_max_c: float,
) -> tuple[WeatherPoint, float] | None:
    for point in sorted(forecast, key=lambda item: item.ts):
        future = apparent_temperature_c(point.temp_c, point.humidity_pct, point.wind_mps)
        if point.temp_c < vent_max_c and indoor_apparent - future >= vent_delta_c:
            return point, future
    return None
