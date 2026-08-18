"""Pure LPG baseline, drift, clustering, and hysteretic event extraction."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from qnova.models import DataSource, GasEvent, Reading


@dataclass(frozen=True, slots=True)
class GasAnalysis:
    """All deterministic facts required by the gas report."""

    baseline_now: float | None
    baseline_7d: float | None
    baseline_28d: float | None
    drift_pct: float | None
    hour_histogram: tuple[int, ...]
    peak_hours: tuple[int, ...]
    events: tuple[GasEvent, ...]
    longest_event_s: int
    total_excursion_s: int
    current_ppm: float | None
    current_state: str
    current_age_s: int | None
    sensor_age_days: float | None
    sufficient_history: bool


def classify_ppm(ppm: float, warn_ppm: float, alarm_ppm: float) -> str:
    """Classify a reported LPG value using analytical thresholds, not an LLM."""

    if ppm >= alarm_ppm:
        return "alarm"
    if ppm >= warn_ppm:
        return "warn"
    return "normal"


def extract_gas_events(
    readings: Sequence[Reading],
    *,
    warn_ppm: float,
    alarm_ppm: float,
    clear_ppm: float,
    clear_hold_s: int,
    source: DataSource = "board",
) -> list[GasEvent]:
    """Extract hysteretic excursions; a lone dip below clear cannot close an event."""

    ordered = sorted(
        (
            item
            for item in readings
            if item.sensor == "lpg"
            and item.source == source
            and item.value >= 0
            and math.isfinite(item.value)
        ),
        key=lambda item: item.ts,
    )
    events: list[GasEvent] = []
    started: int | None = None
    clear_since: int | None = None
    values: list[float] = []
    for reading in ordered:
        if started is None:
            if reading.value >= warn_ppm:
                started, values = reading.ts, [reading.value]
            continue
        values.append(reading.value)
        clear_since = reading.ts if reading.value < clear_ppm and clear_since is None else clear_since
        if reading.value >= clear_ppm:
            clear_since = None
        if clear_since is not None and reading.ts - clear_since >= clear_hold_s:
            events.append(_event(started, reading.ts, values, alarm_ppm, source))
            started, clear_since, values = None, None, []
    if started is not None:
        events.append(_event(started, None, values, alarm_ppm, source))
    return events


def _event(
    started: int,
    ended: int | None,
    values: Sequence[float],
    alarm_ppm: float,
    source: DataSource,
) -> GasEvent:
    peak = max(values)
    return GasEvent(
        started_ts=started,
        ended_ts=ended,
        peak_ppm=peak,
        mean_ppm=statistics.fmean(values),
        severity="alarm" if peak >= alarm_ppm else "warn",
        source=source,
    )


def baseline_median(
    readings: Sequence[Reading],
    events: Sequence[GasEvent],
    start_ts: int,
    end_ts: int,
) -> float | None:
    """Return median non-excursion LPG ppm in a half-open UTC window."""

    values = [
        reading.value
        for reading in readings
        if reading.sensor == "lpg"
        and reading.value >= 0
        and math.isfinite(reading.value)
        and start_ts <= reading.ts < end_ts
        and not _inside_event(reading.ts, events)
    ]
    return None if not values else statistics.median(values)


def _inside_event(ts: int, events: Sequence[GasEvent]) -> bool:
    return any(event.started_ts <= ts and (event.ended_ts is None or ts <= event.ended_ts) for event in events)


def drift_percent(baseline_7d: float | None, baseline_28d: float | None) -> float | None:
    """Compute relative baseline drift, returning no result without a valid denominator."""

    if baseline_7d is None or baseline_28d is None or baseline_28d == 0:
        return None
    return (baseline_7d - baseline_28d) / baseline_28d * 100.0


def hourly_excursion_histogram(
    readings: Sequence[Reading], warn_ppm: float, timezone: str
) -> tuple[int, ...]:
    """Count above-warning readings by local hour, preserving a fixed 24-bin shape."""

    zone = ZoneInfo(timezone)
    bins = [0] * 24
    for reading in readings:
        if (
            reading.sensor == "lpg"
            and reading.value >= warn_ppm
            and math.isfinite(reading.value)
        ):
            hour = datetime.fromtimestamp(reading.ts, zone).hour
            bins[hour] += 1
    return tuple(bins)


def clustered_peak_hours(histogram: Sequence[int]) -> tuple[int, ...]:
    """Return hours above mean plus 1.5 population standard deviations."""

    if len(histogram) != 24 or not any(histogram):
        return ()
    threshold = statistics.fmean(histogram) + 1.5 * statistics.pstdev(histogram)
    return tuple(hour for hour, count in enumerate(histogram) if count > threshold)


def analyze_gas(
    readings: Sequence[Reading],
    events: Sequence[GasEvent],
    *,
    now_ts: int,
    window_days: int,
    timezone: str,
    warn_ppm: float,
    alarm_ppm: float,
    stale_s: float,
) -> GasAnalysis:
    """Assemble longitudinal gas facts without inferring any hardware safety action."""

    ordered = sorted(
        (
            item
            for item in readings
            if item.sensor == "lpg" and item.value >= 0 and math.isfinite(item.value)
        ),
        key=lambda item: item.ts,
    )
    window_start = now_ts - window_days * 86_400
    window_readings = [item for item in ordered if item.ts >= window_start]
    window_events = tuple(event for event in events if event.started_ts < now_ts and (event.ended_ts is None or event.ended_ts >= window_start))
    baseline_now = baseline_median(ordered, events, now_ts - 86_400, now_ts + 1)
    baseline_7d = baseline_median(ordered, events, now_ts - 7 * 86_400, now_ts + 1)
    baseline_28d = baseline_median(ordered, events, now_ts - 28 * 86_400, now_ts + 1)
    latest = ordered[-1] if ordered else None
    current_age = None if latest is None else max(0, now_ts - latest.ts)
    current_state = "not_reporting"
    if latest is not None:
        current_state = "stale" if current_age is not None and current_age > stale_s else classify_ppm(latest.value, warn_ppm, alarm_ppm)
    durations = [max(0, (event.ended_ts or now_ts) - event.started_ts) for event in window_events]
    histogram = hourly_excursion_histogram(window_readings, warn_ppm, timezone)
    sensor_age = None if not ordered else max(0.0, (now_ts - ordered[0].ts) / 86_400.0)
    return GasAnalysis(
        baseline_now,
        baseline_7d,
        baseline_28d,
        drift_percent(baseline_7d, baseline_28d),
        histogram,
        clustered_peak_hours(histogram),
        window_events,
        max(durations, default=0),
        sum(durations),
        None if latest is None else latest.value,
        current_state,
        current_age,
        sensor_age,
        sensor_age is not None and sensor_age >= 7 and len(window_events) >= 3,
    )
