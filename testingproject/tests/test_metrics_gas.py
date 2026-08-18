from __future__ import annotations

import pytest

from qnova.metrics.gas import (
    analyze_gas,
    baseline_median,
    classify_ppm,
    clustered_peak_hours,
    drift_percent,
    extract_gas_events,
    hourly_excursion_histogram,
)
from qnova.models import GasEvent, Reading

PARAMS = {"warn_ppm": 400.0, "alarm_ppm": 800.0, "clear_ppm": 300.0, "clear_hold_s": 20}


def _readings(points: list[tuple[int, float]]) -> list[Reading]:
    return [Reading(ts, "lpg", value) for ts, value in points]


def test_clean_rise_and_held_clear_closes_event() -> None:
    events = extract_gas_events(_readings([(0, 100), (10, 450), (20, 500), (30, 200), (50, 200)]), **PARAMS)
    assert len(events) == 1
    assert events[0].started_ts == 10
    assert events[0].ended_ts == 50
    assert events[0].peak_ppm == 500
    assert events[0].severity == "warn"


def test_single_clear_dip_does_not_end_event() -> None:
    events = extract_gas_events(_readings([(0, 450), (10, 200), (15, 450), (30, 200), (50, 200)]), **PARAMS)
    assert len(events) == 1
    assert events[0].started_ts == 0
    assert events[0].ended_ts == 50


def test_event_can_remain_open_at_window_end() -> None:
    events = extract_gas_events(_readings([(0, 100), (10, 900), (20, 700)]), **PARAMS)
    assert len(events) == 1
    assert events[0].ended_ts is None
    assert events[0].severity == "alarm"


def test_two_events_need_a_complete_clear_period() -> None:
    points = [(0, 450), (10, 200), (30, 200), (40, 100), (50, 450), (60, 200), (80, 200)]
    events = extract_gas_events(_readings(points), **PARAMS)
    assert [(item.started_ts, item.ended_ts) for item in events] == [(0, 30), (50, 80)]


def test_baseline_excludes_event_samples_and_drift_is_relative() -> None:
    readings = _readings([(0, 100), (10, 900), (20, 200)])
    event = GasEvent(10, 10, 900, 900, "alarm")
    assert baseline_median(readings, [event], 0, 30) == 150
    assert drift_percent(110, 100) == pytest.approx(10)
    assert drift_percent(110, 0) is None


def test_histogram_uses_local_hour_and_peak_threshold() -> None:
    readings = _readings([(3_600, 450), (3_601, 500), (7_200, 100)])
    histogram = hourly_excursion_histogram(readings, 400, "UTC")
    assert histogram[1] == 2
    assert sum(histogram) == 2
    assert clustered_peak_hours(histogram) == (1,)


def test_classification_boundaries_and_empty_histogram_have_exact_results() -> None:
    assert classify_ppm(400, 400, 800) == "warn"
    assert classify_ppm(800, 400, 800) == "alarm"
    assert clustered_peak_hours((0,) * 24) == ()


def test_analysis_marks_stale_and_requires_real_history() -> None:
    now = 10 * 86_400
    readings = _readings([(0, 100), (now - 100, 450)])
    event = GasEvent(now - 1_000, now - 900, 500, 450, "warn")
    result = analyze_gas(
        readings, [event], now_ts=now, window_days=30, timezone="UTC",
        warn_ppm=400, alarm_ppm=800, stale_s=20,
    )
    assert result.current_ppm == 450
    assert result.current_state == "stale"
    assert result.sensor_age_days == 10
    assert not result.sufficient_history
    assert classify_ppm(0, 400, 800) == "normal"


def test_analysis_without_readings_is_explicitly_not_reporting() -> None:
    result = analyze_gas(
        [], [], now_ts=100, window_days=30, timezone="UTC",
        warn_ppm=400, alarm_ppm=800, stale_s=20,
    )

    assert result.current_ppm is None
    assert result.current_state == "not_reporting"
    assert result.sensor_age_days is None
