from __future__ import annotations

from datetime import date, timedelta

import pytest

from qnova.config import EnergyConfig
from qnova.metrics.energy import (
    AdviceInputs,
    generate_advice,
    integrate_current_kwh,
    measured_energy_kwh,
    project_cycle_usage,
    relay_runtime_seconds,
    slab_analysis,
    tariff_cost,
    virtual_energy_kwh,
)
from qnova.models import ACAdvice, Reading, RelayEvent, TariffSlab


def test_relay_runtime_clips_window_and_honours_initial_state() -> None:
    events = [
        RelayEvent(600, 0, True, "voice"),
        RelayEvent(900, 1, False, "voice"),
        RelayEvent(1_800, 0, False, "voice"),
    ]
    result = relay_runtime_seconds(events, 0, 3_600, initial_states={1: True})
    assert result[0] == 1_200
    assert result[1] == 900
    assert result[2] == result[3] == 0


def test_relay_runtime_handles_empty_window_and_out_of_window_events() -> None:
    assert relay_runtime_seconds([], 100, 100, channel_count=2) == {0: 0.0, 1: 0.0}

    events = [
        RelayEvent(0, 0, True, "boot"),
        RelayEvent(110, 9, True, "voice"),
        RelayEvent(120, 1, True, "voice"),
        RelayEvent(200, 1, False, "voice"),
    ]
    result = relay_runtime_seconds(events, 100, 200, channel_count=2)
    # Channel 0 was already on at the window start; channel 1 turns on 20 seconds in.
    assert result == {0: 100.0, 1: 80.0}


def test_virtual_energy_is_watts_times_runtime() -> None:
    assert virtual_energy_kwh({0: 3_600}, [1_000.0])[0] == pytest.approx(1.0)


def test_trapezoidal_integration_and_gap_cap() -> None:
    readings = [Reading(0, "amps1", 0.0), Reading(10, "amps1", 2.0), Reading(100, "amps1", 2.0)]
    result = integrate_current_kwh(readings, nominal_volts=100.0, max_gap_s=20)
    # 10 s at mean 1 A + capped 20 s at 2 A, all at 100 V = 5,000 watt-seconds.
    assert result.kwh == pytest.approx(5_000 / 3_600_000)
    assert result.coverage_s == 30
    assert result.samples == 3


def test_current_integration_requires_two_valid_samples_but_keeps_zero() -> None:
    readings = [
        Reading(0, "amps1", -1.0),
        Reading(1, "amps1", float("nan")),
        Reading(2, "amps1", 0.0),
    ]
    result = integrate_current_kwh(readings, nominal_volts=230.0, max_gap_s=30)
    assert result.kwh == 0.0
    assert result.coverage_s == 0.0
    assert result.samples == 1


def test_measured_energy_sums_two_circuits() -> None:
    readings = [
        Reading(0, "temp", 99.0),
        Reading(0, "amps1", 1.0), Reading(3_600, "amps1", 1.0),
        Reading(0, "amps2", 1.0), Reading(3_600, "amps2", 1.0),
    ]
    result = measured_energy_kwh(readings, nominal_volts=100.0, max_gap_s=3_600)
    assert result.kwh == pytest.approx(0.2)
    assert result.coverage_s == 7_200


def test_flat_projection_at_known_cycle_date() -> None:
    start = date(2026, 8, 1)
    daily = {start: 2.0, start + timedelta(days=1): 2.0}
    result = project_cycle_usage(daily, 4.0, start, 5, start + timedelta(days=1))
    assert result.method == "flat_mean"
    assert result.days_elapsed == 2
    assert result.days_remaining == 3
    assert result.projected_units == pytest.approx(10.0)
    assert result.confidence == "low"


def test_weekday_projection_after_fourteen_days() -> None:
    start = date(2026, 8, 1)
    daily = {start + timedelta(days=offset): 1.0 for offset in range(14)}
    result = project_cycle_usage(daily, 14.0, start, 21, start + timedelta(days=13))
    assert result.method == "weekday_weighted"
    assert result.projected_units == pytest.approx(21.0)
    assert result.range_low == result.range_high == 21.0


def test_projection_without_history_is_explicitly_insufficient() -> None:
    result = project_cycle_usage({}, 7.5, date(2026, 8, 1), 5, date(2026, 8, 2))
    assert result.units_so_far == 7.5
    assert result.daily_mean == 0.0
    assert result.projected_units == result.range_low == result.range_high == 7.5
    assert result.days_elapsed == 2
    assert result.days_remaining == 3
    assert result.method == "insufficient"
    assert result.confidence == "low"


def test_progressive_tariff_and_slab_boundary() -> None:
    slabs = (TariffSlab(100, 1), TariffSlab(200, 2), TariffSlab(None, 3))
    assert tariff_cost(150, slabs) == pytest.approx(200)
    analysis = slab_analysis(90, 110, 5, slabs)
    assert analysis.current_rate == 1
    assert analysis.units_to_next == 10
    assert analysis.days_to_next == 2
    assert analysis.cost_so_far == 90
    assert analysis.projected_cost == 120
    assert analysis.marginal_saving == 20
    assert slab_analysis(90, 95, 5, slabs).marginal_saving == 0


def test_tariff_handles_unbounded_and_exact_finite_endings() -> None:
    with_unbounded_tail = (TariffSlab(100, 1), TariffSlab(None, 3))
    assert tariff_cost(150, with_unbounded_tail) == pytest.approx(250)
    assert tariff_cost(0, ()) == 0.0

    finite_only = (TariffSlab(100, 2),)
    assert tariff_cost(100, finite_only) == pytest.approx(200)
    with pytest.raises(ValueError, match="unbounded slab"):
        tariff_cost(101, finite_only)


def test_all_six_advice_rules_are_deterministic() -> None:
    inputs = AdviceInputs(
        device_kwh={0: 10.0, 1: 2.0},
        device_seconds={0: 9 * 3_600 * 7},
        days_observed=7,
        inactive_channels=frozenset({0}),
        night_days={0: 4},
        night_kwh={0: 2.0},
        projected_units=105,
        next_boundary=100,
        marginal_saving=25,
        current_week_kwh=12.1,
        trailing_four_week_mean_kwh=10,
        ac_advice=ACAdvice("AC_UNNECESSARY", "Indoor conditions are comfortable."),
    )
    result = generate_advice(inputs, EnergyConfig(), marginal_rate=5)
    assert {item.id for item in result} == {
        "standby_waste", "top_consumer", "slab_proximity",
        "night_runtime", "ac_unnecessary", "rising_trend",
    }
    assert result == sorted(result, key=lambda item: (item.saving_rupees, item.saving_kwh), reverse=True)


def test_advice_rules_emit_nothing_without_evidence() -> None:
    inputs = AdviceInputs(
        device_kwh={},
        device_seconds={},
        days_observed=0,
        inactive_channels=frozenset(),
        night_days={},
        night_kwh={},
        projected_units=0,
        next_boundary=None,
        marginal_saving=0,
    )
    assert generate_advice(inputs, EnergyConfig(), marginal_rate=5) == []


def test_advice_rules_reject_below_threshold_evidence() -> None:
    inputs = AdviceInputs(
        device_kwh={},
        device_seconds={0: 3_600},
        days_observed=1,
        inactive_channels=frozenset({0}),
        night_days={0: 3},
        night_kwh={0: 1.0},
        projected_units=120,
        next_boundary=100,
        marginal_saving=20,
        current_week_kwh=12,
        trailing_four_week_mean_kwh=10,
        ac_advice=ACAdvice("AC_JUSTIFIED", "Outdoor conditions offer no relief."),
    )
    assert generate_advice(inputs, EnergyConfig(), marginal_rate=5) == []
