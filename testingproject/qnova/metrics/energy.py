"""Pure energy accounting, projection, tariff, and deterministic advice rules."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise

from qnova.config import EnergyConfig
from qnova.models import ACAdvice, Advice, Reading, RelayEvent, TariffSlab


@dataclass(frozen=True, slots=True)
class IntegrationResult:
    """Integrated energy with sampling coverage for confidence labelling."""

    kwh: float
    coverage_s: float
    samples: int


@dataclass(frozen=True, slots=True)
class Projection:
    """A bounded end-of-cycle projection computed from daily measurements."""

    units_so_far: float
    daily_mean: float
    projected_units: float
    range_low: float
    range_high: float
    days_elapsed: int
    days_remaining: int
    method: str
    confidence: str


@dataclass(frozen=True, slots=True)
class SlabAnalysis:
    """Progressive tariff position and the avoidable cost beyond the next boundary."""

    current_rate: float
    next_boundary: float | None
    units_to_next: float | None
    days_to_next: float | None
    cost_so_far: float
    projected_cost: float
    marginal_saving: float


@dataclass(frozen=True, slots=True)
class AdviceInputs:
    """Precomputed evidence needed by the six deterministic advice rules."""

    device_kwh: Mapping[int, float]
    device_seconds: Mapping[int, float]
    days_observed: float
    inactive_channels: frozenset[int]
    night_days: Mapping[int, int]
    night_kwh: Mapping[int, float]
    projected_units: float
    next_boundary: float | None
    marginal_saving: float
    current_week_kwh: float | None = None
    trailing_four_week_mean_kwh: float | None = None
    ac_advice: ACAdvice | None = None


def relay_runtime_seconds(
    events: Sequence[RelayEvent],
    start_ts: int,
    end_ts: int,
    *,
    initial_states: Mapping[int, bool] | None = None,
    channel_count: int = 4,
) -> dict[int, float]:
    """Integrate observed relay states, closing any ongoing ON state at ``end_ts``."""

    if end_ts <= start_ts:
        return {channel: 0.0 for channel in range(channel_count)}
    states = {channel: bool((initial_states or {}).get(channel, False)) for channel in range(channel_count)}
    last_ts = {channel: start_ts for channel in range(channel_count)}
    totals = {channel: 0.0 for channel in range(channel_count)}
    for event in sorted(events, key=lambda item: item.ts):
        if event.channel not in totals:
            continue
        if event.ts < start_ts:
            states[event.channel] = event.state
            continue
        if event.ts >= end_ts:
            break
        channel = event.channel
        if states[channel]:
            totals[channel] += event.ts - last_ts[channel]
        states[channel] = event.state
        last_ts[channel] = event.ts
    for channel in range(channel_count):
        if states[channel]:
            totals[channel] += end_ts - last_ts[channel]
    return totals


def virtual_energy_kwh(
    runtime_seconds: Mapping[int, float], device_watts: Sequence[float]
) -> dict[int, float]:
    """Convert per-relay runtime to exact switched-device virtual kWh."""

    return {
        channel: max(0.0, seconds) * float(device_watts[channel]) / 3_600_000.0
        for channel, seconds in runtime_seconds.items()
        if 0 <= channel < len(device_watts)
    }


def integrate_current_kwh(
    readings: Sequence[Reading], nominal_volts: float, max_gap_s: int
) -> IntegrationResult:
    """Trapezoidally integrate current, capping gaps so outages cannot create energy."""

    ordered = sorted(
        (item for item in readings if item.value != -1.0 and math.isfinite(item.value)),
        key=lambda item: item.ts,
    )
    if len(ordered) < 2:
        return IntegrationResult(0.0, 0.0, len(ordered))
    watt_seconds, coverage = 0.0, 0.0
    for left, right in pairwise(ordered):
        raw_delta = max(0, right.ts - left.ts)
        delta_s = min(raw_delta, max_gap_s)
        mean_amps = (max(0.0, left.value) + max(0.0, right.value)) / 2.0
        watt_seconds += mean_amps * nominal_volts * delta_s
        coverage += delta_s
    return IntegrationResult(watt_seconds / 3_600_000.0, coverage, len(ordered))


def measured_energy_kwh(
    readings: Sequence[Reading], nominal_volts: float, max_gap_s: int
) -> IntegrationResult:
    """Integrate each ACS712 circuit independently and sum their observed energy."""

    by_sensor: dict[str, list[Reading]] = defaultdict(list)
    for reading in readings:
        if reading.sensor in {"amps1", "amps2"}:
            by_sensor[reading.sensor].append(reading)
    results = [integrate_current_kwh(items, nominal_volts, max_gap_s) for items in by_sensor.values()]
    return IntegrationResult(
        kwh=sum(result.kwh for result in results),
        coverage_s=sum(result.coverage_s for result in results),
        samples=sum(result.samples for result in results),
    )


def _weekday_means(values: Mapping[date, float]) -> tuple[dict[int, float], float]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for day, value in values.items():
        grouped[day.weekday()].append(value)
    overall = statistics.fmean(values.values()) if values else 0.0
    return ({weekday: statistics.fmean(items) for weekday, items in grouped.items()}, overall)


def project_cycle_usage(
    daily_kwh: Mapping[date, float],
    units_so_far: float,
    cycle_start: date,
    cycle_days: int,
    as_of_day: date,
    *,
    weighted_min_days: int = 14,
) -> Projection:
    """Project remaining cycle days using weekday means when history supports it."""

    end_exclusive = cycle_start + timedelta(days=cycle_days)
    elapsed = min(cycle_days, max(0, (as_of_day - cycle_start).days + 1))
    remaining_days = max(0, (end_exclusive - max(cycle_start, as_of_day + timedelta(days=1))).days)
    observed = [value for day, value in daily_kwh.items() if day <= as_of_day]
    daily_mean = statistics.fmean(observed) if observed else 0.0
    if not observed:
        return Projection(units_so_far, 0.0, units_so_far, units_so_far, units_so_far, elapsed, remaining_days, "insufficient", "low")
    method = "weekday_weighted" if len(observed) >= weighted_min_days else "flat_mean"
    weekday_means, overall = _weekday_means(daily_kwh)
    remaining = 0.0
    for offset in range(remaining_days):
        future = as_of_day + timedelta(days=offset + 1)
        remaining += weekday_means.get(future.weekday(), overall) if method == "weekday_weighted" else daily_mean
    deviation = statistics.pstdev(observed) if len(observed) > 1 else 0.0
    spread = deviation * math.sqrt(remaining_days)
    projected = units_so_far + remaining
    confidence = "low" if len(observed) < 3 else ("medium" if len(observed) < weighted_min_days else "high")
    return Projection(units_so_far, daily_mean, projected, max(units_so_far, projected - spread), projected + spread, elapsed, remaining_days, method, confidence)


def tariff_cost(units: float, slabs: Sequence[TariffSlab]) -> float:
    """Compute a progressive slab tariff without fixed charges or taxes."""

    remaining, previous, total = max(0.0, units), 0.0, 0.0
    for slab in slabs:
        if slab.upto_units is None:
            total += remaining * slab.rate_per_unit
            return total
        width = max(0.0, slab.upto_units - previous)
        used = min(remaining, width)
        total += used * slab.rate_per_unit
        remaining -= used
        previous = slab.upto_units
        if remaining <= 0:
            return total
    if remaining > 0:
        raise ValueError("tariff slabs must end with an unbounded slab")
    return total


def slab_analysis(
    units_so_far: float,
    projected_units: float,
    daily_mean: float,
    slabs: Sequence[TariffSlab],
) -> SlabAnalysis:
    """Locate the next slab and quantify cost avoidable by staying below it."""

    current = next((slab for slab in slabs if slab.upto_units is None or units_so_far < slab.upto_units), slabs[-1])
    boundary = current.upto_units
    units_to_next = None if boundary is None else max(0.0, boundary - units_so_far)
    days_to_next = None if units_to_next is None or daily_mean <= 0 else units_to_next / daily_mean
    marginal = 0.0
    if boundary is not None and projected_units > boundary:
        marginal = tariff_cost(projected_units, slabs) - tariff_cost(boundary, slabs)
    return SlabAnalysis(
        current_rate=current.rate_per_unit,
        next_boundary=boundary,
        units_to_next=units_to_next,
        days_to_next=days_to_next,
        cost_so_far=tariff_cost(units_so_far, slabs),
        projected_cost=tariff_cost(projected_units, slabs),
        marginal_saving=marginal,
    )


def _money(kwh: float, rate: float) -> float:
    return max(0.0, kwh) * max(0.0, rate)


def generate_advice(
    inputs: AdviceInputs,
    config: EnergyConfig,
    marginal_rate: float,
) -> list[Advice]:
    """Apply all six deterministic rules and rank emitted actions by rupee impact."""

    advice: list[Advice] = []
    if inputs.device_kwh:
        channel = max(inputs.device_kwh, key=inputs.device_kwh.__getitem__)
        saving = inputs.device_kwh[channel] * config.top_consumer_reduction_pct / 100.0
        advice.append(Advice("top_consumer", f"Trim {config.device_names[channel]} runtime", saving, _money(saving, marginal_rate), "high", f"Largest switched load at {inputs.device_kwh[channel]:.3f} kWh."))
    _append_standby(advice, inputs, config, marginal_rate)
    _append_slab(advice, inputs, config)
    _append_night(advice, inputs, config, marginal_rate)
    _append_ac(advice, inputs, config, marginal_rate)
    _append_trend(advice, inputs, config, marginal_rate)
    return sorted(advice, key=lambda item: (item.saving_rupees, item.saving_kwh), reverse=True)


def _append_standby(advice: list[Advice], inputs: AdviceInputs, config: EnergyConfig, rate: float) -> None:
    if inputs.days_observed <= 0:
        return
    candidates = [channel for channel in inputs.inactive_channels if inputs.device_seconds.get(channel, 0.0) / 3_600 / inputs.days_observed > config.standby_hours_per_day]
    if not candidates:
        return
    channel = max(candidates, key=lambda item: inputs.device_seconds.get(item, 0.0))
    saving = inputs.device_kwh.get(channel, 0.0) * config.standby_reduction_pct / 100.0
    advice.append(Advice("standby_waste", f"Switch off idle {config.device_names[channel]}", saving, _money(saving, rate), "medium", "Long runtime occurred without room activity."))


def _append_slab(advice: list[Advice], inputs: AdviceInputs, config: EnergyConfig) -> None:
    boundary = inputs.next_boundary
    if boundary is None or inputs.projected_units <= boundary:
        return
    overage = inputs.projected_units - boundary
    if overage / boundary >= config.slab_proximity_pct / 100.0:
        return
    advice.append(Advice("slab_proximity", "Stay below the next tariff slab", overage, inputs.marginal_saving, "high", f"Projection is only {overage:.2f} kWh over the boundary."))


def _append_night(advice: list[Advice], inputs: AdviceInputs, config: EnergyConfig, rate: float) -> None:
    candidates = [
        channel
        for channel, days in inputs.night_days.items()
        if days > config.night_runtime_days
    ]
    if not candidates:
        return
    channel = max(candidates, key=lambda item: inputs.night_kwh.get(item, 0.0))
    saving = inputs.night_kwh.get(channel, 0.0) * config.night_reduction_pct / 100.0
    advice.append(Advice("night_runtime", f"Stop overnight {config.device_names[channel]} use", saving, _money(saving, rate), "high", f"Used after midnight on {inputs.night_days[channel]} days."))


def _append_ac(advice: list[Advice], inputs: AdviceInputs, config: EnergyConfig, rate: float) -> None:
    ac = inputs.ac_advice
    if ac is None or ac.decision == "AC_JUSTIFIED":
        return
    saving = config.ac_watts * config.ac_avoided_hours / 1_000.0
    advice.append(Advice("ac_unnecessary", "Use the weather-based cooling option", saving, _money(saving, rate), "medium", ac.reason))


def _append_trend(
    advice: list[Advice], inputs: AdviceInputs, config: EnergyConfig, rate: float
) -> None:
    current, trailing = inputs.current_week_kwh, inputs.trailing_four_week_mean_kwh
    threshold = 1.0 + config.rising_trend_pct / 100.0
    if current is None or trailing is None or trailing <= 0 or current <= trailing * threshold:
        return
    saving = current - trailing
    advice.append(Advice("rising_trend", "Return usage to the four-week norm", saving, _money(saving, rate), "medium", f"This week is {(current / trailing - 1) * 100:.1f}% above the trailing mean."))
