"""Deterministic energy, comfort, and gas aggregation for one local day."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import cast

from qnova.config import AppConfig
from qnova.db import Database
from qnova.features.common import local_day_bounds, rounded
from qnova.metrics.comfort import comfort_stats
from qnova.metrics.energy import (
    measured_energy_kwh,
    relay_runtime_seconds,
    tariff_cost,
    virtual_energy_kwh,
)
from qnova.metrics.gas import baseline_median, drift_percent
from qnova.models import DataSource, Reading, RelayEvent


@dataclass(frozen=True, slots=True)
class _Measured:
    kwh: float | None
    coverage_s: float
    sources: frozenset[DataSource]


@dataclass(frozen=True, slots=True)
class _Virtual:
    kwh: float | None
    by_channel: Mapping[int, float]
    seconds: Mapping[int, float]
    sources: frozenset[DataSource]


def _source(value: object) -> DataSource | None:
    text = str(value)
    return cast(DataSource, text) if text in {"board", "sim"} else None


def _valid(readings: Sequence[Reading]) -> list[Reading]:
    return [item for item in readings if item.value != -1.0 and math.isfinite(item.value)]


def _sensor_readings(
    database: Database,
    sensors: Sequence[str],
    start_ts: int,
    end_ts: int,
    source: DataSource,
) -> list[Reading]:
    return _valid(
        [
            item
            for sensor in sensors
            for item in database.get_readings(sensor, start_ts, end_ts, source=source)
        ]
    )


def _measured_window(
    database: Database,
    config: AppConfig,
    start_ts: int,
    end_ts: int,
    source: DataSource,
) -> _Measured:
    grouped: dict[DataSource, list[Reading]] = defaultdict(list)
    for reading in _sensor_readings(
        database, ("amps1", "amps2"), start_ts, end_ts, source
    ):
        grouped[reading.source].append(reading)
    results = [
        measured_energy_kwh(items, config.energy.nominal_volts, config.energy.max_gap_s)
        for items in grouped.values()
    ]
    coverage = sum(item.coverage_s for item in results)
    return _Measured(
        sum(item.kwh for item in results) if coverage > 0 else None,
        coverage,
        frozenset(grouped),
    )


def _convert_relay_rows(rows: Sequence[object]) -> list[RelayEvent]:
    result: list[RelayEvent] = []
    for raw in rows:
        row = cast(Mapping[str, object], raw)
        source = _source(row["source"])
        if source is not None:
            result.append(
                RelayEvent(
                    int(str(row["ts"])), int(str(row["channel"])), bool(row["state"]),
                    str(row["trigger"]), source,
                )
            )
    return result


def _relay_rows(
    database: Database, start_ts: int, end_ts: int, source: DataSource
) -> tuple[list[RelayEvent], list[RelayEvent]]:
    prior_rows = database.query(
        "SELECT ts,channel,state,trigger,source FROM relay_events WHERE ts<? AND source=? "
        "ORDER BY channel,ts DESC,id DESC", (start_ts, source),
    )
    event_rows = database.query(
        "SELECT ts,channel,state,trigger,source FROM relay_events "
        "WHERE ts>=? AND ts<? AND source=? ORDER BY ts,id", (start_ts, end_ts, source),
    )
    prior: dict[tuple[DataSource, int], RelayEvent] = {}
    for event in _convert_relay_rows(prior_rows):
        prior.setdefault((event.source, event.channel), event)
    return list(prior.values()), _convert_relay_rows(event_rows)


def _virtual_window(
    database: Database,
    config: AppConfig,
    start_ts: int,
    end_ts: int,
    source: DataSource,
) -> _Virtual:
    prior, events = _relay_rows(database, start_ts, end_ts, source)
    initial: dict[DataSource, dict[int, bool]] = defaultdict(dict)
    current: dict[DataSource, list[RelayEvent]] = defaultdict(list)
    for event in prior:
        initial[event.source][event.channel] = event.state
    for event in events:
        current[event.source].append(event)
        initial[event.source].setdefault(event.channel, not event.state)
    seconds: dict[int, float] = defaultdict(float)
    known: set[int] = set()
    sources = set(initial) | set(current)
    for source in sources:
        known.update(initial[source])
        runtime = relay_runtime_seconds(
            current[source], start_ts, end_ts, initial_states=initial[source]
        )
        for channel in initial[source]:
            seconds[channel] += runtime[channel]
    by_channel = virtual_energy_kwh(seconds, config.energy.device_watts)
    return _Virtual(
        sum(by_channel.values()) if known else None,
        by_channel,
        dict(seconds),
        frozenset(sources),
    )


def _comparison(current: float | None, prior: float | None) -> tuple[float | None, float | None]:
    if current is None or prior is None:
        return None, None
    delta = current - prior
    return rounded(delta, 3), rounded(None if prior == 0 else delta / prior * 100.0)


def _add_comparisons(
    facts: dict[str, object], day: date, measured: Mapping[date, _Measured],
    virtual: Mapping[date, _Virtual],
) -> None:
    periods = (("yesterday", day - timedelta(days=1)), ("last_week", day - timedelta(days=7)))
    for label, prior_day in periods:
        prior_m, prior_v = measured[prior_day].kwh, virtual[prior_day].kwh
        m_delta, m_pct = _comparison(measured[day].kwh, prior_m)
        v_delta, v_pct = _comparison(virtual[day].kwh, prior_v)
        facts.update({
            f"measured_{label}_kwh": rounded(prior_m, 3),
            f"measured_vs_{label}_kwh": m_delta,
            f"measured_vs_{label}_pct": m_pct,
            f"virtual_{label}_kwh": rounded(prior_v, 3),
            f"virtual_vs_{label}_kwh": v_delta,
            f"virtual_vs_{label}_pct": v_pct,
        })


def _add_top_devices(facts: dict[str, object], energy: _Virtual, config: AppConfig) -> None:
    runtime = {key: value for key, value in energy.seconds.items() if value > 0}
    usage = {key: value for key, value in energy.by_channel.items() if value > 0}
    runtime_channel = max(runtime, key=runtime.__getitem__) if runtime else None
    usage_channel = max(usage, key=usage.__getitem__) if usage else None
    facts.update({
        "top_runtime_device": None if runtime_channel is None else config.energy.device_names[runtime_channel],
        "top_runtime_seconds": None if runtime_channel is None else rounded(runtime[runtime_channel], 1),
        "top_kwh_device": None if usage_channel is None else config.energy.device_names[usage_channel],
        "top_device_kwh": None if usage_channel is None else rounded(usage[usage_channel], 4),
    })


def _covering_cycle(
    database: Database, config: AppConfig, day: date, source: DataSource
) -> Mapping[str, object] | None:
    rows = database.query(
        "SELECT id,start_day,end_day,opening_units,source FROM billing_cycles "
        "WHERE start_day<=? AND source=? ORDER BY start_day DESC,id DESC",
        (day.isoformat(), source),
    )
    for row in rows:
        try:
            start = date.fromisoformat(str(row["start_day"]))
            end = (
                date.fromisoformat(str(row["end_day"])) if row["end_day"] is not None
                else start + timedelta(days=config.energy.cycle_days - 1)
            )
        except ValueError:
            continue
        if start <= day <= end:
            return cast(Mapping[str, object], row)
    return None


def _billing_cost(
    database: Database, config: AppConfig, day: date, measured: _Measured,
    sources: set[DataSource], source: DataSource,
) -> dict[str, object]:
    cycle = _covering_cycle(database, config, day, source)
    if cycle is None or measured.kwh is None:
        reason = "billing cycle does not cover this day" if cycle is None else "ACS712 is not reporting"
        return {"cost_rupees": None, "cost_status": reason}
    cycle_source = _source(cycle["source"])
    if cycle_source is not None:
        sources.add(cycle_source)
    start_day = date.fromisoformat(str(cycle["start_day"]))
    cycle_start = local_day_bounds(start_day, config.timezone)[0]
    day_start = local_day_bounds(day, config.timezone)[0]
    before = _measured_window(database, config, cycle_start, day_start, source)
    sources.update(before.sources)
    before_units = float(str(cycle["opening_units"])) + (before.kwh or 0.0)
    after = tariff_cost(before_units + measured.kwh, config.energy.tariff_slabs)
    cost = after - tariff_cost(before_units, config.energy.tariff_slabs)
    return {
        "cost_rupees": rounded(cost), "cost_status": "available",
        "billing_cycle_id": int(str(cycle["id"])),
    }


def _energy_facts(
    database: Database,
    config: AppConfig,
    day: date,
    sources: set[DataSource],
    observed_end_ts: int,
    source: DataSource,
) -> dict[str, object]:
    windows = (day, day - timedelta(days=1), day - timedelta(days=7))
    measured: dict[date, _Measured] = {}
    virtual: dict[date, _Virtual] = {}
    for item in windows:
        start_ts, end_ts = local_day_bounds(item, config.timezone)
        if item == day:
            end_ts = min(end_ts, observed_end_ts)
        measured[item] = _measured_window(database, config, start_ts, end_ts, source)
        virtual[item] = _virtual_window(database, config, start_ts, end_ts, source)
        sources.update(measured[item].sources | virtual[item].sources)
    current_m, current_v = measured[day], virtual[day]
    facts: dict[str, object] = {
        "measured_kwh": rounded(current_m.kwh, 3),
        "measured_coverage_s": rounded(current_m.coverage_s, 1),
        "measured_status": "available" if current_m.kwh is not None else "not reporting",
        "virtual_kwh": rounded(current_v.kwh, 3),
        "virtual_status": "available" if current_v.kwh is not None else "not reporting",
        "device_seconds": (
            {str(key): rounded(value, 1) for key, value in current_v.seconds.items()}
            if current_v.kwh is not None else None
        ),
        "device_kwh": (
            {str(key): rounded(value, 4) for key, value in current_v.by_channel.items()}
            if current_v.kwh is not None else None
        ),
    }
    _add_comparisons(facts, day, measured, virtual)
    _add_top_devices(facts, current_v, config)
    facts.update(_billing_cost(database, config, day, current_m, sources, source))
    return facts


def _environment_facts(
    database: Database, config: AppConfig, start_ts: int, end_ts: int,
    sources: set[DataSource], source: DataSource,
) -> dict[str, object]:
    readings = _sensor_readings(
        database, ("temp", "hum", "aqi", "watts"), start_ts, end_ts, source
    )
    sources.update(item.source for item in readings)
    stats = comfort_stats(
        readings, comfort_min_c=config.comfort.comfort_min_c,
        comfort_max_c=config.comfort.comfort_max_c,
    )
    aqi = [item.value for item in readings if item.sensor == "aqi"]
    watts = [item.value for item in readings if item.sensor == "watts"]
    return {
        "temp_min_c": rounded(stats.temp_min_c), "temp_max_c": rounded(stats.temp_max_c),
        "temp_mean_c": rounded(stats.temp_mean_c),
        "temp_status": "available" if stats.temp_mean_c is not None else "not reporting",
        "humidity_mean_pct": rounded(stats.humidity_mean_pct),
        "humidity_status": "available" if stats.humidity_mean_pct is not None else "not reporting",
        "hours_outside_band": rounded(stats.hours_outside_band),
        "aqi_mean": rounded(statistics.fmean(aqi)) if aqi else None,
        "peak_watts": rounded(max(watts)) if watts else None,
    }


def _gas_facts(
    database: Database, config: AppConfig, day: date, start_ts: int, end_ts: int,
    sources: set[DataSource], source: DataSource,
) -> dict[str, object]:
    history_start = local_day_bounds(day - timedelta(days=27), config.timezone)[0]
    readings = _sensor_readings(
        database, ("lpg",), history_start, end_ts, source
    )
    events = [event for event in database.get_gas_events(history_start, end_ts)
              if event.source == source and event.started_ts < end_ts
              and (event.ended_ts is None or event.ended_ts > history_start)]
    day_events = [event for event in events
                  if event.started_ts < end_ts and (event.ended_ts is None or event.ended_ts > start_ts)]
    day_readings = [item for item in readings if start_ts <= item.ts < end_ts]
    sources.update(item.source for item in readings)
    sources.update(event.source for event in events)
    baseline = baseline_median(readings, events, start_ts, end_ts)
    baseline_28d = baseline_median(readings, events, history_start, end_ts)
    peak = max((item.value for item in day_readings), default=None)
    return {
        "gas_event_count": len(day_events), "gas_peak_ppm": rounded(peak),
        "gas_baseline_ppm": rounded(baseline), "gas_baseline_28d_ppm": rounded(baseline_28d),
        "gas_baseline_drift_pct": rounded(drift_percent(baseline, baseline_28d)),
        "lpg_status": "available" if day_readings else "not reporting",
        "gas_board_latched_count": sum(event.source == "board" and event.board_latched for event in day_events),
        "gas_simulated_latched_count": sum(event.source == "sim" and event.board_latched for event in day_events),
    }


def _preferred_source(database: Database) -> DataSource:
    """Keep a report on one timeline, preferring genuine board history globally."""

    if database.has_source("board"):
        return "board"
    if database.has_source("sim"):
        return "sim"
    return "board"


def assemble_daily_facts(
    database: Database,
    config: AppConfig,
    day: date,
    observed_end_ts: int | None = None,
) -> tuple[dict[str, object], set[DataSource]]:
    """Build energy, environment, and gas facts with their complete provenance."""

    sources: set[DataSource] = set()
    start_ts, scheduled_end_ts = local_day_bounds(day, config.timezone)
    end_ts = scheduled_end_ts if observed_end_ts is None else min(scheduled_end_ts, observed_end_ts)
    source = _preferred_source(database)
    facts: dict[str, object] = {
        "report_kind": "summary", "day": day.isoformat(), "timezone": config.timezone,
        "analysis_source": source,
    }
    facts["day_complete"] = end_ts >= scheduled_end_ts
    facts.update(_energy_facts(database, config, day, sources, end_ts, source))
    facts.update(_environment_facts(database, config, start_ts, end_ts, sources, source))
    facts.update(_gas_facts(database, config, day, start_ts, end_ts, sources, source))
    return facts, sources


__all__ = ["assemble_daily_facts"]
