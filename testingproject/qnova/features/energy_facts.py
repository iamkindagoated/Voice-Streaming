"""Database-backed deterministic fact assembly for the energy feature."""

from __future__ import annotations

import logging
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from datetime import time as day_time
from typing import Protocol, cast
from zoneinfo import ZoneInfo

from qnova.config import AppConfig
from qnova.db import Database
from qnova.features.common import local_date, local_day_bounds, rounded
from qnova.metrics import energy as energy_metrics
from qnova.metrics.comfort import ac_recommendation, apparent_temperature_c
from qnova.models import ACAdvice, BillingCycle, DataSource, Reading, RelayEvent, WeatherSnapshot
from qnova.weather import WeatherClient

LOGGER = logging.getLogger(__name__)
Clock = Callable[[], float]


class WeatherProvider(Protocol):
    """Weather operation needed by the energy report."""

    def get_weather(self) -> WeatherSnapshot:
        """Return current and forecast weather from a labelled provider."""


@dataclass(frozen=True, slots=True)
class _Measured:
    kwh: float
    coverage_s: float
    samples: int
    available: bool
    sources: frozenset[DataSource]


@dataclass(frozen=True, slots=True)
class _Virtual:
    seconds: Mapping[int, float]
    kwh: Mapping[int, float]
    known_channels: frozenset[int]
    sources: frozenset[DataSource]


def _source(value: object) -> DataSource | None:
    text = str(value)
    return cast(DataSource, text) if text in {"board", "sim"} else None


def _energy_readings(
    database: Database, start_ts: int, end_ts: int, source: DataSource
) -> list[Reading]:
    readings: list[Reading] = []
    for sensor in ("amps1", "amps2"):
        readings.extend(
            database.get_readings(sensor, start_ts, end_ts + 1, source=source)
        )
    return readings


def _measure(readings: Sequence[Reading], config: AppConfig) -> _Measured:
    grouped: dict[DataSource, list[Reading]] = defaultdict(list)
    for reading in readings:
        grouped[reading.source].append(reading)
    results = [
        energy_metrics.measured_energy_kwh(
            items, config.energy.nominal_volts, config.energy.max_gap_s
        )
        for items in grouped.values()
    ]
    coverage = sum(item.coverage_s for item in results)
    return _Measured(
        sum(item.kwh for item in results),
        coverage,
        sum(item.samples for item in results),
        coverage > 0.0,
        frozenset(grouped),
    )


def _relay_rows(
    database: Database, start_ts: int, end_ts: int, source: DataSource
) -> tuple[list[RelayEvent], list[RelayEvent]]:
    prior = database.query(
        """
        SELECT ts,channel,state,trigger,source FROM (
          SELECT *,ROW_NUMBER() OVER (
            PARTITION BY source,channel ORDER BY ts DESC,id DESC
          ) AS rank FROM relay_events WHERE ts<? AND source=?
        ) WHERE rank=1
        """,
        (start_ts, source),
    )
    current = database.query(
        "SELECT ts,channel,state,trigger,source FROM relay_events "
        "WHERE ts>=? AND ts<? AND source=? ORDER BY ts,id",
        (start_ts, end_ts, source),
    )

    def convert(rows: Sequence[object]) -> list[RelayEvent]:
        converted: list[RelayEvent] = []
        for raw in rows:
            row = cast(Mapping[str, object], raw)
            source = _source(row["source"])
            if source is not None:
                converted.append(
                    RelayEvent(
                        int(str(row["ts"])), int(str(row["channel"])),
                        bool(int(str(row["state"]))),
                        str(row["trigger"]), source,
                    )
                )
        return converted

    return convert(prior), convert(current)


def _virtual_window(
    database: Database,
    config: AppConfig,
    start_ts: int,
    end_ts: int,
    source: DataSource,
) -> _Virtual:
    prior, events = _relay_rows(database, start_ts, end_ts, source)
    by_source: dict[DataSource, list[RelayEvent]] = defaultdict(list)
    initial: dict[DataSource, dict[int, bool]] = defaultdict(dict)
    for event in prior:
        initial[event.source][event.channel] = event.state
    for event in events:
        by_source[event.source].append(event)
    sources = set(initial) | set(by_source)
    seconds: dict[int, float] = defaultdict(float)
    known: set[int] = set()
    for source in sources:
        source_events = by_source[source]
        states = dict(initial[source])
        for event in source_events:
            states.setdefault(event.channel, not event.state)
        known.update(states)
        runtime = energy_metrics.relay_runtime_seconds(
            source_events, start_ts, end_ts, initial_states=states
        )
        for channel in states:
            seconds[channel] += runtime[channel]
    kwh = energy_metrics.virtual_energy_kwh(seconds, config.energy.device_watts)
    return _Virtual(dict(seconds), kwh, frozenset(known), frozenset(sources))


def _daily_measured(
    readings: Sequence[Reading], cycle_start: date, as_of_day: date, config: AppConfig
) -> dict[date, float]:
    values: dict[date, float] = {}
    day = cycle_start
    cycle_end = cycle_start + timedelta(days=config.energy.cycle_days)
    while day <= as_of_day and day < cycle_end:
        start_ts, end_ts = local_day_bounds(day, config.timezone)
        result = _measure([item for item in readings if start_ts <= item.ts <= end_ts], config)
        if result.available:
            values[day] = result.kwh
        day += timedelta(days=1)
    return values


def _night_usage(
    database: Database,
    config: AppConfig,
    cycle_start: date,
    as_of_day: date,
    now: int,
    source: DataSource,
) -> tuple[dict[int, int], dict[int, float], frozenset[DataSource]]:
    days: dict[int, int] = defaultdict(int)
    kwh: dict[int, float] = defaultdict(float)
    sources: set[DataSource] = set()
    zone = ZoneInfo(config.timezone)
    first = max(cycle_start, as_of_day - timedelta(days=6))
    for offset in range((as_of_day - first).days + 1):
        day = first + timedelta(days=offset)
        start = int(datetime.combine(day, day_time.min, zone).timestamp())
        scheduled_end = int(datetime.combine(day, day_time(hour=5), zone).timestamp())
        # A report during the current night must not turn future hours into savings.
        end = min(scheduled_end, now) if day == as_of_day else scheduled_end
        if end <= start:
            continue
        result = _virtual_window(database, config, start, end, source)
        sources.update(result.sources)
        for channel, seconds in result.seconds.items():
            if seconds > 0:
                days[channel] += 1
                kwh[channel] += result.kwh.get(channel, 0.0)
    return dict(days), dict(kwh), frozenset(sources)


def _trend(daily: Mapping[date, float], as_of_day: date) -> tuple[float | None, float | None]:
    week_start = as_of_day - timedelta(days=as_of_day.weekday())
    prior_totals: list[float] = []
    for weeks_back in range(1, 5):
        start = week_start - timedelta(days=7 * weeks_back)
        days = [start + timedelta(days=offset) for offset in range(7)]
        if any(day not in daily for day in days):
            return None, None
        prior_totals.append(sum(daily[day] for day in days))
    current = [value for day, value in daily.items() if week_start <= day <= as_of_day]
    return (sum(current), statistics.fmean(prior_totals)) if current else (None, None)


def _activity(
    database: Database, start_ts: int, end_ts: int, source: DataSource
) -> tuple[bool, set[DataSource]]:
    rows = database.query(
        "SELECT source FROM vib_events WHERE ts>=? AND ts<? AND source=? UNION ALL "
        "SELECT source FROM voice_commands WHERE ts>=? AND ts<? AND source=?",
        (start_ts, end_ts, source, start_ts, end_ts, source),
    )
    sources: set[DataSource] = set()
    for row in rows:
        found = _source(row["source"])
        if found is not None:
            sources.add(found)
    return bool(rows), sources


def _billing_source(database: Database, cycle: BillingCycle) -> DataSource:
    rows = database.query("SELECT source FROM billing_cycles WHERE id=?", (cycle.id,))
    source = None if not rows else _source(rows[0]["source"])
    return source or "board"


def _base_facts(as_of_day: date) -> dict[str, object]:
    return {
        "as_of_day": as_of_day.isoformat(),
        "measured_label": "ACS712 current integration at configured nominal voltage",
        "measured_coverage_label": "reported ACS712 circuits only; not a utility-grade meter",
        "virtual_label": "relay runtime multiplied by configured device wattage",
        "virtual_coverage_label": "four switched devices only; excludes unswitched loads",
        "measured_kwh": None,
        "virtual_kwh": None,
        "advice": [],
        "weather_available": False,
        "ac_recommendation": None,
        "includes_simulated": False,
        "data_sources": [],
    }


def _add_weather(
    facts: dict[str, object], database: Database, config: AppConfig, now: int,
    provider: WeatherProvider | None, sources: set[DataSource], data_source: DataSource,
) -> ACAdvice | None:
    temp = database.latest_reported_reading("temp", source=data_source)
    hum = database.latest_reported_reading("hum", source=data_source)
    if temp is None or hum is None:
        facts["ac_unavailable_reason"] = "indoor temperature or humidity is not reporting"
        return None
    if now - temp.ts > config.sensors.stale_s or now - hum.ts > config.sensors.stale_s:
        facts["ac_unavailable_reason"] = "indoor temperature or humidity is stale"
        return None
    sources.update((temp.source, hum.source))
    client = provider or WeatherClient(config, database, clock=lambda: float(now))
    try:
        snapshot = client.get_weather()
    except Exception as exc:
        LOGGER.warning("Weather unavailable for AC advice: %s", type(exc).__name__)
        facts["ac_unavailable_reason"] = "weather is unavailable"
        return None
    declared = getattr(client, "source", None)
    weather_source = "sim" if declared == "sim" else ("cache" if snapshot.from_cache else "live")
    if weather_source == "sim":
        sources.add("sim")
    weather_age = max(0, now - snapshot.fetched_ts, now - snapshot.current.ts)
    facts.update({
        "weather_available": True,
        "weather_source": weather_source,
        "weather_age_s": weather_age,
        "weather_status": "stale" if weather_age > config.weather.cache_s else "available",
    })
    if weather_age > config.weather.cache_s:
        facts["ac_unavailable_reason"] = "weather is stale"
        return None
    indoor = apparent_temperature_c(temp.value, hum.value)
    outdoor = apparent_temperature_c(
        snapshot.current.temp_c, snapshot.current.humidity_pct, snapshot.current.wind_mps
    )
    advice = ac_recommendation(
        indoor, outdoor, snapshot.current.temp_c, hum.value, snapshot.forecast,
        comfort_max_c=config.comfort.comfort_max_c,
        vent_delta_c=config.comfort.vent_delta_c,
        vent_max_c=config.comfort.vent_max_c,
    )
    facts.update({
        "indoor_apparent_c": rounded(indoor),
        "outdoor_apparent_c": rounded(outdoor),
        "ac_recommendation": {
            "decision": advice.decision, "reason": advice.reason,
            "delta_c": rounded(advice.delta_c), "wait_until_ts": advice.wait_until_ts,
        },
    })
    return advice


def _unconfigured_facts(as_of_day: date, status: str) -> dict[str, object]:
    facts = _base_facts(as_of_day)
    facts.update({
        "billing_configured": False,
        "billing_status": status,
        "projection_method": f"unavailable: {status}",
        "projection_confidence": "unavailable",
        "ac_unavailable_reason": "billing cycle is not configured",
    })
    return facts


def _configured_facts(
    database: Database, config: AppConfig, cycle: BillingCycle, now: int,
    provider: WeatherProvider | None,
) -> dict[str, object]:
    as_of_day = local_date(now, config.timezone)
    try:
        cycle_start = date.fromisoformat(cycle.start_day)
    except ValueError:
        return _unconfigured_facts(as_of_day, "billing cycle start day is invalid")
    facts = _base_facts(as_of_day)
    data_source = _billing_source(database, cycle)
    sources: set[DataSource] = {data_source}
    start_ts, _ = local_day_bounds(cycle_start, config.timezone)
    cycle_end_ts, _unused = local_day_bounds(
        cycle_start + timedelta(days=config.energy.cycle_days), config.timezone
    )
    end_ts = min(now, cycle_end_ts)
    facts.update({
        "billing_configured": True, "billing_status": "configured",
        "cycle_start_day": cycle.start_day, "cycle_days": config.energy.cycle_days,
        "opening_units": rounded(cycle.opening_units),
    })
    if end_ts <= start_ts:
        facts.update({
            "projection_method": "unavailable: billing cycle has not started",
            "projection_confidence": "unavailable",
        })
        return facts
    readings = _energy_readings(database, start_ts, end_ts, data_source)
    measured = _measure(readings, config)
    sources.update(measured.sources)
    virtual = _virtual_window(database, config, start_ts, end_ts, data_source)
    sources.update(virtual.sources)
    facts.update({
        "measured_kwh": rounded(measured.kwh, 3) if measured.available else None,
        "measured_samples": measured.samples,
        "measured_coverage_s": rounded(measured.coverage_s, 1),
        "measured_status": "available" if measured.available else "not reporting",
        "virtual_kwh": rounded(sum(virtual.kwh.values()), 3) if virtual.known_channels else None,
        "virtual_status": "available" if virtual.known_channels else "not reporting",
        "virtual_known_channels": sorted(virtual.known_channels),
        "virtual_missing_channels": sorted(set(range(4)) - set(virtual.known_channels)),
        "device_kwh": {str(key): rounded(value, 3) for key, value in virtual.kwh.items()},
        "device_seconds": {str(key): rounded(value, 1) for key, value in virtual.seconds.items()},
    })
    if not measured.available:
        facts.update({
            "projection_method": "unavailable: ACS712 readings are not reporting",
            "projection_confidence": "unavailable",
        })
        _add_weather(facts, database, config, now, provider, sources, data_source)
        facts["data_sources"] = sorted(sources)
        facts["includes_simulated"] = "sim" in sources
        return facts
    daily = _daily_measured(readings, cycle_start, as_of_day, config)
    units = cycle.opening_units + measured.kwh
    projection = energy_metrics.project_cycle_usage(
        daily, units, cycle_start, config.energy.cycle_days, as_of_day,
        weighted_min_days=config.energy.weighted_projection_min_days,
    )
    confidence = (
        "low" if len(daily) < config.energy.projection_min_days else projection.confidence
    )
    slab = energy_metrics.slab_analysis(
        units, projection.projected_units, projection.daily_mean, config.energy.tariff_slabs
    )
    activity, activity_sources = _activity(database, start_ts, end_ts, data_source)
    sources.update(activity_sources)
    night_days, night_kwh, night_sources = _night_usage(
        database, config, cycle_start, as_of_day, now, data_source
    )
    sources.update(night_sources)
    ac_advice = _add_weather(
        facts, database, config, now, provider, sources, data_source
    )
    current_week, trailing = _trend(daily, as_of_day)
    positive_kwh = {key: value for key, value in virtual.kwh.items() if value > 0}
    advice = energy_metrics.generate_advice(
        energy_metrics.AdviceInputs(
            positive_kwh, virtual.seconds, max(1, projection.days_elapsed),
            frozenset() if activity else virtual.known_channels,
            night_days, night_kwh, projection.projected_units, slab.next_boundary,
            slab.marginal_saving, current_week, trailing, ac_advice,
        ),
        config.energy,
        slab.current_rate,
    )
    facts.update({
        "units_so_far": rounded(units, 3), "daily_mean": rounded(projection.daily_mean, 3),
        "history_days": len(daily), "days_elapsed": projection.days_elapsed,
        "days_remaining": projection.days_remaining, "projected_units": rounded(projection.projected_units, 3),
        "range_low": rounded(projection.range_low, 3), "range_high": rounded(projection.range_high, 3),
        "projection_method": projection.method, "projection_confidence": confidence,
        "current_slab_rate": rounded(slab.current_rate), "next_slab_boundary": rounded(slab.next_boundary),
        "units_to_next_slab": rounded(slab.units_to_next, 3), "days_to_next_slab": rounded(slab.days_to_next, 1),
        "cost_so_far": rounded(slab.cost_so_far), "projected_cost": rounded(slab.projected_cost),
        "marginal_saving_rupees": rounded(slab.marginal_saving),
        "advice": [asdict(item) for item in advice],
        "data_sources": sorted(sources), "includes_simulated": "sim" in sources,
    })
    return facts


def build_energy_facts(
    database: Database,
    config: AppConfig,
    clock: Clock = time.time,
    weather_client: WeatherProvider | None = None,
) -> dict[str, object]:
    """Compute every energy, bill, advice, and provenance fact without an LLM."""

    now = int(clock())
    cycle = database.active_billing_cycle()
    if cycle is None:
        return _unconfigured_facts(local_date(now, config.timezone), "billing cycle is not configured")
    return _configured_facts(database, config, cycle, now, weather_client)


__all__ = ["WeatherProvider", "build_energy_facts"]
