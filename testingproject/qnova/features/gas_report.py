"""Deterministic LPG fact assembly with optional guarded LLM narration."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from zoneinfo import ZoneInfo

from qnova.config import AppConfig
from qnova.db import Database
from qnova.features.common import (
    FeatureReport,
    load_cached_report,
    local_date,
    rounded,
    save_report,
)
from qnova.llm.client import LLMClient
from qnova.llm.fallbacks import gas_fallback
from qnova.llm.prompts import gas_prompt
from qnova.metrics.gas import GasAnalysis, analyze_gas, extract_gas_events
from qnova.models import DataSource, GasEvent, Reading

GAS_MAX_TOKENS = 600
_SOURCES: tuple[DataSource, ...] = ("board", "sim")


def _all_lpg_readings(database: Database, now_ts: int, source: DataSource) -> list[Reading]:
    # Defensive filtering keeps a legacy/synthetic -1 sentinel out of every metric.
    return [
        reading
        for reading in database.get_readings("lpg", 0, now_ts + 1, source=source)
        if reading.value >= 0
    ]


def _all_events(database: Database, now_ts: int, source: DataSource) -> list[GasEvent]:
    return [
        event
        for event in database.get_gas_events(0, now_ts + 1)
        if event.source == source
    ]


def _related_events(
    derived: GasEvent,
    existing: Sequence[GasEvent],
    tolerance_s: int,
) -> list[GasEvent]:
    return [
        event
        for event in existing
        if event.started_ts == derived.started_ts
        or (
            event.board_latched
            and event.started_ts >= derived.started_ts - tolerance_s
            and (derived.ended_ts is None or event.started_ts <= derived.ended_ts)
        )
    ]


def _canonical_event(derived: GasEvent, related: Sequence[GasEvent]) -> GasEvent:
    latched = [event for event in related if event.board_latched]
    return GasEvent(
        started_ts=min([derived.started_ts, *(event.started_ts for event in latched)]),
        ended_ts=derived.ended_ts,
        peak_ppm=derived.peak_ppm,
        mean_ppm=derived.mean_ppm,
        severity="alarm" if latched or derived.severity == "alarm" else "warn",
        board_latched=bool(latched),
        acknowledged=any(event.acknowledged for event in related),
        source=derived.source,
    )


def _sync_source_events(
    database: Database,
    readings: Sequence[Reading],
    existing: Sequence[GasEvent],
    config: AppConfig,
    source: DataSource,
) -> None:
    sensors = config.sensors
    derived = extract_gas_events(
        readings,
        warn_ppm=sensors.warn_ppm,
        alarm_ppm=sensors.alarm_ppm,
        clear_ppm=sensors.clear_ppm,
        clear_hold_s=sensors.clear_hold_s,
        source=source,
    )
    tolerance_s = max(
        config.sensors.clear_hold_s,
        math.ceil(config.sensors.poll_interval_s * 2.0),
    )
    for event in derived:
        related = _related_events(event, existing, tolerance_s)
        canonical = _canonical_event(event, related)
        redundant = [
            item.id
            for item in related
            if item.id is not None and item.started_ts != canonical.started_ts
        ]
        database.reconcile_gas_event(canonical, redundant)


def _load_and_sync(
    database: Database,
    config: AppConfig,
    now_ts: int,
) -> tuple[dict[DataSource, list[Reading]], dict[DataSource, list[GasEvent]]]:
    readings = {source: _all_lpg_readings(database, now_ts, source) for source in _SOURCES}
    for source in _SOURCES:
        _sync_source_events(
            database,
            readings[source],
            _all_events(database, now_ts, source),
            config,
            source,
        )
    events = {source: _all_events(database, now_ts, source) for source in _SOURCES}
    return readings, events


def _analysis_source(
    readings: dict[DataSource, list[Reading]],
    events: dict[DataSource, list[GasEvent]],
) -> DataSource | None:
    if readings["board"] or events["board"]:
        return "board"
    if readings["sim"] or events["sim"]:
        return "sim"
    return None


def _analyze(
    readings: Sequence[Reading],
    events: Sequence[GasEvent],
    config: AppConfig,
    now_ts: int,
    days: int,
) -> GasAnalysis:
    return analyze_gas(
        readings,
        events,
        now_ts=now_ts,
        window_days=days,
        timezone=config.timezone,
        warn_ppm=config.sensors.warn_ppm,
        alarm_ppm=config.sensors.alarm_ppm,
        stale_s=config.sensors.stale_s,
    )


def _insufficient_reason(analysis: GasAnalysis) -> str | None:
    if analysis.sufficient_history:
        return None
    if analysis.sensor_age_days is None:
        return "No valid LPG readings are available to establish a baseline."
    too_young = analysis.sensor_age_days < 7
    too_few = len(analysis.events) < 3
    if too_young and too_few:
        return "History is under 7 days and contains fewer than 3 events."
    if too_young:
        return "History is under 7 days."
    return "History contains fewer than 3 events."


def _event_summary(event: GasEvent, now_ts: int, timezone: str) -> dict[str, object]:
    zone = ZoneInfo(timezone)
    ended = event.ended_ts
    return {
        "started_local": datetime.fromtimestamp(event.started_ts, zone).isoformat(timespec="seconds"),
        "duration_s": max(0, (ended or now_ts) - event.started_ts),
        "peak_ppm": rounded(event.peak_ppm),
        "mean_ppm": rounded(event.mean_ppm),
        "severity": event.severity,
        "ongoing": ended is None,
        "source": event.source,
        "hardware_latched": bool(event.board_latched and event.source == "board"),
        "simulated_latch_scenario": bool(event.board_latched and event.source == "sim"),
    }


def _current_facts(
    analysis: GasAnalysis,
    source: DataSource | None,
    latest_ts: int | None,
) -> dict[str, object]:
    latest = rounded(analysis.current_ppm)
    if source != "board":
        return {
            "current_state": "not_reporting",
            "current_ppm": None,
            "current_age_s": None,
            "latest_historical_ppm": latest,
            "latest_historical_age_s": analysis.current_age_s,
            "current_reading_ts": latest_ts,
        }
    current = latest if analysis.current_state not in {"stale", "not_reporting"} else None
    return {
        "current_state": analysis.current_state,
        "current_ppm": current,
        "current_age_s": analysis.current_age_s,
        "latest_historical_ppm": latest,
        "latest_historical_age_s": analysis.current_age_s,
        "current_reading_ts": latest_ts,
    }


def _base_facts(
    analysis: GasAnalysis,
    source: DataSource | None,
    config: AppConfig,
    days: int,
    now_ts: int,
    latest_ts: int | None,
) -> dict[str, object]:
    events = list(analysis.events)
    drift = rounded(analysis.drift_pct)
    direction = "unavailable" if drift is None else ("up" if drift > 0 else "down" if drift < 0 else "stable")
    facts: dict[str, object] = {
        "report_kind": "gas",
        "period_days": days,
        "as_of_local_day": local_date(now_ts, config.timezone).isoformat(),
        "timezone": config.timezone,
        "analysis_source": source or "none",
        "baseline_now": rounded(analysis.baseline_now),
        "baseline_7d": rounded(analysis.baseline_7d),
        "baseline_28d": rounded(analysis.baseline_28d),
        "baseline_now_window_hours": 24,
        "baseline_short_window_days": 7,
        "baseline_long_window_days": 28,
        "drift_pct": drift,
        "drift_direction": direction,
        "hour_histogram": list(analysis.hour_histogram),
        "peak_hours": list(analysis.peak_hours),
        "event_count": len(events),
        "longest_event_s": analysis.longest_event_s,
        "total_excursion_s": analysis.total_excursion_s,
        "event_summaries": [_event_summary(event, now_ts, config.timezone) for event in events],
        "sensor_age_days": rounded(analysis.sensor_age_days),
        "sufficient_history": analysis.sufficient_history,
        "insufficient_history_reason": _insufficient_reason(analysis),
        "minimum_history_days": 7,
        "minimum_pattern_events": 3,
        "analytical_warn_ppm": rounded(config.sensors.warn_ppm),
        "analytical_alarm_ppm": rounded(config.sensors.alarm_ppm),
        "analytical_clear_ppm": rounded(config.sensors.clear_ppm),
    }
    facts.update(_current_facts(analysis, source, latest_ts))
    return facts


def build_gas_facts(
    database: Database,
    config: AppConfig,
    days: int,
    clock: Callable[[], float] = time.time,
) -> dict[str, object]:
    """Synchronize events and return source-aware, precomputed LPG reporting facts."""

    if days <= 0:
        raise ValueError("days must be positive")
    now_ts = int(clock())
    readings, events = _load_and_sync(database, config, now_ts)
    source = _analysis_source(readings, events)
    selected_readings = [] if source is None else readings[source]
    selected_events = [] if source is None else events[source]
    analysis = _analyze(selected_readings, selected_events, config, now_ts, days)
    latest_ts = selected_readings[-1].ts if selected_readings else None
    facts = _base_facts(analysis, source, config, days, now_ts, latest_ts)
    board_window = _analyze(readings["board"], events["board"], config, now_ts, days).events
    sim_window = _analyze(readings["sim"], events["sim"], config, now_ts, days).events
    facts.update(
        {
            "includes_simulated": source == "sim",
            "simulated_data_notice": "SIMULATED HISTORY" if source == "sim" else None,
            "board_reading_count": len(readings["board"]),
            "simulated_reading_count": len(readings["sim"]),
            "board_event_count": len(board_window),
            "simulated_event_count": len(sim_window),
            "simulated_rows_ignored": bool(source == "board" and (readings["sim"] or events["sim"])),
            "board_latched": any(event.board_latched for event in board_window),
            "board_latched_event_count": sum(event.board_latched for event in board_window),
            "simulated_latched_event_count": sum(event.board_latched for event in sim_window),
            "safety_boundary": "Only the STM32 get_gas_alarm flag is a live safety signal.",
        }
    )
    return facts


def _cache_facts_match(
    cached: Mapping[str, object], current: Mapping[str, object]
) -> bool:
    """Ignore only display ages; state transitions and every analytical input matter."""

    volatile = {"current_age_s", "latest_historical_age_s"}
    return (
        {key: value for key, value in cached.items() if key not in volatile}
        == {key: value for key, value in current.items() if key not in volatile}
    )


def generate_gas_report(
    database: Database,
    config: AppConfig,
    days: int,
    *,
    refresh: bool = False,
    llm_client: LLMClient | None = None,
    clock: Callable[[], float] = time.time,
) -> FeatureReport:
    """Return a cached or freshly narrated gas report with deterministic fallback."""

    if days <= 0:
        raise ValueError("days must be positive")
    now_ts = int(clock())
    period_key = f"{local_date(now_ts, config.timezone).isoformat()}:{days}d"
    facts = build_gas_facts(database, config, days, lambda: float(now_ts))
    cached = None if refresh else load_cached_report(database, "gas", period_key)
    if cached is not None and _cache_facts_match(cached.facts, facts):
        return cached
    owned_client = llm_client is None
    client = llm_client or LLMClient(config.llm)
    try:
        narrative = client.generate(
            gas_prompt(facts),
            facts,
            gas_fallback(facts),
            max_tokens=GAS_MAX_TOKENS,
        )
    finally:
        if owned_client:
            client.close()
    save_report(database, "gas", period_key, facts, narrative, now_ts)
    return FeatureReport(facts, narrative)
