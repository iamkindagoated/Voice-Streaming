"""Local-day activity, weather, rollup, caching, and guarded narration."""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta
from typing import Protocol, cast
from zoneinfo import ZoneInfo

from qnova.config import AppConfig
from qnova.db import Database
from qnova.features.common import (
    FeatureReport,
    load_cached_report,
    local_date,
    local_day_bounds,
    rounded,
    save_report,
)
from qnova.features.daily_facts import assemble_daily_facts
from qnova.llm.client import LLMClient
from qnova.llm.fallbacks import summary_fallback
from qnova.llm.prompts import summary_prompt
from qnova.metrics.comfort import ac_recommendation, apparent_temperature_c
from qnova.models import DataSource, NarrativeResult, Reading, WeatherSnapshot
from qnova.weather import WeatherClient

LOGGER = logging.getLogger(__name__)
SUMMARY_MAX_TOKENS = 400
SUMMARY_MAX_WORDS = 200
Clock = Callable[[], float]


class WeatherProvider(Protocol):
    """Weather operation required by the daily summary."""

    def get_weather(self) -> WeatherSnapshot:
        """Return labelled current and forecast weather."""


def _source(value: object) -> DataSource | None:
    text = str(value)
    return cast(DataSource, text) if text in {"board", "sim"} else None


def _activity_facts(
    database: Database, config: AppConfig, start_ts: int, end_ts: int,
    sources: set[DataSource], source: DataSource,
) -> dict[str, object]:
    relays = database.query(
        "SELECT ts,source FROM relay_events WHERE ts>=? AND ts<? AND source=? ORDER BY ts",
        (start_ts, end_ts, source),
    )
    vibrations = database.query(
        "SELECT ts,sensor,source FROM vib_events WHERE ts>=? AND ts<? AND source=? "
        "ORDER BY ts", (start_ts, end_ts, source),
    )
    voices = database.query(
        "SELECT ts,source FROM voice_commands WHERE ts>=? AND ts<? AND source=? ORDER BY ts",
        (start_ts, end_ts, source),
    )
    rows = [*relays, *vibrations, *voices]
    sources.update(
        detected
        for row in rows
        if (detected := _source(row["source"])) is not None
    )
    zone = ZoneInfo(config.timezone)

    def render(timestamp: object) -> str:
        return datetime.fromtimestamp(int(str(timestamp)), zone).strftime("%H:%M:%S")

    timestamps = sorted(int(row["ts"]) for row in rows)
    return {
        "relay_switch_count": len(relays), "voice_command_count": len(voices),
        "vibration_trip_count": len(vibrations),
        "vibration_times": [render(row["ts"]) for row in vibrations],
        "vibration_trips": [
            {"sensor": int(row["sensor"]), "time": render(row["ts"])} for row in vibrations
        ],
        "first_activity": render(timestamps[0]) if timestamps else None,
        "last_activity": render(timestamps[-1]) if timestamps else None,
    }


def _latest_reported(
    database: Database, sensor: str, now: int, source: DataSource
) -> Reading | None:
    rows = database.query(
        "SELECT ts,sensor,value,source FROM readings WHERE sensor=? AND ts<=? "
        "AND value!=-1 AND source=? ORDER BY ts DESC,id DESC LIMIT 1",
        (sensor, now, source),
    )
    if not rows or not math.isfinite(float(rows[0]["value"])):
        return None
    row = rows[0]
    detected = _source(row["source"])
    return None if detected is None else Reading(
        int(row["ts"]), sensor, float(row["value"]), detected
    )


def _add_weather(
    facts: dict[str, object], database: Database, config: AppConfig, day: date, now: int,
    provider: WeatherProvider | None, sources: set[DataSource], source: DataSource,
) -> None:
    client = provider or WeatherClient(config, database, clock=lambda: float(now))
    try:
        snapshot = client.get_weather()
    except Exception as exc:
        LOGGER.warning("Weather unavailable for daily summary: %s", type(exc).__name__)
        facts.update({
            "weather_available": False, "weather_status": "not reporting",
            "forecast_high_c": None, "forecast_status": "not reporting",
            "tomorrow_ac_recommendation": None,
        })
        return
    declared = getattr(client, "source", None)
    if declared == "sim":
        sources.add("sim")
    target, zone = day + timedelta(days=1), ZoneInfo(config.timezone)
    forecast = [
        point for point in snapshot.forecast
        if datetime.fromtimestamp(point.ts, zone).date() == target
    ]
    weather_age = max(0, now - snapshot.fetched_ts, now - snapshot.current.ts)
    weather_stale = weather_age > config.weather.cache_s
    facts.update({
        "weather_available": True,
        "weather_source": "sim" if declared == "sim" else ("cache" if snapshot.from_cache else "live"),
        "weather_age_s": weather_age,
        "weather_status": "stale" if weather_stale else "available",
        "forecast_high_c": rounded(max((point.temp_c for point in forecast), default=None)),
        "forecast_status": "stale" if weather_stale else ("available" if forecast else "not reporting"),
        "tomorrow_ac_recommendation": None,
    })
    if weather_stale:
        facts["ac_unavailable_reason"] = "weather is stale"
        return
    temp = _latest_reported(database, "temp", now, source)
    hum = _latest_reported(database, "hum", now, source)
    if not forecast or temp is None or hum is None:
        facts["ac_unavailable_reason"] = "forecast or indoor temperature/humidity is not reporting"
        return
    if now - temp.ts > config.sensors.stale_s or now - hum.ts > config.sensors.stale_s:
        facts["ac_unavailable_reason"] = "indoor temperature or humidity is stale"
        return
    sources.update((temp.source, hum.source))
    indoor = apparent_temperature_c(temp.value, hum.value)
    outdoor = apparent_temperature_c(
        snapshot.current.temp_c, snapshot.current.humidity_pct, snapshot.current.wind_mps
    )
    advice = ac_recommendation(
        indoor, outdoor, snapshot.current.temp_c, hum.value, forecast,
        comfort_max_c=config.comfort.comfort_max_c,
        vent_delta_c=config.comfort.vent_delta_c,
        vent_max_c=config.comfort.vent_max_c,
    )
    facts.update({
        "tomorrow_ac_recommendation": advice.decision,
        "tomorrow_ac_reason": advice.reason,
        "tomorrow_ac_delta_c": rounded(advice.delta_c),
        "tomorrow_ac_wait_until_ts": advice.wait_until_ts,
    })


def _most_notable(facts: Mapping[str, object]) -> str:
    if int(cast(int, facts["gas_board_latched_count"])) > 0:
        return "A hardware-recorded gas cutoff was the day's main exception."
    if int(cast(int, facts["gas_event_count"])) > 0:
        return "Gas activity was the day's main exception."
    if int(cast(int, facts["vibration_trip_count"])) > 0:
        return "Recorded vibration activity was the day's main exception."
    change = facts.get("measured_vs_yesterday_pct")
    if isinstance(change, (int, float)) and abs(float(change)) > 20:
        return "Measured circuit energy changed materially from yesterday."
    outside = facts.get("hours_outside_band")
    if isinstance(outside, (int, float)) and float(outside) > 0:
        return "Indoor comfort spent part of the day outside the configured band."
    return "No notable exception was recorded in the available data."


def _upsert_rollup(database: Database, day: date, facts: Mapping[str, object]) -> None:
    seconds = facts.get("device_seconds")
    encoded = (
        json.dumps(seconds, sort_keys=True, separators=(",", ":"))
        if isinstance(seconds, dict) else None
    )
    database.execute(
        """INSERT INTO daily_rollup(day,kwh,peak_watts,temp_min,temp_max,temp_mean,
        hum_mean,lpg_baseline,aqi_mean,gas_events,vib_events,device_seconds,
        virtual_kwh,includes_sim,coverage_s,voice_commands) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(day) DO UPDATE SET kwh=excluded.kwh,peak_watts=excluded.peak_watts,
        temp_min=excluded.temp_min,temp_max=excluded.temp_max,temp_mean=excluded.temp_mean,
        hum_mean=excluded.hum_mean,lpg_baseline=excluded.lpg_baseline,aqi_mean=excluded.aqi_mean,
        gas_events=excluded.gas_events,vib_events=excluded.vib_events,
        device_seconds=excluded.device_seconds,virtual_kwh=excluded.virtual_kwh,
        includes_sim=excluded.includes_sim,coverage_s=excluded.coverage_s,
        voice_commands=excluded.voice_commands""",
        (
            day.isoformat(), facts["measured_kwh"], facts["peak_watts"], facts["temp_min_c"],
            facts["temp_max_c"], facts["temp_mean_c"], facts["humidity_mean_pct"],
            facts["gas_baseline_ppm"], facts["aqi_mean"], facts["gas_event_count"],
            facts["vibration_trip_count"], encoded, facts["virtual_kwh"],
            int(bool(facts["includes_simulated"])), facts["measured_coverage_s"],
            facts["voice_command_count"],
        ),
    )


def build_daily_facts(
    database: Database, config: AppConfig, day: date, clock: Clock = time.time,
    weather_client: WeatherProvider | None = None,
) -> dict[str, object]:
    """Compute and persist every local-day summary fact without using an LLM."""

    now = int(clock())
    today = local_date(now, config.timezone)
    if day > today:
        raise ValueError("daily summaries cannot be generated for a future day")
    start_ts, end_ts = local_day_bounds(day, config.timezone)
    end_ts = min(end_ts, now + 1)
    facts, sources = assemble_daily_facts(database, config, day, end_ts)
    selected = cast(DataSource, facts["analysis_source"])
    facts.update(_activity_facts(database, config, start_ts, end_ts, sources, selected))
    _add_weather(facts, database, config, day, now, weather_client, sources, selected)
    facts["data_sources"] = sorted(sources)
    facts["includes_simulated"] = "sim" in sources
    facts["simulated_data_notice"] = "SIMULATED HISTORY" if "sim" in sources else None
    facts["most_notable"] = _most_notable(facts)
    _upsert_rollup(database, day, facts)
    return facts


def generate_daily_summary(
    database: Database, config: AppConfig, day: date, *, refresh: bool = False,
    llm_client: LLMClient | None = None, clock: Clock = time.time,
    weather_client: WeatherProvider | None = None,
) -> FeatureReport:
    """Return a cached or freshly computed daily summary with a guarded narrative."""

    now = int(clock())
    today = local_date(now, config.timezone)
    if day > today:
        raise ValueError("daily summaries cannot be generated for a future day")
    period_key = day.isoformat()
    if day < today and not refresh and (cached := load_cached_report(database, "summary", period_key)) is not None:
        return cached
    facts = build_daily_facts(database, config, day, lambda: float(now), weather_client)
    fallback = summary_fallback(facts)
    client, owned = (llm_client or LLMClient(config.llm)), llm_client is None
    try:
        narrative = client.generate(
            summary_prompt(facts), facts, fallback,
            max_tokens=SUMMARY_MAX_TOKENS, max_words=SUMMARY_MAX_WORDS,
        )
    except Exception as exc:
        LOGGER.warning("Daily-summary narration fallback used: %s", type(exc).__name__)
        narrative = NarrativeResult(fallback, False, None, 0.0, "LLM client failure")
    finally:
        if owned:
            client.close()
    save_report(database, "summary", period_key, facts, narrative, now)
    return FeatureReport(facts, narrative)


__all__ = ["build_daily_facts", "generate_daily_summary"]
