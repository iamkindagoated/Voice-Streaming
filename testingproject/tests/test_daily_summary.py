"""Tests for deterministic local-day facts, rollups, weather, and report caching."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime

import httpx
import pytest

from qnova.config import AppConfig, EnergyConfig, LLMConfig, SensorConfig
from qnova.db import Database
from qnova.features.daily_summary import build_daily_facts, generate_daily_summary
from qnova.llm.client import LLMClient
from qnova.llm.fallbacks import summary_fallback
from qnova.models import (
    BillingCycle,
    GasEvent,
    Reading,
    RelayEvent,
    TariffSlab,
    VibEvent,
    WeatherPoint,
    WeatherSnapshot,
)

DAY = date(2026, 8, 17)
DAY_START = int(datetime(2026, 8, 17, tzinfo=UTC).timestamp())
NOW = int(datetime(2026, 8, 18, 6, tzinfo=UTC).timestamp())


def _config(*, llm_key: str | None = None) -> AppConfig:
    return replace(
        AppConfig(),
        timezone="UTC",
        sensors=SensorConfig(stale_s=30),
        energy=EnergyConfig(
            nominal_volts=100.0,
            max_gap_s=3_600,
            cycle_days=60,
            device_watts=(1_000.0, 2_000.0, 3_000.0, 4_000.0),
            tariff_slabs=(TariffSlab(1.0, 0.0), TariffSlab(None, 10.0)),
        ),
        llm=LLMConfig(api_key=llm_key, max_retries=0),
    )


def _clock() -> float:
    return float(NOW)


class FakeWeather:
    """Deterministic weather provider with observable calls and provenance."""

    source = "board"

    def __init__(self) -> None:
        self.calls = 0

    def get_weather(self) -> WeatherSnapshot:
        """Return reported weather spanning the requested next local day."""

        self.calls += 1
        return WeatherSnapshot(
            current=WeatherPoint(NOW - 10, 27.0, 60.0, 1.0),
            forecast=(
                WeatherPoint(NOW + 3_600, 34.0, 65.0, 1.0),
                WeatherPoint(NOW + 7_200, 32.0, 68.0, 1.0),
                WeatherPoint(NOW + 86_400, 40.0, 50.0, 1.0),
            ),
            fetched_ts=NOW - 5,
        )


def _energy_samples(day_start: int, amps: float, source: str = "board") -> list[Reading]:
    return [
        Reading(day_start, "amps1", amps, source),
        Reading(day_start + 3_600, "amps1", amps, source),
        Reading(day_start, "amps2", 0.0, source),
        Reading(day_start + 3_600, "amps2", 0.0, source),
    ]


def _seed_complete_day(db: Database) -> None:
    db.insert_readings(
        [
            *_energy_samples(DAY_START, 2.0),
            *_energy_samples(DAY_START - 86_400, 1.0),
            *_energy_samples(DAY_START - 7 * 86_400, 0.5),
            Reading(DAY_START, "temp", 25.0),
            Reading(DAY_START + 600, "temp", 31.0),
            Reading(DAY_START, "hum", 60.0),
            Reading(DAY_START + 600, "hum", 70.0),
            Reading(DAY_START, "aqi", 80.0),
            Reading(DAY_START + 600, "aqi", 100.0),
            Reading(DAY_START, "watts", 100.0),
            Reading(DAY_START + 600, "watts", 300.0),
            Reading(DAY_START - 7 * 86_400, "lpg", 160.0),
            Reading(DAY_START, "lpg", 180.0),
            Reading(DAY_START + 300, "lpg", 500.0),
            Reading(NOW - 5, "temp", 32.0),
            Reading(NOW - 5, "hum", 60.0),
        ]
    )
    relay_periods = (
        (DAY_START - 7 * 86_400, 900, 0),
        (DAY_START - 86_400, 1_800, 0),
        (DAY_START, 3_600, 0),
        (DAY_START, 7_200, 3),
    )
    for started, duration, channel in relay_periods:
        db.insert_relay_event(RelayEvent(started, channel, True, "voice"))
        db.insert_relay_event(RelayEvent(started + duration, channel, False, "voice"))
    db.upsert_gas_event(GasEvent(DAY_START + 300, DAY_START + 900, 500.0, 450.0, "warn"))
    db.insert_vib_event(VibEvent(DAY_START + 500, 2))
    db.execute(
        "INSERT INTO voice_commands(ts,phrase,matched,channel,state,source) VALUES (?,?,?,?,?,?)",
        (DAY_START + 600, "lamp on", 1, 3, 1, "board"),
    )
    db.create_billing_cycle(BillingCycle(DAY.isoformat(), None, 1.0))


def test_complete_day_computes_every_section_and_upserts_rollup(db: Database) -> None:
    """Hand-computable measurements remain separate and persist as one local-day rollup."""

    _seed_complete_day(db)
    facts = build_daily_facts(db, _config(), DAY, _clock, FakeWeather())

    assert facts["measured_kwh"] == 0.2
    assert facts["measured_coverage_s"] == 7_200.0
    assert facts["virtual_kwh"] == 9.0
    assert facts["top_runtime_device"] == "lamp"
    assert facts["top_runtime_seconds"] == 7_200.0
    assert facts["top_kwh_device"] == "lamp"
    assert facts["top_device_kwh"] == 8.0
    assert facts["measured_yesterday_kwh"] == 0.1
    assert facts["measured_vs_yesterday_pct"] == 100.0
    assert facts["measured_last_week_kwh"] == 0.05
    assert facts["measured_vs_last_week_pct"] == 300.0
    assert facts["cost_rupees"] == 2.0

    assert facts["temp_min_c"] == 25.0 and facts["temp_max_c"] == 31.0
    assert facts["temp_mean_c"] == 28.0 and facts["humidity_mean_pct"] == 65.0
    assert facts["aqi_mean"] == 90.0 and facts["peak_watts"] == 300.0
    assert facts["gas_event_count"] == 1 and facts["gas_peak_ppm"] == 500.0
    assert facts["gas_baseline_ppm"] == 180.0
    assert facts["gas_baseline_28d_ppm"] == 170.0
    assert facts["gas_baseline_drift_pct"] == 5.88
    assert facts["vibration_trip_count"] == 1
    assert facts["vibration_times"] == ["00:08:20"]
    assert facts["relay_switch_count"] == 4 and facts["voice_command_count"] == 1
    assert facts["first_activity"] == "00:00:00"
    assert facts["last_activity"] == "02:00:00"
    assert facts["forecast_high_c"] == 34.0
    assert facts["tomorrow_ac_recommendation"] == "OPEN_WINDOWS"
    assert facts["includes_simulated"] is False

    rollup = db.query("SELECT * FROM daily_rollup WHERE day=?", (DAY.isoformat(),))[0]
    assert rollup["kwh"] == 0.2 and rollup["virtual_kwh"] == 9.0
    assert rollup["coverage_s"] == 7_200.0 and rollup["voice_commands"] == 1
    assert rollup["gas_events"] == 1 and rollup["vib_events"] == 1
    assert json.loads(str(rollup["device_seconds"])) == {"0": 3_600.0, "3": 7_200.0}


def test_no_key_uses_template_cache_and_refresh_recomputes(db: Database) -> None:
    """Offline summaries are complete, cached by day, and replaced only on refresh."""

    first = generate_daily_summary(db, _config(), DAY, clock=_clock)
    db.insert_vib_event(VibEvent(DAY_START + 60, 1))
    cached = generate_daily_summary(db, _config(), DAY, clock=_clock)
    refreshed = generate_daily_summary(db, _config(), DAY, refresh=True, clock=_clock)

    assert not first.cached and cached.cached and not refreshed.cached
    assert not first.narrative.from_llm
    assert first.narrative.fallback_reason == "no API key"
    assert first.narrative.body == summary_fallback(first.facts)
    assert len(first.narrative.body.split()) <= 200
    assert first.facts["vibration_trip_count"] == cached.facts["vibration_trip_count"] == 0
    assert refreshed.facts["vibration_trip_count"] == 1
    assert len(db.query("SELECT * FROM reports WHERE kind='summary'")) == 1
    assert len(db.query("SELECT * FROM daily_rollup")) == 1


def test_cached_summary_skips_weather_until_refresh(db: Database) -> None:
    """A repeated demo does not call weather or narration inputs again without refresh."""

    weather = FakeWeather()
    generate_daily_summary(db, _config(), DAY, clock=_clock, weather_client=weather)
    generate_daily_summary(db, _config(), DAY, clock=_clock, weather_client=weather)
    generate_daily_summary(
        db, _config(), DAY, refresh=True, clock=_clock, weather_client=weather
    )

    assert weather.calls == 2


def test_missing_sensors_remain_none_and_rollup_never_fabricates_zero(db: Database) -> None:
    """A completely empty day distinguishes absent values from legitimate measured zeroes."""

    facts = build_daily_facts(db, _config(), DAY, _clock)

    for key in (
        "measured_kwh", "virtual_kwh", "cost_rupees", "temp_min_c", "temp_max_c",
        "temp_mean_c", "humidity_mean_pct", "hours_outside_band", "aqi_mean",
        "peak_watts", "gas_peak_ppm", "gas_baseline_ppm", "forecast_high_c",
        "tomorrow_ac_recommendation",
    ):
        assert facts[key] is None, key
    assert facts["measured_status"] == "not reporting"
    assert facts["virtual_status"] == "not reporting"
    assert facts["temp_status"] == "not reporting"
    assert facts["humidity_status"] == "not reporting"
    assert facts["lpg_status"] == "not reporting"
    assert facts["device_seconds"] is None and facts["device_kwh"] is None
    assert facts["relay_switch_count"] == 0
    rollup = db.query("SELECT * FROM daily_rollup")[0]
    assert rollup["kwh"] is None and rollup["virtual_kwh"] is None
    assert rollup["temp_mean"] is None and rollup["lpg_baseline"] is None
    assert rollup["device_seconds"] is None


def test_zero_readings_are_available_measurements_not_missing(db: Database) -> None:
    """Reported zero current, temperature, humidity, LPG, and AQI survive aggregation."""

    db.insert_readings(
        [
            *_energy_samples(DAY_START, 0.0),
            Reading(DAY_START, "temp", 0.0),
            Reading(DAY_START, "hum", 0.0),
            Reading(DAY_START, "lpg", 0.0),
            Reading(DAY_START, "aqi", 0.0),
        ]
    )

    facts = build_daily_facts(db, _config(), DAY, _clock)

    assert facts["measured_kwh"] == 0.0 and facts["measured_status"] == "available"
    assert facts["temp_mean_c"] == 0.0 and facts["humidity_mean_pct"] == 0.0
    assert facts["gas_peak_ppm"] == 0.0 and facts["gas_baseline_ppm"] == 0.0
    assert facts["aqi_mean"] == 0.0


def test_simulated_rows_and_latched_scenario_are_visibly_provenanced(db: Database) -> None:
    """Demo history enters analytical facts and rollups without becoming a board cutoff."""

    db.insert_readings(
        [
            *_energy_samples(DAY_START, 1.0, "sim"),
            Reading(DAY_START, "lpg", 900.0, "sim"),
        ]
    )
    db.insert_relay_event(RelayEvent(DAY_START, 0, True, "boot", "sim"))
    db.insert_relay_event(RelayEvent(DAY_START + 60, 0, False, "boot", "sim"))
    db.upsert_gas_event(
        GasEvent(DAY_START, DAY_START + 60, 900.0, 850.0, "alarm", True, source="sim")
    )

    facts = build_daily_facts(db, _config(), DAY, _clock)

    assert facts["includes_simulated"] is True
    assert facts["simulated_data_notice"] == "SIMULATED HISTORY"
    assert facts["data_sources"] == ["sim"]
    assert facts["gas_board_latched_count"] == 0
    assert facts["gas_simulated_latched_count"] == 1
    assert db.query("SELECT includes_sim FROM daily_rollup")[0]["includes_sim"] == 1


def test_board_history_is_never_mixed_with_simulated_timeline(db: Database) -> None:
    """Real rows take precedence, so demo values cannot alter a household report."""

    _seed_complete_day(db)
    db.insert_readings(
        [
            *_energy_samples(DAY_START, 99.0, "sim"),
            Reading(DAY_START, "temp", 99.0, "sim"),
            Reading(DAY_START, "lpg", 9_999.0, "sim"),
        ]
    )
    db.insert_relay_event(RelayEvent(DAY_START, 1, True, "boot", "sim"))
    db.insert_vib_event(VibEvent(DAY_START + 10, 1, "sim"))
    db.upsert_gas_event(
        GasEvent(DAY_START, DAY_START + 60, 9_999.0, 9_000.0, "alarm", True, source="sim")
    )

    facts = build_daily_facts(db, _config(), DAY, _clock, FakeWeather())

    assert facts["analysis_source"] == "board"
    assert facts["data_sources"] == ["board"]
    assert facts["includes_simulated"] is False
    assert facts["measured_kwh"] == 0.2
    assert facts["temp_max_c"] == 31.0
    assert facts["gas_peak_ppm"] == 500.0
    assert facts["vibration_trip_count"] == 1


def test_llm_word_limit_violation_uses_the_same_template(db: Database) -> None:
    """The feature passes the hard 200-word cap into the guarded client."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "word " * 201}}]},
        )

    config = _config(llm_key="test-only")
    client = LLMClient(config.llm, client=httpx.Client(transport=httpx.MockTransport(handler)))
    try:
        report = generate_daily_summary(db, config, DAY, llm_client=client, clock=_clock)
    finally:
        client.close()

    assert not report.narrative.from_llm
    assert report.narrative.fallback_reason == "response exceeded 200-word limit"
    assert report.narrative.body == summary_fallback(report.facts)


def test_future_day_is_rejected_and_current_day_stops_at_current_time(
    db: Database,
) -> None:
    config = _config()
    tomorrow = date(2026, 8, 19)
    with pytest.raises(ValueError, match="future day"):
        build_daily_facts(db, config, tomorrow, _clock)

    db.insert_relay_event(RelayEvent(NOW - 3_600, 0, True, "voice"))
    facts = build_daily_facts(db, config, date(2026, 8, 18), _clock)

    assert facts["day_complete"] is False
    assert float(facts["top_runtime_seconds"]) <= 3_601
