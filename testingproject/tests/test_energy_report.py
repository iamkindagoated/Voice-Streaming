"""Feature-level tests for deterministic energy facts and guarded narration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, time
from typing import cast
from zoneinfo import ZoneInfo

import pytest
from conftest import FrozenClock

from qnova.config import AppConfig, EnergyConfig
from qnova.db import Database
from qnova.features.energy_report import build_energy_facts, generate_energy_report
from qnova.llm.client import LLMClient
from qnova.models import (
    BillingCycle,
    NarrativeResult,
    Reading,
    RelayEvent,
    TariffSlab,
    WeatherPoint,
    WeatherSnapshot,
)


def _timestamp(day: date, hour: int = 0) -> int:
    return int(datetime.combine(day, time(hour), ZoneInfo("Asia/Kolkata")).timestamp())


def _config() -> AppConfig:
    energy = EnergyConfig(
        nominal_volts=100.0,
        max_gap_s=3_600,
        cycle_days=2,
        device_watts=(1_000.0, 100.0, 100.0, 100.0),
        tariff_slabs=(TariffSlab(50.0, 1.0), TariffSlab(100.0, 2.0), TariffSlab(None, 3.0)),
    )
    return replace(AppConfig(), energy=energy)


def _seed_hand_checked_cycle(db: Database, frozen_clock: FrozenClock) -> AppConfig:
    config = _config()
    day = date(2026, 8, 1)
    start, end = _timestamp(day), _timestamp(day, 1)
    frozen_clock.now = float(end)
    db.create_billing_cycle(BillingCycle(day.isoformat(), None, 50.0))
    db.insert_readings(
        [
            Reading(start, "amps1", 1.0),
            Reading(end, "amps1", 1.0),
            Reading(start, "amps2", 1.0),
            Reading(end, "amps2", 1.0),
        ]
    )
    for channel in range(4):
        db.insert_relay_event(RelayEvent(start - 1, channel, False, "boot"))
    db.insert_relay_event(RelayEvent(start, 0, True, "voice"))
    db.insert_relay_event(RelayEvent(end, 0, False, "voice"))
    return config


def test_build_energy_facts_matches_hand_calculation(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    config = _seed_hand_checked_cycle(db, frozen_clock)

    facts = build_energy_facts(db, config, frozen_clock)

    # Two 1 A circuits for one hour at 100 V = 0.2 kWh measured.
    assert facts["measured_kwh"] == pytest.approx(0.2)
    # One 1 kW switched device for one hour = 1.0 kWh virtual.
    assert facts["virtual_kwh"] == pytest.approx(1.0)
    assert facts["units_so_far"] == pytest.approx(50.2)
    assert facts["daily_mean"] == pytest.approx(0.2)
    assert facts["projected_units"] == pytest.approx(50.4)
    assert facts["projection_method"] == "flat_mean"
    assert facts["projection_confidence"] == "low"
    # Progressive cost: first 50 units at ₹1, then 0.2/0.4 units at ₹2.
    assert facts["cost_so_far"] == pytest.approx(50.4)
    assert facts["projected_cost"] == pytest.approx(50.8)
    assert facts["units_to_next_slab"] == pytest.approx(49.8)
    assert facts["marginal_saving_rupees"] == 0
    assert facts["data_sources"] == ["board"]
    assert facts["includes_simulated"] is False


def test_no_api_key_uses_complete_energy_template(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    config = _seed_hand_checked_cycle(db, frozen_clock)

    report = generate_energy_report(db, config, frozen_clock)

    assert report.narrative.from_llm is False
    assert report.narrative.fallback_reason == "no API key"
    assert "Measured ACS712 energy" in report.narrative.body
    assert "Virtual metering" in report.narrative.body
    assert "AC recommendation is unavailable" in report.narrative.body


class _CountingNarrator:
    def __init__(self) -> None:
        self.calls = 0

    def generate(
        self,
        messages: Sequence[Mapping[str, object]],
        facts: Mapping[str, object],
        fallback: str,
        *,
        max_tokens: int,
        max_words: int | None = None,
    ) -> NarrativeResult:
        self.calls += 1
        return NarrativeResult("cached narrative", True, "test-model", 0.01)


def test_energy_report_cache_is_scoped_to_active_cycle_and_as_of_day(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    config = _seed_hand_checked_cycle(db, frozen_clock)
    narrator = _CountingNarrator()
    client = cast(LLMClient, narrator)

    first = generate_energy_report(db, config, frozen_clock, llm_client=client)
    second = generate_energy_report(db, config, frozen_clock, llm_client=client)

    assert first.cached is False
    assert second.cached is True
    assert second.narrative.body == "cached narrative"
    assert narrator.calls == 1


def test_energy_cache_recomputes_and_renarrates_when_measurements_change(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    """The same cycle/day key cannot hide newly reported deterministic energy facts."""

    config = _seed_hand_checked_cycle(db, frozen_clock)
    narrator = _CountingNarrator()
    client = cast(LLMClient, narrator)
    first = generate_energy_report(db, config, frozen_clock, llm_client=client)
    later = int(frozen_clock.now) + 3_600
    frozen_clock.now = float(later)
    db.insert_readings(
        [Reading(later, "amps1", 2.0), Reading(later, "amps2", 2.0)]
    )

    second = generate_energy_report(db, config, frozen_clock, llm_client=client)

    assert second.cached is False
    assert second.facts["measured_kwh"] != first.facts["measured_kwh"]
    assert narrator.calls == 2


def test_energy_cache_reuses_narrative_when_only_weather_age_changes(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    """Fresh facts expose the new cache age without paying to renarrate stable facts."""

    config = _seed_hand_checked_cycle(db, frozen_clock)
    observed_at = int(frozen_clock.now)
    db.insert_readings(
        [Reading(observed_at, "temp", 32.0), Reading(observed_at, "hum", 60.0)]
    )
    weather = _SimWeather(observed_at)
    narrator = _CountingNarrator()
    client = cast(LLMClient, narrator)
    first = generate_energy_report(
        db, config, frozen_clock, weather, llm_client=client
    )
    frozen_clock.advance(10)

    second = generate_energy_report(
        db, config, frozen_clock, weather, llm_client=client
    )

    assert first.facts["weather_age_s"] == 0
    assert second.facts["weather_age_s"] == 10
    assert second.cached is True
    assert second.narrative == first.narrative
    assert narrator.calls == 1


def test_missing_billing_cycle_is_explicit_and_does_not_invent_a_period(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    facts = build_energy_facts(db, _config(), frozen_clock)

    assert facts["billing_configured"] is False
    assert facts["billing_status"] == "billing cycle is not configured"
    assert facts["measured_kwh"] is None
    assert facts["virtual_kwh"] is None
    assert "units_so_far" not in facts

    report = generate_energy_report(db, _config(), frozen_clock)
    assert "billing cycle is not configured" in report.narrative.body


def test_configured_cycle_without_sensor_data_stays_unavailable(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    today = date(2026, 8, 1)
    frozen_clock.now = float(_timestamp(today, 12))
    db.create_billing_cycle(BillingCycle(today.isoformat(), None, 0.0))

    facts = build_energy_facts(db, _config(), frozen_clock)

    assert facts["measured_status"] == "not reporting"
    assert facts["measured_kwh"] is None
    assert facts["virtual_kwh"] is None
    assert facts["projection_method"] == "unavailable: ACS712 readings are not reporting"
    assert "projected_units" not in facts
    assert facts["advice"] == []
    assert facts["weather_available"] is False
    assert facts["ac_recommendation"] is None


class _SimWeather:
    source = "sim"

    def __init__(self, now: int) -> None:
        self._now = now

    def get_weather(self) -> WeatherSnapshot:
        return WeatherSnapshot(
            WeatherPoint(self._now, 25.0, 50.0, 0.0),
            (),
            self._now,
            False,
        )


def test_ac_advice_requires_fresh_indoor_and_labelled_weather(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    config = _seed_hand_checked_cycle(db, frozen_clock)
    now = int(frozen_clock.now)
    db.insert_readings(
        [Reading(now, "temp", 32.0), Reading(now, "hum", 60.0)]
    )

    facts = build_energy_facts(db, config, frozen_clock, _SimWeather(now))

    advice = cast(dict[str, object], facts["ac_recommendation"])
    assert advice["decision"] == "OPEN_WINDOWS"
    assert facts["weather_source"] == "sim"
    assert facts["includes_simulated"] is True


def test_current_night_advice_never_counts_future_runtime(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    day = date(2026, 8, 1)
    start = _timestamp(day)
    now = _timestamp(day, 2)
    frozen_clock.now = float(now)
    config = _config()
    config = replace(
        config,
        energy=replace(
            config.energy,
            max_gap_s=7_200,
            night_runtime_days=0,
        ),
    )
    db.create_billing_cycle(BillingCycle(day.isoformat(), None, 0.0))
    db.insert_readings(
        [Reading(start, "amps1", 1.0), Reading(now, "amps1", 1.0)]
    )
    db.insert_relay_event(RelayEvent(start - 1, 0, False, "boot"))
    db.insert_relay_event(RelayEvent(start, 0, True, "voice"))

    facts = build_energy_facts(db, config, frozen_clock)

    advice = cast(list[dict[str, object]], facts["advice"])
    night = next(item for item in advice if item["id"] == "night_runtime")
    # Two elapsed hours at 1 kW, with the configured 75% avoidable share.
    assert night["saving_kwh"] == pytest.approx(1.5)
