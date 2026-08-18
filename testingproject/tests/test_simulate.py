"""Tests for deterministic, provenance-safe demo history generation."""

from __future__ import annotations

from datetime import datetime
from itertools import pairwise
from statistics import fmean
from zoneinfo import ZoneInfo

import pytest
from fixtures.seed import FROZEN_NOW, deterministic_history

from qnova.config import AppConfig
from qnova.db import Database
from qnova.models import BillingCycle, Reading
from qnova.simulate import SimulationRefusedError, generate_simulation_history, seed_simulation


def test_thirty_day_history_has_required_sources_sensors_and_two_excursions() -> None:
    """The demo contract has seven sensors and exactly two flagged gas events."""

    history = deterministic_history()
    config = AppConfig()
    expected_energy_samples = 30 * 86_400 // 30
    expected_environment_samples = 30 * 86_400 // 300
    sensor_counts = {
        sensor: sum(reading.sensor == sensor for reading in history.readings)
        for sensor in {reading.sensor for reading in history.readings}
    }

    assert set(sensor_counts) == {"temp", "hum", "lpg", "aqi", "amps1", "amps2", "watts"}
    assert sensor_counts["amps1"] == sensor_counts["amps2"] == expected_energy_samples
    assert sensor_counts["watts"] == expected_energy_samples
    assert sensor_counts["temp"] == sensor_counts["hum"] == expected_environment_samples
    assert sensor_counts["aqi"] == expected_environment_samples
    assert sensor_counts["lpg"] > expected_environment_samples
    assert all(reading.source == "sim" and reading.value != -1 for reading in history.readings)
    assert [(event.severity, event.board_latched) for event in history.gas_events] == [
        ("warn", False),
        ("alarm", True),
    ]
    assert all(event.source == "sim" for event in history.gas_events)
    assert history.gas_events[0].peak_ppm is not None
    assert history.gas_events[0].peak_ppm < config.sensors.alarm_ppm
    assert history.gas_events[1].peak_ppm is not None
    assert history.gas_events[1].peak_ppm > config.sensors.alarm_ppm


def test_only_two_lpg_clusters_cross_the_warning_threshold() -> None:
    """Ordinary cooking spikes remain sub-threshold, leaving exactly two excursions."""

    history = deterministic_history()
    warn_ppm = AppConfig().sensors.warn_ppm
    above = sorted(
        reading.ts
        for reading in history.readings
        if reading.sensor == "lpg" and reading.value >= warn_ppm
    )
    clusters = 1 + sum(current - previous > 300 for previous, current in pairwise(above))

    assert above
    assert clusters == 2


def test_patterns_are_diurnal_drifting_and_use_the_required_relay_map() -> None:
    """Midday heat, LPG drift, and channel activity make reports demonstrable."""

    history = deterministic_history()
    timezone = ZoneInfo(AppConfig().timezone)
    temperatures = [reading for reading in history.readings if reading.sensor == "temp"]
    midday = [
        reading.value
        for reading in temperatures
        if 13 <= datetime.fromtimestamp(reading.ts, timezone).hour <= 15
    ]
    predawn = [
        reading.value
        for reading in temperatures
        if 3 <= datetime.fromtimestamp(reading.ts, timezone).hour <= 5
    ]
    baseline_lpg = [
        reading
        for reading in history.readings
        if reading.sensor == "lpg" and reading.value < AppConfig().sensors.warn_ppm
    ]
    split_ts = FROZEN_NOW - 15 * 86_400
    first_half = [reading.value for reading in baseline_lpg if reading.ts < split_ts]
    second_half = [reading.value for reading in baseline_lpg if reading.ts >= split_ts]

    assert fmean(midday) > fmean(predawn) + 5.0
    assert fmean(second_half) > fmean(first_half)
    assert {event.channel for event in history.relay_events} == {0, 1, 2, 3}
    assert all(event.source == "sim" for event in history.relay_events)
    assert all(
        next(
            event.state
            for event in reversed(history.relay_events)
            if event.channel == channel
        )
        is False
        for channel in range(4)
    )
    assert AppConfig().energy.device_names == (
        "room light",
        "back light",
        "pc back light",
        "lamp",
    )
    assert history.vib_events and all(event.source == "sim" for event in history.vib_events)


def test_generation_is_reproducible_for_a_fixed_seed_and_end_time() -> None:
    """Identical inputs yield byte-for-byte-equivalent typed histories."""

    config = AppConfig()
    arguments = {
        "days": 1,
        "end_ts": FROZEN_NOW,
        "timezone_name": config.timezone,
        "sensors": config.sensors,
        "energy": config.energy,
    }

    assert generate_simulation_history(**arguments) == generate_simulation_history(**arguments)


def test_seed_persists_only_simulated_rows_and_a_simulated_cycle(
    db: Database,
) -> None:
    """Persistence retains provenance and does not write runtime/safety state."""

    result = seed_simulation(db, AppConfig(), days=1, clock=lambda: float(FROZEN_NOW))

    assert result.gas_events == 2
    assert db.row_counts()["readings"] == result.readings
    assert db.row_counts()["relay_events"] == result.relay_events
    assert db.row_counts()["gas_events"] == 2
    assert db.row_counts()["vib_events"] == result.vib_events
    assert not db.has_source("board")
    assert db.has_source("sim")
    reading_sources = db.query("SELECT DISTINCT source FROM readings")
    assert len(reading_sources) == 1 and reading_sources[0]["source"] == "sim"
    assert db.query("SELECT source FROM billing_cycles")[0]["source"] == "sim"
    assert db.query("SELECT * FROM runtime_state") == []


def test_existing_simulation_requires_reset_and_reset_replaces_only_sim(
    db: Database,
) -> None:
    """A repeat is explicit and produces one replacement history, not duplicates."""

    config, clock = AppConfig(), lambda: float(FROZEN_NOW)
    first = seed_simulation(db, config, days=1, clock=clock)

    with pytest.raises(SimulationRefusedError, match="pass reset"):
        seed_simulation(db, config, days=1, clock=clock)

    replacement = seed_simulation(db, config, days=1, reset=True, clock=clock)

    assert replacement == first
    assert db.row_counts()["readings"] == first.readings
    assert db.row_counts()["gas_events"] == 2
    assert db.row_counts()["billing_cycles"] == 1


@pytest.mark.parametrize("reset", [False, True])
def test_board_history_is_always_refused_and_preserved(db: Database, reset: bool) -> None:
    """Reset is never authority to delete or mix with real board measurements."""

    board = Reading(FROZEN_NOW - 60, "temp", 27.0, "board")
    db.insert_readings([board])

    with pytest.raises(SimulationRefusedError, match="separate demo database"):
        seed_simulation(
            db,
            AppConfig(),
            days=1,
            reset=reset,
            clock=lambda: float(FROZEN_NOW),
        )

    assert db.get_readings("temp", 0, FROZEN_NOW, source="board") == [board]
    assert not db.has_source("sim")


def test_board_billing_or_runtime_state_also_blocks_simulation(db: Database) -> None:
    """Non-reading evidence of a live installation still requires an isolated DB."""

    db.create_billing_cycle(BillingCycle("2026-01-01", None), source="board")
    with pytest.raises(SimulationRefusedError):
        seed_simulation(db, AppConfig(), days=1, reset=True, clock=lambda: float(FROZEN_NOW))

    db.execute("DELETE FROM billing_cycles")
    db.set_runtime("poller", {"gas_alarm": 0})
    with pytest.raises(SimulationRefusedError):
        seed_simulation(db, AppConfig(), days=1, reset=True, clock=lambda: float(FROZEN_NOW))


@pytest.mark.parametrize("days", [0, -1])
def test_generation_rejects_non_positive_ranges(days: int) -> None:
    """Invalid history windows fail before allocating or writing any data."""

    config = AppConfig()
    with pytest.raises(ValueError, match="positive"):
        generate_simulation_history(
            days=days,
            end_ts=FROZEN_NOW,
            timezone_name=config.timezone,
            sensors=config.sensors,
            energy=config.energy,
        )
