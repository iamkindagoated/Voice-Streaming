"""Deterministic historical data generation for an isolated QNova demo database."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from statistics import fmean
from zoneinfo import ZoneInfo

from qnova.config import AppConfig, EnergyConfig, SensorConfig
from qnova.db import Database
from qnova.models import BillingCycle, GasEvent, GasSeverity, Reading, RelayEvent, VibEvent

DEFAULT_SIMULATION_SEED = 20_260_818
ENERGY_SAMPLE_S = 30
ENVIRONMENT_SAMPLE_S = 300


class SimulationRefusedError(RuntimeError):
    """Raised when simulated history could mix with real or existing history."""


@dataclass(frozen=True, slots=True)
class SimulationHistory:
    """A complete generated history before any database I/O occurs."""

    readings: tuple[Reading, ...]
    relay_events: tuple[RelayEvent, ...]
    gas_events: tuple[GasEvent, ...]
    vib_events: tuple[VibEvent, ...]
    billing_cycle: BillingCycle


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Counts returned after a successful seed operation."""

    days: int
    readings: int
    relay_events: int
    gas_events: int
    vib_events: int


@dataclass(frozen=True, slots=True)
class _GasProfile:
    started_ts: int
    high_ended_ts: int
    ended_ts: int
    peak_ppm: float
    severity: GasSeverity
    board_latched: bool


def _local_ts(day: date, hour: int, minute: int, timezone: ZoneInfo) -> int:
    local = datetime(day.year, day.month, day.day, hour, minute, tzinfo=timezone)
    return int(local.timestamp())


def _event_pair(
    day: date,
    channel: int,
    on_minute: int,
    off_minute: int,
    timezone: ZoneInfo,
) -> tuple[RelayEvent, RelayEvent]:
    on_day = day + timedelta(days=on_minute // 1_440)
    off_day = day + timedelta(days=off_minute // 1_440)
    on_ts = _local_ts(on_day, (on_minute // 60) % 24, on_minute % 60, timezone)
    off_ts = _local_ts(off_day, (off_minute // 60) % 24, off_minute % 60, timezone)
    return (
        RelayEvent(on_ts, channel, True, "voice", "sim"),
        RelayEvent(off_ts, channel, False, "voice", "sim"),
    )


def _daily_relay_events(
    day: date,
    timezone: ZoneInfo,
    rng: random.Random,
) -> list[RelayEvent]:
    events: list[RelayEvent] = []
    schedules = (
        (0, 18 * 60 + 25 + rng.randint(-8, 8), 22 * 60 + 50 + rng.randint(-8, 8)),
        (1, 19 * 60 + rng.randint(-10, 10), 22 * 60 + 20 + rng.randint(-8, 8)),
        (3, 20 * 60 + 35 + rng.randint(-12, 12), 23 * 60 + 15 + rng.randint(-8, 8)),
    )
    for channel, on_minute, off_minute in schedules:
        events.extend(_event_pair(day, channel, on_minute, off_minute, timezone))
    if day.weekday() < 6:
        # Regular late PC-light use gives the deterministic advice rules useful evidence.
        off_minute = 24 * 60 + (35 if day.weekday() in {0, 2, 4, 5} else 5)
        events.extend(_event_pair(day, 2, 19 * 60 + 40, off_minute, timezone))
    return events


def _relay_history(
    start_ts: int,
    end_ts: int,
    timezone: ZoneInfo,
    seed: int,
) -> tuple[RelayEvent, ...]:
    first_day = datetime.fromtimestamp(start_ts, timezone).date() - timedelta(days=1)
    last_day = datetime.fromtimestamp(end_ts, timezone).date() + timedelta(days=1)
    rng, scheduled = random.Random(seed), []
    for offset in range((last_day - first_day).days + 1):
        scheduled.extend(_daily_relay_events(first_day + timedelta(days=offset), timezone, rng))
    scheduled.sort(key=lambda event: (event.ts, event.channel))
    state_at_start = [False, False, False, False]
    for event in scheduled:
        if event.ts <= start_ts:
            state_at_start[event.channel] = event.state
    boot = [RelayEvent(start_ts, channel, state, "boot", "sim") for channel, state in enumerate(state_at_start)]
    within_window = [event for event in scheduled if start_ts < event.ts < end_ts]
    terminal_state = list(state_at_start)
    for event in within_window:
        terminal_state[event.channel] = event.state
    # Close active simulated intervals at the dataset boundary. Otherwise a report
    # run later would manufacture runtime after the last generated sample.
    terminal = [
        RelayEvent(end_ts, channel, False, "boot", "sim")
        for channel, state in enumerate(terminal_state)
        if state
    ]
    return tuple(
        sorted([*boot, *within_window, *terminal], key=lambda event: (event.ts, event.channel))
    )


def _gas_profiles(
    start_ts: int,
    end_ts: int,
    sensors: SensorConfig,
) -> tuple[_GasProfile, _GasProfile]:
    span = end_ts - start_ts
    warn_start = ((start_ts + span // 3) // ENERGY_SAMPLE_S) * ENERGY_SAMPLE_S
    alarm_start = ((start_ts + (2 * span) // 3) // ENERGY_SAMPLE_S) * ENERGY_SAMPLE_S
    warn_peak = sensors.warn_ppm + 0.65 * (sensors.alarm_ppm - sensors.warn_ppm)
    alarm_peak = sensors.alarm_ppm + max(120.0, sensors.alarm_ppm * 0.2)
    warn_high_end, alarm_high_end = warn_start + 12 * 60, alarm_start + 15 * 60
    return (
        _GasProfile(
            warn_start,
            warn_high_end,
            warn_high_end + sensors.clear_hold_s,
            warn_peak,
            "warn",
            False,
        ),
        _GasProfile(
            alarm_start,
            alarm_high_end,
            alarm_high_end + sensors.clear_hold_s,
            alarm_peak,
            "alarm",
            True,
        ),
    )


def _hour(local: datetime) -> float:
    return local.hour + local.minute / 60 + local.second / 3_600


def _temperature(ts: int, timezone: ZoneInfo, noise: float = 0.0) -> float:
    hour = _hour(datetime.fromtimestamp(ts, timezone))
    return 28.7 + 3.9 * math.sin(2 * math.pi * (hour - 8.5) / 24) + noise


def _ordinary_lpg(
    ts: int,
    start_ts: int,
    end_ts: int,
    timezone: ZoneInfo,
    sensors: SensorConfig,
    noise: float,
) -> float:
    local, progress = datetime.fromtimestamp(ts, timezone), (ts - start_ts) / (end_ts - start_ts)
    baseline = min(sensors.clear_ppm - 45.0, sensors.warn_ppm * 0.45) + 18.0 * progress
    hour = _hour(local)
    breakfast = 38.0 * math.exp(-((hour - 8.1) / 0.55) ** 2)
    cooking = 105.0 * math.exp(-((hour - 19.3) / 0.65) ** 2)
    return max(0.0, min(sensors.warn_ppm - 20.0, baseline + breakfast + cooking + noise))


def _lpg_value(
    ts: int,
    ordinary: float,
    profiles: tuple[_GasProfile, _GasProfile],
    sensors: SensorConfig,
) -> float:
    for profile in profiles:
        if profile.started_ts <= ts < profile.high_ended_ts:
            progress = (ts - profile.started_ts) / (profile.high_ended_ts - profile.started_ts)
            floor = sensors.warn_ppm + 12.0
            return floor + (profile.peak_ppm - floor) * math.sin(math.pi * progress)
        if profile.high_ended_ts <= ts <= profile.ended_ts:
            return min(ordinary, sensors.clear_ppm - 20.0)
    return ordinary


def _environment_readings(
    start_ts: int,
    end_ts: int,
    timezone: ZoneInfo,
    sensors: SensorConfig,
    profiles: tuple[_GasProfile, _GasProfile],
    seed: int,
) -> tuple[list[Reading], dict[int, list[float]]]:
    rng = random.Random(seed + 1)
    readings: list[Reading] = []
    event_values: dict[int, list[float]] = {profile.started_ts: [] for profile in profiles}
    regular = set(range(start_ts, end_ts, ENVIRONMENT_SAMPLE_S))
    event_samples = {
        ts
        for profile in profiles
        for ts in range(profile.started_ts, profile.ended_ts + 1, ENERGY_SAMPLE_S)
    }
    for ts in sorted(regular):
        local = datetime.fromtimestamp(ts, timezone)
        temp = _temperature(ts, timezone, rng.uniform(-0.25, 0.25))
        hum = max(38.0, min(88.0, 66.0 - 2.2 * (temp - 28.7) + rng.uniform(-1.5, 1.5)))
        ordinary = _ordinary_lpg(ts, start_ts, end_ts, timezone, sensors, rng.uniform(-4.0, 4.0))
        lpg = _lpg_value(ts, ordinary, profiles, sensors)
        cooking = 18.0 * math.exp(-((_hour(local) - 19.3) / 0.7) ** 2)
        aqi = max(25.0, 72.0 + cooking + rng.uniform(-5.0, 5.0))
        readings.extend(
            (
                Reading(ts, "temp", round(temp, 2), "sim"),
                Reading(ts, "hum", round(hum, 2), "sim"),
                Reading(ts, "lpg", round(lpg, 2), "sim"),
                Reading(ts, "aqi", round(aqi, 2), "sim"),
            )
        )
        for profile in profiles:
            if profile.started_ts <= ts <= profile.ended_ts:
                event_values[profile.started_ts].append(lpg)
    for ts in sorted(event_samples - regular):
        if not start_ts <= ts < end_ts:
            continue
        ordinary = _ordinary_lpg(ts, start_ts, end_ts, timezone, sensors, rng.uniform(-4.0, 4.0))
        lpg = _lpg_value(ts, ordinary, profiles, sensors)
        readings.append(Reading(ts, "lpg", round(lpg, 2), "sim"))
        for profile in profiles:
            if profile.started_ts <= ts <= profile.ended_ts:
                event_values[profile.started_ts].append(lpg)
    return readings, event_values


def _energy_readings(
    start_ts: int,
    end_ts: int,
    timezone: ZoneInfo,
    energy: EnergyConfig,
    relay_events: tuple[RelayEvent, ...],
    seed: int,
) -> list[Reading]:
    rng, states, event_index = random.Random(seed + 2), [False] * 4, 0
    readings: list[Reading] = []
    for ts in range(start_ts, end_ts, ENERGY_SAMPLE_S):
        while event_index < len(relay_events) and relay_events[event_index].ts <= ts:
            event = relay_events[event_index]
            states[event.channel] = event.state
            event_index += 1
        local, temp = datetime.fromtimestamp(ts, timezone), _temperature(ts, timezone)
        hour = _hour(local)
        ac_load = 900.0 if temp > 30.5 and (13.0 <= hour < 16.5 or 20.0 <= hour < 22.5) else 0.0
        circuit_1_w = 105.0 + sum(energy.device_watts[ch] for ch in (0, 1) if states[ch])
        circuit_2_w = 150.0 + ac_load + sum(energy.device_watts[ch] for ch in (2, 3) if states[ch])
        amps1 = max(0.0, circuit_1_w / energy.nominal_volts + rng.uniform(-0.012, 0.012))
        amps2 = max(0.0, circuit_2_w / energy.nominal_volts + rng.uniform(-0.018, 0.018))
        readings.extend(
            (
                Reading(ts, "amps1", round(amps1, 4), "sim"),
                Reading(ts, "amps2", round(amps2, 4), "sim"),
                Reading(ts, "watts", round((amps1 + amps2) * energy.nominal_volts, 2), "sim"),
            )
        )
    return readings


def _gas_events(
    profiles: tuple[_GasProfile, _GasProfile],
    event_values: dict[int, list[float]],
) -> tuple[GasEvent, ...]:
    events: list[GasEvent] = []
    for profile in profiles:
        values = event_values[profile.started_ts]
        events.append(
            GasEvent(
                profile.started_ts,
                profile.ended_ts,
                round(max(values), 2),
                round(fmean(values), 2),
                profile.severity,
                profile.board_latched,
                False,
                "sim",
            )
        )
    return tuple(events)


def _vibration_events(start_ts: int, end_ts: int, timezone: ZoneInfo) -> tuple[VibEvent, ...]:
    first_day = datetime.fromtimestamp(start_ts, timezone).date()
    events: list[VibEvent] = []
    for offset in range(2, max(3, math.ceil((end_ts - start_ts) / 86_400)), 6):
        ts = _local_ts(first_day + timedelta(days=offset), 14 + offset % 3, 17, timezone)
        if start_ts <= ts < end_ts:
            events.append(VibEvent(ts, 1 + (offset // 6) % 2, "sim"))
    return tuple(events)


def generate_simulation_history(
    *,
    days: int,
    end_ts: int,
    timezone_name: str,
    sensors: SensorConfig,
    energy: EnergyConfig,
    seed: int = DEFAULT_SIMULATION_SEED,
) -> SimulationHistory:
    """Generate reproducible history without touching hardware, networking, or storage."""

    if days <= 0:
        raise ValueError("days must be positive")
    if not sensors.clear_ppm < sensors.warn_ppm < sensors.alarm_ppm:
        raise ValueError("gas thresholds must satisfy clear < warn < alarm")
    if energy.nominal_volts <= 0:
        raise ValueError("nominal_volts must be positive")
    timezone, start_ts = ZoneInfo(timezone_name), end_ts - days * 86_400
    profiles = _gas_profiles(start_ts, end_ts, sensors)
    relay_events = _relay_history(start_ts, end_ts, timezone, seed)
    environment, event_values = _environment_readings(
        start_ts, end_ts, timezone, sensors, profiles, seed
    )
    readings = [*environment, *_energy_readings(start_ts, end_ts, timezone, energy, relay_events, seed)]
    start_day = datetime.fromtimestamp(start_ts, timezone).date().isoformat()
    return SimulationHistory(
        readings=tuple(readings),
        relay_events=relay_events,
        gas_events=_gas_events(profiles, event_values),
        vib_events=_vibration_events(start_ts, end_ts, timezone),
        billing_cycle=BillingCycle(start_day, None, 0.0),
    )


def _has_history(database: Database, source: str) -> bool:
    if database.has_source(source):
        return True
    for table in ("relay_intents", "billing_cycles"):
        if database.query(f"SELECT 1 FROM {table} WHERE source=? LIMIT 1", (source,)):
            return True
    flag = 1 if source == "sim" else 0
    return any(
        database.query(f"SELECT 1 FROM {table} WHERE includes_sim=? LIMIT 1", (flag,))
        for table in ("daily_rollup", "reports")
    )


def _persist(database: Database, history: SimulationHistory) -> None:
    database.insert_readings(history.readings)
    for relay_event in history.relay_events:
        database.insert_relay_event(relay_event)
    for gas_event in history.gas_events:
        database.upsert_gas_event(gas_event)
    for vib_event in history.vib_events:
        database.insert_vib_event(vib_event)
    database.create_billing_cycle(history.billing_cycle, source="sim")


def seed_simulation(
    database: Database,
    config: AppConfig,
    *,
    days: int = 30,
    reset: bool = False,
    clock: Callable[[], float] = time.time,
    seed: int = DEFAULT_SIMULATION_SEED,
) -> SimulationResult:
    """Seed an isolated DB, refusing real history even when reset was requested."""

    if _has_history(database, "board") or database.query("SELECT 1 FROM runtime_state LIMIT 1"):
        raise SimulationRefusedError("board history/state exists; use a separate demo database")
    if _has_history(database, "sim") and not reset:
        raise SimulationRefusedError("simulated history exists; pass reset to replace it")
    end_ts = (int(clock()) // ENERGY_SAMPLE_S) * ENERGY_SAMPLE_S
    history = generate_simulation_history(
        days=days,
        end_ts=end_ts,
        timezone_name=config.timezone,
        sensors=config.sensors,
        energy=config.energy,
        seed=seed,
    )
    # Generate successfully before clearing the old demo so invalid config loses no data.
    if reset:
        database.delete_simulated()
    _persist(database, history)
    return SimulationResult(
        days,
        len(history.readings),
        len(history.relay_events),
        len(history.gas_events),
        len(history.vib_events),
    )
