"""Focused ingestion tests for unit conversion, edges, and safety provenance."""

from __future__ import annotations

import json
import logging

import pytest
from conftest import FrozenClock

from qnova.bridge import FakeBridge
from qnova.config import SensorConfig
from qnova.db import Database
from qnova.poller import SensorPoller, SensorReadMode


def _bulk(**overrides: object) -> str:
    payload: dict[str, object] = {
        "temp": -1,
        "hum": -1,
        "lpg": -1,
        "aqi": -1,
        "amps": -1,
        "watts": -1,
        "vib": 0,
        "relays": 0,
        "gas": 0,
        "warm": 0,
    }
    payload.update(overrides)
    return json.dumps(payload)


def _stored_values(db: Database) -> dict[str, float]:
    rows = db.query("SELECT sensor,value FROM readings ORDER BY sensor")
    return {str(row["sensor"]): float(row["value"]) for row in rows}


def test_bulk_path_drops_minus_one_but_preserves_real_zeroes(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    bridge = FakeBridge(
        {
            "get_sensors": _bulk(
                temp=274,
                hum=0,
                lpg=-1,
                aqi=0,
                amps=1.412,
                amps2=0,
                watts=0,
            )
        }
    )
    poller = SensorPoller(db, bridge, SensorConfig(), clock=frozen_clock)

    assert poller.poll_once()
    assert poller.read_mode is SensorReadMode.BULK
    values = _stored_values(db)
    assert values.pop("temp") == pytest.approx(27.4)
    assert values == {
        "amps1": 1.412,
        "amps2": 0.0,
        "aqi": 0.0,
        "hum": 0.0,
        "watts": 0.0,
    }
    assert "lpg" not in poller.last_seen


def test_unsupported_bulk_is_detected_once_and_individual_amps_are_milliamps(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    bridge = FakeBridge(
        {
            "get_temp": -1,
            "get_hum": 0,
            "get_lpg": 0,
            "get_aqi": -1,
            "get_amps": 1_412,
            "get_watts": 0,
        }
    )
    poller = SensorPoller(db, bridge, SensorConfig(), clock=frozen_clock)

    assert poller.poll_once()
    frozen_clock.advance(5)
    assert poller.poll_once()

    assert poller.read_mode is SensorReadMode.INDIVIDUAL
    assert sum(call.name == "get_sensors" for call in bridge.calls) == 1
    first_poll = db.query(
        "SELECT sensor,value FROM readings WHERE ts=? ORDER BY sensor",
        (int(frozen_clock.now - 5),),
    )
    assert {str(row["sensor"]): float(row["value"]) for row in first_poll} == {
        "amps1": 1.412,
        "hum": 0.0,
        "lpg": 0.0,
        "watts": 0.0,
    }


def test_edges_are_restart_safe_and_hardware_latch_is_immediate(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    snapshots = iter(
        (
            _bulk(relays=0, vib=0, gas=0),
            _bulk(relays=0b0101, vib=0b01, gas=1),
            _bulk(relays=0b0101, vib=0b01, gas=1),
        )
    )
    bridge = FakeBridge({"get_sensors": lambda: next(snapshots)})
    poller = SensorPoller(db, bridge, SensorConfig(poll_interval_s=5), clock=frozen_clock)

    assert poller.poll_once()  # establish a baseline; it is not a transition
    frozen_clock.advance(5)
    db.execute(
        "INSERT INTO relay_intents(ts,channel,state,trigger,source) VALUES (?,?,?,?,?)",
        (int(frozen_clock.now), 0, 1, "voice", "board"),
    )
    assert poller.poll_once()
    frozen_clock.advance(5)
    assert poller.poll_once()

    relay_rows = db.query("SELECT channel,state,trigger FROM relay_events ORDER BY channel")
    assert [tuple(row) for row in relay_rows] == [(0, 1, "voice"), (2, 1, "board")]
    assert [int(row["sensor"]) for row in db.query("SELECT sensor FROM vib_events")] == [1]
    gas_rows = db.query("SELECT peak_ppm,mean_ppm,board_latched FROM gas_events")
    assert len(gas_rows) == 1
    assert gas_rows[0]["peak_ppm"] is None
    assert gas_rows[0]["mean_ppm"] is None
    assert int(gas_rows[0]["board_latched"]) == 1

    # Persisted masks mean a new poller instance does not replay the same edges.
    restart = SensorPoller(
        db,
        FakeBridge({"get_sensors": _bulk(relays=0b0101, vib=0b01, gas=1)}),
        SensorConfig(),
        clock=frozen_clock,
    )
    assert restart.poll_once()
    assert len(db.query("SELECT id FROM relay_events")) == 2
    assert len(db.query("SELECT id FROM vib_events")) == 1
    assert len(db.query("SELECT id FROM gas_events")) == 1


def test_simulated_alarm_flag_never_enters_hardware_latch_path(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    poller = SensorPoller(
        db,
        FakeBridge({"get_sensors": _bulk(lpg=900, gas=1)}),
        SensorConfig(),
        source="sim",
        clock=frozen_clock,
    )

    assert poller.poll_once()
    assert db.query("SELECT id FROM gas_events") == []


def test_one_failed_poll_does_not_poison_the_reader(
    db: Database,
    frozen_clock: FrozenClock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail() -> object:
        raise OSError("bridge offline")

    names = (
        "get_sensors",
        "get_temp",
        "get_hum",
        "get_lpg",
        "get_aqi",
        "get_amps",
        "get_watts",
        "get_relays",
        "get_vib",
        "get_gas_alarm",
        "get_warmup",
    )
    bridge = FakeBridge({name: fail for name in names})
    poller = SensorPoller(db, bridge, SensorConfig(), clock=frozen_clock)

    with caplog.at_level(logging.WARNING):
        assert not poller.poll_once()
    for name in names[1:]:
        bridge.set_response(name, -1 if name.startswith("get_") else 0)
    bridge.set_response("get_relays", 0)
    bridge.set_response("get_vib", 0)
    bridge.set_response("get_gas_alarm", 0)
    bridge.set_response("get_warmup", 0)

    assert poller.poll_once()
    assert poller.read_mode is SensorReadMode.INDIVIDUAL
    assert "polling loop will continue" in caplog.text
