"""Tests for migrations and the narrow SQLite data-access contract."""

from __future__ import annotations

from conftest import FrozenClock

from qnova.db import MIGRATIONS, Database
from qnova.models import BillingCycle, GasEvent, Reading, RelayEvent, VibEvent


def test_schema_migrations_are_versioned_and_idempotent(db: Database) -> None:
    """Every migration is recorded once, even if migration runs repeatedly."""

    expected_versions = list(range(1, len(MIGRATIONS) + 1))
    assert db.schema_version() == len(MIGRATIONS)
    assert [row["version"] for row in db.query("SELECT version FROM schema_version ORDER BY version")] == expected_versions

    db.migrate()

    assert db.schema_version() == len(MIGRATIONS)
    assert [row["version"] for row in db.query("SELECT version FROM schema_version ORDER BY version")] == expected_versions
    table_names = {
        str(row["name"])
        for row in db.query("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {
        "readings",
        "relay_events",
        "gas_events",
        "vib_events",
        "daily_rollup",
        "reports",
        "billing_cycles",
        "weather_cache",
        "voice_commands",
        "runtime_state",
        "relay_intents",
    } <= table_names


def test_database_preserves_zero_and_does_not_interpret_sensor_sentinels(db: Database) -> None:
    """Sentinel removal belongs at the board boundary; SQLite stores exactly what it receives."""

    db.insert_readings(
        [
            Reading(ts=100, sensor="amps1", value=-1.0),
            Reading(ts=101, sensor="amps1", value=0.0),
        ]
    )

    readings = db.get_readings("amps1", 100, 102)
    assert [reading.value for reading in readings] == [-1.0, 0.0]
    assert db.latest_reading("amps1") == Reading(
        ts=101,
        sensor="amps1",
        value=0.0,
    )
    assert db.latest_reading("never-reported") is None


def test_reading_queries_are_ordered_half_open_and_source_aware(db: Database) -> None:
    """History queries enforce UTC bounds and optional provenance filtering."""

    db.insert_readings(
        [
            Reading(ts=30, sensor="lpg", value=130.0, source="board"),
            Reading(ts=10, sensor="lpg", value=110.0, source="board"),
            Reading(ts=20, sensor="lpg", value=120.0, source="sim"),
            Reading(ts=20, sensor="temp", value=27.5, source="board"),
        ]
    )

    assert [reading.ts for reading in db.get_readings("lpg", 10, 30)] == [10, 20]
    assert db.get_readings("lpg", 0, 40, source="sim") == [
        Reading(ts=20, sensor="lpg", value=120.0, source="sim")
    ]


def test_relay_and_vibration_inserts_are_reflected_in_diagnostics(db: Database) -> None:
    """Discrete hardware events retain state, trigger, sensor, and source fields."""

    relay_id = db.insert_relay_event(
        RelayEvent(ts=500, channel=2, state=True, trigger="voice")
    )
    vibration_id = db.insert_vib_event(VibEvent(ts=510, sensor=2, source="sim"))

    assert relay_id > 0
    assert vibration_id > 0
    relay = db.query("SELECT * FROM relay_events WHERE id=?", (relay_id,))[0]
    vibration = db.query("SELECT * FROM vib_events WHERE id=?", (vibration_id,))[0]
    assert dict(relay) == {
        "id": relay_id,
        "ts": 500,
        "channel": 2,
        "state": 1,
        "trigger": "voice",
        "source": "board",
    }
    assert dict(vibration) == {
        "id": vibration_id,
        "ts": 510,
        "sensor": 2,
        "source": "sim",
    }
    assert db.row_counts()["relay_events"] == 1
    assert db.row_counts()["vib_events"] == 1


def test_hardware_latched_gas_event_allows_unknown_ppm_and_upserts_once(
    db: Database,
) -> None:
    """An immediate STM32 latch can precede ppm context and later reconcile in place."""

    hardware_event = GasEvent(
        started_ts=1_000,
        ended_ts=None,
        peak_ppm=None,
        mean_ppm=None,
        severity="alarm",
        board_latched=True,
    )
    first_id = db.upsert_gas_event(hardware_event)
    repeated_id = db.upsert_gas_event(hardware_event)
    reconciled_id = db.upsert_gas_event(
        GasEvent(
            started_ts=1_000,
            ended_ts=1_120,
            peak_ppm=910.0,
            mean_ppm=640.0,
            severity="alarm",
            board_latched=False,
        )
    )

    assert first_id == repeated_id == reconciled_id
    assert db.row_counts()["gas_events"] == 1
    assert db.get_gas_events(900, 1_200) == [
        GasEvent(
            started_ts=1_000,
            ended_ts=1_120,
            peak_ppm=910.0,
            mean_ppm=640.0,
            severity="alarm",
            board_latched=True,
            id=first_id,
        )
    ]


def test_delete_simulated_history_preserves_every_board_row(db: Database) -> None:
    """Demo cleanup removes only explicitly simulated history and derived output."""

    for source in ("board", "sim"):
        db.insert_readings([Reading(ts=1, sensor="temp", value=25.0, source=source)])
        db.insert_relay_event(
            RelayEvent(ts=2, channel=0, state=True, trigger="boot", source=source)
        )
        db.upsert_gas_event(
            GasEvent(3, 4, 500.0, 450.0, "warn", source=source)
        )
        db.insert_vib_event(VibEvent(ts=5, sensor=1, source=source))
        db.execute(
            "INSERT INTO voice_commands(ts,phrase,matched,channel,state,source) "
            "VALUES (?,?,?,?,?,?)",
            (6, "lamp on", 1, 3, 1, source),
        )
        db.execute(
            "INSERT INTO relay_intents(ts,channel,state,trigger,source) VALUES (?,?,?,?,?)",
            (7, 3, 1, "voice", source),
        )
        db.create_billing_cycle(
            BillingCycle(start_day="2026-07-01" if source == "board" else "2026-08-01", end_day="2026-08-29"),
            source=source,
        )

    db.execute(
        "INSERT INTO daily_rollup(day,kwh,includes_sim) VALUES (?,?,?)",
        ("2026-08-17", 1.0, 0),
    )
    db.execute(
        "INSERT INTO daily_rollup(day,kwh,includes_sim) VALUES (?,?,?)",
        ("2026-08-18", 2.0, 1),
    )
    db.execute(
        "INSERT INTO reports(kind,period_key,generated_ts,facts_json,body,from_llm,"
        "includes_sim) VALUES (?,?,?,?,?,?,?)",
        ("summary", "board-day", 10, "{}", "board", 0, 0),
    )
    db.execute(
        "INSERT INTO reports(kind,period_key,generated_ts,facts_json,body,from_llm,"
        "includes_sim) VALUES (?,?,?,?,?,?,?)",
        ("summary", "sim-day", 10, "{}", "sim", 0, 1),
    )

    assert db.has_source("board")
    assert db.has_source("sim")
    db.delete_simulated()

    for table in (
        "readings",
        "relay_events",
        "gas_events",
        "vib_events",
        "voice_commands",
        "relay_intents",
        "billing_cycles",
    ):
        sources = [str(row["source"]) for row in db.query(f"SELECT source FROM {table}")]
        assert sources == ["board"], table
    assert [row["day"] for row in db.query("SELECT day FROM daily_rollup")] == [
        "2026-08-17"
    ]
    assert [row["period_key"] for row in db.query("SELECT period_key FROM reports")] == [
        "board-day"
    ]
    assert db.has_source("board")
    assert not db.has_source("sim")


def test_runtime_state_round_trips_json_and_uses_injected_clock(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    """Poller checkpoints survive restarts without relying on wall-clock time."""

    assert db.get_runtime("poller") is None
    db.set_runtime("poller", {"relay_mask": 5, "sensors": ["temp", "lpg"]})
    first_timestamp = int(frozen_clock())
    assert db.get_runtime("poller") == {
        "relay_mask": 5,
        "sensors": ["temp", "lpg"],
    }

    frozen_clock.advance(15)
    db.set_runtime("poller", {"relay_mask": 1})

    row = db.query("SELECT value_json,updated_ts FROM runtime_state WHERE key='poller'")[0]
    assert row["value_json"] == '{"relay_mask":1}'
    assert row["updated_ts"] == first_timestamp + 15
    assert db.get_runtime("poller") == {"relay_mask": 1}


def test_active_billing_cycle_is_explicit_and_returns_the_latest_open_cycle(
    db: Database,
) -> None:
    """Billing queries never fabricate a cycle and ignore already closed periods."""

    assert db.active_billing_cycle() is None
    db.create_billing_cycle(BillingCycle("2026-04-01", "2026-05-30", 4.0))
    older_open_id = db.create_billing_cycle(BillingCycle("2026-06-01", None, 7.5))
    latest_open_id = db.create_billing_cycle(BillingCycle("2026-08-01", None, 12.25))

    assert older_open_id > 0
    assert db.active_billing_cycle() == BillingCycle(
        start_day="2026-08-01",
        end_day=None,
        opening_units=12.25,
        id=latest_open_id,
    )
