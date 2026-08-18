"""SQLite migrations, retrying transactions, and narrow QNova data access helpers."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

from qnova.config import DatabaseConfig
from qnova.models import BillingCycle, GasEvent, Reading, RelayEvent, VibEvent

LOGGER = logging.getLogger(__name__)
T = TypeVar("T")


def _migration_1(connection: sqlite3.Connection) -> None:
    """Create the supplied core schema, permitting unknown ppm on a hardware-only latch."""

    connection.executescript(
        """
        CREATE TABLE readings (
            id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, sensor TEXT NOT NULL,
            value REAL NOT NULL, source TEXT NOT NULL DEFAULT 'board'
        );
        CREATE INDEX idx_readings_sensor_ts ON readings(sensor, ts);
        CREATE TABLE relay_events (
            id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, channel INTEGER NOT NULL,
            state INTEGER NOT NULL, trigger TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'board'
        );
        CREATE INDEX idx_relay_ts ON relay_events(ts);
        CREATE TABLE gas_events (
            id INTEGER PRIMARY KEY, started_ts INTEGER NOT NULL, ended_ts INTEGER,
            peak_ppm REAL, mean_ppm REAL, severity TEXT NOT NULL,
            board_latched INTEGER NOT NULL DEFAULT 0,
            acknowledged INTEGER NOT NULL DEFAULT 0,
            source TEXT NOT NULL DEFAULT 'board'
        );
        CREATE TABLE vib_events (
            id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, sensor INTEGER NOT NULL,
            source TEXT NOT NULL DEFAULT 'board'
        );
        CREATE TABLE daily_rollup (
            day TEXT PRIMARY KEY, kwh REAL, peak_watts REAL, temp_min REAL,
            temp_max REAL, temp_mean REAL, hum_mean REAL, lpg_baseline REAL,
            aqi_mean REAL, gas_events INTEGER, vib_events INTEGER,
            device_seconds TEXT
        );
        CREATE TABLE reports (
            id INTEGER PRIMARY KEY, kind TEXT NOT NULL, period_key TEXT NOT NULL,
            generated_ts INTEGER NOT NULL, facts_json TEXT NOT NULL, body TEXT NOT NULL,
            from_llm INTEGER NOT NULL, model TEXT, UNIQUE(kind, period_key)
        );
        CREATE TABLE billing_cycles (
            id INTEGER PRIMARY KEY, start_day TEXT NOT NULL, end_day TEXT,
            opening_units REAL NOT NULL DEFAULT 0
        );
        """
    )


def _migration_2(connection: sqlite3.Connection) -> None:
    """Add provenance, persistent runtime state, weather caching, and voice intents."""

    connection.executescript(
        """
        CREATE INDEX idx_readings_source_sensor_ts ON readings(source, sensor, ts);
        CREATE INDEX idx_relay_source_channel_ts ON relay_events(source, channel, ts);
        CREATE UNIQUE INDEX idx_gas_source_start ON gas_events(source, started_ts);
        CREATE INDEX idx_vib_source_ts ON vib_events(source, ts);
        CREATE TABLE weather_cache (
            cache_key TEXT PRIMARY KEY, fetched_ts INTEGER NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE voice_commands (
            id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, phrase TEXT NOT NULL,
            matched INTEGER NOT NULL, channel INTEGER, state INTEGER,
            source TEXT NOT NULL DEFAULT 'board'
        );
        CREATE TABLE runtime_state (
            key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_ts INTEGER NOT NULL
        );
        CREATE TABLE relay_intents (
            id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, channel INTEGER NOT NULL,
            state INTEGER NOT NULL, trigger TEXT NOT NULL, observed INTEGER NOT NULL DEFAULT 0,
            source TEXT NOT NULL DEFAULT 'board'
        );
        ALTER TABLE daily_rollup ADD COLUMN virtual_kwh REAL;
        ALTER TABLE daily_rollup ADD COLUMN includes_sim INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE daily_rollup ADD COLUMN coverage_s REAL;
        ALTER TABLE daily_rollup ADD COLUMN voice_commands INTEGER;
        ALTER TABLE reports ADD COLUMN fallback_reason TEXT;
        ALTER TABLE reports ADD COLUMN latency_s REAL NOT NULL DEFAULT 0;
        ALTER TABLE reports ADD COLUMN facts_hash TEXT;
        ALTER TABLE reports ADD COLUMN includes_sim INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE billing_cycles ADD COLUMN source TEXT NOT NULL DEFAULT 'board';
        """
    )


MIGRATIONS: tuple[Callable[[sqlite3.Connection], None], ...] = (
    _migration_1,
    _migration_2,
)

_GAS_UPSERT_SQL = """
    INSERT INTO gas_events(started_ts,ended_ts,peak_ppm,mean_ppm,severity,
        board_latched,acknowledged,source) VALUES (?,?,?,?,?,?,?,?)
    ON CONFLICT(source,started_ts) DO UPDATE SET
        ended_ts=excluded.ended_ts,
        peak_ppm=COALESCE(excluded.peak_ppm,gas_events.peak_ppm),
        mean_ppm=COALESCE(excluded.mean_ppm,gas_events.mean_ppm),
        severity=excluded.severity,
        board_latched=MAX(gas_events.board_latched,excluded.board_latched),
        acknowledged=MAX(gas_events.acknowledged,excluded.acknowledged)
"""


def _gas_parameters(event: GasEvent) -> tuple[object, ...]:
    return (
        event.started_ts,
        event.ended_ts,
        event.peak_ppm,
        event.mean_ppm,
        event.severity,
        int(event.board_latched),
        int(event.acknowledged),
        event.source,
    )


class Database:
    """Own SQLite connection policy and provide source-aware transactional helpers."""

    def __init__(self, config: DatabaseConfig, *, clock: Callable[[], float] = time.time) -> None:
        self.config = config
        self.clock = clock
        self._anchor: sqlite3.Connection | None = None
        raw_path = str(config.path)
        if raw_path == ":memory:":
            self._target = f"file:qnova-{uuid.uuid4().hex}?mode=memory&cache=shared"
            self._uri = True
            self._anchor = self._open()
        else:
            config.path.parent.mkdir(parents=True, exist_ok=True)
            self._target, self._uri = raw_path, False
        self.migrate()

    def _open(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._target,
            timeout=self.config.busy_timeout_ms / 1_000,
            uri=self._uri,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout={self.config.busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured connection and always close it after the operation."""

        connection = self._open()
        try:
            yield connection
        finally:
            connection.close()

    def close(self) -> None:
        """Release the anchor that keeps a shared in-memory database alive."""

        if self._anchor is not None:
            self._anchor.close()
            self._anchor = None

    def migrate(self) -> None:
        """Apply each ordered schema migration once in its own transaction."""

        with self.connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS schema_version "
                "(version INTEGER PRIMARY KEY, applied_ts INTEGER NOT NULL)"
            )
            applied = {int(row[0]) for row in connection.execute("SELECT version FROM schema_version")}
            for version, migration in enumerate(MIGRATIONS, start=1):
                if version in applied:
                    continue
                with connection:
                    migration(connection)
                    connection.execute(
                        "INSERT INTO schema_version(version, applied_ts) VALUES (?, ?)",
                        (version, int(self.clock())),
                    )

    def _write(self, operation: Callable[[sqlite3.Connection], T]) -> T:
        for attempt in range(self.config.write_retries + 1):
            try:
                with self.connect() as connection, connection:
                    return operation(connection)
            except sqlite3.OperationalError as exc:
                locked = "locked" in str(exc).lower() or "busy" in str(exc).lower()
                if not locked or attempt >= self.config.write_retries:
                    raise
                delay = 0.05 * (2**attempt)
                LOGGER.warning("SQLite busy; retrying write in %.2fs", delay)
                time.sleep(delay)
        raise RuntimeError("unreachable SQLite retry state")

    def query(self, sql: str, parameters: Sequence[object] = ()) -> list[sqlite3.Row]:
        """Run a read-only query, retrying transient WAL/shared-cache contention."""

        for attempt in range(self.config.write_retries + 1):
            try:
                with self.connect() as connection:
                    return list(connection.execute(sql, parameters))
            except sqlite3.OperationalError as exc:
                locked = "locked" in str(exc).lower() or "busy" in str(exc).lower()
                if not locked or attempt >= self.config.write_retries:
                    raise
                delay = 0.05 * (2**attempt)
                LOGGER.warning("SQLite busy; retrying read in %.2fs", delay)
                time.sleep(delay)
        raise RuntimeError("unreachable SQLite retry state")

    def execute(self, sql: str, parameters: Sequence[object] = ()) -> int:
        """Run one retrying write and return its inserted row id."""

        def operation(connection: sqlite3.Connection) -> int:
            cursor = connection.execute(sql, parameters)
            return int(cursor.lastrowid or 0)

        return self._write(operation)

    def insert_readings(self, readings: Sequence[Reading]) -> None:
        """Store valid readings atomically; callers must already have removed sentinels."""

        if not readings:
            return

        def operation(connection: sqlite3.Connection) -> None:
            connection.executemany(
                "INSERT INTO readings(ts, sensor, value, source) VALUES (?, ?, ?, ?)",
                [(item.ts, item.sensor, item.value, item.source) for item in readings],
            )

        self._write(operation)

    def get_readings(
        self,
        sensor: str,
        start_ts: int,
        end_ts: int,
        *,
        source: str | None = None,
    ) -> list[Reading]:
        """Return chronologically ordered readings in the half-open UTC interval."""

        sql = "SELECT ts, sensor, value, source FROM readings WHERE sensor=? AND ts>=? AND ts<?"
        params: list[object] = [sensor, start_ts, end_ts]
        if source is not None:
            sql, params = f"{sql} AND source=?", [*params, source]
        rows = self.query(f"{sql} ORDER BY ts", params)
        return [Reading(int(r["ts"]), str(r["sensor"]), float(r["value"]), r["source"]) for r in rows]

    def latest_reading(self, sensor: str, *, source: str | None = None) -> Reading | None:
        """Return the newest reported value, preserving zero as a real measurement."""

        sql, params = "SELECT ts,sensor,value,source FROM readings WHERE sensor=?", [sensor]
        if source is not None:
            sql, params = f"{sql} AND source=?", [*params, source]
        rows = self.query(f"{sql} ORDER BY ts DESC LIMIT 1", params)
        if not rows:
            return None
        row = rows[0]
        return Reading(int(row["ts"]), str(row["sensor"]), float(row["value"]), row["source"])

    def latest_reported_reading(
        self, sensor: str, *, source: str | None = None
    ) -> Reading | None:
        """Return the newest finite non-sentinel reading, or ``None`` if absent."""

        sql = (
            "SELECT ts,sensor,value,source FROM readings WHERE sensor=? "
            "AND value!=-1 AND value BETWEEN -1.7976931348623157e308 "
            "AND 1.7976931348623157e308"
        )
        params: list[object] = [sensor]
        if source is not None:
            sql, params = f"{sql} AND source=?", [*params, source]
        rows = self.query(f"{sql} ORDER BY ts DESC,id DESC LIMIT 1", params)
        if not rows:
            return None
        row = rows[0]
        return Reading(int(row["ts"]), str(row["sensor"]), float(row["value"]), row["source"])

    def insert_relay_event(self, event: RelayEvent) -> int:
        """Record one observed relay transition."""

        return self.execute(
            "INSERT INTO relay_events(ts,channel,state,trigger,source) VALUES (?,?,?,?,?)",
            (event.ts, event.channel, int(event.state), event.trigger, event.source),
        )

    def insert_vib_event(self, event: VibEvent) -> int:
        """Record one vibration rising edge."""

        return self.execute(
            "INSERT INTO vib_events(ts,sensor,source) VALUES (?,?,?)",
            (event.ts, event.sensor, event.source),
        )

    def upsert_gas_event(self, event: GasEvent) -> int:
        """Create or reconcile a derived event by stable source/start identity."""

        return self.reconcile_gas_event(event, ())

    def reconcile_gas_event(
        self, event: GasEvent, redundant_ids: Sequence[int]
    ) -> int:
        """Upsert one canonical excursion and atomically remove overlapping duplicates."""

        def operation(connection: sqlite3.Connection) -> int:
            connection.execute(_GAS_UPSERT_SQL, _gas_parameters(event))
            row = connection.execute(
                "SELECT id FROM gas_events WHERE source=? AND started_ts=?",
                (event.source, event.started_ts),
            ).fetchone()
            if row is None:
                raise sqlite3.IntegrityError("canonical gas event was not persisted")
            event_id = int(row[0])
            connection.executemany(
                "DELETE FROM gas_events WHERE id=? AND id!=?",
                [(item, event_id) for item in redundant_ids],
            )
            return event_id

        return self._write(operation)

    def get_gas_events(self, start_ts: int, end_ts: int) -> list[GasEvent]:
        """Return gas events overlapping a UTC interval."""

        rows = self.query(
            "SELECT * FROM gas_events WHERE started_ts<? AND (ended_ts IS NULL OR ended_ts>=?) "
            "ORDER BY started_ts",
            (end_ts, start_ts),
        )
        return [
            GasEvent(
                started_ts=int(r["started_ts"]),
                ended_ts=None if r["ended_ts"] is None else int(r["ended_ts"]),
                peak_ppm=None if r["peak_ppm"] is None else float(r["peak_ppm"]),
                mean_ppm=None if r["mean_ppm"] is None else float(r["mean_ppm"]),
                severity=r["severity"],
                board_latched=bool(r["board_latched"]),
                acknowledged=bool(r["acknowledged"]),
                source=r["source"],
                id=int(r["id"]),
            )
            for r in rows
        ]

    def set_runtime(self, key: str, value: object) -> None:
        """Persist poller state so restarts do not manufacture transitions."""

        self.execute(
            "INSERT INTO runtime_state(key,value_json,updated_ts) VALUES (?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,updated_ts=excluded.updated_ts",
            (key, json.dumps(value, separators=(",", ":")), int(self.clock())),
        )

    def get_runtime(self, key: str) -> object | None:
        """Load a persisted poller state value."""

        rows = self.query("SELECT value_json FROM runtime_state WHERE key=?", (key,))
        return None if not rows else json.loads(str(rows[0]["value_json"]))

    def row_counts(self) -> dict[str, int]:
        """Return diagnostics counts for all durable application tables."""

        tables = (
            "readings", "relay_events", "gas_events", "vib_events", "daily_rollup",
            "reports", "billing_cycles", "weather_cache", "voice_commands", "relay_intents",
        )
        return {table: int(self.query(f"SELECT COUNT(*) AS n FROM {table}")[0]["n"]) for table in tables}

    def has_source(self, source: str) -> bool:
        """Return whether any primary historical table contains this provenance."""

        for table in ("readings", "relay_events", "gas_events", "vib_events", "voice_commands"):
            if self.query(f"SELECT 1 FROM {table} WHERE source=? LIMIT 1", (source,)):
                return True
        return False

    def delete_simulated(self) -> None:
        """Delete only simulated history; real board data is never touched."""

        def operation(connection: sqlite3.Connection) -> None:
            for table in ("readings", "relay_events", "gas_events", "vib_events", "voice_commands", "relay_intents", "billing_cycles"):
                connection.execute(f"DELETE FROM {table} WHERE source='sim'")
            connection.execute("DELETE FROM daily_rollup WHERE includes_sim=1")
            connection.execute("DELETE FROM reports WHERE includes_sim=1")

        self._write(operation)

    def active_billing_cycle(self) -> BillingCycle | None:
        """Return the configured open billing cycle without inventing one."""

        rows = self.query(
            "SELECT * FROM billing_cycles WHERE end_day IS NULL "
            "ORDER BY (source='board') DESC,start_day DESC,id DESC LIMIT 1"
        )
        if not rows:
            return None
        row = rows[0]
        return BillingCycle(str(row["start_day"]), None, float(row["opening_units"]), int(row["id"]))

    def create_billing_cycle(self, cycle: BillingCycle, *, source: str = "board") -> int:
        """Create an explicitly configured billing cycle."""

        return self.execute(
            "INSERT INTO billing_cycles(start_day,end_day,opening_units,source) VALUES (?,?,?,?)",
            (cycle.start_day, cycle.end_day, cycle.opening_units, source),
        )

    def schema_version(self) -> int:
        """Return the newest applied migration number."""

        return int(self.query("SELECT COALESCE(MAX(version),0) AS version FROM schema_version")[0]["version"])


def database_from_path(path: Path, *, clock: Callable[[], float] = time.time) -> Database:
    """Construct a database using default contention settings and a custom path."""

    return Database(DatabaseConfig(path=path), clock=clock)
