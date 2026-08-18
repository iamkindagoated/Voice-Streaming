"""Focused tests for bounded, failure-contained voice integration hooks."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence

import pytest
from conftest import FrozenClock

import qnova.hooks as hooks
from qnova.db import Database
from qnova.hooks import HookDispatcher


def _wait_for_rows(database: Database, table: str, count: int) -> None:
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        rows = database.query(f"SELECT COUNT(*) AS n FROM {table}")
        if int(rows[0]["n"]) == count:
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {count} rows in {table}")


def test_dispatcher_opens_database_lazily_and_writes_intents(
    db: Database,
    frozen_clock: FrozenClock,
) -> None:
    opened = 0

    def open_database() -> Database:
        nonlocal opened
        opened += 1
        return db

    dispatcher = HookDispatcher(open_database, clock=frozen_clock)
    assert opened == 0

    assert dispatcher.enqueue_relay_change(2, True, "voice")
    assert dispatcher.enqueue_voice_command("turn on the pc light", True, 2, True)
    _wait_for_rows(db, "relay_intents", 1)
    _wait_for_rows(db, "voice_commands", 1)

    intent = db.query("SELECT ts,channel,state,trigger,observed FROM relay_intents")[0]
    assert tuple(intent) == (int(frozen_clock.now), 2, 1, "voice", 0)
    voice = db.query("SELECT phrase,matched,channel,state FROM voice_commands")[0]
    assert tuple(voice) == ("turn on the pc light", 1, 2, 1)
    assert db.query("SELECT id FROM relay_events") == []
    assert opened == 1
    dispatcher.close()


class _FailingDispatcher:
    def enqueue_relay_change(self, channel: int, state: bool, trigger: str) -> bool:
        raise RuntimeError("queue failed")

    def enqueue_voice_command(
        self,
        phrase: str,
        matched: bool,
        channel: int | None,
        state: bool | None,
    ) -> bool:
        raise RuntimeError("queue failed")


def test_public_hooks_never_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hooks, "_DEFAULT_DISPATCHER", _FailingDispatcher())

    hooks.log_relay_change(0, True, "voice")
    hooks.log_voice_command("anything", False, None, None)


class _MemoryDatabase:
    def __init__(self) -> None:
        self.rows: list[tuple[str, Sequence[object]]] = []

    def execute(self, sql: str, parameters: Sequence[object] = ()) -> int:
        self.rows.append((sql, parameters))
        return len(self.rows)

    def close(self) -> None:
        return


def test_bounded_queue_drops_instead_of_blocking(frozen_clock: FrozenClock) -> None:
    factory_entered = threading.Event()
    release_factory = threading.Event()
    database = _MemoryDatabase()

    def slow_factory() -> _MemoryDatabase:
        factory_entered.set()
        release_factory.wait(1.0)
        return database

    dispatcher = HookDispatcher(slow_factory, clock=frozen_clock, queue_size=1)
    assert dispatcher.enqueue_relay_change(0, True, "voice")
    assert factory_entered.wait(0.5)
    assert dispatcher.enqueue_relay_change(1, True, "voice")

    started = time.monotonic()
    assert not dispatcher.enqueue_relay_change(2, True, "voice")
    assert time.monotonic() - started < 0.1

    release_factory.set()
    deadline = time.monotonic() + 1.0
    while len(database.rows) < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(database.rows) == 2
    dispatcher.close()
