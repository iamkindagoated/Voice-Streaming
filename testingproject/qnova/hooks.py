"""Non-blocking integration hooks for the existing voice application."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from qnova.config import load_config
from qnova.db import Database

LOGGER = logging.getLogger(__name__)
DEFAULT_QUEUE_SIZE = 256


class _HookDatabase(Protocol):
    def execute(self, sql: str, parameters: Sequence[object] = ()) -> int: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _RelayIntent:
    ts: int
    channel: int
    state: bool
    trigger: str


@dataclass(frozen=True, slots=True)
class _VoiceCommand:
    ts: int
    phrase: str
    matched: bool
    channel: int | None
    state: bool | None


@dataclass(frozen=True, slots=True)
class _Stop:
    pass


_HookItem = _RelayIntent | _VoiceCommand | _Stop


class HookDispatcher:
    """Move tiny hook records onto a bounded queue for one daemon DB writer."""

    def __init__(
        self,
        database_factory: Callable[[], _HookDatabase],
        *,
        clock: Callable[[], float] = time.time,
        queue_size: int = DEFAULT_QUEUE_SIZE,
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be positive")
        self._database_factory = database_factory
        self._clock = clock
        self._queue: queue.Queue[_HookItem] = queue.Queue(maxsize=queue_size)
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        """Return whether the background writer is alive."""

        return self._thread is not None and self._thread.is_alive()

    def enqueue_relay_change(self, channel: int, state: bool, trigger: str) -> bool:
        """Queue a local relay intent without claiming a physical transition.

        The poller records the eventual relay event only after observing the
        hardware bitmask and correlates it with this intent.
        """

        try:
            if channel not in range(4) or not isinstance(state, bool) or not trigger.strip():
                LOGGER.warning("Ignoring invalid relay hook payload")
                return False
            item = _RelayIntent(int(self._clock()), channel, state, trigger.strip())
            return self._enqueue(item)
        except Exception:
            LOGGER.exception("Relay hook failed before enqueue")
            return False

    def enqueue_voice_command(
        self,
        phrase: str,
        matched: bool,
        channel: int | None,
        state: bool | None,
    ) -> bool:
        """Queue one voice-command observation for daily activity accounting."""

        try:
            if not isinstance(matched, bool) or not self._valid_optional_action(channel, state):
                LOGGER.warning("Ignoring invalid voice hook payload")
                return False
            item = _VoiceCommand(int(self._clock()), str(phrase), matched, channel, state)
            return self._enqueue(item)
        except Exception:
            LOGGER.exception("Voice hook failed before enqueue")
            return False

    def close(self, timeout_s: float = 1.0) -> None:
        """Stop the writer for orderly shutdown or tests; logging hooks need not call this."""

        thread = self._thread
        if thread is None:
            return
        try:
            self._queue.put_nowait(_Stop())
        except queue.Full:
            LOGGER.warning("Hook queue full during shutdown; daemon will exit with the process")
            return
        thread.join(timeout=max(0.0, timeout_s))

    @staticmethod
    def _valid_optional_action(channel: int | None, state: bool | None) -> bool:
        channel_ok = channel is None or (isinstance(channel, int) and channel in range(4))
        state_ok = state is None or isinstance(state, bool)
        return channel_ok and state_ok

    def _enqueue(self, item: _HookItem) -> bool:
        self._ensure_started()
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            LOGGER.warning("Hook queue full; dropping %s", type(item).__name__)
            return False
        return True

    def _ensure_started(self) -> None:
        if self.is_running:
            return
        with self._start_lock:
            # Another caller can start the worker while this one waits for the lock.
            if self.is_running:
                return  # type: ignore[unreachable]
            self._thread = threading.Thread(
                target=self._worker,
                name="qnova-hooks",
                daemon=True,
            )
            self._thread.start()

    def _worker(self) -> None:
        database: _HookDatabase | None = None
        try:
            while True:
                item = self._queue.get()
                try:
                    if isinstance(item, _Stop):
                        return
                    if database is None:
                        database = self._database_factory()
                    self._persist(database, item)
                except Exception:
                    LOGGER.exception("Could not persist %s", type(item).__name__)
                finally:
                    self._queue.task_done()
        finally:
            if database is not None:
                try:
                    database.close()
                except Exception:
                    LOGGER.exception("Could not close hook database")

    @staticmethod
    def _persist(database: _HookDatabase, item: _RelayIntent | _VoiceCommand) -> None:
        if isinstance(item, _RelayIntent):
            database.execute(
                "INSERT INTO relay_intents(ts,channel,state,trigger,observed,source) "
                "VALUES (?,?,?,?,0,'board')",
                (item.ts, item.channel, int(item.state), item.trigger),
            )
            return
        database.execute(
            "INSERT INTO voice_commands(ts,phrase,matched,channel,state,source) "
            "VALUES (?,?,?,?,?,'board')",
            (
                item.ts,
                item.phrase,
                int(item.matched),
                item.channel,
                None if item.state is None else int(item.state),
            ),
        )


def _open_database() -> _HookDatabase:
    return Database(load_config().database)


_DEFAULT_DISPATCHER = HookDispatcher(_open_database)


def log_relay_change(channel: int, state: bool, trigger: str) -> None:
    """Fire-and-forget a local relay intent; this function never raises."""

    try:
        _DEFAULT_DISPATCHER.enqueue_relay_change(channel, state, trigger)
    except Exception:
        LOGGER.exception("Relay hook dispatcher rejected an event")


def log_voice_command(
    phrase: str,
    matched: bool,
    channel: int | None,
    state: bool | None,
) -> None:
    """Fire-and-forget a voice attempt for activity reporting; this never raises."""

    try:
        _DEFAULT_DISPATCHER.enqueue_voice_command(phrase, matched, channel, state)
    except Exception:
        LOGGER.exception("Voice hook dispatcher rejected an event")
