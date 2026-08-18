"""Shared deterministic fixtures for the QNova test suite."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from qnova.config import DatabaseConfig
from qnova.db import Database


@dataclass
class FrozenClock:
    """A mutable callable clock so time-dependent behavior stays deterministic."""

    now: float = 1_777_000_000.0

    def __call__(self) -> float:
        """Return the current frozen Unix timestamp."""

        return self.now

    def advance(self, seconds: float) -> None:
        """Move the frozen clock forward by an explicit number of seconds."""

        self.now += seconds


@pytest.fixture
def frozen_clock() -> FrozenClock:
    """Provide a controllable clock shared by database and metric tests."""

    return FrozenClock()


@pytest.fixture
def db(frozen_clock: FrozenClock) -> Iterator[Database]:
    """Provide a migrated shared in-memory database and close its anchor afterward."""

    database = Database(
        DatabaseConfig(path=Path(":memory:"), busy_timeout_ms=100, write_retries=0),
        clock=frozen_clock,
    )
    try:
        yield database
    finally:
        database.close()
