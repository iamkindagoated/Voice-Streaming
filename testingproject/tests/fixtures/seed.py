"""Reusable deterministic simulation fixture helpers."""

from __future__ import annotations

from qnova.config import AppConfig
from qnova.simulate import DEFAULT_SIMULATION_SEED, SimulationHistory, generate_simulation_history

FROZEN_NOW = 1_776_532_800  # 2026-04-18T00:00:00Z; exact value matters, not wall time.


def deterministic_history(days: int = 30) -> SimulationHistory:
    """Return the same realistic simulated history on every test run."""

    config = AppConfig()
    return generate_simulation_history(
        days=days,
        end_ts=FROZEN_NOW,
        timezone_name=config.timezone,
        sensors=config.sensors,
        energy=config.energy,
        seed=DEFAULT_SIMULATION_SEED,
    )
