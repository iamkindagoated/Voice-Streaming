"""Typed domain objects shared by QNova's deterministic and I/O layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

DataSource = Literal["board", "sim"]
SensorName = Literal["temp", "hum", "lpg", "aqi", "amps1", "amps2", "watts"]
GasSeverity = Literal["warn", "alarm"]
ACDecision = Literal["OPEN_WINDOWS", "AC_JUSTIFIED", "AC_UNNECESSARY", "WAIT_UNTIL"]


@dataclass(frozen=True, slots=True)
class Reading:
    """A single valid sensor value received at a UTC Unix timestamp."""

    ts: int
    sensor: str
    value: float
    source: DataSource = "board"


@dataclass(frozen=True, slots=True)
class RelayEvent:
    """A relay transition, including who or what initiated it."""

    ts: int
    channel: int
    state: bool
    trigger: str
    source: DataSource = "board"


@dataclass(frozen=True, slots=True)
class GasEvent:
    """A hysteretic LPG excursion; an absent end timestamp means it is ongoing."""

    started_ts: int
    ended_ts: int | None
    peak_ppm: float | None
    mean_ppm: float | None
    severity: GasSeverity
    board_latched: bool = False
    acknowledged: bool = False
    source: DataSource = "board"
    id: int | None = None

    @property
    def duration_s(self) -> int | None:
        """Return the duration for a closed event, otherwise ``None``."""

        return None if self.ended_ts is None else max(0, self.ended_ts - self.started_ts)


@dataclass(frozen=True, slots=True)
class VibEvent:
    """A rising-edge trip from one of the two vibration sensors."""

    ts: int
    sensor: int
    source: DataSource = "board"


@dataclass(frozen=True, slots=True)
class TariffSlab:
    """An incremental tariff band ending at ``upto_units``; ``None`` is unbounded."""

    upto_units: float | None
    rate_per_unit: float


@dataclass(frozen=True, slots=True)
class Advice:
    """A deterministic energy-saving action whose impact was computed in Python."""

    id: str
    title: str
    saving_kwh: float
    saving_rupees: float
    confidence: Literal["low", "medium", "high"]
    evidence: str


@dataclass(frozen=True, slots=True)
class ACAdvice:
    """A deterministic cooling or ventilation recommendation."""

    decision: ACDecision
    reason: str
    delta_c: float | None = None
    wait_until_ts: int | None = None


@dataclass(frozen=True, slots=True)
class WeatherPoint:
    """A weather observation or forecast point."""

    ts: int
    temp_c: float
    humidity_pct: float
    wind_mps: float = 0.0


@dataclass(frozen=True, slots=True)
class WeatherSnapshot:
    """Current outdoor weather plus the next available forecast points."""

    current: WeatherPoint
    forecast: tuple[WeatherPoint, ...] = field(default_factory=tuple)
    fetched_ts: int = 0
    from_cache: bool = False


@dataclass(frozen=True, slots=True)
class NarrativeResult:
    """A report body and auditable provenance for LLM/template rendering."""

    body: str
    from_llm: bool
    model: str | None
    latency_s: float
    fallback_reason: str | None = None


@dataclass(frozen=True, slots=True)
class BillingCycle:
    """A local-date billing window and any meter units that predate QNova samples."""

    start_day: str
    end_day: str | None
    opening_units: float = 0.0
    id: int | None = None


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A model-requested deterministic tool invocation."""

    id: str
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True, slots=True)
class ModelTurn:
    """One parsed LLM turn, containing either text, tool calls, or both."""

    text: str | None
    tool_calls: tuple[ToolCall, ...] = field(default_factory=tuple)
