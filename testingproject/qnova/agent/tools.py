"""Strict read-only tool schemas and dispatch into real QNova data queries."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import date, timedelta

from qnova.config import AppConfig
from qnova.db import Database
from qnova.features.common import local_date, local_day_bounds, rounded
from qnova.metrics.energy import measured_energy_kwh, relay_runtime_seconds, virtual_energy_kwh
from qnova.models import DataSource, RelayEvent, WeatherPoint
from qnova.weather import WeatherClient, WeatherError

MAX_HISTORY_DAYS = 366
MAX_EVENT_ROWS = 500
SENSORS = frozenset({"temp", "hum", "lpg", "aqi", "amps1", "amps2", "watts"})


def _schema(name: str, description: str, properties: dict[str, object], required: list[str]) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS: tuple[dict[str, object], ...] = (
    _schema("get_energy", "Get measured and virtual energy for an inclusive local-day range.", {
        "start_day": {"type": "string", "format": "date"},
        "end_day": {"type": "string", "format": "date"},
        "group_by": {"type": "string", "enum": ["day", "device"], "default": "day"},
    }, ["start_day", "end_day"]),
    _schema("get_sensor_history", "Get daily aggregates from reported sensor samples.", {
        "sensor": {"type": "string", "enum": sorted(SENSORS)},
        "days": {"type": "integer", "minimum": 1, "maximum": MAX_HISTORY_DAYS},
        "aggregate": {"type": "string", "enum": ["mean", "max", "min", "median"]},
    }, ["sensor", "days", "aggregate"]),
    _schema("get_relay_events", "Get confirmed relay state transitions.", {
        "channel": {"type": ["integer", "null"], "minimum": 0, "maximum": 3},
        "days": {"type": "integer", "minimum": 1, "maximum": MAX_HISTORY_DAYS, "default": 7},
    }, []),
    _schema("get_gas_events", "Get deterministic historical LPG excursions.", {
        "days": {"type": "integer", "minimum": 1, "maximum": MAX_HISTORY_DAYS, "default": 30},
    }, []),
    _schema("get_weather", "Get cached or live reported outdoor weather.", {
        "when": {"type": "string", "enum": ["now", "forecast"], "default": "now"},
    }, []),
    _schema("get_daily_rollup", "Get one previously computed local-day rollup.", {
        "day": {"type": "string", "format": "date"},
    }, ["day"]),
)


class ToolValidationError(ValueError):
    """Raised when a model requests an unknown, mutating, or out-of-range query."""


class ToolDispatcher:
    """Validate and execute bounded read-only tools against the configured database."""

    def __init__(
        self,
        database: Database,
        config: AppConfig,
        *,
        clock: Callable[[], float] = time.time,
        weather_client: WeatherClient | None = None,
    ) -> None:
        self.database, self.config, self.clock = database, config, clock
        self.weather_client = weather_client or WeatherClient(config, database, clock=clock)

    def dispatch(self, name: str, arguments: Mapping[str, object]) -> dict[str, object]:
        """Dispatch one allowlisted tool and always return structured JSON-compatible data."""

        handlers: dict[str, Callable[[Mapping[str, object]], dict[str, object]]] = {
            "get_energy": self._get_energy,
            "get_sensor_history": self._get_sensor_history,
            "get_relay_events": self._get_relay_events,
            "get_gas_events": self._get_gas_events,
            "get_weather": self._get_weather,
            "get_daily_rollup": self._get_daily_rollup,
        }
        if name not in handlers:
            raise ToolValidationError(f"unknown tool: {name}")
        return handlers[name](arguments)

    def _select_source(
        self,
        table: str,
        predicate: str,
        parameters: Sequence[object],
    ) -> DataSource | None:
        """Prefer board rows for one bounded query scope, otherwise use simulation."""

        for source in ("board", "sim"):
            rows = self.database.query(
                f"SELECT 1 FROM {table} WHERE source=? AND ({predicate}) LIMIT 1",
                (source, *parameters),
            )
            if rows:
                return source
        return None

    def _energy_source(self, start_ts: int, end_ts: int) -> DataSource | None:
        for source in ("board", "sim"):
            currents = self.database.query(
                "SELECT 1 FROM readings WHERE source=? AND sensor IN ('amps1','amps2') "
                "AND ts>=? AND ts<? LIMIT 1",
                (source, start_ts, end_ts),
            )
            relay_context = self.database.query(
                "SELECT 1 FROM relay_events WHERE source=? AND ts<? LIMIT 1",
                (source, end_ts),
            )
            if currents or relay_context:
                return source
        return None

    def _get_energy(self, arguments: Mapping[str, object]) -> dict[str, object]:
        start = _day(arguments, "start_day")
        end = _day(arguments, "end_day")
        if end < start or (end - start).days >= MAX_HISTORY_DAYS:
            raise ToolValidationError("energy range must be ordered and at most 366 days")
        today = local_date(int(self.clock()), self.config.timezone)
        if end > today:
            raise ToolValidationError("energy range cannot include future days")
        group_by = str(arguments.get("group_by", "day"))
        if group_by not in {"day", "device"}:
            raise ToolValidationError("group_by must be day or device")
        start_ts = local_day_bounds(start, self.config.timezone)[0]
        end_ts = min(
            local_day_bounds(end + timedelta(days=1), self.config.timezone)[0],
            int(self.clock()) + 1,
        )
        source = self._energy_source(start_ts, end_ts)
        if group_by == "device":
            return self._energy_by_device(start, end, start_ts, end_ts, source)
        values = []
        day = start
        while day <= end:
            left, right = local_day_bounds(day, self.config.timezone)
            values.append(self._energy_day(day, left, min(right, end_ts), source))
            day += timedelta(days=1)
        result: dict[str, object] = {
            "group_by": "day", "start_day": start.isoformat(),
            "end_day": end.isoformat(), "values": values,
            "data_source": source, "includes_simulated": source == "sim",
        }
        result.update(_energy_day_summary(values))
        return result

    def _energy_day(
        self, day: date, start_ts: int, end_ts: int, source: DataSource | None
    ) -> dict[str, object]:
        currents = [] if source is None else [
            *self.database.get_readings("amps1", start_ts, end_ts, source=source),
            *self.database.get_readings("amps2", start_ts, end_ts, source=source),
        ]
        measured = measured_energy_kwh(currents, self.config.energy.nominal_volts, self.config.energy.max_gap_s)
        runtime = self._runtime(start_ts, end_ts, source)
        virtual = virtual_energy_kwh(runtime, self.config.energy.device_watts)
        relay_available = source is not None and self._has_relay_context(source, end_ts)
        return {"day": day.isoformat(), "measured_kwh": rounded(measured.kwh, 4) if measured.coverage_s > 0 else None, "virtual_kwh": rounded(sum(virtual.values()), 4) if relay_available else None, "data_source": source, "includes_simulated": source == "sim"}

    def _energy_by_device(
        self, start: date, end: date, start_ts: int, end_ts: int,
        source: DataSource | None,
    ) -> dict[str, object]:
        runtime = self._runtime(start_ts, end_ts, source)
        energy = virtual_energy_kwh(runtime, self.config.energy.device_watts)
        available = source is not None and self._has_relay_context(source, end_ts)
        values = [{"channel": channel, "device": self.config.energy.device_names[channel], "runtime_s": rounded(runtime[channel], 1) if available else None, "virtual_kwh": rounded(energy.get(channel, 0.0), 4) if available else None} for channel in range(4)]
        return {"group_by": "device", "start_day": start.isoformat(), "end_day": end.isoformat(), "values": values, "data_source": source, "includes_simulated": source == "sim"}

    def _runtime(
        self, start_ts: int, end_ts: int, source: DataSource | None
    ) -> dict[int, float]:
        if source is None:
            return {channel: 0.0 for channel in range(4)}
        initial: dict[int, bool] = {}
        for channel in range(4):
            rows = self.database.query("SELECT state FROM relay_events WHERE source=? AND channel=? AND ts<? ORDER BY ts DESC,id DESC LIMIT 1", (source, channel, start_ts))
            initial[channel] = bool(rows[0]["state"]) if rows else False
        rows = self.database.query("SELECT ts,channel,state,trigger,source FROM relay_events WHERE source=? AND ts>=? AND ts<? ORDER BY ts,id", (source, start_ts, end_ts))
        events = [RelayEvent(int(row["ts"]), int(row["channel"]), bool(row["state"]), str(row["trigger"]), source) for row in rows]
        return relay_runtime_seconds(events, start_ts, end_ts, initial_states=initial)

    def _has_relay_context(self, source: DataSource, end_ts: int) -> bool:
        return bool(self.database.query(
            "SELECT 1 FROM relay_events WHERE source=? AND ts<? LIMIT 1",
            (source, end_ts),
        ))

    def _get_sensor_history(self, arguments: Mapping[str, object]) -> dict[str, object]:
        sensor = str(arguments.get("sensor", ""))
        if sensor not in SENSORS:
            raise ToolValidationError("unsupported sensor")
        days = _integer(arguments, "days", minimum=1, maximum=MAX_HISTORY_DAYS)
        aggregate = str(arguments.get("aggregate", ""))
        if aggregate not in {"mean", "max", "min", "median"}:
            raise ToolValidationError("unsupported aggregate")
        end_ts, start_ts = int(self.clock()) + 1, int(self.clock()) - days * 86_400
        source = self._select_source(
            "readings", "sensor=? AND ts>=? AND ts<?", (sensor, start_ts, end_ts)
        )
        readings = [
            item
            for item in (
                [] if source is None
                else self.database.get_readings(sensor, start_ts, end_ts, source=source)
            )
            if item.value != -1.0 and math.isfinite(item.value)
        ]
        grouped: dict[date, list[float]] = {}
        for reading in readings:
            grouped.setdefault(local_date(reading.ts, self.config.timezone), []).append(reading.value)
        values = [{"day": day.isoformat(), "value": rounded(_aggregate(items, aggregate), 3), "samples": len(items)} for day, items in sorted(grouped.items())]
        return {"sensor": sensor, "days": days, "aggregate": aggregate, "values": values, "data_source": source, "includes_simulated": source == "sim"}

    def _get_relay_events(self, arguments: Mapping[str, object]) -> dict[str, object]:
        days = _integer(arguments, "days", default=7, minimum=1, maximum=MAX_HISTORY_DAYS)
        channel_raw = arguments.get("channel")
        channel = None if channel_raw is None else _integer(arguments, "channel", minimum=0, maximum=3)
        start = int(self.clock()) - days * 86_400
        predicate, predicate_params = "ts>=?", [start]
        if channel is not None:
            predicate, predicate_params = f"{predicate} AND channel=?", [*predicate_params, channel]
        source = self._select_source("relay_events", predicate, predicate_params)
        rows = [] if source is None else self.database.query(
            f"SELECT * FROM relay_events WHERE source=? AND {predicate} "
            f"ORDER BY ts DESC,id DESC LIMIT {MAX_EVENT_ROWS + 1}",
            (source, *predicate_params),
        )
        values = [{"ts": int(row["ts"]), "channel": int(row["channel"]), "state": bool(row["state"]), "trigger": str(row["trigger"]), "source": str(row["source"])} for row in rows[:MAX_EVENT_ROWS]]
        return {"days": days, "channel": channel, "events": values, "truncated": len(rows) > MAX_EVENT_ROWS, "data_source": source, "includes_simulated": source == "sim"}

    def _get_gas_events(self, arguments: Mapping[str, object]) -> dict[str, object]:
        days = _integer(arguments, "days", default=30, minimum=1, maximum=MAX_HISTORY_DAYS)
        start_ts, end_ts = int(self.clock()) - days * 86_400, int(self.clock()) + 1
        predicate = "started_ts<? AND (ended_ts IS NULL OR ended_ts>=?)"
        source = self._select_source("gas_events", predicate, (end_ts, start_ts))
        rows = [] if source is None else self.database.query(
            "SELECT * FROM gas_events WHERE source=? AND started_ts<? "
            "AND (ended_ts IS NULL OR ended_ts>=?) ORDER BY started_ts "
            f"LIMIT {MAX_EVENT_ROWS + 1}",
            (source, end_ts, start_ts),
        )
        values = [{"started_ts": int(row["started_ts"]), "ended_ts": None if row["ended_ts"] is None else int(row["ended_ts"]), "peak_ppm": rounded(None if row["peak_ppm"] is None else float(row["peak_ppm"]), 2), "mean_ppm": rounded(None if row["mean_ppm"] is None else float(row["mean_ppm"]), 2), "severity": str(row["severity"]), "board_latched": bool(row["board_latched"]) and source == "board", "simulated_latch_scenario": bool(row["board_latched"]) and source == "sim", "source": source} for row in rows[:MAX_EVENT_ROWS]]
        return {"days": days, "events": values, "truncated": len(rows) > MAX_EVENT_ROWS, "data_source": source, "includes_simulated": source == "sim"}

    def _get_weather(self, arguments: Mapping[str, object]) -> dict[str, object]:
        when = str(arguments.get("when", "now"))
        if when not in {"now", "forecast"}:
            raise ToolValidationError("when must be now or forecast")
        try:
            weather = self.weather_client.get_weather()
        except WeatherError as exc:
            return {"available": False, "reason": type(exc).__name__, "data_source": None, "includes_simulated": False}
        points: Sequence[WeatherPoint] = (weather.current,) if when == "now" else weather.forecast
        now = int(self.clock())
        age_s = max(0, now - weather.fetched_ts, now - weather.current.ts)
        simulated = getattr(self.weather_client, "source", None) == "sim"
        data_source = "sim" if simulated else ("cache" if weather.from_cache else "live")
        return {"available": True, "when": when, "values": [{"ts": point.ts, "temp_c": point.temp_c, "humidity_pct": point.humidity_pct, "wind_mps": point.wind_mps} for point in points], "from_cache": weather.from_cache, "age_s": age_s, "stale": age_s > self.config.weather.cache_s, "data_source": data_source, "includes_simulated": simulated}

    def _get_daily_rollup(self, arguments: Mapping[str, object]) -> dict[str, object]:
        day = _day(arguments, "day")
        rows = self.database.query("SELECT * FROM daily_rollup WHERE day=?", (day.isoformat(),))
        simulated = bool(rows and rows[0]["includes_sim"])
        source = None if not rows else ("sim" if simulated else "board")
        rollup = None if not rows else dict(rows[0])
        return {"day": day.isoformat(), "available": bool(rows), "rollup": rollup, "data_source": source, "includes_simulated": simulated}


def _day(arguments: Mapping[str, object], key: str) -> date:
    value = arguments.get(key)
    if not isinstance(value, str):
        raise ToolValidationError(f"{key} must be an ISO date")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ToolValidationError(f"{key} must be an ISO date") from exc


def _integer(arguments: Mapping[str, object], key: str, *, default: int | None = None, minimum: int, maximum: int) -> int:
    value = arguments.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ToolValidationError(f"{key} must be between {minimum} and {maximum}")
    return value


def _aggregate(values: Sequence[float], aggregate: str) -> float:
    if aggregate == "mean":
        return statistics.fmean(values)
    if aggregate == "max":
        return max(values)
    if aggregate == "min":
        return min(values)
    return statistics.median(values)


def _energy_day_summary(values: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Precompute concise totals so neither the LLM nor template performs arithmetic."""

    measured = [
        (str(item["day"]), float(value))
        for item in values
        if isinstance((value := item.get("measured_kwh")), (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ]
    virtual = [
        float(value)
        for item in values
        if isinstance((value := item.get("virtual_kwh")), (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ]
    highest = max(measured, key=lambda item: item[1]) if measured else None
    return {
        "reported_days": len(measured),
        "measured_total_kwh": rounded(sum(value for _day, value in measured), 4)
        if measured else None,
        "measured_daily_mean_kwh": rounded(
            statistics.fmean(value for _day, value in measured), 4
        ) if measured else None,
        "highest_measured_day": None if highest is None else highest[0],
        "highest_measured_kwh": None if highest is None else rounded(highest[1], 4),
        "virtual_total_kwh": rounded(sum(virtual), 4) if virtual else None,
    }
