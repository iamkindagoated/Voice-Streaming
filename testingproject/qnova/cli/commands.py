"""One implementation function per QNova CLI command."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from qnova.agent.loop import QueryAgent
from qnova.agent.tools import ToolDispatcher
from qnova.bridge import BridgeProtocol, FakeBridge, load_bridge
from qnova.cli.render import (
    SensorDisplay,
    StatusView,
    energy_report,
    gas_report,
    simulation_banner,
    status_panel,
    summary_report,
)
from qnova.config import AppConfig
from qnova.db import Database
from qnova.features.common import local_date, local_day_bounds
from qnova.features.daily_summary import generate_daily_summary
from qnova.features.energy_report import generate_energy_report
from qnova.features.gas_report import generate_gas_report
from qnova.llm.client import LLMClient
from qnova.metrics.energy import measured_energy_kwh, tariff_cost
from qnova.metrics.gas import classify_ppm
from qnova.poller import SensorPoller, SensorReader
from qnova.simulate import SimulationRefusedError, seed_simulation
from qnova.weather import weather_cache_key


@dataclass(frozen=True, slots=True)
class CommandContext:
    """Shared explicit dependencies for CLI commands."""

    config: AppConfig
    database: Database
    console: Console
    clock: Callable[[], float] = time.time


def status_command(context: CommandContext, *, iterations: int | None = None) -> int:
    """Render live status every two seconds until interrupted."""

    count = 0
    try:
        with Live(status_panel(_status_view(context)), console=context.console, refresh_per_second=4) as live:
            while iterations is None or count < iterations:
                if count:
                    live.update(status_panel(_status_view(context)), refresh=True)
                count += 1
                if iterations is None or count < iterations:
                    time.sleep(2.0)
    except KeyboardInterrupt:
        return 0
    return 0


def _status_view(context: CommandContext) -> StatusView:
    now = int(context.clock())
    sensors = tuple(_sensor_display(context.database, sensor, label, unit, now, context.config.sensors.stale_s) for sensor, label, unit in (
        ("temp", "Temperature", "°C"), ("hum", "Humidity", "%"),
        ("lpg", "LPG", "ppm"), ("aqi", "Air quality", "ppm"),
        ("amps1", "Circuit 1 current", "A"), ("amps2", "Circuit 2 current", "A"),
        ("watts", "Power", "W"),
    ))
    relay_mask, relay_sim = _relay_mask(context.database)
    gas_alarm = context.database.get_runtime("poller.gas_alarm") == 1
    latest_lpg = context.database.latest_reported_reading("lpg", source="board")
    gas_state, gas_ppm = "not reporting", None
    if latest_lpg is not None:
        gas_ppm = latest_lpg.value
        gas_state = "stale" if now - latest_lpg.ts > context.config.sensors.stale_s else classify_ppm(gas_ppm, context.config.sensors.warn_ppm, context.config.sensors.alarm_ppm)
    today_kwh, today_cost, energy_source = _today_energy(context, now)
    warmup = _warmup_remaining(context, now)
    connected = context.database.get_runtime("poller.connected")
    includes_sim = (
        relay_sim
        or energy_source == "sim"
        or any(item.source == "sim" for item in sensors)
        or context.database.has_source("sim")
    )
    return StatusView(
        datetime.fromtimestamp(now, ZoneInfo(context.config.timezone)).strftime("%Y-%m-%d %H:%M:%S"),
        connected if isinstance(connected, bool) else None,
        _runtime_text(context.database, "poller.read_mode"),
        warmup,
        sensors,
        relay_mask,
        today_kwh,
        today_cost,
        gas_state,
        gas_ppm,
        gas_alarm,
        context.config.database.path,
        context.database.row_counts(),
        includes_sim,
    )


def _sensor_display(database: Database, sensor: str, label: str, unit: str, now: int, stale_s: float) -> SensorDisplay:
    reading = database.latest_reported_reading(
        sensor, source="board"
    ) or database.latest_reported_reading(sensor, source="sim")
    if reading is None:
        return SensorDisplay(label, None, unit, "not reporting", None)
    status = "stale" if now - reading.ts > stale_s else "current"
    return SensorDisplay(label, reading.value, unit, status, reading.source)


def _relay_mask(database: Database) -> tuple[int | None, bool]:
    runtime = database.get_runtime("poller.relay_mask")
    if isinstance(runtime, int) and not isinstance(runtime, bool):
        return runtime, False
    board = database.query("SELECT 1 FROM relay_events WHERE source='board' LIMIT 1")
    simulated_rows = database.query("SELECT 1 FROM relay_events WHERE source='sim' LIMIT 1")
    source = "board" if board else ("sim" if simulated_rows else None)
    if source is None:
        return None, False
    mask, found = 0, False
    for channel in range(4):
        rows = database.query(
            "SELECT state FROM relay_events WHERE source=? AND channel=? "
            "ORDER BY ts DESC,id DESC LIMIT 1",
            (source, channel),
        )
        if rows:
            found = True
            if rows[0]["state"]:
                mask |= 1 << channel
    return (mask if found else None), source == "sim"


def _today_energy(
    context: CommandContext, now: int
) -> tuple[float | None, float | None, str | None]:
    start, end = local_day_bounds(local_date(now, context.config.timezone), context.config.timezone)
    stop = min(end, now + 1)
    board = [
        *context.database.get_readings("amps1", start, stop, source="board"),
        *context.database.get_readings("amps2", start, stop, source="board"),
    ]
    source = "board" if board else "sim"
    readings = board or [
        *context.database.get_readings("amps1", start, stop, source="sim"),
        *context.database.get_readings("amps2", start, stop, source="sim"),
    ]
    result = measured_energy_kwh(readings, context.config.energy.nominal_volts, context.config.energy.max_gap_s)
    if result.coverage_s <= 0:
        return None, None, source if readings else None
    cost = tariff_cost(result.kwh, context.config.energy.tariff_slabs)
    return round(result.kwh, 4), round(cost, 2), source


def _warmup_remaining(context: CommandContext, now: int) -> int | None:
    if context.database.get_runtime("poller.warmup") != 1:
        return None
    started = context.database.get_runtime("poller.warmup_started_ts")
    if not isinstance(started, int) or isinstance(started, bool):
        return context.config.sensors.mq_warmup_s
    return max(0, context.config.sensors.mq_warmup_s - (now - started))


def _runtime_text(database: Database, key: str) -> str | None:
    value = database.get_runtime(key)
    return value if isinstance(value, str) else None


def gas_command(context: CommandContext, days: int, refresh: bool) -> int:
    """Compute and render the longitudinal gas report."""

    context.console.print(gas_report(generate_gas_report(context.database, context.config, days, refresh=refresh, clock=context.clock)))
    return 0


def energy_command(context: CommandContext, refresh: bool) -> int:
    """Compute and render EB projection and reduction advice."""

    context.console.print(energy_report(generate_energy_report(context.database, context.config, refresh=refresh, clock=context.clock)))
    return 0


def summary_command(context: CommandContext, day: date, refresh: bool) -> int:
    """Compute and render a cached local-day summary."""

    try:
        report = generate_daily_summary(
            context.database,
            context.config,
            day,
            refresh=refresh,
            clock=context.clock,
        )
    except ValueError as exc:
        context.console.print(f"[bold red]Summary unavailable:[/bold red] {exc}")
        return 2
    context.console.print(summary_report(report))
    return 0


def ask_command(context: CommandContext, question: str) -> int:
    """Run the bounded read-only agent while streaming its tool trace."""

    client = LLMClient(context.config.llm)
    try:
        dispatcher = ToolDispatcher(context.database, context.config, clock=context.clock)
        agent = QueryAgent(dispatcher, client, context.config, clock=context.clock)
        result = agent.ask(question, on_tool_call=lambda name, arguments: context.console.print(f"[cyan]→ {name}[/cyan]({arguments})"))
    finally:
        client.close()
    if result.includes_simulated:
        context.console.print(simulation_banner())
    context.console.print(Panel(result.answer, title="QNova answer", border_style="green"))
    source = "LLM" if result.from_llm else f"template ({result.fallback_reason})"
    context.console.print(f"[dim]source: {source} · tool calls: {len(result.trace)}[/dim]")
    return 0


def simulate_command(context: CommandContext, days: int, reset: bool) -> int:
    """Seed isolated deterministic demo history with visible provenance."""

    try:
        result = seed_simulation(context.database, context.config, days=days, reset=reset, clock=context.clock)
    except (SimulationRefusedError, ValueError) as exc:
        context.console.print(f"[bold red]Simulation refused:[/bold red] {exc}")
        return 2
    context.console.print(Panel(
        f"SIMULATED HISTORY seeded for {result.days} days\n"
        f"readings={result.readings:,} · relay events={result.relay_events:,} · "
        f"gas events={result.gas_events} · vibration events={result.vib_events}",
        style="bold black on yellow",
    ))
    return 0


def doctor_command(context: CommandContext, bridge: BridgeProtocol | None = None) -> int:
    """Run storage, Bridge, key-presence, cache, and sensor freshness diagnostics."""

    table = Table(title="QNova doctor")
    table.add_column("Check")
    table.add_column("Result")
    table.add_row("Database", f"reachable · {context.config.database.path}")
    table.add_row("Schema", f"version {context.database.schema_version()}")
    table.add_row("Rows", ", ".join(f"{key}={value}" for key, value in context.database.row_counts().items()))
    _doctor_bridge(table, bridge or load_bridge())
    table.add_row("OPENAI_API_KEY", "present" if context.config.llm.api_key else "missing (templates active)")
    table.add_row("OPENWEATHER_API_KEY", "present" if context.config.weather.api_key else "missing (cache only)")
    coordinates = (
        context.config.weather.latitude is not None
        and context.config.weather.longitude is not None
    )
    table.add_row(
        "Weather location",
        "configured" if coordinates else "missing (weather advice unavailable)",
    )
    table.add_row("Weather cache", _weather_cache_age(context))
    table.add_row(
        "Billing cycle",
        "configured" if context.database.active_billing_cycle() else "missing (projection unavailable)",
    )
    last_seen = context.database.get_runtime("poller.last_seen")
    table.add_row("Last poll per sensor", str(last_seen) if isinstance(last_seen, dict) and last_seen else "not reporting")
    if context.database.has_source("sim"):
        context.console.print(simulation_banner())
    context.console.print(table)
    return 0


def _doctor_bridge(table: Table, bridge: BridgeProtocol) -> None:
    if isinstance(bridge, FakeBridge):
        table.add_row(
            "Bridge",
            "UNAVAILABLE · laptop fake has no hardware connection",
            style="yellow",
        )
        return
    try:
        reader = SensorReader(bridge)
        reader.read()
        table.add_row(
            "Bridge",
            f"reachable · Arduino · {reader.mode.value if reader.mode else 'unknown'} path",
        )
    except Exception as exc:
        table.add_row("Bridge", f"BROKEN · {type(exc).__name__}: {exc}", style="red")


def _weather_cache_age(context: CommandContext) -> str:
    latitude = context.config.weather.latitude
    longitude = context.config.weather.longitude
    if latitude is None or longitude is None:
        return "unavailable (location missing)"
    rows = context.database.query(
        "SELECT fetched_ts FROM weather_cache WHERE cache_key=?",
        (weather_cache_key(latitude, longitude),),
    )
    if not rows:
        return "empty"
    timestamp = rows[0]["fetched_ts"]
    return f"{max(0, int(context.clock()) - int(timestamp))} seconds old"


def default_summary_day(context: CommandContext) -> date:
    """Return yesterday in configured local time for the summary default."""

    return local_date(int(context.clock()), context.config.timezone) - timedelta(days=1)


def start_optional_poller(context: CommandContext, enabled: bool) -> SensorPoller | None:
    """Start the standalone in-process poller only when explicitly requested."""

    if not enabled:
        return None
    if context.database.has_source("sim"):
        context.console.print(
            "[yellow]Sensor poller not started: this database contains simulated history. "
            "Use a separate live database.[/yellow]"
        )
        return None
    bridge = load_bridge()
    if isinstance(bridge, FakeBridge):
        context.database.set_runtime("poller.connected", False)
        context.database.set_runtime("poller.read_mode", "unavailable")
        context.console.print(
            "[yellow]Sensor poller not started: Arduino Bridge is unavailable.[/yellow]"
        )
        return None
    poller = SensorPoller(context.database, bridge, context.config.sensors, clock=context.clock)
    poller.start()
    return poller
