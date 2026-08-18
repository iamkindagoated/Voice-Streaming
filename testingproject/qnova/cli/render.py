"""Rich renderers kept separate from queries and infinite live loops."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from rich import box
from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from qnova.features.common import FeatureReport


@dataclass(frozen=True, slots=True)
class SensorDisplay:
    """One current-value row already classified for staleness and provenance."""

    label: str
    value: float | None
    unit: str
    status: str
    source: str | None


@dataclass(frozen=True, slots=True)
class StatusView:
    """All read-only facts required to render one status refresh."""

    clock_text: str
    connected: bool | None
    read_mode: str | None
    warmup_remaining_s: int | None
    sensors: tuple[SensorDisplay, ...]
    relay_mask: int | None
    today_kwh: float | None
    today_cost: float | None
    gas_state: str
    gas_ppm: float | None
    gas_alarm: bool
    database_path: Path
    row_counts: Mapping[str, int]
    includes_simulated: bool


def simulation_banner() -> Panel:
    """Return the mandatory visible warning used whenever displayed rows are simulated."""

    return Panel(
        "SIMULATED HISTORY — demonstration data, never a live alarm signal",
        style="bold black on yellow",
        box=box.HEAVY,
    )


def facts_table(title: str, facts: Mapping[str, object], keys: Sequence[tuple[str, str]]) -> Table:
    """Render selected computed facts without substituting missing values with zero."""

    table = Table(title=title, box=box.ROUNDED, show_header=False)
    table.add_column("Fact", style="cyan", no_wrap=True)
    table.add_column("Computed value", style="white")
    for key, label in keys:
        table.add_row(label, format_value(facts.get(key)))
    return table


def format_value(value: object, *, missing: str = "not reporting") -> str:
    """Format a value for CLI display while preserving absence distinctly from zero."""

    if value is None:
        return f"[dim]{missing}[/dim]"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:,.3f}".rstrip("0").rstrip(".")
    if isinstance(value, (list, tuple)):
        return "none" if not value else ", ".join(format_value(item) for item in value)
    return str(value)


def source_footer(report: FeatureReport) -> Text:
    """Show whether prose came from the model or deterministic local template."""

    result = report.narrative
    cache = " · cached" if report.cached else ""
    if result.from_llm:
        return Text(f"source: {result.model} ({result.latency_s:.1f} s){cache}", style="dim")
    reason = result.fallback_reason or "offline"
    return Text(f"source: template (reason: {reason}){cache}", style="dim")


def gas_report(report: FeatureReport) -> Group:
    """Render the computed gas panel beside its optional narrative."""

    facts = report.facts
    table = facts_table("Computed gas facts", facts, (
        ("current_state", "Current state"), ("current_ppm", "Current LPG (ppm)"),
        ("baseline_now", "24 h baseline (ppm)"), ("baseline_7d", "7 d baseline (ppm)"),
        ("baseline_28d", "28 d baseline (ppm)"), ("drift_pct", "Baseline drift (%)"),
        ("peak_hours", "Peak local hours"), ("event_count", "Events"),
        ("longest_event_s", "Longest event (s)"), ("total_excursion_s", "Total excursion (s)"),
        ("sensor_age_days", "Sensor history (days)"), ("sufficient_history", "Pattern confidence sufficient"),
    ))
    parts: list[RenderableType] = []
    if report.includes_simulated:
        parts.append(simulation_banner())
    parts.extend((table, Panel(report.narrative.body, title="Assessment", border_style="green"), source_footer(report)))
    return Group(*parts)


def energy_report(report: FeatureReport) -> Group:
    """Render projection, slab progress, advice, cooling decision, and narrative."""

    facts = report.facts
    projection = facts_table("EB projection", facts, (
        ("measured_kwh", "Measured ACS712 units"), ("virtual_kwh", "Virtual switched units"),
        ("units_so_far", "Cycle units so far"), ("daily_mean", "Daily mean"),
        ("projected_units", "Projected cycle units"), ("projected_cost", "Projected cost (₹)"),
        ("projection_method", "Projection method"), ("projection_confidence", "Confidence"),
        ("range_low", "Projection low"), ("range_high", "Projection high"),
    ))
    slab = _slab_panel(facts)
    advice = _advice_table(facts.get("advice"))
    ac = facts.get("ac_recommendation")
    parts: list[RenderableType] = []
    if report.includes_simulated:
        parts.append(simulation_banner())
    parts.extend((projection, slab, advice, Panel(format_value(ac, missing="weather unavailable"), title="AC recommendation"), Panel(report.narrative.body, title="Narrative", border_style="green"), source_footer(report)))
    return Group(*parts)


def _slab_panel(facts: Mapping[str, object]) -> Panel:
    units = facts.get("units_so_far")
    boundary = facts.get("next_slab_boundary", facts.get("next_boundary"))
    if not isinstance(units, (int, float)) or not isinstance(boundary, (int, float)) or boundary <= 0:
        return Panel("Next slab boundary not available", title="Tariff slab")
    ratio = min(1.0, max(0.0, float(units) / float(boundary)))
    bar = ProgressBar(total=100, completed=ratio * 100, width=48)
    detail = Text.from_markup(
        f"{float(units):.2f} / {float(boundary):.2f} units  ·  marginal saving: ₹{format_value(facts.get('marginal_saving_rupees', facts.get('marginal_saving')), missing='not available')}"
    )
    body = Table.grid(expand=True)
    body.add_row(bar)
    body.add_row(detail)
    return Panel(body, title="Progress to next slab", border_style="magenta")


def _advice_table(value: object) -> Table:
    table = Table(title="Ranked deterministic advice", box=box.ROUNDED)
    table.add_column("Priority", justify="right")
    table.add_column("Action")
    table.add_column("Saving")
    items = value if isinstance(value, list) else []
    for index, item in enumerate(items[:3], start=1):
        if not isinstance(item, Mapping):
            continue
        table.add_row(str(index), str(item.get("title", item.get("id", "Action"))), f"{format_value(item.get('saving_kwh'))} units · ₹{format_value(item.get('saving_rupees'))}")
    if not table.rows:
        table.add_row("—", "No deterministic rule triggered", "—")
    return table


def summary_report(report: FeatureReport) -> Group:
    """Render compact daily facts and the <=200-word narrative."""

    facts = report.facts
    table = facts_table(f"Daily facts · {facts.get('day', '')}", facts, (
        ("measured_kwh", "Measured units"), ("virtual_kwh", "Virtual units"),
        ("cost_rupees", "Cost (₹)"), ("top_runtime_device", "Top device by runtime"),
        ("top_kwh_device", "Top switched kWh device"), ("temp_min_c", "Temperature min (°C)"),
        ("temp_max_c", "Temperature max (°C)"), ("humidity_mean_pct", "Humidity mean (%)"),
        ("gas_event_count", "Gas events"), ("gas_peak_ppm", "Gas peak (ppm)"),
        ("vibration_trip_count", "Vibration trips"), ("relay_switch_count", "Relay switches"),
        ("voice_command_count", "Voice commands"), ("forecast_high_c", "Tomorrow high (°C)"),
    ))
    parts: list[RenderableType] = []
    if report.includes_simulated:
        parts.append(simulation_banner())
    parts.extend((table, Panel(report.narrative.body, title="Daily narration", border_style="green"), source_footer(report)))
    return Group(*parts)


def status_panel(view: StatusView) -> Panel:
    """Render one status frame; hardware gas latch alone selects the red safety layout."""

    if view.gas_alarm:
        instructions = Text.from_markup(
            "[bold]STM32 GAS ALARM — RELAYS CUT OFF[/bold]\n\n"
            "Leave the area. Avoid flames and electrical switches. Ventilate only when safe. "
            "Contact a qualified LPG technician.\n\n"
            "This alert comes directly from get_gas_alarm(); no network or LLM is involved."
        )
        return Panel(instructions, title=f"QNova · {view.clock_text}", style="bold white on red", box=box.HEAVY)
    body: list[RenderableType] = [_status_header(view), _sensor_table(view.sensors), _relay_row(view.relay_mask)]
    gas = f"{view.gas_state}{f' · {view.gas_ppm:.1f} ppm' if view.gas_ppm is not None else ''}"
    energy = "not reporting" if view.today_kwh is None else f"{view.today_kwh:.3f} units · ₹{format_value(view.today_cost)}"
    body.append(Panel(f"Gas: {gas}\nToday: {energy}", border_style="blue"))
    if view.includes_simulated:
        body.append(simulation_banner())
    counts = ", ".join(f"{key}={value}" for key, value in view.row_counts.items())
    body.append(Text(f"DB: {view.database_path} · {counts}", style="dim"))
    return Panel(Group(*body), title="QNova live status", border_style="cyan")


def _status_header(view: StatusView) -> Text:
    connected = "connected" if view.connected else ("disconnected" if view.connected is False else "unknown")
    warmup = "" if view.warmup_remaining_s is None else f" · MQ warm-up {view.warmup_remaining_s}s"
    return Text(f"{view.clock_text} · Bridge {connected} · read path {view.read_mode or 'not selected'}{warmup}")


def _sensor_table(sensors: Sequence[SensorDisplay]) -> Table:
    table = Table(box=box.SIMPLE, expand=True)
    table.add_column("Sensor")
    table.add_column("Value", justify="right")
    table.add_column("State")
    for item in sensors:
        value = "not reporting" if item.value is None else f"{item.value:.2f} {item.unit}".rstrip("0").rstrip(".")
        style = "yellow" if item.status == "stale" else ("dim" if item.status == "not reporting" else "green")
        table.add_row(item.label, value, item.status, style=style)
    return table


def _relay_row(mask: int | None) -> Panel:
    names = ("room light", "back light", "pc back light", "lamp")
    if mask is None:
        return Panel(" · ".join(f"{name}: not reporting" for name in names), title="Relays")
    values = [f"{name}: {'● ON' if mask & (1 << channel) else '○ off'}" for channel, name in enumerate(names)]
    return Panel("   ".join(values), title="Relays")
