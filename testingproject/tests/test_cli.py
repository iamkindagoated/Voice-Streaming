from __future__ import annotations

from pathlib import Path

from rich.console import Console

import qnova.cli.commands as commands
from qnova.bridge import FakeBridge
from qnova.cli.commands import CommandContext, start_optional_poller
from qnova.cli.render import SensorDisplay, StatusView, status_panel
from qnova.config import AppConfig
from qnova.db import Database
from qnova.models import Reading


def _render(view: StatusView) -> str:
    console = Console(record=True, width=120, color_system=None)
    console.print(status_panel(view))
    return console.export_text()


def test_hardware_alarm_selects_fixed_red_layout_without_llm() -> None:
    view = StatusView(
        "2026-08-18 12:00:00", True, "bulk", None, (), 0, 0.0, 0.0,
        "normal", 100.0, True, Path("demo.db"), {}, False,
    )
    output = _render(view)
    assert "STM32 GAS ALARM" in output
    assert "get_gas_alarm" in output
    assert "no network or LLM" in output


def test_missing_sensor_is_not_rendered_as_zero() -> None:
    sensor = SensorDisplay("Temperature", None, "°C", "not reporting", None)
    view = StatusView(
        "2026-08-18 12:00:00", None, None, None, (sensor,), None, None, None,
        "not reporting", None, False, Path("demo.db"), {"readings": 0}, False,
    )
    output = _render(view)
    assert "not reporting" in output
    assert "0.00 °C" not in output


def test_simulated_rows_force_visible_banner() -> None:
    view = StatusView(
        "2026-08-18 12:00:00", None, None, None,
        (SensorDisplay("Temperature", 28, "°C", "stale", "sim"),),
        0, 1.0, 2.0, "not reporting", None, False, Path("demo.db"), {}, True,
    )
    assert "SIMULATED HISTORY" in _render(view)


def test_laptop_fake_never_clears_latched_alarm_or_claims_connection(
    db: Database, monkeypatch
) -> None:
    db.set_runtime("poller.gas_alarm", 1)
    console = Console(record=True, color_system=None)
    context = CommandContext(AppConfig(), db, console)
    monkeypatch.setattr(commands, "load_bridge", lambda: FakeBridge())

    assert start_optional_poller(context, True) is None
    assert db.get_runtime("poller.gas_alarm") == 1
    assert db.get_runtime("poller.connected") is False
    assert "not started" in console.export_text()


def test_status_uses_board_energy_only_and_marks_present_sim_history(
    db: Database, frozen_clock
) -> None:
    now = int(frozen_clock())
    db.insert_readings(
        [
            Reading(now - 10, "amps1", 1.0, "board"),
            Reading(now - 5, "amps1", 1.0, "board"),
            Reading(now - 10, "amps1", 20.0, "sim"),
            Reading(now - 5, "amps1", 20.0, "sim"),
        ]
    )
    context = CommandContext(
        AppConfig(), db, Console(record=True, color_system=None), frozen_clock
    )

    view = commands._status_view(context)

    assert view.today_kwh == 0.0003
    assert view.includes_simulated is True


def test_status_ignores_legacy_no_reading_sentinel(db: Database, frozen_clock) -> None:
    now = int(frozen_clock())
    db.insert_readings(
        [Reading(now - 2, "temp", 0.0), Reading(now - 1, "temp", -1.0)]
    )
    context = CommandContext(
        AppConfig(), db, Console(record=True, color_system=None), frozen_clock
    )

    temperature = commands._status_view(context).sensors[0]

    assert temperature.value == 0.0
    assert temperature.status == "current"


def test_doctor_reports_missing_optional_configuration(db: Database) -> None:
    console = Console(record=True, width=120, color_system=None)
    context = CommandContext(AppConfig(), db, console)

    assert commands.doctor_command(context, FakeBridge()) == 0

    output = console.export_text()
    assert "UNAVAILABLE" in output
    assert "Weather location" in output
    assert "missing (weather advice unavailable)" in output
    assert "Billing cycle" in output
    assert "missing (projection unavailable)" in output
