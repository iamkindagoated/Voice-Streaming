"""Argument parsing and process lifecycle for ``python -m qnova.cli``."""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
from datetime import date
from pathlib import Path

from rich.console import Console

from qnova.cli.commands import (
    CommandContext,
    ask_command,
    default_summary_day,
    doctor_command,
    energy_command,
    gas_command,
    simulate_command,
    start_optional_poller,
    status_command,
    summary_command,
)
from qnova.config import load_config
from qnova.db import Database


def _configure_windows_utf8() -> None:
    """Keep required symbols such as ``₹`` printable on legacy Windows code pages."""

    if os.name != "nt":
        return
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    """Build the dependency-light command tree used on the UNO Q and laptops."""

    parser = argparse.ArgumentParser(prog="qnova", description="QNova deterministic intelligence layer")
    parser.add_argument("--config", type=Path, help="path to qnova.toml")
    parser.add_argument("--with-poller", action="store_true", help="start sensor polling in this process")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="live sensor, relay, gas, and energy status")
    gas = sub.add_parser("gas", help="longitudinal LPG report")
    gas.add_argument("--days", type=int, default=30)
    gas.add_argument("--refresh", action="store_true")
    energy = sub.add_parser("energy", help="EB bill projection and advice")
    energy.add_argument("--refresh", action="store_true")
    summary = sub.add_parser("summary", help="daily narrated report")
    summary.add_argument("day", nargs="?", type=date.fromisoformat)
    summary.add_argument("--refresh", action="store_true")
    ask = sub.add_parser("ask", help="bounded open-ended query")
    ask.add_argument("question")
    simulate = sub.add_parser("simulate", help="seed deterministic demo history")
    simulate.add_argument("--days", type=int, default=30)
    simulate.add_argument("--reset", action="store_true")
    sub.add_parser("doctor", help="configuration and connectivity diagnostics")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Load configuration, own resources, and dispatch exactly one CLI command."""

    args = build_parser().parse_args(argv)
    _configure_windows_utf8()
    console = Console()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        config = load_config(args.config)
        database = Database(config.database)
    except Exception as exc:
        console.print(f"[bold red]Configuration/database failure:[/bold red] {type(exc).__name__}: {exc}")
        return 2
    context = CommandContext(config, database, console)
    poller = start_optional_poller(context, bool(args.with_poller))
    try:
        if args.command == "status":
            return status_command(context)
        if args.command == "gas":
            return gas_command(context, args.days, args.refresh)
        if args.command == "energy":
            return energy_command(context, args.refresh)
        if args.command == "summary":
            return summary_command(context, args.day or default_summary_day(context), args.refresh)
        if args.command == "ask":
            return ask_command(context, args.question)
        if args.command == "simulate":
            return simulate_command(context, args.days, args.reset)
        if args.command == "doctor":
            return doctor_command(context)
        return 2
    finally:
        if poller is not None:
            poller.stop()
        database.close()


if __name__ == "__main__":
    raise SystemExit(main())
