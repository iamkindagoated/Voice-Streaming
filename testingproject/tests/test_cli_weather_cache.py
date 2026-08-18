from __future__ import annotations

from dataclasses import replace

from rich.console import Console

import qnova.cli.commands as commands
from qnova.cli.commands import CommandContext
from qnova.config import AppConfig
from qnova.db import Database
from qnova.weather import weather_cache_key


def test_doctor_weather_cache_age_is_scoped_to_configured_location(
    db: Database, frozen_clock
) -> None:
    now = int(frozen_clock())
    config = replace(
        AppConfig(),
        weather=replace(AppConfig().weather, latitude=13.0827, longitude=80.2707),
    )
    db.execute(
        "INSERT INTO weather_cache(cache_key,fetched_ts,payload_json) VALUES (?,?,?)",
        (weather_cache_key(13.0827, 80.2707), now - 600, "{}"),
    )
    db.execute(
        "INSERT INTO weather_cache(cache_key,fetched_ts,payload_json) VALUES (?,?,?)",
        (weather_cache_key(28.6139, 77.2090), now - 5, "{}"),
    )
    context = CommandContext(
        config, db, Console(record=True, color_system=None), frozen_clock
    )

    assert commands._weather_cache_age(context) == "600 seconds old"

