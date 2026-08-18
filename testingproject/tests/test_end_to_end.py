from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import httpx
from rich.console import Console

from qnova.cli.render import energy_report, gas_report, summary_report
from qnova.config import AppConfig, LLMConfig
from qnova.db import Database
from qnova.features.common import local_date
from qnova.features.daily_summary import generate_daily_summary
from qnova.features.energy_report import generate_energy_report
from qnova.features.gas_report import generate_gas_report
from qnova.llm.client import LLMClient
from qnova.simulate import seed_simulation


def test_seed_compute_and_render_with_mocked_llm(db: Database, frozen_clock) -> None:
    config = replace(AppConfig(timezone="UTC"), llm=LLMConfig(api_key="test-only", max_retries=0))
    seeded = seed_simulation(db, config, days=1, reset=True, clock=frozen_clock)
    assert seeded.gas_events == 2

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "QNova found a notable household pattern."}}]})

    client = LLMClient(config.llm, client=httpx.Client(transport=httpx.MockTransport(handler)))
    gas = generate_gas_report(db, config, 1, refresh=True, llm_client=client, clock=frozen_clock)
    energy = generate_energy_report(db, config, frozen_clock, refresh=True, llm_client=client)
    day = local_date(int(frozen_clock()), config.timezone) - timedelta(days=1)
    summary = generate_daily_summary(db, config, day, refresh=True, llm_client=client, clock=frozen_clock)
    console = Console(record=True, width=120, color_system=None)
    console.print(gas_report(gas), energy_report(energy), summary_report(summary))
    output = console.export_text()
    assert gas.narrative.from_llm and energy.narrative.from_llm and summary.narrative.from_llm
    assert output.count("SIMULATED HISTORY") >= 3
    assert "Computed gas facts" in output
    assert "EB projection" in output
    assert "Daily facts" in output
