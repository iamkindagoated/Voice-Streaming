"""Caching and guarded narration orchestration for computed energy facts."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import date

from qnova.config import AppConfig
from qnova.db import Database
from qnova.features.common import FeatureReport, load_cached_report, local_date, save_report
from qnova.features.energy_facts import WeatherProvider, build_energy_facts
from qnova.llm.client import LLMClient, verify_numbers
from qnova.llm.fallbacks import energy_fallback
from qnova.llm.prompts import energy_prompt
from qnova.models import BillingCycle, NarrativeResult

LOGGER = logging.getLogger(__name__)
Clock = Callable[[], float]
_VOLATILE_FACT_KEYS = frozenset({"weather_age_s"})


def _period_key(cycle: BillingCycle | None, as_of_day: date) -> str:
    identity = "unconfigured" if cycle is None else f"{cycle.id or cycle.start_day}:{cycle.start_day}"
    return f"{identity}:{as_of_day.isoformat()}"


def _stable_facts(facts: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in facts.items() if key not in _VOLATILE_FACT_KEYS}


def _reusable_cache(cached: FeatureReport, fresh_facts: dict[str, object]) -> bool:
    if _stable_facts(cached.facts) != _stable_facts(fresh_facts):
        LOGGER.warning("Ignoring energy cache because deterministic facts changed")
        return False
    if cached.narrative.from_llm and not verify_numbers(cached.narrative.body, fresh_facts):
        LOGGER.warning("Ignoring energy cache because its LLM body is stale for fresh facts")
        return False
    return True


def generate_energy_report(
    database: Database,
    config: AppConfig,
    clock: Clock = time.time,
    weather_client: WeatherProvider | None = None,
    *,
    refresh: bool = False,
    llm_client: LLMClient | None = None,
) -> FeatureReport:
    """Return cached or freshly computed energy facts with guarded narration."""

    now = int(clock())
    cycle = database.active_billing_cycle()
    period_key = _period_key(cycle, local_date(now, config.timezone))
    facts = build_energy_facts(database, config, clock, weather_client)
    if (
        not refresh
        and (cached := load_cached_report(database, "energy", period_key)) is not None
        and _reusable_cache(cached, facts)
    ):
        return FeatureReport(facts, cached.narrative, True)
    fallback = energy_fallback(facts)
    client, owned = (llm_client or LLMClient(config.llm)), llm_client is None
    try:
        narrative = client.generate(energy_prompt(facts), facts, fallback, max_tokens=500)
    except Exception as exc:
        LOGGER.warning("Energy narration fallback used: %s", type(exc).__name__)
        narrative = NarrativeResult(fallback, False, None, 0.0, "LLM client failure")
    finally:
        if owned:
            client.close()
    save_report(database, "energy", period_key, facts, narrative, now)
    return FeatureReport(facts, narrative)


__all__ = ["build_energy_facts", "generate_energy_report"]
