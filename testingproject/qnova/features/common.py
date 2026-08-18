"""Shared report caching, provenance, and local-day helpers."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import cast
from zoneinfo import ZoneInfo

from qnova.db import Database
from qnova.llm.client import verify_numbers
from qnova.models import NarrativeResult

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FeatureReport:
    """Computed facts beside guarded narrative output and cache provenance."""

    facts: dict[str, object]
    narrative: NarrativeResult
    cached: bool = False

    @property
    def includes_simulated(self) -> bool:
        """Return whether any fact in this report came from a simulated row."""

        return bool(self.facts.get("includes_simulated", False))


def local_day_bounds(day: date, timezone: str) -> tuple[int, int]:
    """Return UTC Unix boundaries for one local calendar day."""

    zone = ZoneInfo(timezone)
    start = datetime.combine(day, time.min, zone)
    end = datetime.combine(day + timedelta(days=1), time.min, zone)
    return int(start.timestamp()), int(end.timestamp())


def local_date(timestamp: int, timezone: str) -> date:
    """Convert a UTC Unix timestamp into its configured local date."""

    return datetime.fromtimestamp(timestamp, ZoneInfo(timezone)).date()


def rounded(value: float | None, places: int = 2) -> float | None:
    """Round a computed value exactly once before it reaches prompt or display."""

    return None if value is None else round(value, places)


def _facts_json(facts: Mapping[str, object]) -> str:
    return json.dumps(
        facts,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _facts_hash(facts_json: str) -> str:
    return hashlib.sha256(facts_json.encode("utf-8")).hexdigest()


def _valid_json_value(value: object) -> bool:
    if value is None or isinstance(value, (bool, str, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_valid_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _valid_json_value(item)
            for key, item in value.items()
        )
    return False


def _stored_flag(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    return None


def _optional_text(value: object) -> tuple[bool, str | None]:
    if value is None or isinstance(value, str):
        return True, value
    return False, None


def _invalid_cache(kind: str, period_key: str, reason: str) -> None:
    LOGGER.warning("Ignoring cached %s report %s: %s", kind, period_key, reason)


def _decode_facts(row: sqlite3.Row, kind: str, period_key: str) -> dict[str, object] | None:
    try:
        raw_json = row["facts_json"]
        if not isinstance(raw_json, str):
            raise TypeError("facts_json is not text")
        raw_facts = json.loads(raw_json)
        if not isinstance(raw_facts, dict) or not _valid_json_value(raw_facts):
            raise TypeError("facts_json is not a valid fact object")
        facts = cast(dict[str, object], raw_facts)
        canonical = _facts_json(facts)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        _invalid_cache(kind, period_key, str(exc))
        return None
    if row["facts_hash"] != _facts_hash(canonical):
        _invalid_cache(kind, period_key, "facts hash mismatch")
        return None
    provenance = facts.get("includes_simulated", False)
    stored_provenance = _stored_flag(row["includes_sim"])
    if not isinstance(provenance, bool) or stored_provenance is None:
        _invalid_cache(kind, period_key, "invalid simulation provenance type")
        return None
    if provenance != stored_provenance:
        _invalid_cache(kind, period_key, "simulation provenance mismatch")
        return None
    return facts


def _decode_narrative(
    row: sqlite3.Row,
    facts: Mapping[str, object],
    kind: str,
    period_key: str,
) -> NarrativeResult | None:
    body, from_llm = row["body"], _stored_flag(row["from_llm"])
    model_valid, model = _optional_text(row["model"])
    fallback_valid, fallback_reason = _optional_text(row["fallback_reason"])
    latency = row["latency_s"]
    valid_latency = (
        isinstance(latency, (int, float))
        and not isinstance(latency, bool)
        and math.isfinite(float(latency))
        and float(latency) >= 0
    )
    if not isinstance(body, str) or from_llm is None or not model_valid or not fallback_valid or not valid_latency:
        _invalid_cache(kind, period_key, "invalid narrative field type")
        return None
    if from_llm and not verify_numbers(body, facts):
        _invalid_cache(kind, period_key, "cached LLM body failed numeric guard")
        return None
    return NarrativeResult(
        body,
        from_llm,
        model,
        float(latency),
        fallback_reason,
    )


def load_cached_report(database: Database, kind: str, period_key: str) -> FeatureReport | None:
    """Load a cache row only after validating facts, provenance, and guarded prose."""

    rows = database.query(
        "SELECT * FROM reports WHERE kind=? AND period_key=? LIMIT 1",
        (kind, period_key),
    )
    if not rows:
        return None
    row = rows[0]
    facts = _decode_facts(row, kind, period_key)
    if facts is None:
        return None
    narrative = _decode_narrative(row, facts, kind, period_key)
    return None if narrative is None else FeatureReport(facts, narrative, True)


def save_report(
    database: Database,
    kind: str,
    period_key: str,
    facts: Mapping[str, object],
    narrative: NarrativeResult,
    generated_ts: int,
) -> None:
    """Atomically cache a report alongside exact prompt facts and provenance."""

    facts_json = _facts_json(facts)
    facts_hash = _facts_hash(facts_json)
    database.execute(
        """
        INSERT INTO reports(kind,period_key,generated_ts,facts_json,body,from_llm,model,
            fallback_reason,latency_s,facts_hash,includes_sim)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(kind,period_key) DO UPDATE SET
            generated_ts=excluded.generated_ts,facts_json=excluded.facts_json,
            body=excluded.body,from_llm=excluded.from_llm,model=excluded.model,
            fallback_reason=excluded.fallback_reason,latency_s=excluded.latency_s,
            facts_hash=excluded.facts_hash,includes_sim=excluded.includes_sim
        """,
        (
            kind,
            period_key,
            generated_ts,
            facts_json,
            narrative.body,
            int(narrative.from_llm),
            narrative.model,
            narrative.fallback_reason,
            narrative.latency_s,
            facts_hash,
            int(bool(facts.get("includes_simulated", False))),
        ),
    )


def source_in_rows(rows: list[object]) -> bool:
    """Return simulated provenance for row-like objects exposing ``source``."""

    return any(getattr(row, "source", None) == "sim" for row in rows)
