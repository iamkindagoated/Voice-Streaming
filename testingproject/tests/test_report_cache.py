"""Focused tests for treating persisted report rows as untrusted cache data."""

from __future__ import annotations

import logging

import pytest

from qnova.db import Database
from qnova.features.common import load_cached_report, save_report
from qnova.models import NarrativeResult


def _save(
    db: Database,
    *,
    facts: dict[str, object] | None = None,
    body: str = "Usage was 12 units.",
    from_llm: bool = True,
) -> None:
    save_report(
        db,
        "energy",
        "period",
        facts or {"units": 12, "includes_simulated": False},
        NarrativeResult(body, from_llm, "test-model" if from_llm else None, 0.1),
        123,
    )


def test_valid_cached_report_round_trips_exact_facts(db: Database) -> None:
    """A canonical row remains reusable after all cache integrity checks."""

    _save(db)

    report = load_cached_report(db, "energy", "period")

    assert report is not None and report.cached
    assert report.facts == {"units": 12, "includes_simulated": False}
    assert report.narrative.body == "Usage was 12 units."


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("facts_json", "{broken", "Expecting property name"),
        ("facts_hash", "not-the-canonical-hash", "facts hash mismatch"),
        ("includes_sim", 1, "simulation provenance mismatch"),
        ("latency_s", "not-a-number", "invalid narrative field type"),
    ],
)
def test_malformed_or_inconsistent_cache_rows_are_misses(
    db: Database,
    caplog: pytest.LogCaptureFixture,
    column: str,
    value: object,
    reason: str,
) -> None:
    """Corrupt JSON, metadata, provenance, and narrative types never reach a report."""

    _save(db)
    db.execute(f"UPDATE reports SET {column}=?", (value,))

    with caplog.at_level(logging.WARNING):
        report = load_cached_report(db, "energy", "period")

    assert report is None
    assert reason in caplog.text


def test_non_boolean_fact_provenance_is_rejected_even_when_storage_agrees(
    db: Database,
) -> None:
    """Truthiness cannot turn an arbitrary provenance value into simulated data."""

    _save(db, facts={"units": 12, "includes_simulated": "yes"})

    assert load_cached_report(db, "energy", "period") is None


def test_cached_llm_body_must_still_pass_numeric_guard(db: Database) -> None:
    """A tampered or legacy model body with an absent figure is treated as a miss."""

    _save(db, body="Usage was 999 units.")

    assert load_cached_report(db, "energy", "period") is None


def test_template_body_is_not_subjected_to_the_llm_numeric_guard(db: Database) -> None:
    """Only model prose is guarded; deterministic fallback wording remains loadable."""

    _save(db, body="Template version 999.", from_llm=False)

    assert load_cached_report(db, "energy", "period") is not None
