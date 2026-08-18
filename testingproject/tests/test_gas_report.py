"""Tests for source-aware gas reporting, event synchronization, and guarded narration."""

from __future__ import annotations

from dataclasses import replace

import httpx
import pytest

from qnova.config import AppConfig, LLMConfig, SensorConfig
from qnova.db import Database
from qnova.features.gas_report import build_gas_facts, generate_gas_report
from qnova.llm.client import LLMClient
from qnova.llm.fallbacks import gas_fallback
from qnova.models import GasEvent, Reading

NOW = 2_000_000_000


def _config(*, api_key: str | None = None) -> AppConfig:
    sensors = SensorConfig(
        poll_interval_s=5,
        stale_s=20,
        warn_ppm=400,
        alarm_ppm=800,
        clear_ppm=300,
        clear_hold_s=20,
    )
    return replace(
        AppConfig(),
        timezone="UTC",
        sensors=sensors,
        llm=LLMConfig(api_key=api_key, max_retries=0),
    )


def _clock() -> float:
    return float(NOW)


def test_no_key_uses_complete_gas_template_and_caches_exact_facts(db: Database) -> None:
    """Offline generation remains useful and records its auditable fallback reason."""

    db.insert_readings(
        [
            Reading(NOW - 8 * 86_400, "lpg", 178.0),
            Reading(NOW - 10, "lpg", 182.0),
        ]
    )

    report = generate_gas_report(db, _config(), 30, clock=_clock)

    assert not report.narrative.from_llm
    assert report.narrative.fallback_reason == "no API key"
    assert report.narrative.body == gas_fallback(report.facts)
    assert report.facts["baseline_now"] == 182.0
    assert report.facts["sufficient_history"] is False
    assert "fewer than 3 events" in str(report.facts["insufficient_history_reason"])
    cached = db.query("SELECT facts_json,from_llm,fallback_reason FROM reports")
    assert len(cached) == 1
    assert cached[0]["from_llm"] == 0
    assert cached[0]["fallback_reason"] == "no API key"


def test_invented_model_number_falls_back_to_same_fact_template(db: Database) -> None:
    """A model response containing an absent number never reaches the report body."""

    db.insert_readings([Reading(NOW - 5, "lpg", 180.0)])

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "The unexplained level is 999 ppm."}}]},
        )

    config = _config(api_key="test-only")
    client = LLMClient(
        config.llm,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        report = generate_gas_report(db, config, 30, llm_client=client, clock=_clock)
    finally:
        client.close()

    assert not report.narrative.from_llm
    assert report.narrative.fallback_reason == "numeric guard rejected response"
    assert report.narrative.body == gas_fallback(report.facts)
    assert "999" not in report.narrative.body


def test_cache_skips_llm_until_refresh_is_requested(db: Database) -> None:
    """The local-day/window key avoids repeat calls while refresh replaces the row."""

    db.insert_readings([Reading(NOW - 5, "lpg", 180.0)])
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "No unusual pattern is established."}}]},
        )

    config = _config(api_key="test-only")
    client = LLMClient(
        config.llm,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        first = generate_gas_report(db, config, 14, llm_client=client, clock=_clock)
        cached = generate_gas_report(db, config, 14, llm_client=client, clock=_clock)
        refreshed = generate_gas_report(
            db,
            config,
            14,
            refresh=True,
            llm_client=client,
            clock=_clock,
        )
    finally:
        client.close()

    assert calls == 2
    assert not first.cached and cached.cached and not refreshed.cached
    assert cached.facts == first.facts == refreshed.facts
    row = db.query("SELECT period_key FROM reports")[0]
    assert str(row["period_key"]).endswith(":14d")


def test_cached_current_value_is_reclassified_when_stale_or_removed(db: Database) -> None:
    now = NOW
    db.insert_readings([Reading(now - 1, "lpg", 180.0)])

    def clock() -> float:
        return float(now)

    first = generate_gas_report(db, _config(), 14, clock=clock)
    assert first.facts["current_state"] == "normal"

    now += 3_600
    stale = generate_gas_report(db, _config(), 14, clock=clock)
    assert stale.cached is False
    assert stale.facts["current_state"] == "stale"
    assert stale.facts["current_ppm"] is None

    db.execute("DELETE FROM readings WHERE sensor='lpg'")
    missing = generate_gas_report(db, _config(), 14, clock=clock)
    assert missing.cached is False
    assert missing.facts["current_state"] == "not_reporting"
    assert missing.facts["current_ppm"] is None


def test_event_sync_is_exactly_idempotent_and_reconciles_latched_event(db: Database) -> None:
    """A hardware latch enriches the threshold-started event without duplication."""

    board_points = [(100, 450.0), (110, 900.0), (120, 200.0), (140, 200.0)]
    sim_points = [(300, 450.0), (310, 500.0), (320, 200.0), (340, 200.0)]
    db.insert_readings(
        [Reading(ts, "lpg", value) for ts, value in board_points]
        + [Reading(ts, "lpg", value, "sim") for ts, value in sim_points]
    )
    db.upsert_gas_event(GasEvent(110, None, None, None, "alarm", board_latched=True))

    build_gas_facts(db, _config(), 30, _clock)
    first_rows = db.query(
        "SELECT started_ts,ended_ts,peak_ppm,board_latched,source FROM gas_events "
        "ORDER BY source,started_ts"
    )
    build_gas_facts(db, _config(), 30, _clock)
    repeated_rows = db.query(
        "SELECT started_ts,ended_ts,peak_ppm,board_latched,source FROM gas_events "
        "ORDER BY source,started_ts"
    )

    assert [dict(row) for row in repeated_rows] == [dict(row) for row in first_rows]
    assert len(repeated_rows) == 2
    board = next(row for row in repeated_rows if row["source"] == "board")
    simulated = next(row for row in repeated_rows if row["source"] == "sim")
    assert dict(board) == {
        "started_ts": 100,
        "ended_ts": 140,
        "peak_ppm": 900.0,
        "board_latched": 1,
        "source": "board",
    }
    assert simulated["started_ts"] == 300
    assert simulated["board_latched"] == 0


def test_late_hardware_latch_merges_into_previously_open_derived_event(
    db: Database,
) -> None:
    start = NOW - 100
    db.insert_readings(
        [Reading(start, "lpg", 450.0), Reading(start + 10, "lpg", 900.0)]
    )
    build_gas_facts(db, _config(), 30, _clock)
    assert [(item.started_ts, item.ended_ts) for item in db.get_gas_events(0, NOW)] == [
        (start, None)
    ]

    db.upsert_gas_event(
        GasEvent(start + 30, None, None, None, "alarm", board_latched=True)
    )
    db.insert_readings(
        [Reading(start + 40, "lpg", 200.0), Reading(start + 60, "lpg", 200.0)]
    )
    facts = build_gas_facts(db, _config(), 30, _clock)
    events = db.get_gas_events(0, NOW)

    assert len(events) == 1
    assert (events[0].started_ts, events[0].ended_ts) == (start, start + 60)
    assert events[0].board_latched is True
    assert facts["event_count"] == 1


def test_hardware_only_latch_remains_authoritative_and_nullable(db: Database) -> None:
    """A board cutoff with no valid ppm context is reported without fabricating ppm."""

    db.upsert_gas_event(
        GasEvent(NOW - 60, None, None, None, "alarm", board_latched=True)
    )

    facts = build_gas_facts(db, _config(), 30, _clock)
    event = db.get_gas_events(NOW - 100, NOW + 1)[0]

    assert event.board_latched and event.severity == "alarm"
    assert event.peak_ppm is None and event.mean_ppm is None
    assert facts["board_latched"] is True
    assert facts["current_state"] == "not_reporting"
    assert facts["current_ppm"] is None
    summary = facts["event_summaries"]
    assert isinstance(summary, list) and summary[0]["peak_ppm"] is None


def test_never_reported_and_stale_values_are_not_current(db: Database) -> None:
    """Missing and old readings stay distinct from a legitimate current zero."""

    db.insert_readings([Reading(NOW - 1, "lpg", -1.0)])
    missing = build_gas_facts(db, _config(), 30, _clock)
    assert missing["current_state"] == "not_reporting"
    assert missing["current_ppm"] is None

    db.insert_readings([Reading(NOW - 100, "lpg", 0.0)])
    stale = build_gas_facts(db, _config(), 30, _clock)

    assert stale["current_state"] == "stale"
    assert stale["current_ppm"] is None
    assert stale["latest_historical_ppm"] == 0.0
    assert stale["latest_historical_age_s"] == 100


def test_simulated_alarm_scenario_is_bannered_but_never_live_safety(db: Database) -> None:
    """Simulated alarm history can inform a demo without asserting a current alarm."""

    db.insert_readings([Reading(NOW - 10, "lpg", 900.0, "sim")])
    db.upsert_gas_event(
        GasEvent(
            NOW - 10,
            None,
            900.0,
            900.0,
            "alarm",
            board_latched=True,
            source="sim",
        )
    )

    facts = build_gas_facts(db, _config(), 30, _clock)

    assert facts["analysis_source"] == "sim"
    assert facts["includes_simulated"] is True
    assert facts["simulated_data_notice"] == "SIMULATED HISTORY"
    assert facts["current_state"] == "not_reporting"
    assert facts["current_ppm"] is None
    assert facts["board_latched"] is False
    assert facts["simulated_latched_event_count"] == 1
    summaries = facts["event_summaries"]
    assert isinstance(summaries, list)
    assert summaries[0]["hardware_latched"] is False
    assert summaries[0]["simulated_latch_scenario"] is True


def test_board_data_takes_precedence_and_simulated_rows_are_excluded(db: Database) -> None:
    """A mixed database never lets simulated ppm alter board-derived live facts."""

    db.insert_readings(
        [
            Reading(NOW - 5, "lpg", 180.0, "board"),
            Reading(NOW - 1, "lpg", 950.0, "sim"),
        ]
    )

    facts = build_gas_facts(db, _config(), 30, _clock)

    assert facts["analysis_source"] == "board"
    assert facts["includes_simulated"] is False
    assert facts["simulated_rows_ignored"] is True
    assert facts["current_state"] == "normal"
    assert facts["current_ppm"] == 180.0
    assert facts["event_count"] == 0


@pytest.mark.parametrize("days", [0, -1])
def test_invalid_windows_fail_before_query_or_cache(days: int, db: Database) -> None:
    """Non-positive windows have no meaningful cache or metric interpretation."""

    with pytest.raises(ValueError, match="positive"):
        build_gas_facts(db, _config(), days, _clock)
    with pytest.raises(ValueError, match="positive"):
        generate_gas_report(db, _config(), days, clock=_clock)
