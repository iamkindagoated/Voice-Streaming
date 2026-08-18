from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from qnova.agent.loop import QueryAgent
from qnova.agent.tools import ToolDispatcher, ToolValidationError
from qnova.config import AppConfig, EnergyConfig, LLMConfig
from qnova.db import Database
from qnova.llm.fallbacks import AGENT_GAS_SAFETY_STATEMENT
from qnova.models import GasEvent, ModelTurn, Reading, RelayEvent, ToolCall


def test_sensor_tool_returns_daily_structured_json(db: Database, frozen_clock) -> None:
    db.insert_readings([Reading(int(frozen_clock()) - 10, "temp", 25), Reading(int(frozen_clock()) - 5, "temp", 27)])
    dispatcher = ToolDispatcher(db, AppConfig(timezone="UTC"), clock=frozen_clock)
    result = dispatcher.dispatch("get_sensor_history", {"sensor": "temp", "days": 1, "aggregate": "mean"})
    assert result["sensor"] == "temp"
    assert result["data_source"] == "board"
    assert result["includes_simulated"] is False
    expected_day = datetime.fromtimestamp(frozen_clock(), UTC).date().isoformat()
    assert result["values"] == [{"day": expected_day, "value": 26.0, "samples": 2}]


def test_tool_dispatch_rejects_unknown_or_unbounded_queries(db: Database, frozen_clock) -> None:
    dispatcher = ToolDispatcher(db, AppConfig(timezone="UTC"), clock=frozen_clock)
    with pytest.raises(ToolValidationError):
        dispatcher.dispatch("delete_everything", {})
    with pytest.raises(ToolValidationError):
        dispatcher.dispatch("get_sensor_history", {"sensor": "temp", "days": 999, "aggregate": "mean"})


class _FixedLLM:
    def __init__(self) -> None:
        self.turns = [
            ModelTurn(None, (ToolCall("call-1", "get_gas_events", {"days": 30}),)),
            ModelTurn("Gas history was retrieved from the database."),
        ]
        self.message_history: list[list[dict[str, object]]] = []

    def request_turn(self, messages, *, max_tokens: int, tools=None) -> ModelTurn:
        self.message_history.append([dict(item) for item in messages])
        return self.turns.pop(0)


def test_agent_runs_fixed_tool_sequence_and_sends_full_history(db: Database, frozen_clock) -> None:
    db.upsert_gas_event(GasEvent(int(frozen_clock()) - 100, int(frozen_clock()) - 50, 500, 450, "warn"))
    config = replace(AppConfig(timezone="UTC"), llm=LLMConfig(api_key="test-only"))
    dispatcher = ToolDispatcher(db, config, clock=frozen_clock)
    model = _FixedLLM()
    trace: list[str] = []
    agent = QueryAgent(dispatcher, model, config, clock=frozen_clock)  # type: ignore[arg-type]
    result = agent.ask(
        "Summarise the available household history.",
        on_tool_call=lambda name, _args: trace.append(name),
    )
    assert result.from_llm
    assert trace == ["get_gas_events"]
    assert result.answer == "Gas history was retrieved from the database."
    assert len(model.message_history) == 2
    assert any(message.get("role") == "tool" for message in model.message_history[1])


def test_agent_offline_keyword_router_still_queries_real_data(db: Database, frozen_clock) -> None:
    config = replace(AppConfig(timezone="UTC"), llm=LLMConfig(api_key=None))
    dispatcher = ToolDispatcher(db, config, clock=frozen_clock)
    agent = QueryAgent(dispatcher, _FixedLLM(), config, clock=frozen_clock)  # type: ignore[arg-type]
    result = agent.ask("Why was my bill high last week?")
    assert not result.from_llm
    assert result.fallback_reason == "no API key"
    assert result.trace[0].startswith("get_energy(")
    assert '"end_day": "2026-04-23"' in result.trace[0]
    assert "Measured ACS712 energy is not reporting" in result.answer


@pytest.mark.parametrize(
    "question",
    [
        "Does the propane cylinder smell odd?",
        "Are MQ-2 fumes dangerous?",
        "I notice an odour near the stove",
    ],
)
def test_offline_safety_synonyms_route_to_gas_and_state_hardware_behavior(
    question: str, db: Database, frozen_clock
) -> None:
    """Offline routing cannot omit gas history or the STM32 boundary for indirect wording."""

    config = replace(AppConfig(timezone="UTC"), llm=LLMConfig(api_key=None))
    agent = QueryAgent(
        ToolDispatcher(db, config, clock=frozen_clock),
        _FixedLLM(),  # type: ignore[arg-type]
        config,
        clock=frozen_clock,
    )

    result = agent.ask(question)

    assert result.trace[0].startswith("get_gas_events(")
    assert AGENT_GAS_SAFETY_STATEMENT in result.answer


def test_gas_safety_route_precedes_energy_words_and_never_calls_online_model(
    db: Database, frozen_clock
) -> None:
    """A mixed bill/cylinder question retains gas priority in offline and online paths."""

    offline_config = replace(AppConfig(timezone="UTC"), llm=LLMConfig(api_key=None))
    offline = QueryAgent(
        ToolDispatcher(db, offline_config, clock=frozen_clock),
        _FixedLLM(),  # type: ignore[arg-type]
        offline_config,
        clock=frozen_clock,
    ).ask("Did a propane odor affect my electricity bill?")
    assert offline.trace[0].startswith("get_gas_events(")

    online_config = replace(AppConfig(timezone="UTC"), llm=LLMConfig(api_key="test-only"))
    online_model = _FixedLLM()
    online = QueryAgent(
        ToolDispatcher(db, online_config, clock=frozen_clock),
        online_model,  # type: ignore[arg-type]
        online_config,
        clock=frozen_clock,
    ).ask("Does my MQ2 cylinder sensor smell indicate fumes?")
    assert not online.from_llm
    assert online.fallback_reason == "gas safety decisions bypass the LLM"
    assert AGENT_GAS_SAFETY_STATEMENT in online.answer
    assert online.trace[0].startswith("get_gas_events(")
    assert online_model.message_history == []


def test_simulated_gas_scenario_is_labelled_and_never_becomes_hardware_latch(
    db: Database, frozen_clock
) -> None:
    db.upsert_gas_event(
        GasEvent(
            int(frozen_clock()) - 100,
            int(frozen_clock()) - 50,
            900,
            700,
            "alarm",
            board_latched=True,
            source="sim",
        )
    )
    config = replace(AppConfig(timezone="UTC"), llm=LLMConfig(api_key=None))
    dispatcher = ToolDispatcher(db, config, clock=frozen_clock)
    tool_result = dispatcher.dispatch("get_gas_events", {"days": 30})
    assert tool_result["data_source"] == "sim"
    event = tool_result["events"][0]  # type: ignore[index]
    assert event["board_latched"] is False  # type: ignore[index]
    assert event["simulated_latch_scenario"] is True  # type: ignore[index]

    agent = QueryAgent(dispatcher, _FixedLLM(), config, clock=frozen_clock)  # type: ignore[arg-type]
    result = agent.ask("What happened with gas?")
    assert result.includes_simulated is True


def test_energy_tool_rejects_future_and_does_not_turn_single_samples_into_zero(
    db: Database, frozen_clock
) -> None:
    config = AppConfig(timezone="UTC")
    dispatcher = ToolDispatcher(db, config, clock=frozen_clock)
    today = datetime.fromtimestamp(frozen_clock(), UTC).date()
    tomorrow = today + timedelta(days=1)
    with pytest.raises(ToolValidationError, match="future"):
        dispatcher.dispatch(
            "get_energy",
            {"start_day": today.isoformat(), "end_day": tomorrow.isoformat()},
        )

    db.insert_readings(
        [
            Reading(int(frozen_clock()) - 5, "amps1", 1.0),
            Reading(int(frozen_clock()) - 5, "amps2", 1.0),
        ]
    )
    result = dispatcher.dispatch(
        "get_energy",
        {"start_day": today.isoformat(), "end_day": today.isoformat()},
    )
    assert result["values"][0]["measured_kwh"] is None  # type: ignore[index]


def test_sensor_tool_omits_legacy_minus_one_but_preserves_zero(
    db: Database, frozen_clock
) -> None:
    db.insert_readings(
        [
            Reading(int(frozen_clock()) - 2, "aqi", 0.0),
            Reading(int(frozen_clock()) - 1, "aqi", -1.0),
        ]
    )
    result = ToolDispatcher(
        db, AppConfig(timezone="UTC"), clock=frozen_clock
    ).dispatch("get_sensor_history", {"sensor": "aqi", "days": 1, "aggregate": "mean"})
    assert result["values"][0]["value"] == 0.0  # type: ignore[index]
    assert result["values"][0]["samples"] == 1  # type: ignore[index]


def test_sensor_history_prefers_board_without_mixing_simulated_samples(
    db: Database, frozen_clock
) -> None:
    now = int(frozen_clock())
    db.insert_readings(
        [
            Reading(now - 3, "temp", 100.0, "sim"),
            Reading(now - 2, "temp", 20.0, "board"),
            Reading(now - 1, "temp", 22.0, "board"),
        ]
    )

    result = ToolDispatcher(db, AppConfig(timezone="UTC"), clock=frozen_clock).dispatch(
        "get_sensor_history", {"sensor": "temp", "days": 1, "aggregate": "mean"}
    )

    assert result["data_source"] == "board"
    assert result["includes_simulated"] is False
    assert result["values"][0]["value"] == 21.0  # type: ignore[index]
    assert result["values"][0]["samples"] == 2  # type: ignore[index]


def test_energy_uses_one_board_timeline_for_current_and_relay_runtime(
    db: Database, frozen_clock
) -> None:
    now = int(frozen_clock())
    today = datetime.fromtimestamp(now, UTC).date()
    day_start = int(datetime.combine(today, datetime.min.time(), UTC).timestamp())
    config = replace(
        AppConfig(timezone="UTC"),
        energy=EnergyConfig(
            nominal_volts=100.0,
            max_gap_s=1_000,
            device_watts=(3_600.0, 1.0, 1.0, 1.0),
        ),
    )
    db.insert_readings(
        [
            Reading(now - 100, "amps1", 1.0, "board"),
            Reading(now, "amps1", 1.0, "board"),
            Reading(now - 100, "amps1", 10.0, "sim"),
            Reading(now, "amps1", 10.0, "sim"),
        ]
    )
    for source in ("board", "sim"):
        db.insert_relay_event(RelayEvent(day_start - 1, 0, False, "boot", source))
    db.insert_relay_event(RelayEvent(now - 100, 0, True, "voice", "board"))
    db.insert_relay_event(RelayEvent(now, 0, False, "voice", "board"))
    db.insert_relay_event(RelayEvent(now - 1_000, 0, True, "voice", "sim"))
    db.insert_relay_event(RelayEvent(now, 0, False, "voice", "sim"))

    result = ToolDispatcher(db, config, clock=frozen_clock).dispatch(
        "get_energy",
        {"start_day": today.isoformat(), "end_day": today.isoformat(), "group_by": "day"},
    )
    day = result["values"][0]  # type: ignore[index]

    assert result["data_source"] == "board"
    assert result["includes_simulated"] is False
    assert day["data_source"] == "board"  # type: ignore[index]
    assert day["measured_kwh"] == pytest.approx(0.0028)  # type: ignore[index]
    assert day["virtual_kwh"] == pytest.approx(0.1)  # type: ignore[index]
    assert result["reported_days"] == 1
    assert result["measured_total_kwh"] == pytest.approx(0.0028)
    assert result["measured_daily_mean_kwh"] == pytest.approx(0.0028)
    assert result["highest_measured_day"] == today.isoformat()
    assert result["highest_measured_kwh"] == pytest.approx(0.0028)
    assert result["virtual_total_kwh"] == pytest.approx(0.1)


def test_event_tools_prefer_board_rows_over_simulated_rows(
    db: Database, frozen_clock
) -> None:
    now = int(frozen_clock())
    db.insert_relay_event(RelayEvent(now - 20, 0, True, "voice", "sim"))
    db.insert_relay_event(RelayEvent(now - 10, 1, True, "voice", "board"))
    db.upsert_gas_event(GasEvent(now - 200, now - 150, 900, 700, "alarm", source="sim"))
    db.upsert_gas_event(GasEvent(now - 100, now - 50, 500, 450, "warn", source="board"))
    dispatcher = ToolDispatcher(db, AppConfig(timezone="UTC"), clock=frozen_clock)

    relays = dispatcher.dispatch("get_relay_events", {"days": 1})
    gases = dispatcher.dispatch("get_gas_events", {"days": 1})

    assert relays["data_source"] == "board"
    assert relays["includes_simulated"] is False
    assert [item["source"] for item in relays["events"]] == ["board"]  # type: ignore[index]
    assert gases["data_source"] == "board"
    assert gases["includes_simulated"] is False
    assert [item["source"] for item in gases["events"]] == ["board"]  # type: ignore[index]


def test_daily_rollup_reports_its_single_persisted_source(
    db: Database, frozen_clock
) -> None:
    day = datetime.fromtimestamp(frozen_clock(), UTC).date().isoformat()
    db.execute(
        "INSERT INTO daily_rollup(day,kwh,includes_sim) VALUES (?,?,?)",
        (day, 1.25, 1),
    )

    result = ToolDispatcher(db, AppConfig(timezone="UTC"), clock=frozen_clock).dispatch(
        "get_daily_rollup", {"day": day}
    )

    assert result["data_source"] == "sim"
    assert result["includes_simulated"] is True


class _TooManyCallsLLM:
    def request_turn(self, messages, *, max_tokens: int, tools=None) -> ModelTurn:
        calls = tuple(
            ToolCall(f"call-{index}", "get_gas_events", {"days": 1})
            for index in range(100)
        )
        return ModelTurn(None, calls)


def test_agent_caps_total_tool_calls_even_with_many_in_one_turn(
    db: Database, frozen_clock
) -> None:
    config = replace(
        AppConfig(timezone="UTC"),
        llm=LLMConfig(api_key="test-only", max_tool_iterations=3),
    )
    agent = QueryAgent(
        ToolDispatcher(db, config, clock=frozen_clock),
        _TooManyCallsLLM(),  # type: ignore[arg-type]
        config,
        clock=frozen_clock,
    )
    result = agent.ask("Investigate the available household history.")
    assert len(result.trace) == 3
    assert result.fallback_reason == "tool iteration cap reached"


class _UngroundedLLM:
    def request_turn(self, messages, *, max_tokens: int, tools=None) -> ModelTurn:
        return ModelTurn("Your bill was high.")


def test_agent_rejects_first_turn_prose_without_tool_grounding(
    db: Database, frozen_clock
) -> None:
    config = replace(AppConfig(timezone="UTC"), llm=LLMConfig(api_key="test-only"))
    agent = QueryAgent(
        ToolDispatcher(db, config, clock=frozen_clock),
        _UngroundedLLM(),  # type: ignore[arg-type]
        config,
        clock=frozen_clock,
    )
    result = agent.ask("Why was my bill high last week?")
    assert not result.from_llm
    assert result.trace[0].startswith("get_energy(")
    assert result.fallback_reason == "model answered without tool grounding"
