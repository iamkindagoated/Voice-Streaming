"""Bounded tool-calling loop with deterministic offline routing and final numeric guard."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timedelta

from qnova.agent.tools import TOOL_SCHEMAS, ToolDispatcher, ToolValidationError
from qnova.config import AppConfig
from qnova.features.common import local_date
from qnova.llm.client import LLMClient, LLMError, unexpected_numbers, verify_numbers
from qnova.llm.fallbacks import (
    AGENT_GAS_SAFETY_STATEMENT,
    agent_fallback,
    is_gas_safety_question,
)
from qnova.llm.prompts import agent_tool_prompt
from qnova.models import ModelTurn, ToolCall

LOGGER = logging.getLogger(__name__)
@dataclass(frozen=True, slots=True)
class AgentResult:
    """A grounded answer plus the visible read-only tool trace and provenance."""

    answer: str
    trace: tuple[str, ...]
    from_llm: bool
    includes_simulated: bool = False
    fallback_reason: str | None = None


class QueryAgent:
    """Answer household questions through a capped sequence of read-only tools."""

    def __init__(
        self,
        dispatcher: ToolDispatcher,
        llm_client: LLMClient,
        config: AppConfig,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.dispatcher, self.llm_client, self.config, self.clock = dispatcher, llm_client, config, clock

    def ask(
        self,
        question: str,
        *,
        on_tool_call: Callable[[str, Mapping[str, object]], None] | None = None,
    ) -> AgentResult:
        """Run the full-history loop or a deterministic keyword route when offline."""

        # A safety question is never sent to a model. The agent can show recorded
        # history, but only the STM32 flag is allowed to represent a live alarm.
        if is_gas_safety_question(question):
            return self._offline(
                question,
                on_tool_call,
                "gas safety decisions bypass the LLM",
            )
        if not self.config.llm.api_key:
            return self._offline(question, on_tool_call, "no API key")
        messages: list[dict[str, object]] = [dict(item) for item in agent_tool_prompt(question)]
        gathered: dict[str, object] = {}
        trace: list[str] = []
        tool_calls_used = 0
        while tool_calls_used < self.config.llm.max_tool_iterations:
            try:
                turn = self.llm_client.request_turn(messages, max_tokens=500, tools=TOOL_SCHEMAS)
            except (LLMError, ValueError, TypeError, KeyError) as exc:
                LOGGER.warning("Agent LLM fallback used: %s", exc)
                if not gathered:
                    return self._offline(question, on_tool_call, str(exc))
                return self._fallback(question, gathered, trace, str(exc))
            if turn.tool_calls:
                remaining = self.config.llm.max_tool_iterations - tool_calls_used
                executed = self._run_calls(
                    turn, messages, gathered, trace, on_tool_call, remaining
                )
                tool_calls_used += executed
                if executed < len(turn.tool_calls):
                    gathered["iteration_cap_reached"] = True
                    return self._fallback(question, gathered, trace, "tool iteration cap reached")
                if tool_calls_used == self.config.llm.max_tool_iterations:
                    return self._answer_after_cap(question, messages, gathered, trace)
                continue
            if turn.text:
                if not gathered:
                    return self._offline(
                        question,
                        on_tool_call,
                        "model answered without tool grounding",
                    )
                return self._finish(question, turn.text, gathered, trace)
            return self._fallback(question, gathered, trace, "model returned no text or tools")
        gathered["iteration_cap_reached"] = True
        return self._fallback(question, gathered, trace, "tool iteration cap reached")

    def _answer_after_cap(
        self,
        question: str,
        messages: list[dict[str, object]],
        gathered: dict[str, object],
        trace: list[str],
    ) -> AgentResult:
        """Permit one tool-free final turn after the maximum number of read-only calls."""

        try:
            turn = self.llm_client.request_turn(messages, max_tokens=500)
        except (LLMError, ValueError, TypeError, KeyError) as exc:
            return self._fallback(question, gathered, trace, str(exc))
        if turn.text and not turn.tool_calls:
            return self._finish(question, turn.text, gathered, trace)
        gathered["iteration_cap_reached"] = True
        return self._fallback(question, gathered, trace, "tool iteration cap reached")

    def _run_calls(
        self,
        turn: ModelTurn,
        messages: list[dict[str, object]],
        gathered: dict[str, object],
        trace: list[str],
        callback: Callable[[str, Mapping[str, object]], None] | None,
        limit: int,
    ) -> int:
        selected = turn.tool_calls[:limit]
        messages.append(_assistant_tool_message(selected))
        for call in selected:
            if callback is not None:
                callback(call.name, call.arguments)
            trace.append(f"{call.name}({json.dumps(call.arguments, sort_keys=True)})")
            try:
                result = self.dispatcher.dispatch(call.name, call.arguments)
            except (ToolValidationError, ValueError) as exc:
                result = {"error": str(exc)}
            key = f"{call.name}_{len(gathered) + 1}"
            gathered[key] = result
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, sort_keys=True, separators=(",", ":")),
            })
        return len(selected)

    def _finish(
        self,
        question: str,
        text: str,
        gathered: Mapping[str, object],
        trace: list[str],
    ) -> AgentResult:
        if not verify_numbers(text, gathered):
            LOGGER.warning("Agent numeric guard rejected: %s", unexpected_numbers(text, gathered))
            return self._fallback(question, gathered, trace, "numeric guard rejected response")
        answer = (
            f"{AGENT_GAS_SAFETY_STATEMENT}\n\n{text}"
            if is_gas_safety_question(question) else text
        )
        return AgentResult(answer, tuple(trace), True, _includes_simulated(gathered))

    def _offline(
        self,
        question: str,
        callback: Callable[[str, Mapping[str, object]], None] | None,
        reason: str,
    ) -> AgentResult:
        calls = self._keyword_route(question)
        gathered: dict[str, object] = {}
        trace: list[str] = []
        for name, arguments in calls:
            if callback is not None:
                callback(name, arguments)
            trace.append(f"{name}({json.dumps(arguments, sort_keys=True)})")
            try:
                gathered[f"{name}_{len(gathered) + 1}"] = self.dispatcher.dispatch(name, arguments)
            except (ToolValidationError, ValueError) as exc:
                gathered[f"{name}_{len(gathered) + 1}"] = {"error": str(exc)}
        return self._fallback(question, gathered, trace, reason)

    def _keyword_route(self, question: str) -> list[tuple[str, dict[str, object]]]:
        lower = question.lower()
        today = local_date(int(self.clock()), self.config.timezone)
        start = today - timedelta(days=6)
        if is_gas_safety_question(question):
            return [("get_gas_events", {"days": 30})]
        if any(word in lower for word in ("bill", "energy", "electric", "units", "cost")):
            end = today
            if "last week" in lower:
                end = today - timedelta(days=1)
                start = end - timedelta(days=6)
            return [("get_energy", {"start_day": start.isoformat(), "end_day": end.isoformat(), "group_by": "day"})]
        if any(word in lower for word in ("weather", "outside", "forecast")):
            return [("get_weather", {"when": "forecast"})]
        if any(word in lower for word in ("relay", "light", "lamp", "switch")):
            return [("get_relay_events", {"days": 7})]
        sensor = next((item for item in ("temp", "hum", "lpg", "aqi", "amps1", "amps2", "watts") if item in lower), None)
        if sensor is not None:
            return [("get_sensor_history", {"sensor": sensor, "days": 7, "aggregate": "mean"})]
        return [("get_daily_rollup", {"day": (today - timedelta(days=1)).isoformat()})]

    @staticmethod
    def _fallback(
        question: str,
        gathered: Mapping[str, object],
        trace: list[str],
        reason: str,
    ) -> AgentResult:
        LOGGER.warning("Agent fallback used: %s", reason)
        return AgentResult(
            agent_fallback(gathered, question),
            tuple(trace),
            False,
            _includes_simulated(gathered),
            reason,
        )


def _assistant_tool_message(calls: tuple[ToolCall, ...]) -> dict[str, object]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, sort_keys=True, separators=(",", ":")),
                },
            }
            for call in calls
        ],
    }


def _includes_simulated(value: object) -> bool:
    if isinstance(value, Mapping):
        if value.get("includes_simulated") is True:
            return True
        return any(_includes_simulated(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_includes_simulated(item) for item in value)
    return False
