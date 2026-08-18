"""Minimal OpenAI HTTPS client with retries, provenance, and a conservative numeric guard."""

from __future__ import annotations

import json
import logging
import math
import random
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import cast

import httpx

from qnova.config import LLMConfig
from qnova.models import ModelTurn, NarrativeResult, ToolCall

LOGGER = logging.getLogger(__name__)
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
NUMBER_PATTERN = re.compile(
    r"(?<![\d.])[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)"
    r"(?:[eE][-+]?\d+)?(?!\d)"
)
_SMALL_NUMBERS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALES = {"thousand": 1_000, "lakh": 100_000, "million": 1_000_000, "crore": 10_000_000}
_STRUCTURED_TIME = re.compile(
    r"^(?:\d{4}-(?:\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
    r"(?:Z|[+-]\d{2}:\d{2})?)?|W\d{2})|\d{2}:\d{2}(?::\d{2})?)$"
)
_IMPLICIT_QUANTITY = re.compile(
    r"\b(?:half|halves|quarter|quarters|dozen|dozens|twice|double|doubled|"
    r"triple|tripled|thrice)\b",
    re.IGNORECASE,
)


class LLMError(RuntimeError):
    """Base class for errors that must trigger deterministic fallback behavior."""


class MissingAPIKeyError(LLMError):
    """Raised when no OpenAI key is configured in the environment."""


class MalformedLLMResponseError(LLMError):
    """Raised when the API response cannot be interpreted safely."""


class NumericGuardError(LLMError):
    """Raised when model prose contains a number absent from computed facts."""


def _numbers_in_text(text: str) -> list[tuple[float, int]]:
    result: list[tuple[float, int]] = []
    for match in NUMBER_PATTERN.finditer(text):
        token = match.group(0).replace(",", "")
        mantissa = re.split("[eE]", token, maxsplit=1)[0]
        decimals = len(mantissa.rsplit(".", 1)[1]) if "." in mantissa else 0
        result.append((float(token), decimals))
    result.extend(_word_numbers(text))
    return result


def _word_numbers(text: str) -> list[tuple[float, int]]:
    """Extract common English/Indian cardinal phrases so spelling cannot bypass the guard."""

    result: list[tuple[float, int]] = []
    total = current = 0
    active = complex_phrase = False

    def flush() -> None:
        nonlocal total, current, active, complex_phrase
        if active:
            result.append((float(total + current), 0))
        total = current = 0
        active = complex_phrase = False

    for match in re.finditer(r"[A-Za-z]+", text.lower()):
        word = match.group(0)
        if word in _SMALL_NUMBERS:
            current += _SMALL_NUMBERS[word]
            active = True
        elif word in _TENS:
            current += _TENS[word]
            active = True
        elif word == "hundred":
            current = max(1, current) * 100
            active = complex_phrase = True
        elif word in _SCALES:
            total += max(1, current) * _SCALES[word]
            current = 0
            active = complex_phrase = True
        elif word == "and" and active and complex_phrase:
            continue
        else:
            flush()
    flush()
    return result


def _fact_numbers(value: object) -> list[float]:
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        number = float(value)
        return [number] if math.isfinite(number) else []
    if isinstance(value, str):
        # Domain facts carry quantities as typed leaves. Only ISO/local time strings
        # are allowed to contribute digits; labels such as ACS712 or STM32 cannot.
        if _STRUCTURED_TIME.fullmatch(value.strip()) is not None:
            return [number for number, _places in _numbers_in_text(value)]
        return []
    if isinstance(value, Mapping):
        return [number for item in value.values() for number in _fact_numbers(item)]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [number for item in value for number in _fact_numbers(item)]
    return []


def _matches_fact(value: float, decimals: int, allowed: Sequence[float]) -> bool:
    for fact in allowed:
        tolerance = max(1e-9, abs(fact) * 1e-9)
        if math.isclose(value, fact, rel_tol=0.0, abs_tol=tolerance):
            return True
        if math.isclose(value, round(fact, decimals), rel_tol=0.0, abs_tol=10 ** (-(decimals + 3))):
            return True
    return False


def verify_numbers(response: str, facts: Mapping[str, object]) -> bool:
    """Verify every numeric token in prose exists in facts, allowing display rounding."""

    if _IMPLICIT_QUANTITY.search(response) is not None:
        return False
    allowed = _fact_numbers(facts)
    return all(_matches_fact(value, places, allowed) for value, places in _numbers_in_text(response))


def unexpected_numbers(response: str, facts: Mapping[str, object]) -> list[float]:
    """Return response numbers that failed verification for audit logging and tests."""

    allowed = _fact_numbers(facts)
    result = [
        value
        for value, places in _numbers_in_text(response)
        if not _matches_fact(value, places, allowed)
    ]
    if _IMPLICIT_QUANTITY.search(response) is not None and not result:
        result.append(math.nan)
    return result


class LLMClient:
    """Call Chat Completions over HTTPS while keeping all fallbacks local and deterministic."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._client = client or httpx.Client(timeout=config.timeout_s)
        self._owns_client = client is None
        self._sleep, self._jitter, self._monotonic = sleep, jitter, monotonic

    def close(self) -> None:
        """Close the internally-created HTTP connection pool."""

        if self._owns_client:
            self._client.close()

    def generate(
        self,
        messages: Sequence[Mapping[str, object]],
        facts: Mapping[str, object],
        fallback: str,
        *,
        max_tokens: int,
        max_words: int | None = None,
    ) -> NarrativeResult:
        """Generate guarded prose or return the supplied deterministic template on any failure."""

        started = self._monotonic()
        try:
            turn = self.request_turn(messages, max_tokens=max_tokens)
            if not turn.text:
                raise MalformedLLMResponseError("response contained no text")
            if max_words is not None and len(turn.text.split()) > max_words:
                raise MalformedLLMResponseError(f"response exceeded {max_words}-word limit")
            if not verify_numbers(turn.text, facts):
                raise NumericGuardError(f"invented numbers: {unexpected_numbers(turn.text, facts)}")
            return NarrativeResult(turn.text, True, self.config.model, self._monotonic() - started)
        except (LLMError, httpx.HTTPError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            reason = _fallback_reason(exc)
            LOGGER.warning("LLM fallback used: %s", reason)
            return NarrativeResult(fallback, False, None, self._monotonic() - started, reason)

    def request_turn(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        max_tokens: int,
        tools: Sequence[Mapping[str, object]] | None = None,
    ) -> ModelTurn:
        """Request one model turn; callers must catch ``LLMError`` and apply a local fallback."""

        if not self.config.api_key:
            raise MissingAPIKeyError("no API key")
        payload: dict[str, object] = {
            "model": self.config.model,
            "messages": [dict(message) for message in messages],
            "temperature": self.config.temperature,
            "max_completion_tokens": max_tokens,
            "reasoning_effort": "none",
        }
        if tools:
            payload["tools"] = [dict(tool) for tool in tools]
            payload["tool_choice"] = "auto"
        response = self._post_with_retry(payload)
        return _parse_turn(response)

    def _post_with_retry(self, payload: Mapping[str, object]) -> Mapping[str, object]:
        headers = {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}
        for attempt in range(self.config.max_retries + 1):
            try:
                response = self._client.post(OPENAI_CHAT_URL, headers=headers, json=payload, timeout=self.config.timeout_s)
                response.raise_for_status()
                parsed = response.json()
                if not isinstance(parsed, dict):
                    raise MalformedLLMResponseError("response root was not an object")
                return cast(Mapping[str, object], parsed)
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                if attempt >= self.config.max_retries:
                    raise LLMError(f"OpenAI request failed: {type(exc).__name__}") from exc
                self._sleep(self._jitter(0.15, 0.35) * (2**attempt))
        raise RuntimeError("unreachable OpenAI retry state")


def _parse_turn(response: Mapping[str, object]) -> ModelTurn:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise MalformedLLMResponseError("missing choices")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise MalformedLLMResponseError("missing assistant message")
    content = message.get("content")
    text = content.strip() if isinstance(content, str) and content.strip() else None
    raw_calls = message.get("tool_calls", [])
    if not isinstance(raw_calls, list):
        raise MalformedLLMResponseError("tool_calls was not an array")
    calls = tuple(_parse_tool_call(item) for item in raw_calls)
    return ModelTurn(text, calls)


def _parse_tool_call(value: object) -> ToolCall:
    if not isinstance(value, dict) or not isinstance(value.get("function"), dict):
        raise MalformedLLMResponseError("malformed tool call")
    function = value["function"]
    name, raw_arguments = function.get("name"), function.get("arguments", "{}")
    if not isinstance(name, str) or not isinstance(raw_arguments, str):
        raise MalformedLLMResponseError("malformed tool function")
    arguments = json.loads(raw_arguments)
    if not isinstance(arguments, dict):
        raise MalformedLLMResponseError("tool arguments were not an object")
    return ToolCall(str(value.get("id", "")), name, cast(dict[str, object], arguments))


def _fallback_reason(exc: Exception) -> str:
    if isinstance(exc, MissingAPIKeyError):
        return "no API key"
    if isinstance(exc, NumericGuardError):
        return "numeric guard rejected response"
    if isinstance(exc, httpx.TimeoutException):
        return "API timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return str(exc) or type(exc).__name__
