from __future__ import annotations

import httpx

from qnova.config import LLMConfig
from qnova.llm.client import LLMClient, unexpected_numbers, verify_numbers


def test_guard_accepts_numbers_supplied_in_facts() -> None:
    facts = {"units": 1234, "cost": 456.78, "day": "2026-08-18"}
    assert verify_numbers("Usage was 1,234 units and cost ₹456.78 on 2026-08-18.", facts)


def test_guard_rejects_an_invented_figure() -> None:
    facts = {"units": 120.0}
    assert not verify_numbers("Usage was 120 units and the saving is ₹99.", facts)
    assert unexpected_numbers("Usage was 120 units and the saving is ₹99.", facts) == [99.0]


def test_guard_tolerates_display_rounding() -> None:
    assert verify_numbers("The projection is 12.3 units.", {"projected_units": 12.345})


def test_guard_catches_unit_suffix_scientific_decimal_and_spelled_numbers() -> None:
    facts = {"event_count": 2}
    for response in ("Level reached 999ppm.", "Delta was .5.", "Estimate is 1e6.", "There were three events."):
        assert not verify_numbers(response, facts), response
    assert verify_numbers("There were two events.", facts)
    assert verify_numbers("The threshold is one hundred ppm.", {"threshold": 100})
    assert not verify_numbers("Saving is 1 rupee.", {"get_energy_1": {"available": False}})


def test_labels_and_implicit_arithmetic_cannot_authorize_invented_numbers() -> None:
    """Hardware names and prose labels are not quantitative fact leaves."""

    assert not verify_numbers(
        "Save 712 units.", {"measured_label": "ACS712 current integration"}
    )
    assert not verify_numbers(
        "Gas is 32 ppm.", {"safety_boundary": "STM32 hardware"}
    )
    for response in ("Save half a unit.", "Save a dozen units.", "Usage doubled."):
        assert not verify_numbers(response, {}), response
    assert verify_numbers(
        "Report date is 2026-08-18 at 08:30:00.",
        {"day": "2026-08-18", "first_activity": "08:30:00"},
    )


def test_generate_falls_back_when_guard_rejects_response() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "Saving is 99."}}]})

    config = LLMConfig(api_key="test-only", max_retries=0)
    client = LLMClient(config, client=httpx.Client(transport=httpx.MockTransport(handler)))
    result = client.generate(
        [{"role": "user", "content": "report"}],
        {"saving": 10},
        "Template saving is 10.",
        max_tokens=100,
    )
    assert result.body == "Template saving is 10."
    assert not result.from_llm
    assert result.fallback_reason == "numeric guard rejected response"


def test_generate_falls_back_without_key_and_never_calls_network() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("network must not be called without a key")

    client = LLMClient(LLMConfig(api_key=None), client=httpx.Client(transport=httpx.MockTransport(handler)))
    result = client.generate([], {}, "Offline report.", max_tokens=50)
    assert result.body == "Offline report."
    assert result.fallback_reason == "no API key"


def test_network_error_retries_once_then_falls_back() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("offline")

    client = LLMClient(
        LLMConfig(api_key="test-only", max_retries=1),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda _delay: None,
        jitter=lambda _low, _high: 0,
    )
    result = client.generate([], {}, "Offline report.", max_tokens=50)
    assert calls == 2
    assert not result.from_llm
    assert "request failed" in (result.fallback_reason or "")
