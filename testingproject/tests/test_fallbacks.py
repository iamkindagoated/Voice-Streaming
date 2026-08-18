"""Tests for complete deterministic narration when network or keys are unavailable."""

from __future__ import annotations

import pytest

from qnova.llm.fallbacks import (
    AGENT_GAS_SAFETY_STATEMENT,
    agent_fallback,
    energy_fallback,
    gas_fallback,
    is_gas_safety_question,
    summary_fallback,
)


def test_every_fallback_renders_with_empty_facts() -> None:
    """Missing optional facts produce availability language rather than exceptions or zeroes."""

    outputs = (
        gas_fallback({}),
        energy_fallback({}),
        summary_fallback({}),
        agent_fallback({}),
    )
    assert all(output.strip() for output in outputs)
    assert "0 ppm" not in outputs[0]
    assert "₹0" not in outputs[1]
    assert "No reportable measurements" in outputs[2]
    assert "No verified tool data" in outputs[3]


def test_gas_fallback_covers_computed_facts_hardware_boundary_and_remedies() -> None:
    """The gas template explains reported state without claiming it detected the hazard."""

    output = gas_fallback(
        {
            "current_state": "alarm",
            "current_ppm": 845.0,
            "board_latched": True,
            "baseline_now": 182.0,
            "drift_pct": 6.5,
            "peak_hours": [7, 19],
            "event_count": 2,
            "longest_event_s": 90,
            "total_excursion_s": 150,
            "sufficient_history": False,
        }
    )

    assert "845 ppm" in output
    assert "182 ppm" in output
    assert "6.5%" in output and "upward" in output
    assert "7, 19" in output
    assert "2 recorded gas events" in output
    assert "STM32 latched" in output
    assert "neither decided nor delayed" in output
    assert "insufficient" in output
    assert "qualified LPG technician" in output


def test_stale_gas_value_is_not_presented_as_current() -> None:
    """A supplied stale ppm remains hidden behind an explicit stale marker."""

    output = gas_fallback({"current_state": "stale", "current_ppm": 777.0})

    assert "stale" in output
    assert "777" not in output


def test_energy_fallback_labels_both_estimates_and_preserves_ranked_advice() -> None:
    """Offline energy output keeps coverage caveats, projections, rupees, and AC advice."""

    output = energy_fallback(
        {
            "measured_kwh": 18.4,
            "virtual_kwh": 3.2,
            "units_so_far": 43.5,
            "daily_mean": 2.1,
            "projected_units": 126.0,
            "range_low": 118.0,
            "range_high": 134.0,
            "projected_cost_rupees": 734.5,
            "projection_method": "weekday_weighted",
            "projection_confidence": "high",
            "next_boundary": 150.0,
            "units_to_next_slab": 23.5,
            "marginal_saving_rupees": 210.0,
            "advice": [
                {
                    "title": "Switch the lamp off overnight",
                    "saving_kwh": 4.5,
                    "saving_rupees": 51.75,
                    "evidence": "Night runtime was repeatedly observed.",
                }
            ],
            "ac_recommendation": {
                "decision": "OPEN_WINDOWS",
                "reason": "Outdoor air is cooler than indoor air.",
            },
        }
    )

    assert "Measured ACS712" in output and "18.4 units" in output
    assert "Virtual metering" in output and "3.2 units" in output
    assert "unswitched household loads" in output
    assert "weekday_weighted" in output and "high" in output
    assert "₹210" in output
    assert "Switch the lamp off overnight" in output and "₹51.75" in output
    assert "OPEN_WINDOWS" in output


def test_summary_fallback_is_short_and_omits_absent_sections() -> None:
    """The daily template leads with supplied significance and remains within its cap."""

    output = summary_fallback(
        {
            "most_notable": "The hardware-recorded gas event was the day's main exception.",
            "gas_event_count": 1,
            "gas_peak_ppm": 810.0,
            "measured_kwh": 4.25,
            "virtual_kwh": 0.8,
            "cost_rupees": 31.5,
            "temp_min_c": 25.0,
            "temp_max_c": 31.0,
            "vibration_trip_count": 0,
            "relay_switch_count": 6,
            "forecast_high_c": 33.0,
            "tomorrow_ac_recommendation": "WAIT_UNTIL",
        }
    )

    body = output.split("\n\n", maxsplit=1)[1]
    assert body.startswith("The hardware-recorded gas event")
    assert "810 ppm" in output
    assert "measured circuits used 4.25 units" in output
    assert "switched-device virtual metering recorded 0.8 units" in output
    assert "WAIT_UNTIL" in output
    assert "humidity" not in output.lower()
    assert len(output.split()) <= 200


def test_agent_fallback_returns_only_gathered_values_and_hardware_safety_context() -> None:
    """Offline open-ended queries expose tool data and retain the gas safety boundary."""

    output = agent_fallback(
        {"event_count": 2, "peak_ppm": 805.0},
        "Did the LPG leak alarm decide to cut power?",
    )

    assert "event_count: 2" in output
    assert "peak_ppm: 805" in output
    assert "STM32 hardware thresholds" in output
    assert "No additional inference" in output


@pytest.mark.parametrize(
    "question",
    [
        "Is propane escaping?",
        "The LPG cylinder smells odd",
        "Check the MQ-2 please",
        "Is MQ2 reporting fumes?",
        "There is a strange odor",
        "I notice an odour near the stove",
        "The room smells smoky",
    ],
)
def test_gas_safety_classifier_and_fallback_cover_household_wording(question: str) -> None:
    """Every supported synonym receives the deterministic hardware-threshold statement."""

    assert is_gas_safety_question(question)
    assert AGENT_GAS_SAFETY_STATEMENT in agent_fallback({}, question)


def test_gas_safety_classifier_uses_words_not_incidental_substrings() -> None:
    """Broad safety matching does not classify unrelated words containing short tokens."""

    assert not is_gas_safety_question("Compare my Vegas holiday electricity cost")


def test_fallbacks_never_read_or_echo_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Templates are pure fact renderers and remain independent of API configuration."""

    secret = "must-not-appear-in-template"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setenv("OPENWEATHER_API_KEY", secret)
    assert secret not in gas_fallback({"current_state": "normal"})
    assert secret not in energy_fallback({"projection_confidence": "low"})
    assert secret not in summary_fallback({"most_notable": "Nothing unusual was recorded."})
