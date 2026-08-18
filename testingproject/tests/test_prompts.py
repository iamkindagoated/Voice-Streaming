"""Tests for auditable feature prompts and compact facts serialization."""

from __future__ import annotations

from qnova.llm.prompts import (
    SYSTEM_PROMPT,
    agent_prompt,
    agent_tool_prompt,
    energy_prompt,
    gas_prompt,
    summary_prompt,
)


def test_shared_system_prompt_enforces_numeric_and_safety_boundaries() -> None:
    """All feature calls share the same arithmetic, safety, history, and India constraints."""

    assert "Every number you use MUST come from the FACTS block" in SYSTEM_PROMPT
    assert "Never compute, estimate" in SYSTEM_PROMPT
    assert "You do not detect hazards" in SYSTEM_PROMPT
    assert "hardware threshold" in SYSTEM_PROMPT
    assert "insufficient history" in SYSTEM_PROMPT
    assert "Indian rupees" in SYSTEM_PROMPT and "₹1,234" in SYSTEM_PROMPT
    assert '"units"' in SYSTEM_PROMPT and "EB bill" in SYSTEM_PROMPT


def test_prompt_messages_use_chat_roles_and_compact_sorted_json() -> None:
    """Stable compact serialization keeps caches auditable and prompt payloads small."""

    messages = gas_prompt({"z_value": 2, "a_value": 1})

    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1]["role"] == "user"
    assert 'FACTS\n{"a_value":1,"z_value":2}\n\nTASK\n' in messages[1]["content"]


def test_gas_prompt_requests_ranked_explanations_and_insufficient_data_honesty() -> None:
    """Gas narration interprets hardware-reported history rather than detecting a leak."""

    task = gas_prompt({})[1]["content"]

    assert "one-line assessment" in task
    assert "rank" in task and "confirm or rule out" in task
    assert "under seven days" in task and "fewer than three events" in task
    assert "STM32 already reported" in task
    assert "never decide whether a leak or alarm exists" in task


def test_energy_prompt_preserves_estimate_labels_and_precomputed_advice_numbers() -> None:
    """The energy task distinguishes meters and forbids arithmetic delegation."""

    task = energy_prompt({})[1]["content"]

    assert "measured ACS712 estimate" in task
    assert "virtual switched-device estimate" in task
    assert "without recomputing anything" in task
    assert "at most three supplied advice items" in task
    assert "preserving every supplied units and rupee figure exactly" in task
    assert "deterministic AC recommendation" in task


def test_summary_prompt_caps_length_and_forbids_manufactured_significance() -> None:
    """Daily narration is explicitly concise, availability-aware, and salience-first."""

    task = summary_prompt({})[1]["content"]

    assert "at most 200 words" in task
    assert "Lead with the most notable supplied fact" in task
    assert "If nothing notable happened, say so briefly" in task
    assert "do not manufacture significance" in task


def test_agent_prompt_contains_question_and_deterministic_gas_instruction() -> None:
    """The final agent answer remains grounded in accumulated structured results."""

    messages = agent_prompt("Why was my bill high?", {"weekly_units": 22.0})
    task = messages[1]["content"]

    assert "Why was my bill high?" in task
    assert 'FACTS\n{"weekly_units":22.0}' in task
    assert "Use only the gathered FACTS" in task
    assert "deterministic STM32 thresholds" in task
    assert "do not reason about whether an alarm should fire" in task


def test_reporting_prompts_do_not_embed_api_sampling_parameters() -> None:
    """Temperature and token caps remain client settings, not prompt text."""

    combined = "\n".join(
        prompt({})[1]["content"] for prompt in (gas_prompt, energy_prompt, summary_prompt)
    )
    assert "temperature=0.3" not in combined


def test_agent_tool_prompt_requires_read_only_grounding() -> None:
    task = agent_tool_prompt("Why was my bill high?")[1]["content"]
    assert "use one or more provided read-only tools" in task
    assert "outside its schema" in task
    assert "deterministic STM32 thresholds" in task
