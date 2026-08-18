"""LLM prompts and deterministic offline narration for QNova."""

from qnova.llm.fallbacks import agent_fallback, energy_fallback, gas_fallback, summary_fallback
from qnova.llm.prompts import (
    SYSTEM_PROMPT,
    agent_prompt,
    agent_tool_prompt,
    energy_prompt,
    gas_prompt,
    summary_prompt,
)

__all__ = [
    "SYSTEM_PROMPT",
    "agent_fallback",
    "agent_prompt",
    "agent_tool_prompt",
    "energy_fallback",
    "energy_prompt",
    "gas_fallback",
    "gas_prompt",
    "summary_fallback",
    "summary_prompt",
]
