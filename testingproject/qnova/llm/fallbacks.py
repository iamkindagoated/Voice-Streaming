"""Deterministic offline report renderers built only from supplied facts."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence

_MISSING = object()
_MAX_SUMMARY_WORDS = 200
AGENT_GAS_SAFETY_STATEMENT = (
    "Gas alarms and relay cutoff are controlled by deterministic STM32 hardware "
    "thresholds, independent of this answer."
)
_GAS_SAFETY_PATTERN = re.compile(
    r"\b(?:gas|lpg|leaks?|alarms?|propane|cylinders?|mq[\s-]?2|fumes?|"
    r"odou?rs?|smells?|smoke)\b",
    re.IGNORECASE,
)


def is_gas_safety_question(question: str) -> bool:
    """Conservatively identify wording that may concern household gas safety."""

    return _GAS_SAFETY_PATTERN.search(question) is not None


def _first(facts: Mapping[str, object], *keys: str) -> object:
    for key in keys:
        if key in facts:
            return facts[key]
    return _MISSING


def _number(value: object) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    if isinstance(value, int) or float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _measure(value: object, unit: str) -> str | None:
    rendered = _number(value)
    return None if rendered is None else f"{rendered} {unit}"


def _text(value: object) -> str | None:
    if value is _MISSING or value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _number(value)
    return None


def _sequence(value: object) -> Sequence[object] | None:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return value
    return None


def _gas_current(facts: Mapping[str, object]) -> str:
    state = (_text(_first(facts, "current_state", "gas_state")) or "").lower()
    ppm = _measure(_first(facts, "current_ppm", "lpg_ppm"), "ppm")
    if not state:
        return "Current LPG status is unavailable."
    if state in {"not_reporting", "not reporting", "unavailable"}:
        return "The LPG sensor is not reporting."
    if state == "stale":
        return "The latest LPG sample is stale, so it is not presented as a current reading."
    label = {"warn": "elevated", "alarm": "in the alarm band"}.get(state, state)
    return f"Current LPG status is {label}{f' at {ppm}' if ppm else ''}."


def _gas_baseline(facts: Mapping[str, object]) -> str:
    baseline = _measure(_first(facts, "baseline_now", "baseline_now_ppm"), "ppm")
    if baseline is None:
        return "A current LPG baseline is not available."
    return f"The non-excursion baseline for the latest available day is {baseline}."


def _gas_drift(facts: Mapping[str, object]) -> str:
    raw = _first(facts, "drift_pct", "baseline_drift_pct")
    rendered = _number(raw)
    if rendered is None:
        return "Long-term baseline drift cannot yet be assessed."
    assert isinstance(raw, (int, float))
    direction = "upward" if raw > 0 else ("downward" if raw < 0 else "stable")
    return f"Seven-day versus twenty-eight-day baseline drift is {rendered}% ({direction})."


def _gas_peaks(facts: Mapping[str, object]) -> str:
    raw = _first(facts, "peak_hours", "gas_peak_hours")
    if raw is _MISSING or raw is None:
        return "Peak-hour clustering is not available."
    hours = _sequence(raw)
    if hours is None:
        return "Peak-hour clustering is not available."
    rendered = [item for item in (_text(hour) for hour in hours) if item is not None]
    if not rendered:
        return "No recurring peak hour was identified in the supplied history."
    return f"Excursions cluster in local hour buckets: {', '.join(rendered)}."


def _gas_events(facts: Mapping[str, object]) -> str:
    count = _number(_first(facts, "event_count", "gas_event_count", "events_count"))
    if count is None:
        return "Gas event history is not available."
    details = [f"The reporting window contains {count} recorded gas events."]
    longest = _measure(_first(facts, "longest_event_s"), "seconds")
    total = _measure(_first(facts, "total_excursion_s"), "seconds")
    if longest is not None:
        details.append(f"The longest lasted {longest}.")
    if total is not None:
        details.append(f"Total excursion time was {total}.")
    return " ".join(details)


def gas_fallback(facts: Mapping[str, object]) -> str:
    """Render a complete gas assessment without detecting or deciding a hazard."""

    assessment = [_gas_current(facts)]
    if _first(facts, "board_latched", "gas_board_latched") is True:
        assessment.append(
            "The STM32 latched the hardware gas cutoff independently; this report neither "
            "decided nor delayed that action."
        )
    assessment.extend((_gas_baseline(facts), _gas_drift(facts), _gas_peaks(facts), _gas_events(facts)))
    if _first(facts, "sufficient_history", "history_sufficient") is False:
        assessment.append(
            "History is insufficient for a reliable recurring-pattern explanation, so no "
            "cause is inferred from these samples."
        )
    remedies = (
        "- If the hardware alarm is active, avoid flames and electrical switches, leave the "
        "area, and ventilate only when it is safe to do so.",
        "- Have a qualified LPG technician inspect the cylinder valve, regulator, hose, and "
        "appliance connections.",
        "- Compare recorded event times with cooking and ventilation, and service the sensor "
        "if its verified baseline continues to drift.",
    )
    return "Gas assessment\n\n" + " ".join(assessment) + "\n\nPriority remedies\n" + "\n".join(remedies)


def _energy_estimates(facts: Mapping[str, object]) -> str:
    measured = _measure(_first(facts, "measured_kwh", "measured_units"), "units (kWh)")
    virtual = _measure(_first(facts, "virtual_kwh", "virtual_units"), "units (kWh)")
    parts: list[str] = []
    if measured is not None:
        parts.append(f"Measured ACS712 energy is {measured} for the supplied period.")
    if virtual is not None:
        parts.append(
            f"Virtual metering for the four switched devices is {virtual}; it does not cover "
            "unswitched household loads."
        )
    return " ".join(parts) if parts else "No energy estimate is available for the supplied period."


def _energy_projection(facts: Mapping[str, object]) -> str:
    fields = (
        ("units so far", _measure(_first(facts, "units_so_far"), "units")),
        ("daily mean", _measure(_first(facts, "daily_mean", "daily_mean_kwh"), "units/day")),
        ("projected cycle total", _measure(_first(facts, "projected_units"), "units")),
        ("method", _text(_first(facts, "projection_method", "method"))),
        ("confidence", _text(_first(facts, "projection_confidence", "confidence"))),
    )
    present = [f"{label}: {value}" for label, value in fields if value is not None]
    cost = _number(_first(facts, "projected_cost", "projected_cost_rupees"))
    if cost is not None:
        present.append(f"projected cost: ₹{cost}")
    low = _measure(_first(facts, "range_low", "projection_range_low"), "units")
    high = _measure(_first(facts, "range_high", "projection_range_high"), "units")
    if low is not None and high is not None:
        present.append(f"supplied range: {low} to {high}")
    if not present:
        return "Billing projection is unavailable because no computed projection facts were supplied."
    return "Billing projection — " + "; ".join(present) + "."


def _energy_slab(facts: Mapping[str, object]) -> str:
    fields = (
        ("next boundary", _measure(_first(facts, "next_boundary", "next_slab_boundary"), "units")),
        ("units to boundary", _measure(_first(facts, "units_to_next", "units_to_next_slab"), "units")),
        ("days to boundary", _measure(_first(facts, "days_to_next", "days_to_next_slab"), "days")),
    )
    present = [f"{label}: {value}" for label, value in fields if value is not None]
    saving = _number(_first(facts, "marginal_saving", "marginal_saving_rupees"))
    if saving is not None:
        present.append(f"avoidable cost beyond that boundary: ₹{saving}")
    return (
        "Slab position — " + "; ".join(present) + "."
        if present
        else "Tariff slab position is not available."
    )


def _advice_lines(facts: Mapping[str, object]) -> list[str]:
    raw = _first(facts, "advice", "ranked_advice")
    items = _sequence(raw)
    if items is None:
        return ["- Ranked deterministic advice is not available."]
    if not items:
        return ["- No deterministic saving rule was triggered by the supplied facts."]
    rendered: list[str] = []
    for item in items[:3]:
        if not isinstance(item, Mapping):
            continue
        title = _text(item.get("title")) or _text(item.get("id")) or "Energy-saving action"
        saving_kwh = _measure(item.get("saving_kwh"), "units")
        saving_rupees = _number(item.get("saving_rupees"))
        evidence = _text(item.get("evidence"))
        impacts = [value for value in (saving_kwh, f"₹{saving_rupees}" if saving_rupees else None) if value]
        line = f"- {title}"
        if impacts:
            line += f" — supplied saving: {', '.join(impacts)}"
        if evidence:
            line += f". {evidence}"
        rendered.append(line.rstrip(".") + ".")
    return rendered or ["- Ranked deterministic advice is not available."]


def _ac_line(facts: Mapping[str, object]) -> str:
    raw = _first(facts, "ac_recommendation", "ac_advice")
    decision: str | None = None
    reason: str | None = None
    if isinstance(raw, Mapping):
        decision = _text(raw.get("decision"))
        reason = _text(raw.get("reason"))
    else:
        decision = _text(raw) or _text(_first(facts, "ac_decision"))
        reason = _text(_first(facts, "ac_reason"))
    if decision is None and reason is None:
        return "AC recommendation is unavailable because the required indoor and weather facts were not supplied."
    result = f"AC recommendation: {decision}." if decision else "AC recommendation is available."
    return result + (f" {reason}" if reason else "")


def energy_fallback(facts: Mapping[str, object]) -> str:
    """Render both energy estimates, projection, slab position, and ranked advice offline."""

    sections = (
        "Energy report",
        _energy_estimates(facts),
        _energy_projection(facts),
        _energy_slab(facts),
        "Priorities\n" + "\n".join(_advice_lines(facts)),
        _ac_line(facts),
    )
    return "\n\n".join(sections)


def _summary_energy(facts: Mapping[str, object]) -> str | None:
    measured = _measure(_first(facts, "measured_kwh", "energy_measured_kwh"), "units")
    virtual = _measure(_first(facts, "virtual_kwh", "energy_virtual_kwh"), "units")
    cost = _number(_first(facts, "cost_rupees", "energy_cost_rupees"))
    parts = [
        text
        for text in (
            f"measured circuits used {measured}" if measured else None,
            f"switched-device virtual metering recorded {virtual}" if virtual else None,
            f"computed cost was ₹{cost}" if cost is not None else None,
        )
        if text is not None
    ]
    return None if not parts else "Energy: " + "; ".join(parts) + "."


def _summary_comfort(facts: Mapping[str, object]) -> str | None:
    fields = (
        ("minimum", _measure(_first(facts, "temp_min_c"), "°C")),
        ("maximum", _measure(_first(facts, "temp_max_c"), "°C")),
        ("mean", _measure(_first(facts, "temp_mean_c"), "°C")),
        ("mean humidity", _measure(_first(facts, "humidity_mean_pct", "hum_mean_pct"), "%")),
        ("outside the comfort band", _measure(_first(facts, "hours_outside_band"), "hours")),
    )
    present = [f"{label} {value}" for label, value in fields if value is not None]
    return None if not present else "Comfort: " + ", ".join(present) + "."


def _summary_gas(facts: Mapping[str, object]) -> str | None:
    fields = (
        ("events", _number(_first(facts, "gas_event_count", "event_count"))),
        ("peak", _measure(_first(facts, "gas_peak_ppm", "peak_ppm"), "ppm")),
        ("baseline", _measure(_first(facts, "gas_baseline_ppm", "baseline_now"), "ppm")),
        ("baseline drift", _measure(_first(facts, "gas_baseline_drift_pct", "drift_pct"), "%")),
    )
    present = [f"{label} {value}" for label, value in fields if value is not None]
    return None if not present else "Gas: " + ", ".join(present) + "."


def _summary_security(facts: Mapping[str, object]) -> str | None:
    count = _number(_first(facts, "vibration_trip_count", "vib_event_count"))
    times = _sequence(_first(facts, "vibration_times", "vib_times"))
    rendered_times = [] if times is None else [value for item in times if (value := _text(item))]
    if count is None and not rendered_times:
        return None
    result = f"Security: {count} vibration trips" if count is not None else "Security: vibration trips"
    return result + (f" at {', '.join(rendered_times)}." if rendered_times else ".")


def _summary_activity(facts: Mapping[str, object]) -> str | None:
    fields = (
        ("relay switches", _number(_first(facts, "relay_switch_count"))),
        ("first activity", _text(_first(facts, "first_activity"))),
        ("last activity", _text(_first(facts, "last_activity"))),
        ("voice commands", _number(_first(facts, "voice_command_count"))),
    )
    present = [f"{label} {value}" for label, value in fields if value is not None]
    return None if not present else "Activity: " + ", ".join(present) + "."


def _summary_tomorrow(facts: Mapping[str, object]) -> str | None:
    high = _measure(_first(facts, "forecast_high_c", "tomorrow_high_c"), "°C")
    ac = _text(_first(facts, "ac_recommendation", "tomorrow_ac_recommendation"))
    parts = [value for value in (f"forecast high {high}" if high else None, ac) if value]
    return None if not parts else "Tomorrow: " + "; ".join(parts) + "."


def _limit_words(text: str) -> str:
    words = text.split()
    if len(words) <= _MAX_SUMMARY_WORDS:
        return text
    return " ".join([*words[: _MAX_SUMMARY_WORDS - 1], "…"])


def summary_fallback(facts: Mapping[str, object]) -> str:
    """Render an availability-aware daily narrative of at most two hundred words."""

    notable = _text(_first(facts, "most_notable", "notable"))
    sections = [
        item
        for item in (
            notable,
            _summary_gas(facts),
            _summary_energy(facts),
            _summary_comfort(facts),
            _summary_security(facts),
            _summary_activity(facts),
            _summary_tomorrow(facts),
        )
        if item is not None
    ]
    if not sections:
        sections.append("No reportable measurements are available for this day.")
    return _limit_words("Daily summary\n\n" + " ".join(sections))


def _render_fact(value: object) -> str:
    if value is None:
        return "not available"
    number = _number(value)
    if number is not None:
        return number
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return "not available"


def _agent_energy_summary(facts: Mapping[str, object]) -> str | None:
    result = next(
        (
            item
            for item in facts.values()
            if isinstance(item, Mapping) and item.get("group_by") == "day"
        ),
        None,
    )
    if result is None:
        return None
    measured = _measure(result.get("measured_total_kwh"), "units (kWh)")
    mean = _measure(result.get("measured_daily_mean_kwh"), "units/day")
    reported = _number(result.get("reported_days"))
    highest_day = _text(result.get("highest_measured_day"))
    highest = _measure(result.get("highest_measured_kwh"), "units (kWh)")
    virtual = _measure(result.get("virtual_total_kwh"), "units (kWh)")
    if measured is None:
        return "Measured ACS712 energy is not reporting for the requested days."
    lines = [
        f"Measured ACS712 total: {measured}",
        f"Reported days: {reported or 'not available'}; daily mean: {mean or 'not available'}",
    ]
    if highest_day is not None and highest is not None:
        lines.append(f"Highest measured day: {highest_day} at {highest}")
    if virtual is not None:
        lines.append(f"Four-device virtual-meter total: {virtual}")
    lines.append(
        "These estimates cover different loads, so daily totals alone do not prove a "
        "device-level cause for a high bill."
    )
    return "Computed energy summary:\n- " + "\n- ".join(lines)


def agent_fallback(facts: Mapping[str, object], question: str | None = None) -> str:
    """Return gathered tool facts directly when an open-ended model answer is unavailable."""

    lines = ["Offline query result"]
    if question and is_gas_safety_question(question):
        lines.append(AGENT_GAS_SAFETY_STATEMENT)
    if not facts:
        lines.append("No verified tool data was gathered for this question.")
        return "\n\n".join(lines)
    energy_summary = _agent_energy_summary(facts)
    if energy_summary is not None:
        lines.append(energy_summary)
    else:
        lines.append("Verified tool data:\n" + "\n".join(
            f"- {key}: {_render_fact(facts[key])}" for key in sorted(facts)
        ))
    lines.append("No additional inference was made while the language service was unavailable.")
    return "\n\n".join(lines)


__all__ = [
    "AGENT_GAS_SAFETY_STATEMENT",
    "agent_fallback",
    "energy_fallback",
    "gas_fallback",
    "is_gas_safety_question",
    "summary_fallback",
]
