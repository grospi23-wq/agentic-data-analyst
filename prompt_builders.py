"""
prompt_builders.py
------------------
A dedicated factory for constructing LLM prompts. 
It encapsulates the string formatting logic, separating data and configuration 
from the raw text templates sent to the agents.
"""

import json
from typing import Dict, Any, Mapping

from schema import StrategyExploration


def _format_exploration_block(exploration: StrategyExploration | Mapping[str, Any] | None) -> str:
    if exploration is None:
        return ""
    if isinstance(exploration, StrategyExploration):
        competing = exploration.competing_explanation
        check = exploration.discriminating_check
    else:
        competing = str(exploration.get("competing_explanation", "")).strip()
        check = str(exploration.get("discriminating_check", "")).strip()
    if not competing and not check:
        return ""
    lines = [
        "OPTIONAL EXPLORATORY CHECK (non-mandatory; outside Required analytical obligations; "
        "you may refine this check after profiling or drop it if it has no payoff):",
    ]
    if competing:
        lines.append(f"- Competing explanation: {competing}")
    if check:
        lines.append(f"- Discriminating check: {check}")
    return "\n".join(lines)


def build_analyst_mission_prompt(
    template: str,
    hypothesis: str,
    questions: list[str],
    data_json: str,
    schema_context: str,
    analysis_mode: str = "separate",
    cross_sheet_hypothesis: str = "N/A",
    exploration: StrategyExploration | Mapping[str, Any] | None = None,
) -> str:
    """
    Constructs the initial analyst mission prompt for Attempt 1 (and base context for retries).
    Injects the schema guardrail to prevent hallucinated columns and optional exploration leads.
    """
    questions_block = "\n".join(f"- {q}" for q in questions)
    
    formatted_body = template.format(
        hypothesis=hypothesis,
        questions=questions_block,
        data=data_json,
        analysis_mode=analysis_mode,
        cross_sheet_hypothesis=cross_sheet_hypothesis,
    )

    exploration_block = _format_exploration_block(exploration)
    suffix = f"\n\n{exploration_block}" if exploration_block else ""
    
    return (
        f"CRITICAL — VERIFIED SCHEMA (use these EXACT names, do not guess):\n"
        f"{schema_context}\n\n"
        f"{formatted_body}"
        f"{suffix}"
    )


def build_autonomous_analyst_prompt(
    template: str,
    table_name: str,
    data_json: str,
    schema_context: str,
    discovery_hints: Mapping[str, Any] | None = None,
    planning_summary: Mapping[str, Any] | None = None,
) -> str:
    """Construct the autonomous single-table Analyst prompt with verified schema and read-only diagnostic hints."""
    formatted_body = template.format(
        table_name=table_name,
        data=data_json,
    )
    parts = [
        f"CRITICAL — VERIFIED SCHEMA (use these EXACT names, do not guess):\n{schema_context}",
        formatted_body,
    ]
    if discovery_hints is not None:
        hints_json = json.dumps(discovery_hints, separators=(",", ":"), ensure_ascii=False)
        parts.append(
            "DISCOVERY DIAGNOSTIC HINTS (read-only, non-citable schema metadata; "
            "roles and name hints are tentative; when inspected_rows < row_count, validate on full data):\n"
            f"{hints_json}"
        )
    if planning_summary is not None:
        summary_json = json.dumps(planning_summary, separators=(",", ":"), ensure_ascii=False)
        parts.append(
            "PRELIMINARY PLANNING SUMMARY (read-only, non-citable hints):\n"
            f"{summary_json}"
        )
    return "\n\n".join(parts)

def build_retry_prompt(
    template: str,
    revision_instructions: str,
    previous_narrative: str
) -> str:
    """
    Constructs the retry prompt based on Critic feedback.
    This is intentionally lean, sending only the required rewrites and the past attempt.
    """
    return template.format(
        revision_instructions=revision_instructions,
        previous_narrative=previous_narrative
    )

def build_self_validation_prompt(
    template: str,
    schema_context: str,
    validation_notes: list[str],
    draft_narrative: str
) -> str:
    """
    Constructs the self-reflection prompt where the Analyst critiques its own draft
    before sending it to the formal Critic.
    """
    validation_block = "\n".join(validation_notes)
    
    return (
        f"CRITICAL — VERIFIED SCHEMA (use these EXACT names, do not guess):\n"
        f"{schema_context}\n\n"
        + template.format(
            validation_notes=validation_block,
            draft_narrative=draft_narrative
        )
    )

def build_cdo_single_prompt(
    sheet_name: str,
    metadata_json: str,
    planning_summary: Mapping[str, Any] | None = None,
) -> str:
    """Construct the single-sheet CDO prompt, keeping discovery metadata JSON first and unchanged."""
    base = f"Define strategy for {sheet_name}: {metadata_json}"
    if planning_summary is None:
        return base
    summary_json = json.dumps(planning_summary, separators=(",", ":"), ensure_ascii=False)
    return (
        f"{base}\n\n"
        "PRELIMINARY PLANNING SUMMARY (read-only, non-citable hints):\n"
        f"{summary_json}"
    )


def build_cdo_multisheet_prompt(
    pruned_map: Dict[str, Any],
    memory_context: str,
    lean_mode: bool,
    planning_summary: Mapping[str, Any] | None = None,
) -> str:
    """
    Constructs the input context for the CDO multi-sheet strategy agent,
    combining the current discovery map, optional bounded planning hints, and historical memory.
    """
    structure = json.dumps(pruned_map, separators=(",", ":")) if lean_mode else json.dumps(pruned_map, indent=2)
    parts = [f"DATASET STRUCTURE ({'Lean' if lean_mode else 'Full'} Context):\n{structure}"]
    if planning_summary is not None:
        summary_json = json.dumps(planning_summary, separators=(",", ":"), ensure_ascii=False)
        parts.append(
            "PRELIMINARY PLANNING SUMMARY (read-only, non-citable hints):\n"
            f"{summary_json}"
        )
    parts.append(memory_context)
    return "\n\n".join(parts)
