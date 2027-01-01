"""
mission_utils.py
----------------
UI and formatting utilities for mission orchestration.
Extracted from missions.py to keep orchestration logic separate from presentation.
"""

import os

from lib.validation import VALIDATION_SCOPE
from schema import CriticReport, MissionResult


def logfire_send_override() -> bool | None:
    """Keep credentials passive. None lets the SDK validate an explicit send mode."""
    return None if os.getenv("LOGFIRE_SEND_TO_LOGFIRE") else False


def format_rewrites(critic_report: CriticReport | None) -> str:
    """Converts structured Critic rewrites into a readable prompt string."""
    # Handle the None case safely to satisfy the type checker
    if not critic_report:
        return "Revise the report to address the findings."

    if critic_report.required_rewrites:
        lines = [
            f"- [{rw.insight_id}] ({rw.issue_type}): {rw.fix_instruction}"
            for rw in critic_report.required_rewrites
        ]
        return "\n".join(lines)

    return critic_report.revision_instructions or "Revise the report to address the Critic's findings."


def print_rejection_detail(
    critic_report: CriticReport,
    attempt: int,
    max_attempts: int,
) -> None:
    """Prints a structured summary of Critic rejections."""
    n = len(critic_report.required_rewrites)

    value = critic_report.overall_value_score
    value_text = "N/A" if value is None else f"{value:.2f}"
    print(
        f"  ⚠️  Revision Required (Attempt {attempt}/{max_attempts})"
        f" — Score {critic_report.score:.2f}"
        f", Value {value_text}"
        f" — {n} rewrite(s)"
    )

    if critic_report.structural_failures:
        print("  🔴  Structural failures:")
        for failure in critic_report.structural_failures:
            print(f"       • {failure}")

    if critic_report.required_rewrites:
        print("  🔧  Required rewrites:")
        # Show only first 3 rewrites
        for rw in critic_report.required_rewrites[:3]:
            print(f"       [{rw.insight_id}] ({rw.issue_type}): {rw.fix_instruction}")

        # The test specifically expects this line if there are more than 3 rewrites
        if n > 3:
            print(f"       … and {n - 3} more (see Logfire for full list)")


def completion_summary(result: MissionResult) -> str:
    score = result["critic_score"]
    lines = [
        f"Route: {result['route']} | Backend: {result['backend'] or 'unavailable'} | Preflight: {result['preflight']}",
        f"Analysis: {result['analysis_status']} | Critic: {result['critic_decision']} | Score: {score if score is not None else 'N/A'}",
        f"Aggregate validation: {result['validation_status']}",
        f"Presentation: {result['presentation_status']}",
    ]
    lines.extend(result.get("memory_notices", []))
    if result["validation_status"] == "scoped_checks_passed":
        lines.append(VALIDATION_SCOPE)
    for name, pop in result.get("populations", {}).items():
        lines.append(f"{name}: {pop.loaded_count} loaded rows, {pop.included_count} included, "
                     f"{pop.excluded_count} excluded. {pop.limitation}".rstrip())
    for audit in result.get("join_audits", {}).values():
        lines.extend(audit.limitations())
    for name, profile in result.get("profile_results", {}).items():
        lines.extend(f"{name}.{note}" for note in profile.numeric_limitations)
    if result["pptx_path"]:
        lines.append(f"Output: {result['pptx_path']}")
    if result["reason"]:
        lines.append(result["reason"])
    return "\n".join(lines)


def mission_exit_code(result: MissionResult) -> int:
    if result["analysis_status"] == "rejected":
        return 2
    if result["analysis_status"] != "completed":
        return 1
    return 0 if result["presentation_status"] in {"generated", "skipped"} else 3
