"""
missions.py
-----------
Orchestration layer for all analysis mission types.
Refactored to enforce DRY principles across Multi-Sheet and SQL pipelines.
Maintains backward compatibility for tests via function aliases.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import inspect
import json
import pickle
import logfire
import pandas as pd
import numpy as np
from pydantic import ValidationError
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.usage import UsageLimits
from tempfile import TemporaryDirectory
from uuid import uuid4
from pathlib import Path
from types import MappingProxyType
from typing import Dict, cast, Tuple
from generated_modules.data_profiler import ProfilerReport, get_full_profile
from schema import (
    SheetAnalysisPlan, SpecialistType, AnalystDraft, MultiSheetStrategy, CriticReport,
    MissionRoute, MissionResult, PlanningMode, PresentationSpec, mission_result,
)
from lib.ui_bridge import UIBridge 
from agents import (
    BackendConfigurationError,
    AgentDeps,
    AnalystDeps,
    AnalysisStrategy,
    openrouter_provider,
    orchestrator_agent,
    analyst_agent,
    correction_agent,
    critic_agent,
    multi_orchestrator_agent,
    load_prompt,
    get_execution_backend,
    replay_required_measurements,
)
from memory_schema import (
    AnalystMemoryStore,
    JoinMemoryRecord,
    QualityWarning,
    mission_memory_key,
)
from memory_manager import MemoryManager, MemorySourceConflict
import prompt_builders as pb
from lib.path_utils import SourcePathError, resolve_file_path, resolve_sql_connection, sqlite_source_path
from lib.data_discovery_lib import load_file_discovery, load_sql_discovery, GlobalDiscoveryMap
from lib.critic_review import (
    build_critic_protocol_retry_payload,
    critic_protocol_error,
    critic_review_payload,
    safe_critic_exception_summary,
)
from lib.csv_ingestion import CsvMissingValues, CsvSchema
from lib.evidence_checks import evidence_check_requires_analytical_recovery
from lib.joins import JoinAudit, JoinBatch, JoinError, run_join_plan
from lib.measurements import column_operand_kind
from lib.planning_profile import build_planning_summary
from lib.population import PopulationError, PopulationOverrides
from lib.profile_payload import model_profile
from lib.presentation import default_layout, resolve_layout, reviewed_sections, verify_presentation_coverage
from lib.report_compiler import CompilationError, compile_report, diagnose_draft, draft_catalog, unpublished_draft
from lib.revision import (
    apply_correction, apply_post_critic_revision, attribute_review_requirements, blocking_finding_key,
    build_full_recovery_resolution_request, build_outstanding_blockers, build_revision_resolution_request,
    correction_request, plan_post_critic_revision, revision_diff, supplement_coverage,
)
from lib.selection import draft_digest, reconcile_selection
from lib.validation import (
    Attempt, EvidenceLedger, HistoricalAttemptEvidence, Metric, ReplayTarget, Review, TextIssue,
    analyst_retry_context, blocker_binding_digest, build_blocker_bindings, check_claims,
    immutable_blocker, render_claims, retry_review_context, shared_requirements_binding_digest,
)
from execution_backend import CodeExecutionBackend

OUTPUT_DIR = Path("outputs")
_VALID_PLANNING_MODES: tuple[PlanningMode, ...] = ("cdo", "autonomous")


# ---------------------------------------------------------------------------
# SHARED HELPERS: PROMPTING & FORMATTING
# ---------------------------------------------------------------------------

def _load_specialist_prompt(specialist_type: SpecialistType) -> str:
    """Loads the specific domain prompt or falls back to GENERAL."""
    try:
        return load_prompt(f"specialists/{specialist_type.value}")
    except FileNotFoundError:
        logfire.warn("No specialist prompt for '{t}' — falling back to GENERAL", t=specialist_type.value)
        return load_prompt("specialists/GENERAL")


_ANALYST_RETRY_TEMPLATE = load_prompt("analyst_retry")


def _critic_retry_kwargs() -> dict:
    """Pass strict 1-request UsageLimits on Critic-only retries when supported by the callable."""
    limits = UsageLimits(request_limit=1, tool_calls_limit=0)
    run_fn = critic_agent.run
    side_effect = getattr(run_fn, "side_effect", None)
    target = side_effect if callable(side_effect) else run_fn
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return {"usage_limits": limits}
    if "usage_limits" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return {"usage_limits": limits}
    return {}


async def _run_critic_review(
    attempt: Attempt,
    profiles: dict,
    *,
    attempt_number: int,
    call_path: str,
) -> bool:
    """Execute Critic review with at most one Critic-only retry for pure protocol errors.

    Returns True when Critic protocol retry was exhausted (caller must fail closed without
    starting a new Analyst attempt or measurement replay). Infrastructure, budget, HTTP,
    timeout, and cancellation exceptions are never retried as Critic protocol errors.
    """
    digest = attempt.digest()
    base_payload = critic_review_payload(attempt, profiles, review_digest=digest)
    review = json.dumps(base_payload, separators=(",", ":"), ensure_ascii=False)

    initial_error: str | None = None
    decision: CriticReport | None = None
    try:
        raw_decision = (await critic_agent.run(review)).output
        decision = CriticReport.model_validate(raw_decision.model_dump())
    except (UnexpectedModelBehavior, ValidationError) as exc:
        initial_error = safe_critic_exception_summary(exc)
    else:
        initial_error = critic_protocol_error(attempt, decision)
        if initial_error is None:
            attempt.review = Review(digest, decision.model_dump_json())
            return False

    # Pure Critic protocol error: allow at most one corrective Critic-only retry on the exact same candidate.
    if attempt.digest() != digest:
        raise ValueError("Candidate digest changed before Critic-only corrective retry.")
    retry_payload = build_critic_protocol_retry_payload(
        base_payload,
        attempt,
        error=initial_error,
        attempt_number=attempt_number,
    )
    retry_review = json.dumps(retry_payload, separators=(",", ":"), ensure_ascii=False)
    audit_entry: dict = {
        "stage": "critic_protocol_retry",
        "attempt": attempt_number,
        "call_path": call_path,
        "review_digest": digest,
        "initial_error": initial_error,
        "status": "exhausted",
    }
    logfire.warn(
        "Critic protocol retry triggered",
        attempt=attempt_number,
        call_path=call_path,
        error=initial_error,
    )

    retry_decision: CriticReport | None = None
    final_error: str | None = None
    try:
        raw_retry = (await critic_agent.run(retry_review, **_critic_retry_kwargs())).output
        retry_decision = CriticReport.model_validate(raw_retry.model_dump())
    except (UnexpectedModelBehavior, ValidationError) as exc:
        final_error = safe_critic_exception_summary(exc)
    else:
        final_error = critic_protocol_error(attempt, retry_decision)
        if final_error is None:
            if attempt.digest() != digest:
                raise ValueError("Candidate digest changed during Critic-only corrective retry.")
            audit_entry["status"] = "repaired"
            attempt.critic_protocol_retries.append(audit_entry)
            attempt.review = Review(digest, retry_decision.model_dump_json())
            return False

    audit_entry["final_error"] = final_error
    attempt.critic_protocol_retries.append(audit_entry)
    if retry_decision is not None:
        attempt.review = Review(digest, retry_decision.model_dump_json())
    else:
        attempt.error = f"Critic protocol failed after corrective retry on attempt {attempt_number}: {final_error}"
    logfire.error(
        "Critic protocol retry exhausted",
        attempt=attempt_number,
        call_path=call_path,
        error=final_error,
    )
    return True


def _validate_candidate(attempt: Attempt, draft: AnalystDraft, frames: dict[str, pd.DataFrame],
                        required: set[Metric], missing_profile: bool) -> None:
    """Compile and independently verify every candidate against the same trusted frames."""
    first_candidate = attempt.report is None
    attempt.selected_evidence = tuple(draft.selected_evidence)
    attempt.draft_obligations = tuple(draft.obligations)
    attempt.draft_charts = tuple(draft.charts)
    issues: list[str] = []
    compiled = True
    try:
        attempt.report = compile_report(draft, attempt.evidence, attempt.obligations)
    except CompilationError as exc:
        compiled = False
        issues.extend(diagnose_draft(
            draft,
            attempt.evidence,
            attempt.obligations,
            frames=frames,
            historical_evidence=attempt.evidence_history,
            primary_error=str(exc),
        ))
        attempt.report = unpublished_draft(draft, attempt.evidence)
    issues.extend(check_claims(attempt.report, attempt.evidence, frames, required, compiled=compiled,
                               obligations=attempt.obligations))
    if missing_profile:
        issues.append("A requested table profile is unavailable.")
    terminal = immutable_blocker(attempt.evidence, frames, required, missing_profile)
    if terminal is not None and terminal not in issues:
        issues.insert(0, terminal)
    # Surface terminal blockers first, then other blocking causes, then repairable text issues.
    attempt.issues = tuple(sorted(
        issues,
        key=lambda issue: (0 if issue == terminal else 1, isinstance(issue, TextIssue)),
    ))

    if compiled and attempt.issues == (TextIssue.COVERAGE,):
        # Rechecking the very same Analyst submission must reproduce its reviewed text.
        # A later model-authored Correction follows its usual validation path.
        if not first_candidate and attempt.coverage_source_json != draft.model_dump_json():
            return
        proposal = supplement_coverage(attempt.report)
        if proposal is None:
            return
        revised, missing = proposal
        # Validate the complete proposed report before replacing the Correction input.
        try:
            remaining = check_claims(revised, attempt.evidence, frames, required,
                                     obligations=attempt.obligations)
        except Exception:
            # The original validated candidate remains available to targeted Correction.
            return
        if not remaining:
            if first_candidate:
                attempt.coverage_source_json = draft.model_dump_json()
                attempt.revisions.append({
                    "stage": "narrative_coverage", "attempt": len(attempt.evidence_history) + 1,
                    "source_draft_digest": draft_digest(draft), "issues": [TextIssue.COVERAGE],
                    "appended_claim_refs": missing, "status": "validated",
                })
            attempt.report = revised
            attempt.issues = ()
    if compiled and attempt.report is not None:
        attempt.bind_evidence_checks(frames)
    else:
        attempt.evidence_checks = []
        attempt._evidence_checks_report_digest = None


def _repeated_columns(audit: JoinAudit | None) -> set[str]:
    if audit is None:
        return set()
    return {
        col.output_column
        for root in audit.lineage
        if root.repeated_rows
        for col in root.columns
    }


async def _profile_sheet_async(
    df: pd.DataFrame, 
    plan: SheetAnalysisPlan,
    correlations_enabled: bool = True,
    audit: JoinAudit | None = None,
) -> Tuple[str, ProfilerReport]:
    """Runs statistical profiling on a single dataframe in a thread pool."""
    enabled = correlations_enabled and plan.run_correlation_matrix
    columns = (plan.correlation_columns or None) if enabled else []
    outliers = plan.target_columns_for_outliers if plan.run_outlier_detection else []
    report = await asyncio.to_thread(
        get_full_profile, df, skip_discrete_outliers=True,
        outlier_columns=outliers,
        excluded_columns=plan.id_like_columns + plan.excluded_from_profiling,
        correlation_columns=columns,
        repeated_columns=_repeated_columns(audit),
    )
    return plan.sheet_name, report


# ---------------------------------------------------------------------------
# SHARED CORE PHASES (The DRY Engine)
# ---------------------------------------------------------------------------

# Only aggregate statistics and schema metadata belong in strategy prompts.
_PRIVATE_SHEET_FIELDS = {"sample_rows": True, "columns": {"__all__": {"sample_values"}}}


async def _shared_phase2_strategy(
    global_map: GlobalDiscoveryMap,
    memory_store: AnalystMemoryStore, 
    agent_deps: AgentDeps, 
    mission_label: str = "Mission",
    bridge: UIBridge | None = None,
    planning_summary: dict | None = None,
) -> MultiSheetStrategy | None:
    """Shared Phase 2: High-level orchestration and adaptive pruning."""
    if bridge:
        await bridge.emit(2, "Strategy", "running", f"CDO is defining strategy for {mission_label}")

    with logfire.span(f"Phase 2: {mission_label} Strategy"):
        num_items = len(global_map.sheets)
        
        lean_mode = num_items > 10
        pruned_map = global_map.model_dump(exclude={"source_path": True, "sheets": {"__all__": _PRIVATE_SHEET_FIELDS}})
        # Lean mode compacts serialization without dropping semantic or precision evidence.
        input_text = pb.build_cdo_multisheet_prompt(
            pruned_map=pruned_map, 
            memory_context=memory_store.to_cdo_context_block(), 
            lean_mode=lean_mode,
            planning_summary=planning_summary,
        )
        
        try:
            strategy_res = await multi_orchestrator_agent.run(input_text, deps=agent_deps)
            strategy = strategy_res.output
            
            if bridge:
                await bridge.emit(2, "Strategy", "done", "Strategy defined.")
                
            return strategy
        except Exception:
            logfire.error(f"{mission_label} strategy failed")
            if bridge:
                await bridge.emit(2, "Strategy", "error", "Strategy generation failed.")
            return None


def _run_joins_sync(
    dfs: Dict[str, pd.DataFrame],
    strategy: MultiSheetStrategy,
) -> JoinBatch:
    return run_join_plan(dfs, strategy.joins_to_execute)


async def _shared_phase3_joins(
    dfs: Dict[str, pd.DataFrame], strategy: MultiSheetStrategy, bridge: UIBridge | None = None,
) -> JoinBatch:
    if bridge:
        await bridge.emit(3, "Joins", "running", f"Checking {len(strategy.joins_to_execute)} join contracts.")
    batch = await asyncio.to_thread(_run_joins_sync, dfs, strategy)
    if bridge:
        await bridge.emit(3, "Joins", "done", f"Reconciled {len(batch.audits)} joined tables.")
    return batch


async def _shared_phase4_profiling(
    dfs: Dict[str, pd.DataFrame], 
    strategy: MultiSheetStrategy, 
    mission_label: str = "Mission",
    bridge: UIBridge | None = None,
    join_audits: Dict[str, JoinAudit] | None = None,
) -> Dict[str, ProfilerReport]: 
    """Shared Phase 4: Parallel profiling of all active datasets."""
    if bridge:
        await bridge.emit(4, "Profiling", "running", f"Starting parallel profiling for {mission_label}")

    audits = join_audits or {}
    with logfire.span(f"Phase 4: Parallel Profiling ({mission_label})"):
        active_plans = [p for p in strategy.per_sheet_plans if p.should_profile]
        tasks = [
            _profile_sheet_async(dfs[p.sheet_name], p, True, audits.get(p.sheet_name)) 
            for p in active_plans if p.sheet_name in dfs
        ]
        
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)
        profile_results: Dict[str, ProfilerReport] = {}
        
        for item in raw_results:
            if not isinstance(item, BaseException):
                name, report = cast(Tuple[str, ProfilerReport], item)
                profile_results[name] = report
        
        if bridge:
            await bridge.emit(4, "Profiling", "done", f"Profiling complete for {len(profile_results)} tables")
                
        return profile_results 


def _schema_context(
    dfs: Dict[str, pd.DataFrame],
    join_audits: Dict[str, JoinAudit],
    discovery: GlobalDiscoveryMap | None = None,
) -> str:
    """Summarize verified tables, population grain, column operand kinds, and repeated join sources."""
    sheets = discovery.sheets if discovery is not None else {}
    lines: list[str] = []
    for name, df in dfs.items():
        audit = join_audits.get(name)
        population = "joined_rows" if audit is not None else "analytical_rows"
        meta_by_col = {col.name: col for col in sheets[name].columns} if name in sheets else {}
        repeated_from: dict[str, str] = {}
        origins: dict[str, list[tuple[str, str]]] = {}
        if audit is not None:
            for root in audit.lineage:
                for col in root.columns:
                    origins.setdefault(col.output_column, []).append((root.source, col.source_column))
                    if root.repeated_rows or root.max_copies > 1:
                        repeated_from[col.output_column] = root.source
        columns: list[str] = []
        for col_name in df.columns:
            label = str(col_name)
            series = df[col_name]
            if not isinstance(series, pd.Series):
                columns.append(f"{label} (ambiguous)")
                continue
            meta = meta_by_col.get(label)
            if meta is None and len(origins.get(label, ())) == 1:
                src_table, src_col = origins[label][0]
                if src_table in sheets:
                    meta = next((c for c in sheets[src_table].columns if c.name == src_col), None)
            if meta is not None and meta.value_family not in {"numeric", "temporal"}:
                kind = meta.value_family
            else:
                kind = column_operand_kind(series)
            tags = [kind]
            if meta is not None and meta.value_family == "numeric" and not meta.numeric_measurement:
                tags.append("non-numeric")
            if label in repeated_from:
                tags.append(f"repeated from {repeated_from[label]!r}")
            columns.append(f"{label} ({', '.join(tags)})")
        lines.append(f"{name!r} [population={population}]: {', '.join(columns)}")
    return "\n".join(lines)


def _outstanding_obligations(previous: Attempt, decision: CriticReport | None) -> list[str]:
    """Identify original obligation_ids omitted, unresolved, infeasible, or Critic-flagged."""
    expected = [ob.obligation_id for ob in previous.obligations]
    if not expected:
        return []
    expected_set = set(expected)
    outstanding: set[str] = set()
    if previous.report is not None and previous.report.obligations:
        by_id = {item.obligation_id: item for item in previous.report.obligations}
        for ob_id in expected:
            item = by_id.get(ob_id)
            if item is None or item.status != "answered":
                outstanding.add(ob_id)
    elif previous.draft_obligations:
        by_id = {item.obligation_id: item for item in previous.draft_obligations}
        for ob_id in expected:
            item = by_id.get(ob_id)
            if item is None or item.status != "answered":
                outstanding.add(ob_id)
    else:
        outstanding.update(expected)
    if decision is not None:
        for finding in decision.findings:
            if finding.finding_type in {"omitted_obligation", "inadequate_obligation_evidence"}:
                affected = finding.affected_insight.strip()
                if affected in expected_set:
                    outstanding.add(affected)
    return [ob_id for ob_id in expected if ob_id in outstanding]


def _unrepaired_invalid_summary(ledger: EvidenceLedger) -> list[dict]:
    """Summarize required invalid requests still awaiting an explicit model choice."""
    items = []
    for key, request in ledger.invalid_requests.items():
        if request.original.required and request.corrected_by is None:
            items.append({
                "evidence_id": key,
                "table": request.original.table,
                "reason": request.original.reason,
                "allowed_correction_count": len(request.original.repair_options),
            })
    return items


def _compact_replay_diagnostic(summary: dict) -> dict:
    """Keep retry diagnostics concise while surfacing replay counts and any non-computed issues."""
    compact = {
        key: summary[key]
        for key in (
            "attempt", "replayed", "computed", "undefined", "failed",
            "duplicates_deduplicated", "unrepaired_invalid_skipped",
            "source_incompatible", "malformed_specs", "calculation_failed",
        )
    }
    non_computed = [
        {k: v for k, v in entry.items() if k != "historical_evidence_ids"}
        for entry in summary["entries"]
        if entry["status"] != "computed"
    ]
    if non_computed:
        compact["non_computed_entries"] = non_computed
    return compact


def _clone_evidence_ledger(ledger: EvidenceLedger) -> EvidenceLedger:
    """Clone attempt ledger containers for an evidence-preserving post-Critic revision without mutating the source."""
    return EvidenceLedger(
        attempt_id=ledger.attempt_id,
        source_fingerprints=ledger.source_fingerprints.copy(),
        join_audits=ledger.join_audits.copy(),
        populations=ledger.populations.copy(),
        records=dict(ledger.records),
        numeric_limitations=list(ledger.numeric_limitations),
        invalid_requests=ledger.invalid_requests.copy(),
    )


def _compact_outstanding_blockers_for_prompt(blockers: list[dict]) -> list[dict]:
    """Compact unresolved blocker requirements for Analyst retry diagnostics without raw historical payloads."""
    items: list[dict] = []
    for entry in blockers:
        item: dict = {
            "finding_id": entry["finding_id"],
            "source_attempt": entry["source_attempt"],
            "finding_type": entry["finding_type"],
            "affected_insight": entry["affected_insight"],
            "reason": entry["reason"],
        }
        if entry.get("aligned_structural_failures"):
            item["aligned_structural_failures"] = list(entry["aligned_structural_failures"])
        if entry.get("fix_instructions"):
            item["fix_instructions"] = list(entry["fix_instructions"])
        src_instr = entry.get("source_revision_instructions")
        if isinstance(src_instr, str) and src_instr.strip():
            item["source_revision_instructions"] = src_instr
        items.append(item)
    return items


def _finding_signature(finding_type: str, affected_insight: str, reason: str) -> tuple[str, str, str]:
    """Conservative, lossless blocker identity preserving case, whitespace, Unicode, and business literals."""
    return blocking_finding_key(finding_type, affected_insight, reason)


def _compact_shared_requirements_for_prompt(shared_requirements: list[dict]) -> list[dict]:
    """Project active review-level shared requirements concisely for Analyst retry diagnostics."""
    items: list[dict] = []
    for req in shared_requirements:
        item: dict = {
            "source_attempt": req["source_attempt"],
            "linked_finding_ids": list(req["linked_finding_ids"]),
        }
        if req.get("structural_failures"):
            item["structural_failures"] = list(req["structural_failures"])
        if req.get("required_rewrites"):
            item["required_rewrites"] = list(req["required_rewrites"])
        src_instr = req.get("revision_instructions")
        if isinstance(src_instr, str) and src_instr.strip():
            item["revision_instructions"] = src_instr
        items.append(item)
    return items


def _clear_resolved_blockers(
    outstanding_blockers: list[dict],
    shared_requirements: list[dict],
    attempt: Attempt,
    decision: CriticReport,
) -> tuple[list[dict], list[dict]]:
    """Clear existing blockers only on valid, complete, provenance-verified current-review resolution."""
    if not outstanding_blockers:
        return [], []
    expected_ids = [entry["finding_id"] for entry in outstanding_blockers]
    returned_ids = [res.finding_id for res in decision.blocking_resolutions]
    req_ids, req_err = attempt._validate_resolution_request_envelope()
    provenance_matches = False
    if req_err is None and req_ids is not None and isinstance(attempt.revision_resolution_request, dict):
        req = attempt.revision_resolution_request
        mode = req.get("mode", "targeted_revision")
        fallback_instr = req.get("source_revision_instructions") if mode == "targeted_revision" else None
        expected_bindings, expected_shared_digest = build_blocker_bindings(outstanding_blockers, shared_requirements)
        expected_binding_map = dict(expected_bindings)
        actual_binding_map = {
            str(item["finding_id"]): blocker_binding_digest(item, fallback_revision_instructions=fallback_instr)
            for item in req["blocking_findings"]
        }
        actual_shared_digest = shared_requirements_binding_digest(req.get("shared_requirements") or ())
        provenance_matches = (
            actual_binding_map == expected_binding_map
            and actual_shared_digest == expected_shared_digest
        )
    can_clear = (
        provenance_matches
        and len(returned_ids) == len(set(returned_ids))
        and set(returned_ids) == set(expected_ids)
        and attempt.evidence_check_blocker(decision) is None
    )
    if can_clear:
        by_id = {res.finding_id: res for res in decision.blocking_resolutions}
        retained = [
            entry for entry in outstanding_blockers
            if not by_id[entry["finding_id"]].resolved or not by_id[entry["finding_id"]].rationale.strip()
        ]
    else:
        retained = list(outstanding_blockers)
    active_ids = {entry["finding_id"] for entry in retained}
    kept_shared = [
        req for req in shared_requirements
        if any(fid in active_ids for fid in req.get("linked_finding_ids", ()))
    ]
    return retained, kept_shared


def _append_post_critic_review_audit(revisions: list[dict], previous: Attempt, prev_attempt_number: int) -> None:
    """Append resolution/evidence-check audit summary when advancing past a resolution-bearing Critic review."""
    prev_decision = previous.paired_decision()
    if (previous.revision_resolution_request is not None or previous.outstanding_blocker_ids) and prev_decision is not None:
        res_blocker = previous.resolution_blocker(prev_decision)
        ev_blocker = previous.evidence_check_blocker(prev_decision)
        revisions.append({
            "stage": "post_critic_review",
            "attempt": prev_attempt_number,
            "review_digest": previous.review.digest if previous.review else None,
            "approved": prev_decision.approved,
            "score": prev_decision.score,
            "resolution_blocker": res_blocker,
            "evidence_check_blocker": ev_blocker,
            "blocking_resolutions": [item.model_dump() for item in prev_decision.blocking_resolutions],
            "unresolved_finding_ids": [
                item.finding_id for item in prev_decision.blocking_resolutions if not item.resolved
            ],
        })


def _reconcile_outstanding_blockers(
    outstanding_blockers: list[dict],
    attempt: Attempt,
    attempt_number: int,
    next_blocker_seq: int,
    shared_requirements: list[dict] | None = None,
) -> tuple[list[dict], list[dict], int]:
    """Update active mission blockers and shared review requirements fail-closed after a non-terminal attempt.

    Separates authority to CLEAR existing blockers (requiring a valid, complete, current-review
    resolution set matching every active finding_id with applicable evidence checks satisfied) from
    the obligation to RECORD newly raised severity='block' findings and review-level requirements
    from any valid paired Critic decision—including initial analytical, mixed, or non-localizable
    blocking rejections. Unavailable/unparseable reviews and intermediate stage errors preserve
    active state unchanged without fabricating findings.
    """
    active_shared = list(shared_requirements or [])
    decision = attempt.paired_decision()
    if decision is None:
        return list(outstanding_blockers), active_shared, next_blocker_seq

    # 1. Authority to CLEAR existing blockers: ONLY when resolution accounting is valid, complete,
    # non-stale, and all application-owned evidence checks passed.
    retained, kept_shared = _clear_resolved_blockers(
        outstanding_blockers, active_shared, attempt, decision,
    )

    # 2. Obligation to RECORD newly raised blocking findings (even when resolution was missing/incomplete/unknown,
    # or when no prior blockers were active yet).
    retained_sigs = {
        _finding_signature(entry["finding_type"], str(entry["affected_insight"]), str(entry["reason"]))
        for entry in retained
    }
    new_blocks = []
    seen_new_sigs: set[tuple[str, str, str]] = set()
    for finding in decision.findings:
        if finding.severity != "block":
            continue
        sig = _finding_signature(finding.finding_type, finding.affected_insight, finding.reason)
        if sig in retained_sigs or sig in seen_new_sigs:
            continue
        seen_new_sigs.add(sig)
        new_blocks.append(finding)

    # Attribute structural failures & required rewrites directly only when unambiguous; keep ambiguous ones shared.
    per_sf, per_rw, shared_sf, shared_rw = attribute_review_requirements(
        new_blocks,
        decision.structural_failures,
        decision.required_rewrites,
        existing_blockers=retained,
    )

    for idx, finding in enumerate(new_blocks):
        fid = f"BF{next_blocker_seq}"
        next_blocker_seq += 1
        rec = {
            "finding_id": fid,
            "source_attempt": attempt_number,
            "source_review_digest": attempt.review.digest if attempt.review else None,
            "finding_type": finding.finding_type,
            "severity": finding.severity,
            "affected_insight": finding.affected_insight,
            "reason": finding.reason,
            "aligned_structural_failures": per_sf[idx],
            "fix_instructions": per_rw[idx],
            "source_revision_instructions": decision.revision_instructions,
            "original_text": finding.affected_insight,
        }
        retained.append(rec)

    # 3. Preserve active shared review-level requirements until ALL linked blockers are cleared.
    if retained and (shared_sf or shared_rw):
        linked_ids = [entry["finding_id"] for entry in retained]
        # Avoid duplicating identical shared requirements if the exact same review digest was already recorded.
        review_digest = attempt.review.digest if attempt.review else None
        if not any(req.get("source_review_digest") == review_digest and req.get("source_attempt") == attempt_number
                   for req in kept_shared):
            shared_entry: dict = {
                "source_attempt": attempt_number,
                "source_review_digest": review_digest,
                "linked_finding_ids": linked_ids,
                "structural_failures": shared_sf,
                "required_rewrites": shared_rw,
            }
            if decision.revision_instructions and decision.revision_instructions.strip():
                shared_entry["revision_instructions"] = decision.revision_instructions
            kept_shared.append(shared_entry)

    return retained, kept_shared, next_blocker_seq


async def _shared_phase5_synthesis(
    deps: AnalystDeps,
    combined_reports: Dict[str, ProfilerReport],
    strategy: MultiSheetStrategy | None, 
    mission_label: str = "Mission",
    bridge: UIBridge | None = None, render_presentation: bool = True, *,
    planning_mode: PlanningMode = "cdo",
    table_name: str | None = None,
    discovery_hints: dict | None = None,
    planning_summary: dict | None = None,
) -> Attempt:
    """Keep the report, evidence and decision together throughout each attempt."""
    if planning_mode not in _VALID_PLANNING_MODES:
        raise ValueError(f"Unsupported planning mode: {planning_mode!r}.")
    schema_context = _schema_context(deps.dfs, deps.evidence.join_audits, deps.discovery)
    profiles = {k: model_profile(v) for k, v in combined_reports.items()}
    if planning_mode == "autonomous":
        if strategy is not None:
            raise ValueError("Autonomous synthesis cannot accept a CDO strategy.")
        resolved_table = table_name or next(iter(combined_reports), next(iter(deps.dfs), ""))
        template = load_prompt("autonomous_analyst")
        initial = pb.build_autonomous_analyst_prompt(
            template, resolved_table, json.dumps(profiles), schema_context,
            discovery_hints=discovery_hints, planning_summary=planning_summary,
        )
        missing_profile = not resolved_table or resolved_table not in profiles
        primary_questions: tuple[str, ...] = ()
        business_hypothesis = ""
        cross_sheet_hypothesis = ""
        analysis_mode = "separate"
        exploration = None
    else:
        if strategy is None:
            raise ValueError("CDO synthesis requires a strategy.")
        template = _load_specialist_prompt(strategy.specialist_type)
        initial = pb.build_analyst_mission_prompt(
            template, strategy.business_hypothesis, strategy.primary_questions,
            json.dumps(profiles), schema_context, strategy.analysis_mode, strategy.cross_sheet_hypothesis,
            exploration=strategy.exploration,
        )
        missing_profile = any(plan.should_profile and plan.sheet_name not in profiles for plan in strategy.per_sheet_plans)
        primary_questions = tuple(strategy.primary_questions)
        business_hypothesis = strategy.business_hypothesis
        cross_sheet_hypothesis = strategy.cross_sheet_hypothesis
        analysis_mode = strategy.analysis_mode
        exploration = strategy.exploration
    # Only round-trip process-owned, freshly loaded frames. Pandas deep copies share object cells.
    snapshot = pickle.dumps(deps.dfs, protocol=pickle.HIGHEST_PROTOCOL)
    required_measurements: set[Metric] = set()
    required_replay_targets: dict[tuple[Metric, bool, str | None], ReplayTarget] = {}
    evidence_history: list[HistoricalAttemptEvidence] = []
    pending_duplicates = 0
    pre_attempt = Attempt(primary_questions=primary_questions, render_presentation=render_presentation,
                          business_hypothesis=business_hypothesis,
                          cross_sheet_hypothesis=cross_sheet_hypothesis,
                          analysis_mode=analysis_mode,
                          exploration=exploration,
                          planning_mode=planning_mode)
    pre_attempt.evidence.join_audits = deps.evidence.join_audits.copy()
    pre_attempt.evidence.populations = deps.evidence.populations.copy()
    pre_attempt.evidence.source_fingerprints = deps.evidence.source_fingerprints.copy()
    if (pre_blocker := immutable_blocker(pre_attempt.evidence, deps.dfs, required_measurements, missing_profile)) is not None:
        pre_attempt.evidence.add_profiles(combined_reports, deps.dfs)
        pre_attempt.issues = (pre_blocker,)
        if bridge:
            await bridge.emit(5, "Synthesis", "error", pre_attempt.publication_blocker() or pre_blocker)
        return pre_attempt
    previous: Attempt | None = None
    last_draft: tuple[AnalystDraft, EvidenceLedger] | None = None
    last_critic_attempt: tuple[int, Attempt] | None = None
    last_validated_attempt: tuple[int, Attempt] | None = None
    pending_targeted_revision: tuple[int, Attempt, AnalystDraft, dict, dict] | None = None
    post_critic_revision_used = False
    outstanding_blockers: list[dict] = []
    shared_requirements: list[dict] = []
    next_blocker_seq = 1
    for number in range(1, 5):
        blocker_bindings, shared_digest = build_blocker_bindings(outstanding_blockers, shared_requirements)
        attempt = Attempt(primary_questions=primary_questions, render_presentation=render_presentation,
                          business_hypothesis=business_hypothesis,
                          cross_sheet_hypothesis=cross_sheet_hypothesis,
                          analysis_mode=analysis_mode,
                          exploration=exploration,
                          planning_mode=planning_mode,
                          outstanding_blocker_ids=tuple(fid for fid, _ in blocker_bindings),
                          outstanding_blocker_bindings=blocker_bindings,
                          shared_requirements_digest=shared_digest)
        critic_protocol_exhausted = False
        if pending_targeted_revision is not None:
            source_num, source_attempt, base_draft, request, meta = pending_targeted_revision
            pending_targeted_revision = None
            attempt.evidence = _clone_evidence_ledger(source_attempt.evidence)
            attempt.revisions = source_attempt.revisions.copy()
            attempt.critic_protocol_retries = source_attempt.critic_protocol_retries.copy()
            _append_post_critic_review_audit(attempt.revisions, source_attempt, source_num)
            attempt.replay_history = source_attempt.replay_history.copy()
            attempt.evidence_history = tuple(evidence_history)
            attempt.original_draft = base_draft.model_copy(deep=True)
            if (pre_rev_blocker := immutable_blocker(attempt.evidence, deps.dfs, required_measurements, missing_profile)) is not None:
                attempt.issues = (pre_rev_blocker,)
                if bridge:
                    await bridge.emit(5, "Synthesis", "error", attempt.publication_blocker() or pre_rev_blocker)
                return attempt
            if bridge:
                await bridge.emit(5, "Synthesis", "running", f"Targeted post-Critic revision attempt {number}/4.")
            source_decision = source_attempt.paired_decision()
            change: dict = {
                "stage": "post_critic_revision",
                "attempt": number,
                "source_attempt": source_num,
                "source_draft_digest": request["base_digest"],
                "source_review_digest": source_attempt.review.digest if source_attempt.review else None,
                "source_critic_score": source_decision.score if source_decision else None,
                "source_blocking_finding_ids": meta["blocking_finding_ids"],
                "source_blocking_finding_types": meta["blocking_finding_types"],
                "targets": sorted(request["targets"]),
                "targeting_method": meta["targeting_method"],
                "ignored_mismatched_insight_ids": meta["ignored_mismatched_insight_ids"],
                "untouched_warnings": meta["untouched_warnings"],
                "before": request["base_digest"],
                "status": "failed",
            }
            attempt.revisions.append(change)
            stage = "Targeted post-Critic revision"
            draft = None
            try:
                response = await correction_agent.run(
                    json.dumps(request, ensure_ascii=False),
                    usage_limits=UsageLimits(request_limit=1, tool_calls_limit=0),
                )
                change["proposed_edits"] = [edit.model_dump() for edit in response.output.edits]
                change["reason"] = response.output.reason
                try:
                    revised = apply_post_critic_revision(base_draft, request, response.output)
                except ValueError as exc:
                    change["status"] = "rejected"
                    change["rejection_reason"] = str(exc)
                    raise
                change.update(revision_diff(base_draft, revised, attempt.evidence, attempt.evidence))
                draft = revised
                stage = "Aggregate revalidation"
                _validate_candidate(attempt, draft, deps.dfs, required_measurements, missing_profile)
                change.update(status="invalid" if attempt.issues else "validated",
                              remaining_issues=attempt.issues)
                # No nested correction loop: a failed post-Critic revision falls back to full recovery.
                if attempt.structural_blocker() is None and source_attempt.report is not None and attempt.report is not None:
                    stage = "Critic"
                    attempt.revision_resolution_request = build_revision_resolution_request(
                        source_attempt.report,
                        attempt.report,
                        meta,
                        revision_attempt=number,
                        source_attempt=source_num,
                        source_draft_digest=request["base_digest"],
                        source_review_digest=source_attempt.review.digest if source_attempt.review else "",
                        revised_draft_digest=draft_digest(draft),
                    )
                    critic_protocol_exhausted = await _run_critic_review(
                        attempt,
                        profiles,
                        attempt_number=number,
                        call_path="targeted_revision",
                    )
            except Exception:
                attempt.error = f"{stage} failed on attempt {number}."
                if draft is not None and attempt.report is None:
                    attempt.report = unpublished_draft(draft, attempt.evidence)
                logfire.error("Analysis attempt failed", stage=stage, attempt=number)
        else:
            if previous is not None:
                attempt.evidence.invalid_requests = previous.evidence.invalid_requests.copy()
                attempt.revisions = previous.revisions.copy()
                attempt.critic_protocol_retries = previous.critic_protocol_retries.copy()
                _append_post_critic_review_audit(attempt.revisions, previous, number - 1)
                attempt.replay_history = previous.replay_history.copy()
                attempt.evidence_history = tuple(evidence_history)
            attempt.evidence.join_audits = deps.evidence.join_audits.copy()
            attempt.evidence.populations = deps.evidence.populations.copy()
            attempt.evidence.source_fingerprints = deps.evidence.source_fingerprints.copy()
            current = _execution_context(pickle.loads(snapshot), deps.executor)
            current.bind_measurements(deps.dfs, attempt.evidence)
            # Tools contribute measurements; the application owns the audit and fingerprint snapshot.
            current.evidence_writer = attempt.evidence.add
            current.evidence = EvidenceLedger(attempt_id=attempt.evidence.attempt_id, records=MappingProxyType(attempt.evidence.records),
                                              populations=attempt.evidence.populations.copy(),
                                              source_fingerprints=attempt.evidence.source_fingerprints.copy(),
                                              join_audits=attempt.evidence.join_audits.copy())
            attempt.evidence.add_profiles(combined_reports, deps.dfs)
            if previous is not None:
                ordered_targets = tuple(sorted(
                    required_replay_targets.values(),
                    key=lambda t: (t.spec_json, t.legacy, t.source_fingerprint or ""),
                ))
                replay_summary = await asyncio.to_thread(
                    replay_required_measurements,
                    current,
                    attempt.evidence,
                    ordered_targets,
                    attempt_number=number,
                    duplicates_deduplicated=pending_duplicates,
                )
                attempt.replay_summary = replay_summary
                attempt.replay_history.append(replay_summary)
                if (pre_retry_blocker := immutable_blocker(attempt.evidence, deps.dfs, required_measurements, missing_profile)) is not None:
                    attempt.issues = (pre_retry_blocker,)
                    if bridge:
                        await bridge.emit(5, "Synthesis", "error", attempt.publication_blocker() or pre_retry_blocker)
                    return attempt
            prompt = initial + "\nSource row populations: " + json.dumps(attempt.review_payload()["populations"])
            prompt += "\nRequired analytical obligations: " + json.dumps(attempt.review_payload()["obligations"])
            if attempt.evidence.join_audits:
                prompt += ("\nUse population=joined_rows for aggregates over join outputs. "
                           "Compute source-grain measures on the original table. Purpose is a planning assertion. "
                           "Current join audits: " + json.dumps(attempt.review_payload()["join_audits"]))
            if previous is not None:
                decision = previous.paired_decision()
                unresolved_decision = (
                    last_critic_attempt[1].paired_decision()
                    if decision is None and last_critic_attempt is not None
                    else None
                )
                diagnostics: dict = {
                    "failure": previous.error,
                    "check_failures": list(previous.issues) if previous.issues is not None else None,
                    "decision": decision.model_dump() if decision else None,
                }
                if decision is not None:
                    res_issue = previous.resolution_blocker(decision)
                    if res_issue is not None:
                        diagnostics["resolution_failure"] = res_issue
                    ev_issue = previous.evidence_check_blocker(decision)
                    if ev_issue is not None:
                        diagnostics["evidence_check_failure"] = ev_issue
                if unresolved_decision is not None and last_critic_attempt is not None:
                    diagnostics["unresolved_critic_feedback"] = {
                        "attempt": last_critic_attempt[0],
                        "decision": unresolved_decision.model_dump(),
                    }
                if outstanding_blockers:
                    diagnostics["outstanding_blockers"] = _compact_outstanding_blockers_for_prompt(outstanding_blockers)
                if shared_requirements:
                    diagnostics["shared_outstanding_requirements"] = _compact_shared_requirements_for_prompt(
                        shared_requirements
                    )
                if attempt.replay_summary is not None:
                    diagnostics["measurement_replay"] = _compact_replay_diagnostic(attempt.replay_summary)
                use_validated_context = (
                    previous.report is None
                    and not previous.draft_obligations
                    and last_validated_attempt is not None
                )
                obligation_source = last_validated_attempt[1] if use_validated_context and last_validated_attempt is not None else previous
                outstanding = _outstanding_obligations(obligation_source, decision or unresolved_decision)
                if outstanding:
                    diagnostics["outstanding_obligations"] = outstanding
                unrepaired = _unrepaired_invalid_summary(attempt.evidence)
                if unrepaired:
                    diagnostics["unrepaired_invalid_requests"] = unrepaired
                if use_validated_context and last_validated_attempt is not None:
                    retry_ctx = analyst_retry_context(last_validated_attempt[1], attempt)
                    retry_ctx["validated_context_attempt"] = last_validated_attempt[0]
                    retry_ctx["latest_execution_error"] = {
                        "attempt": number - 1,
                        "error": previous.error,
                        "check_failures": list(previous.issues) if previous.issues is not None else None,
                    }
                    if len(previous.revisions) > len(last_validated_attempt[1].revisions):
                        prev_revisions = analyst_retry_context(previous, attempt).get("revisions")
                        if isinstance(prev_revisions, list):
                            retry_ctx["revisions"] = prev_revisions
                else:
                    retry_ctx = analyst_retry_context(previous, attempt)
                prompt += "\n" + pb.build_retry_prompt(
                    _ANALYST_RETRY_TEMPLATE,
                    json.dumps(diagnostics),
                    json.dumps(retry_ctx),
                )
            current_required = attempt.evidence.required_records()
            repeat = [
                json.loads(key) for key in sorted(required_measurements)
                if (rec := current_required.get(key)) is None
                or (rec.status != "computed" and rec.ratio_limitation() is None)
            ]
            prompt += "\nMeasurements to repeat in this attempt: " + json.dumps(repeat)
            prompt += "\nCurrent evidence:\n" + json.dumps(draft_catalog(attempt.evidence), separators=(",", ":"))
            if bridge:
                await bridge.emit(5, "Synthesis", "running", f"Analysis attempt {number}/4.")
            stage = "Analyst"
            draft = None
            try:
                initial_output = (await analyst_agent.run(prompt, deps=current)).output
                draft = AnalystDraft.model_validate(initial_output.model_dump())
                stage = "Selection reconciliation"
                submitted = draft
                draft, reconciliation = reconcile_selection(submitted, attempt.evidence, deps.dfs)
                if reconciliation is not None:
                    attempt.original_draft = submitted.model_copy(deep=True)
                    attempt.revisions.append({**reconciliation, "attempt": number})
                stage = "Aggregate validation"
                if last_draft is not None:
                    prior, ledger = last_draft
                    attempt.revisions.append({"stage": "retry", "attempt": number,
                                              **revision_diff(prior, draft, ledger, attempt.evidence)})
                _validate_candidate(attempt, draft, deps.dfs, required_measurements, missing_profile)

                if (attempt.report is not None and attempt.issues
                        and all(isinstance(issue, TextIssue) for issue in attempt.issues)):
                    stage = "Targeted correction"
                    request = correction_request(draft, attempt.report, frames=deps.dfs, obligations=attempt.obligations)
                    change = {"stage": "correction", "attempt": number, "issues": attempt.issues,
                              "before": request["base_digest"], "status": "failed"}
                    attempt.revisions.append(change)
                    response = await correction_agent.run(
                        json.dumps(request, ensure_ascii=False),
                        usage_limits=UsageLimits(request_limit=1, tool_calls_limit=0),
                    )
                    revised = apply_correction(draft, request, response.output)
                    change.update(revision_diff(draft, revised, attempt.evidence, attempt.evidence))
                    draft = revised
                    stage = "Aggregate revalidation"
                    _validate_candidate(attempt, draft, deps.dfs, required_measurements, missing_profile)
                    change.update(reason=response.output.reason, status="invalid" if attempt.issues else "validated",
                                  remaining_issues=attempt.issues)

                if attempt.structural_blocker() is None:
                    stage = "Critic"
                    if outstanding_blockers and draft is not None:
                        attempt.revision_resolution_request = build_full_recovery_resolution_request(
                            outstanding_blockers,
                            review_attempt=number,
                            current_draft_digest=draft_digest(draft),
                            shared_requirements=shared_requirements,
                        )
                    critic_protocol_exhausted = await _run_critic_review(
                        attempt,
                        profiles,
                        attempt_number=number,
                        call_path="standard",
                    )
            except Exception:
                attempt.error = f"{stage} failed on attempt {number}."
                if draft is not None and attempt.report is None:
                    attempt.report = unpublished_draft(draft, attempt.evidence)
                if attempt.issues is None and any(
                    r.source == "measurement" and r.required and r.status != "computed"
                    and r.ratio_limitation() is None
                    and not (r.status == "invalid" and (req := attempt.evidence.invalid_requests.get(k)) is not None and req.corrected_by is not None)
                    for k, r in attempt.evidence.records.items()
                ):
                    attempt.issues = ("A required measurement did not complete successfully.",)
                logfire.error("Analysis attempt failed", stage=stage, attempt=number)
        terminal = immutable_blocker(attempt.evidence, deps.dfs, required_measurements, missing_profile)
        if terminal is not None:
            if attempt.issues is None or terminal not in attempt.issues:
                attempt.issues = (terminal, *(attempt.issues or ()))
            elif attempt.issues[0] != terminal:
                attempt.issues = (terminal, *(i for i in attempt.issues if i != terminal))
            if attempt.error and terminal not in attempt.error:
                attempt.error = f"{terminal} ({attempt.error})"
        blocker = attempt.publication_blocker()
        if bridge:
            await bridge.emit(5, "Synthesis", "error" if blocker else "done",
                              blocker or "Critic approved and scoped aggregate checks passed.")
        if not blocker or terminal is not None or critic_protocol_exhausted:
            return attempt
        evidence_history.append(attempt.snapshot_evidence(number))
        attempt_targets, pending_duplicates = attempt.evidence.required_replay_targets()
        for target in attempt_targets:
            identity = target.identity_key()
            existing = required_replay_targets.get(identity)
            if existing is None:
                required_replay_targets[identity] = target
            else:
                merged_ids = tuple(dict.fromkeys((*existing.historical_evidence_ids, *target.historical_evidence_ids)))
                required_replay_targets[identity] = replace(existing, historical_evidence_ids=merged_ids)
        required_measurements.update(attempt.evidence.requested_measurements())
        if draft is not None:
            last_draft = (draft, attempt.evidence)
        if attempt.structural_blocker() is None and attempt.report is not None:
            last_validated_attempt = (number, attempt)
        attempt_decision = attempt.paired_decision()
        if attempt_decision is not None:
            last_critic_attempt = (number, attempt)
            prior_blockers, prior_shared = _clear_resolved_blockers(
                outstanding_blockers, shared_requirements, attempt, attempt_decision,
            )
            active_checks = attempt.active_evidence_checks()
            checks_allow_targeted = (
                not active_checks
                or (
                    {r.check_id for r in attempt_decision.evidence_check_responses}
                    == {c["check_id"] for c in active_checks}
                    and len(attempt_decision.evidence_check_responses) == len(active_checks)
                    and not evidence_check_requires_analytical_recovery(
                        active_checks, attempt_decision.evidence_check_responses
                    )
                )
            )
            planned_targeted = False
            if (
                not prior_blockers
                and not prior_shared
                and number < 4
                and not post_critic_revision_used
                and attempt.structural_blocker() is None
                and attempt.report is not None
                and draft is not None
                and attempt.coverage_source_json is None
                and not attempt_decision.approved
                and checks_allow_targeted
            ):
                plan = plan_post_critic_revision(
                    draft, attempt.report, attempt_decision,
                    frames=deps.dfs, obligations=attempt.obligations,
                    start_finding_seq=next_blocker_seq,
                )
                if plan.eligible and plan.request is not None:
                    outstanding_blockers = build_outstanding_blockers(
                        attempt.report,
                        plan.metadata,
                        source_attempt=number,
                        source_draft_digest=plan.request["base_digest"],
                        source_review_digest=attempt.review.digest if attempt.review else "",
                    )
                    shared_requirements = []
                    next_blocker_seq += len(outstanding_blockers)
                    pending_targeted_revision = (
                        number, attempt, draft.model_copy(deep=True), plan.request, plan.metadata,
                    )
                    post_critic_revision_used = True
                    planned_targeted = True
            if not planned_targeted:
                outstanding_blockers, shared_requirements, next_blocker_seq = _reconcile_outstanding_blockers(
                    outstanding_blockers, attempt, number, next_blocker_seq, shared_requirements,
                )
        previous = attempt
    return attempt


async def _shared_phase5_5_persist_memory(
    attempt: Attempt, manager: MemoryManager, store: AnalystMemoryStore, result: MissionResult,
) -> None:
    """Count each final, evidence-bound decision once, even a warning-free rejection."""
    critic = attempt.paired_decision()
    if critic is None or not store.history_available or store.skipped_records:
        return
    eligible = attempt.publication_blocker() is None
    try:
        records = [JoinMemoryRecord.from_audit(store.schema_hash, audit, critic.score)
                   for audit in attempt.evidence.join_audits.values() if eligible and audit.matched_pairs]
        warnings = [
            QualityWarning(schema_hash=store.schema_hash, finding_type=f.finding_type,
                           affected_column_or_insight=f.affected_insight, reason=f.reason, severity="warn")
            for f in critic.findings if f.severity == "warn"
        ]
        await manager.persist(store, records, warnings, critic_approved=eligible)
        result["memory_status"] = "updated"
    except MemorySourceConflict:
        raise
    except Exception:
        result["memory_status"] = "write_failed"
        result["memory_notices"].append("Memory update failed. This review may be absent from future history.")


async def _shared_phase6_formatting(
    title: str, 
    filename: str, 
    strategy: MultiSheetStrategy | None, 
    attempt: Attempt
) -> str | None:
    """Shared Phase 6: PPTX generation architecture."""
    review = attempt.review
    report, critic = attempt.report, attempt.paired_decision()
    if (attempt.publication_blocker() or report is None or critic is None
            or critic.presentation_approved is not True):
        return None
    preview = attempt.presentation_preview()
    if preview is None:
        return None
        
    stage = "layout"
    try:
        sections = reviewed_sections(report, critic)
        layout = default_layout(sections)
        if attempt.review != review or attempt.publication_blocker():
            return None
        analysis_mode = strategy.analysis_mode if strategy is not None else (attempt.analysis_mode or "separate")
        spec = PresentationSpec(deck_title=title, subtitle="Critic-reviewed report",
                                slides=resolve_layout(layout, sections), critic_score=critic.score,
                                analysis_mode=analysis_mode)
        verify_presentation_coverage(spec, report, critic, reviewed_preview=preview)
        from pptx_renderer import render_pptx, validate_rendered_pptx

        stage = "render"
        OUTPUT_DIR.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=OUTPUT_DIR) as staging:
            candidate = Path(staging) / "presentation.pptx"
            rendered = render_pptx(spec.model_copy(deep=True), str(candidate))
            if Path(rendered).resolve() != candidate.resolve() or not candidate.is_file():
                return None
            stage = "validate"
            validate_rendered_pptx(candidate, spec)
            if attempt.review != review or attempt.publication_blocker():
                return None
            stage = "publish"
            destination = OUTPUT_DIR / f"{Path(filename).stem}_{uuid4().hex}.pptx"
            candidate.replace(destination)
            return str(destination)
    except Exception as exc:
        logfire.error("Presentation generation failed", stage=stage, error_type=type(exc).__name__)
        return None


class DataAvailabilityError(ValueError):
    """A safe, operator-facing explanation of a data availability failure."""


def _execution_context(dfs: dict[str, pd.DataFrame], backend: CodeExecutionBackend | None) -> AnalystDeps:
    return AnalystDeps(dfs=dfs, executor=backend, namespace={"dfs": dfs, "pd": pd, "np": np})


async def _check_data_access(deps: AnalystDeps, expected: dict[str, int], digests: dict[str, str] | None = None) -> None:
    """Exercise the same namespace and output channel used by the analyst."""
    if not expected:
        raise DataAvailabilityError("No tables are available in the source.")
    if deps.executor is None:
        raise DataAvailabilityError("No execution backend is available.")
    # repr quotes table names as Python literals. Only booleans and a synthetic sum are printed.
    probe = (
        "from lib.frame_integrity import frame_digest as _frame_digest\n"
        f"expected_counts = {expected!r}\n"
        f"expected_digests = {digests or {}!r}\n"
        "print(set(dfs) == set(expected_counts) and all("
        "isinstance(dfs[name], pd.DataFrame) and len(dfs[name]) == count "
        "for name, count in expected_counts.items()) and all("
        "_frame_digest(dfs[n]) == d "
        "for n, d in expected_digests.items()), int(np.sum([2, 5])))\n"
        "del expected_counts, expected_digests, _frame_digest"
    )
    try:
        output = await deps.executor.run(probe, deps.namespace)
    except Exception:
        raise DataAvailabilityError("The execution backend could not access the expected tables.") from None
    if output != "True 7":
        raise DataAvailabilityError("Backend tables, row membership, counts or calculation output did not match.")


def _load_sql_source(source: str, manager: MemoryManager | None = None) -> tuple[GlobalDiscoveryMap, dict[str, pd.DataFrame]]:
    engine, _ = resolve_sql_connection(source)
    try:
        database = sqlite_source_path(engine)
        if database is not None:
            if not database.is_file():
                raise DataAvailabilityError("The SQLite source file is unavailable.")
            if manager is not None:
                manager.protect_source(database, sqlite=True)
        return load_sql_discovery(engine, "SQL database")
    finally:
        engine.dispose()


def _single_strategy(sheet: str, strategy: AnalysisStrategy) -> MultiSheetStrategy:
    plan = SheetAnalysisPlan(
        sheet_name=sheet, should_profile=True, primary_focus=strategy.business_hypothesis,
        id_like_columns=strategy.id_like_columns,
        excluded_from_profiling=strategy.excluded_from_profiling,
        correlation_columns=strategy.correlation_columns if strategy.run_correlation_matrix else [],
        run_correlation_matrix=strategy.run_correlation_matrix,
        run_outlier_detection=strategy.run_outlier_detection,
        target_columns_for_outliers=strategy.target_columns_for_outliers if strategy.run_outlier_detection else [],
    )
    return MultiSheetStrategy(
        analysis_mode="separate", business_hypothesis=strategy.business_hypothesis,
        primary_questions=strategy.primary_questions, reasoning=strategy.reasoning,
        specialist_type=strategy.specialist_type, per_sheet_plans=[plan],
        joins_to_execute=[], cross_sheet_hypothesis="",
        exploration=strategy.exploration,
    )


async def _build_planning_context(
    discovery: GlobalDiscoveryMap,
    dfs: Dict[str, pd.DataFrame],
) -> dict:
    """Shared read-only preliminary planning summary built before single or relational CDO calls."""
    return await asyncio.to_thread(build_planning_summary, discovery, dfs)


async def _single_analysis(
    discovery: GlobalDiscoveryMap, deps: AnalystDeps, result: MissionResult, bridge: UIBridge | None,
    *, render_presentation: bool = True, planning_mode: PlanningMode = "cdo",
) -> Attempt:
    meta = next(iter(discovery.sheets.values()))
    planning_summary = await _build_planning_context(discovery, deps.dfs)
    if planning_mode == "autonomous":
        if bridge:
            await bridge.emit(2, "Preparation", "done", "Autonomous single-table preparation complete.")
        profile = await asyncio.to_thread(
            get_full_profile,
            deps.dfs[meta.name],
            skip_discrete_outliers=True,
            outlier_columns=None,
            excluded_columns=[],
            correlation_columns=None,
            repeated_columns=set(),
        )
        for note in meta.numeric_limitations:
            if note not in profile.numeric_limitations:
                profile.numeric_limitations.append(note)
        profiles = {meta.name: profile}
        result["profile_results"] = profiles
        discovery_hints = meta.model_dump(
            exclude={"population": True, "numeric_limitations": True, **_PRIVATE_SHEET_FIELDS}
        )
        return await _shared_phase5_synthesis(
            deps, profiles, None, result["route"], bridge, render_presentation,
            planning_mode="autonomous",
            table_name=meta.name,
            discovery_hints=discovery_hints,
            planning_summary=planning_summary,
        )
    metadata = meta.model_dump_json(exclude=_PRIVATE_SHEET_FIELDS)
    strategy_prompt = pb.build_cdo_single_prompt(meta.name, metadata, planning_summary)
    response = await orchestrator_agent.run(strategy_prompt)
    original = response.output
    strategy = _single_strategy(meta.name, original)
    result["strategy"] = strategy
    if bridge:
        await bridge.emit(2, "Strategy", "done", "Strategy defined.")
    _, profile = await _profile_sheet_async(deps.dfs[meta.name], strategy.per_sheet_plans[0],
                                            original.run_correlation_matrix)
    for note in meta.numeric_limitations:
        if note not in profile.numeric_limitations:
            profile.numeric_limitations.append(note)
    profiles = {meta.name: profile}
    result["profile_results"] = profiles
    return await _shared_phase5_synthesis(deps, profiles, strategy, result["route"], bridge, render_presentation)


@asynccontextmanager
async def _optional_history(manager: MemoryManager, key: str | None, result: MissionResult):
    """Contain history failures without retrying analysis or bypassing source isolation."""
    if key is None:
        result["memory_status"] = "unavailable"
        result["memory_notices"].append(
            "Memory disabled for a non-file source. Supply a refresh family to enable history."
        )
        yield AnalystMemoryStore(schema_hash="none", history_available=False)
        return
    try:
        try:
            await manager.init()
            store = await manager.load(key)
        except MemorySourceConflict:
            raise
        except Exception:
            result["memory_status"] = "unavailable"
            result["memory_notices"].append("Memory unavailable. Analysis proceeds without history or memory updates.")
            store = AnalystMemoryStore(schema_hash=key, history_available=False)
        else:
            if store.skipped_records:
                result["memory_status"] = "partial"
                result["memory_notices"].append(
                    f"Memory skipped {store.skipped_records} invalid records. History is read-only for this run."
                )
            else:
                result["memory_status"] = "available"
        yield store
    finally:
        try:
            await manager.close()
        except Exception:
            result["memory_notices"].append("Memory connection cleanup failed.")


async def _relational_analysis(
    discovery: GlobalDiscoveryMap, deps: AnalystDeps, expected: dict[str, int],
    result: MissionResult, bridge: UIBridge | None, manager: MemoryManager, refresh_family: str | None,
    *, render_presentation: bool = True,
) -> Attempt:
    label = result["route"]
    key = mission_memory_key(discovery.model_dump(), manager.source_path,
                             deps.evidence.source_fingerprints, refresh_family)
    async with _optional_history(manager, key, result) as store:
        planning_summary = await _build_planning_context(discovery, deps.dfs)
        strategy = await _shared_phase2_strategy(
            discovery, store, AgentDeps(memory_store=store, schema_hash=store.schema_hash), label, bridge,
            planning_summary=planning_summary,
        )
        result["strategy"] = strategy
        if strategy is None:
            result["reason"] = "Strategy generation failed."
            return Attempt(error=result["reason"])
        if (strategy.analysis_mode in {"joined", "both"}) != bool(strategy.joins_to_execute):
            raise JoinError("The analysis mode and requested join contracts disagree.")
        batch = await _shared_phase3_joins(deps.dfs, strategy, bridge)
        if batch.audits:
            deps.evidence.join_audits = batch.audits
            deps.evidence.source_fingerprints.update(batch.fingerprints)
            derived = {name: a.actual_rows for name, a in batch.audits.items()}
            await _check_data_access(deps, expected | derived, deps.evidence.source_fingerprints)
            result["join_audits"] = batch.audits.copy()
        profiles = await _shared_phase4_profiling(deps.dfs, strategy, label, bridge, deps.evidence.join_audits)
        result["profile_results"] = profiles
        attempt = await _shared_phase5_synthesis(deps, profiles, strategy, label, bridge, render_presentation)
        await _shared_phase5_5_persist_memory(attempt, manager, store, result)
    return attempt


async def _mission(route: MissionRoute, source: str | Path, target_sheet: str | None, bridge: UIBridge | None,
                   population_overrides: PopulationOverrides | None = None,
                   header_overrides: dict[str, int] | None = None, *,
                   csv_schema: CsvSchema | None = None, csv_missing_values: CsvMissingValues | None = None,
                   refresh_family: str | None = None, render_presentation: bool = True,
                   planning_mode: PlanningMode = "cdo") -> MissionResult:
    if planning_mode not in _VALID_PLANNING_MODES:
        return mission_result(route, "Unsupported planning mode. Use 'cdo' or 'autonomous'.")
    if planning_mode == "autonomous" and route != "single-sheet":
        return mission_result(
            route,
            "Autonomous planning mode applies only to single-table CSV and Excel analyses.",
            planning_mode=planning_mode,
        )
    if refresh_family is not None and (not isinstance(refresh_family, str) or not refresh_family.strip()
                                       or refresh_family != refresh_family.strip() or len(refresh_family) > 128):
        return mission_result(route, "Use a nonblank refresh family of up to 128 characters without outer spaces.",
                              planning_mode=planning_mode)
    result = mission_result(route, planning_mode=planning_mode)
    try:
        backend = get_execution_backend()
        result["backend"] = type(backend).__name__
        detail = f"Route: {route} | Backend: {result['backend']}"
        print(detail)
        if bridge:
            await bridge.emit(1, "Preflight", "running", detail)
        result["preflight"] = "failed"
        manager = None if route == "single-sheet" else MemoryManager()
        if route == "sql":
            discovery, dfs = await asyncio.to_thread(_load_sql_source, str(source), manager)
            title, filename = "Database analysis", "output_sql.pptx"
        else:
            # The service already selected and size-checked its absolute Path.
            path = source if isinstance(source, Path) and source.is_absolute() else resolve_file_path(str(source))
            if not path.is_file() or path.suffix.lower() not in {".csv", ".xlsx"}:
                raise DataAvailabilityError("A readable CSV or XLSX source file is required.")
            if manager is not None:
                manager.protect_source(path)
            discovery, dfs = await asyncio.to_thread(
                load_file_discovery, path, target_sheet, single_sheet=route == "single-sheet",
                population_overrides=population_overrides, header_overrides=header_overrides,
                csv_schema=csv_schema, csv_missing_values=csv_missing_values
            )
            title, filename = f"{path.stem} Analysis", f"output_{path.stem}_multi.pptx"
            if route == "single-sheet":
                sheet = next(iter(discovery.sheets))
                title, filename = f"{sheet} Analysis", f"output_{path.stem}_{sheet}.pptx"
        expected = {name: meta.row_count for name, meta in discovery.sheets.items()}
        deps = _execution_context(dfs, backend)
        deps.discovery = discovery
        for name, meta in discovery.sheets.items():
            if meta.population is None or meta.population.included_count != meta.row_count or meta._frame_digest is None:
                raise DataAvailabilityError("Source population provenance is missing or inconsistent.")
            result["populations"][name] = meta.population
            deps.evidence.source_fingerprints[name] = meta._frame_digest
        deps.evidence.populations = result["populations"].copy()
        await _check_data_access(deps, expected, deps.evidence.source_fingerprints)
        result["preflight"] = "passed"
        detail = f"Data access preflight passed for {len(expected)} table(s)."
        print(detail)
        if bridge:
            await bridge.emit(1, "Preflight", "done", detail)
        if not any(expected.values()):
            result["reason"] = ("The analytical population contains zero rows after selection."
                                if any(pop.loaded_count for pop in result["populations"].values())
                                else "The source is accessible but contains zero rows.")
            if bridge:
                await bridge.emit(1, "Analysis", "error", result["reason"])
            return result

        if openrouter_provider is None:
            result["reason"] = "Model configuration requires OPENROUTER_API_KEY."
            return result
        if route == "single-sheet":
            attempt = await _single_analysis(discovery, deps, result, bridge, render_presentation=render_presentation,
                                             planning_mode=planning_mode)
        else:
            assert manager is not None
            attempt = await _relational_analysis(discovery, deps, expected, result, bridge, manager, refresh_family,
                                                 render_presentation=render_presentation)

        result["revision_history"] = [*attempt.revisions, *attempt.critic_protocol_retries]
        result["measurement_replay"] = attempt.replay_history
        release = attempt.analytical_result()
        review = attempt.review
        artifact = None
        if render_presentation and release is not None:
            strategy = result["strategy"]
            result["presentation_status"] = "failed"
            decision = attempt.paired_decision()
            if decision and decision.presentation_approved is True and attempt.presentation_preview() is not None:
                artifact = await _shared_phase6_formatting(title, filename, strategy, attempt)
            else:
                result["reason"] = "No approved presentation preview is available."
        report, critic = attempt.report, attempt.paired_decision()
        blocker = attempt.publication_blocker()
        if not blocker and (release is None or review != attempt.review):
            blocker = "The Critic decision changed after analytical review."
            critic = None
        if attempt.issues is not None:
            result["validation_status"] = ("failed" if attempt.issues or
                                           (attempt.review is not None and critic is None) else "scoped_checks_passed")
        if critic is not None:
            result["critic_score"] = critic.score
            resolution_issue = attempt.resolution_blocker(critic)
            evidence_issue = attempt.evidence_check_blocker(critic)
            result["critic_decision"] = (
                "approved"
                if (critic.approved and resolution_issue is None and evidence_issue is None)
                else "rejected"
            )
        if blocker:
            if report is not None:
                result["narrative"] = "Unpublished draft\n\n" + render_claims(report.final_report_markdown, report)
            result["reason"] = blocker
            if critic is not None and (
                not critic.approved
                or attempt.resolution_blocker(critic) is not None
                or attempt.evidence_check_blocker(critic) is not None
            ):
                result["analysis_status"] = "rejected"
        else:
            assert release is not None
            result.update(analytical_result=release, narrative=release.narrative, analysis_status="completed")
            if artifact:
                result.update(pptx_path=artifact, presentation_status="generated")
                if bridge:
                    await bridge.emit(6, "Rendering", "done", "Presentation generated.")
            elif render_presentation and not result["reason"]:
                result["reason"] = "Presentation generation failed or produced no current artifact."
    except JoinError as exc:
        result["reason"] = str(exc)
        result["join_failure"] = exc.rejection
        result["validation_status"] = "failed"
    except BackendConfigurationError as exc:
        result["reason"] = str(exc)
    except (DataAvailabilityError, PopulationError, MemorySourceConflict, SourcePathError) as exc:
        result["preflight"] = "failed"
        result["reason"] = str(exc)
    except Exception:
        result["reason"] = (
            "The data source or selected sheet could not be read."
            if result["preflight"] == "failed" else "Mission planning or analysis did not finish."
        )
    if bridge and result["reason"]:
        await bridge.emit(6, "Mission", "error", result["reason"])
    return result


async def execute_analysis_mission(file_path: str | Path, target_sheet: str | None = None, bridge: UIBridge | None = None, *,
                                   population_overrides: PopulationOverrides | None = None,
                                   header_overrides: dict[str, int] | None = None, csv_schema: CsvSchema | None = None,
                                   csv_missing_values: CsvMissingValues | None = None,
                                   render_presentation: bool = True,
                                   planning_mode: PlanningMode = "cdo") -> MissionResult:
    return await _mission("single-sheet", file_path, target_sheet, bridge, population_overrides, header_overrides,
                          csv_schema=csv_schema, csv_missing_values=csv_missing_values,
                          render_presentation=render_presentation, planning_mode=planning_mode)


async def execute_multi_sheet_mission(file_path: str | Path, bridge: UIBridge | None = None, *,
                                      population_overrides: PopulationOverrides | None = None,
                                      header_overrides: dict[str, int] | None = None,
                                      refresh_family: str | None = None, render_presentation: bool = True) -> MissionResult:
    return await _mission("multi-sheet", file_path, None, bridge, population_overrides, header_overrides,
                          refresh_family=refresh_family, render_presentation=render_presentation)


async def execute_sql_mission(connection_input: str, bridge: UIBridge | None = None, *,
                              refresh_family: str | None = None, render_presentation: bool = True) -> MissionResult:
    return await _mission("sql", connection_input, None, bridge, refresh_family=refresh_family, render_presentation=render_presentation)
