"""
agents.py
---------
Defines all PydanticAI agents used in the analysis pipeline.
Optimized for modular execution and structured visualization data.
"""

import asyncio
import hashlib
import json
import math
import os
import re
from decimal import Decimal
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Dict, Literal, Optional, Any, Mapping, Sequence

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

import logfire
from execution_backend import LocalExecBackend, CodeExecutionBackend
from schema import (
    AnalysisStrategy,
    AnalystDraft,
    DraftCorrection,
    CriticReport,
    MultiSheetStrategy,
)
from memory_schema import AnalystMemoryStore
from lib.validation import Evidence, EvidenceLedger, ReplayFailureKind, ReplayTarget, _safe_spec_label
from lib.report_compiler import report_refs
from lib.measurements import MeasurementError, MeasurementOptions, MeasurementSpec, calculate, count_and_population
from lib.frame_integrity import frame_digest
from lib.joins import JoinAudit
from pydantic import JsonValue, ValidationError

# Load environment configuration
load_dotenv()

# ---------------------------------------------------------------------------
# Dependency Containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MeasurementSource:
    frame: pd.DataFrame
    fingerprint: str
    expected_rows: int
    audit: JoinAudit | None


@dataclass
class AnalystDeps:
    """
    Container for Analyst Agent dependencies.
    - dfs: Dictionary of DataFrames for analysis.
    - executor: The engine used to run Python code (Local or E2B).
    - namespace: State dictionary maintained between code executions.
    """
    dfs: Dict[str, pd.DataFrame]
    executor: Optional[CodeExecutionBackend] = None
    namespace: Dict[str, Any] = field(default_factory=dict)
    evidence: EvidenceLedger = field(default_factory=EvidenceLedger)
    measurement_sources: Mapping[str, MeasurementSource] = field(default_factory=dict)
    evidence_writer: Callable[[Evidence], str] | None = None
    discovery: Any = None

    def record(self, evidence: Evidence) -> str:
        return (self.evidence_writer or self.evidence.add)(evidence)

    def bind_measurements(self, frames: dict[str, pd.DataFrame], evidence: EvidenceLedger):
        """Snapshot source provenance separately from the writable tool catalog and exploration frames."""
        sources = {}
        for name, fingerprint in evidence.source_fingerprints.items():
            pop, audit = evidence.populations.get(name), evidence.join_audits.get(name)
            if name not in frames:
                continue
            if audit is not None:
                if pop is not None or audit.contract.result_name != name or audit.expected_rows != audit.actual_rows:
                    continue
                rows = audit.actual_rows
            elif pop is not None:
                rows = pop.included_count
            else:
                continue
            sources[name] = MeasurementSource(frames[name], fingerprint, rows, audit)
        self.measurement_sources = MappingProxyType(sources)

@dataclass
class AgentDeps:
    """
    Shared dependencies for orchestration agents (CDO).
    Carries historical memory context for multi-sheet/SQL missions.
    """
    memory_store: AnalystMemoryStore = field(
        default_factory=lambda: AnalystMemoryStore(schema_hash="none")
    )
    schema_hash: str = "none"

# ---------------------------------------------------------------------------
# Backend Factory
# ---------------------------------------------------------------------------

class BackendConfigurationError(ValueError):
    """The mission cannot use the requested execution environment."""


def get_execution_backend() -> CodeExecutionBackend:
    selection = os.getenv("EXECUTION_BACKEND", "").strip()
    if selection == "local":
        return LocalExecBackend()
    if selection == "e2b":
        if not os.getenv("E2B_API_KEY"):
            raise BackendConfigurationError("E2B requires E2B_API_KEY and is currently unavailable.")
        raise BackendConfigurationError("The experimental E2B backend is unavailable for missions.")
    raise BackendConfigurationError("Set EXECUTION_BACKEND explicitly to local or e2b.")


# ---------------------------------------------------------------------------
# Provider & Model Configuration
# ---------------------------------------------------------------------------

def load_prompt(name: str) -> str:
    """Load a system prompt template from the prompts/ directory."""
    return (Path(__file__).resolve().parent / "prompts" / f"{name}.txt").read_text(encoding="utf-8").strip()


api_key = os.getenv("OPENROUTER_API_KEY")
openrouter_provider = (
    OpenAIProvider(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    if api_key else None
)


def _configured_model(name: str, *, single_request: bool = False) -> OpenAIChatModel | None:
    # Allow the CLI and GUI to report configuration errors through the mission result.
    if openrouter_provider is None:
        return None
    provider = openrouter_provider
    if single_request:
        # PydanticAI's request limit does not count retries inside the OpenAI client.
        provider = OpenAIProvider(openai_client=provider.client.with_options(max_retries=0))
    return OpenAIChatModel(name, provider=provider)


# ---------------------------------------------------------------------------
# Model Configurations (Tiered Resource Allocation)
# ---------------------------------------------------------------------------

# --- Model Selection ---
# Model IDs can be overridden independently without changing source code.
# OpenRouter's Auto Router avoids pinning the project to a retired model.
DEFAULT_MODEL = "openrouter/auto"
CDO_MODEL = os.getenv("OPENROUTER_CDO_MODEL", DEFAULT_MODEL)
ANALYST_MODEL = os.getenv("OPENROUTER_ANALYST_MODEL", DEFAULT_MODEL)
CRITIC_MODEL = os.getenv("OPENROUTER_CRITIC_MODEL", DEFAULT_MODEL)

# --- Heavy: High-capacity planning (CDO) ---
# Used for complex schema mapping and strategy generation.
DEFAULT_CDO_MAX_TOKENS = 8000
DEFAULT_ANALYST_MAX_TOKENS = 8000
DEFAULT_CRITIC_MAX_TOKENS = 5000
DEFAULT_CORRECTION_MAX_TOKENS = 2000
MIN_ROLE_MAX_TOKENS = 1000
MAX_ROLE_MAX_TOKENS = 16000
_CANONICAL_POSITIVE_INT = re.compile(r"^[1-9][0-9]*$")

SUPPORTED_REASONING_MODEL = "openai/gpt-5.4-mini"
ROLE_REASONING_EFFORTS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "CDO": ("none", "low", "medium", "high"),
    "ANALYST": ("none", "low", "medium", "high"),
    "CRITIC": ("high",),
    "CORRECTION": ("none", "low"),
})


def _parse_role_max_tokens(env_var: str, default: int) -> int:
    raw = os.getenv(env_var)
    if raw is None:
        return default
    if not raw.isascii() or len(raw) > 10 or not _CANONICAL_POSITIVE_INT.fullmatch(raw):
        raise ValueError(
            f"{env_var} must be unset or an integer between {MIN_ROLE_MAX_TOKENS} and {MAX_ROLE_MAX_TOKENS}."
        )
    value = int(raw)
    if value < MIN_ROLE_MAX_TOKENS or value > MAX_ROLE_MAX_TOKENS:
        raise ValueError(
            f"{env_var} must be unset or an integer between {MIN_ROLE_MAX_TOKENS} and {MAX_ROLE_MAX_TOKENS}."
        )
    return value


def _parse_role_reasoning_effort(role: str, env_var: str, model_env_var: str, model: str) -> str | None:
    effort = os.getenv(env_var)
    if effort is None:
        return None
    allowed = ROLE_REASONING_EFFORTS[role]
    if effort not in allowed:
        if len(allowed) == 1:
            raise ValueError(f"{env_var} must be unset or set to {allowed[0]}.")
        raise ValueError(f"{env_var} must be unset or one of: {', '.join(allowed)}.")
    if model != SUPPORTED_REASONING_MODEL:
        raise ValueError(f"{env_var} requires {model_env_var}={SUPPORTED_REASONING_MODEL}.")
    return effort


def _apply_reasoning_effort(settings: ModelSettings, effort: str | None) -> ModelSettings:
    if effort is not None:
        # OpenAI Chat Completions forwards extra_body as top-level OpenRouter JSON.
        settings["extra_body"] = {"reasoning": {"effort": effort}}
    return settings


def _cdo_settings() -> ModelSettings:
    settings = ModelSettings(max_tokens=DEFAULT_CDO_MAX_TOKENS)
    effort = _parse_role_reasoning_effort(
        "CDO", "OPENROUTER_CDO_REASONING_EFFORT", "OPENROUTER_CDO_MODEL", CDO_MODEL
    )
    return _apply_reasoning_effort(settings, effort)


def _analyst_settings() -> ModelSettings:
    settings = ModelSettings(
        max_tokens=_parse_role_max_tokens("OPENROUTER_ANALYST_MAX_TOKENS", DEFAULT_ANALYST_MAX_TOKENS)
    )
    effort = _parse_role_reasoning_effort(
        "ANALYST", "OPENROUTER_ANALYST_REASONING_EFFORT", "OPENROUTER_ANALYST_MODEL", ANALYST_MODEL
    )
    return _apply_reasoning_effort(settings, effort)


def _correction_settings() -> ModelSettings:
    settings = ModelSettings(max_tokens=DEFAULT_CORRECTION_MAX_TOKENS)
    effort = _parse_role_reasoning_effort(
        "CORRECTION", "OPENROUTER_CORRECTION_REASONING_EFFORT", "OPENROUTER_ANALYST_MODEL", ANALYST_MODEL
    )
    return _apply_reasoning_effort(settings, effort)


def _critic_settings() -> ModelSettings:
    settings = ModelSettings(
        max_tokens=_parse_role_max_tokens("OPENROUTER_CRITIC_MAX_TOKENS", DEFAULT_CRITIC_MAX_TOKENS)
    )
    effort = _parse_role_reasoning_effort(
        "CRITIC", "OPENROUTER_CRITIC_REASONING_EFFORT", "OPENROUTER_CRITIC_MODEL", CRITIC_MODEL
    )
    return _apply_reasoning_effort(settings, effort)


HEAVY_MODEL = _cdo_settings()

# ---------------------------------------------------------------------------
# Agent Definitions
# ---------------------------------------------------------------------------

# Agent 1: Chief Data Officer (Single-Sheet)
orchestrator_agent: Agent[None, AnalysisStrategy] = Agent(
    _configured_model(CDO_MODEL),
    output_type=AnalysisStrategy,
    system_prompt=load_prompt("cdo_strategy"),
    model_settings=HEAVY_MODEL,
)

# Agent 2: Senior Data Analyst
analyst_agent: Agent[AnalystDeps, AnalystDraft] = Agent(
    _configured_model(ANALYST_MODEL),
    deps_type=AnalystDeps,
    output_type=AnalystDraft,
    system_prompt=load_prompt("analyst_synthesis"),
    model_settings=_analyst_settings(),
)

# Separate output contract, no Analyst dependencies, conversation history or function tools.
correction_agent: Agent[None, DraftCorrection] = Agent(
    _configured_model(ANALYST_MODEL, single_request=True),
    output_type=DraftCorrection,
    system_prompt=load_prompt("self_validation"),
    model_settings=_correction_settings(),
    retries=0,
    output_retries=0,
)

# Agent 3: Critic / Auditor
critic_agent: Agent[None, CriticReport] = Agent(
    _configured_model(CRITIC_MODEL),
    output_type=CriticReport,
    system_prompt=load_prompt("critic_auditor"),
    model_settings=_critic_settings(),
)

# Agent 4: Multi-Sheet/SQL CDO
multi_orchestrator_agent: Agent[AgentDeps, MultiSheetStrategy] = Agent(
    _configured_model(CDO_MODEL),
    deps_type=AgentDeps,
    output_type=MultiSheetStrategy,
    system_prompt=load_prompt("cdo_multi_sheet"),
    model_settings=HEAVY_MODEL,
)

# ---------------------------------------------------------------------------
# Analyst Tools
# ---------------------------------------------------------------------------

async def _run_analysis_code(deps: AnalystDeps, code: str) -> str:
    if deps.executor is None:
        raise RuntimeError("Execution backend unavailable.")
    if not deps.namespace:
        deps.namespace.update({"dfs": deps.dfs, "pd": pd, "np": np})
    return await deps.executor.run(code, deps.namespace)


@analyst_agent.tool
async def execute_python_analysis(ctx: RunContext[AnalystDeps], code: str, structured: bool = False) -> str:
    """Explore the current attempt using DataFrames in dfs[table_name], pandas as pd and NumPy as np.
    Local structured exploration requires structured=true and a final expression.
    Structured output is limited to 8 rows × 6 columns per DataFrame and 12 entries per
    dictionary or list, subject to additional serialization limits.
    Exploratory outputs cannot support published claims.
    """
    payload: dict[str, Any] = {}
    try:
        if structured:
            if not isinstance(ctx.deps.executor, LocalExecBackend):
                raise RuntimeError("Structured exploration requires the local mission backend.")
            if not ctx.deps.namespace:
                ctx.deps.namespace.update({"dfs": ctx.deps.dfs, "pd": pd, "np": np})
            summary = await ctx.deps.executor.explore(code, ctx.deps.namespace)
            payload["exploration"] = summary
            unusable = summary["value"] in (None, {"unsupported": True})
            record = Evidence("python", "unusable" if unusable else "computed")
            if unusable:
                payload["reason"] = summary.get(
                    "reason",
                    "Structured result was empty or unsupported; end with a bounded DataFrame, list, dict or scalar.",
                )
        else:
            output = await _run_analysis_code(ctx.deps, code)
            text = output.strip()
            if len(text) <= 1100 and re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,4})?", text):
                exact = Decimal(text)
                scalar = float(exact)
                payload["exploratory_number_text"] = text
                compatible = math.isfinite(scalar) and Decimal(str(scalar)) == exact
                record = Evidence("python", "computed", scalar=scalar if compatible else None)
            else:
                record = Evidence("python", "unusable")
                payload["reason"] = (
                    "Output was not a single finite numeric scalar. Use structured=true ending with a bounded expression."
                )
    except Exception as exc:
        record = Evidence("python", "failed")
        payload["reason"] = f"Exploratory execution failed ({type(exc).__name__})."
    key = ctx.deps.record(record)
    logfire.info("execute_python_analysis", status=record.status)
    return json.dumps({"evidence_id": key, "status": record.status, "exploratory_scalar": record.scalar, **payload})


def _validation_summary(exc: ValidationError) -> str:
    """Extract concise, value-free schema error diagnostics."""
    parts: list[str] = []
    for err in exc.errors()[:3]:
        loc_parts = err.get("loc", ())
        if err.get("type") == "extra_forbidden" and loc_parts:
            loc_parts = loc_parts[:-1]
        loc = ".".join(str(p) for p in loc_parts)
        if err.get("type") == "union_tag_invalid":
            expected = err.get("ctx", {}).get("expected_tags")
            msg = f"Input should be one of: {expected}." if expected else "Invalid operand kind."
        else:
            msg = str(err.get("msg", "Invalid measurement contract.")).removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) or "Invalid measurement contract."


def _normalize_operand(item: Any) -> Any:
    """Losslessly normalize native JSON scalar values when Operand.kind is already explicitly declared."""
    if not isinstance(item, dict) or "kind" not in item or "value" not in item:
        return item
    kind, value = item["kind"], item["value"]
    if not isinstance(kind, str):
        return item
    if kind in {"integer", "decimal"} and isinstance(value, int) and not isinstance(value, bool):
        return {**item, "value": str(value)}
    if kind == "boolean":
        if isinstance(value, bool):
            return {**item, "value": "true" if value else "false"}
        if isinstance(value, str) and value in {"True", "False", "TRUE", "FALSE"}:
            return {**item, "value": value.lower()}
    if kind == "float" and not isinstance(value, bool):
        if isinstance(value, int):
            try:
                number = float(value)
            except OverflowError:
                return item
            if math.isfinite(number) and int(number) == value:
                return {**item, "value": repr(number) if number else "0.0"}
        elif isinstance(value, float) and math.isfinite(value):
            return {**item, "value": repr(value) if value else "0.0"}
    return item


_PREDICATE_OP_ALIASES: Mapping[str, str] = MappingProxyType({
    "equals": "eq",
    "==": "eq",
    "=": "eq",
    "!=": "ne",
    "<>": "ne",
    "<": "lt",
    "<=": "le",
    ">": "gt",
    ">=": "ge",
})


def _normalize_predicate(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    updated = item
    op = item.get("op")
    if isinstance(op, str) and op in _PREDICATE_OP_ALIASES:
        updated = {**updated, "op": _PREDICATE_OP_ALIASES[op]}
    operands = item.get("operands")
    if isinstance(operands, dict):
        updated = {**updated, "operands": [_normalize_operand(operands)]}
    elif isinstance(operands, list):
        normalized = [_normalize_operand(operand) for operand in operands]
        if normalized != operands:
            updated = {**updated, "operands": normalized}
    return updated


def _normalize_comparison(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    updated = dict(item)
    for side in ("baseline", "target"):
        key = updated.get(side)
        if isinstance(key, dict):
            updated[side] = [_normalize_operand(key)]
        elif isinstance(key, list):
            updated[side] = [_normalize_operand(part) for part in key]
    return updated


def _request_completions(raw, table, missing_column, *, expected_population: str | None = None):
    """Enumerate omitted policies and lossless structural wrappers with fixed analytical operands."""
    if missing_column is not None or not isinstance(raw, dict) or raw.get("table", table) != table:
        return ()
    if expected_population is not None and raw.get("population") is not None and raw.get("population") != expected_population:
        return ()
    contract = dict(raw, table=table)
    if expected_population is not None and raw.get("population") is None:
        contract["population"] = expected_population
    filters = raw.get("filters")
    if isinstance(filters, dict):
        contract["filters"] = [_normalize_predicate(filters)]
    elif isinstance(filters, list):
        normalized_filters = [_normalize_predicate(p) for p in filters]
        if normalized_filters != filters:
            contract["filters"] = normalized_filters
    event = raw.get("event")
    if isinstance(event, dict):
        normalized_event = _normalize_predicate(event)
        if normalized_event != event:
            contract["event"] = normalized_event
    grouping = raw.get("grouping")
    if isinstance(grouping, dict):
        updated_grouping = dict(grouping)
        if isinstance(updated_grouping.get("columns"), str):
            updated_grouping["columns"] = [updated_grouping["columns"]]
        if isinstance(updated_grouping.get("comparison"), dict):
            updated_grouping["comparison"] = _normalize_comparison(updated_grouping["comparison"])
        if updated_grouping != grouping:
            grouping = updated_grouping
            contract["grouping"] = grouping
    candidates = [contract]
    if contract.get("method") == "event_rate" and contract.get("denominator_policy") is None:
        candidates = [dict(c, denominator_policy=p) for c in candidates for p in ("known", "all_eligible")]
    if contract.get("method") == "ratio_of_sums" and contract.get("missing_policy") is None:
        candidates = [dict(c, missing_policy=p) for c in candidates for p in ("complete_pairs", "all_eligible")]
    if contract.get("method") == "ratio_of_sums" and contract.get("ratio_scale") is None:
        candidates = [dict(c, ratio_scale=s) for c in candidates for s in ("ratio", "percent")]
    if isinstance(grouping, dict) and grouping.get("missing") is None:
        candidates = [dict(c, grouping=dict(grouping, missing=p)) for c in candidates for p in ("include", "exclude")]
    if len(candidates) == 1 and contract == dict(raw, table=table):
        return ()
    valid: list[MeasurementSpec] = []
    seen: set[MeasurementSpec] = set()
    for candidate in candidates:
        try:
            spec = MeasurementSpec.model_validate(candidate)
        except ValidationError:
            continue
        if expected_population is not None and spec.population != expected_population:
            continue
        if spec not in seen:
            seen.add(spec)
            valid.append(spec)
    return tuple(valid)


def _measure_scalar(deps, table, missing_column, measurement, required):
    raw = (
        measurement.model_dump(mode="json", exclude_unset=True)
        if isinstance(measurement, MeasurementOptions)
        else measurement
    )
    source = deps.measurement_sources.get(table)
    expected_population = ("joined_rows" if source.audit else "analytical_rows") if source is not None else None
    try:
        if not isinstance(raw, dict):
            raise MeasurementError("Supply measurement as a JSON object matching MeasurementOptions.")
        if missing_column is not None or raw.get("table", table) != table:
            raise MeasurementError("Conflicting table or column arguments.")
        if source is not None and source.audit is not None and raw.get("population") is None:
            raise MeasurementError(f"Joined table {table!r} requires population='joined_rows'.")
        spec = MeasurementSpec.model_validate({**raw, "table": table})
    except (ValidationError, MeasurementError) as exc:
        token = hashlib.sha256(json.dumps([table, missing_column, raw], sort_keys=True).encode()).hexdigest()
        options = (
            _request_completions(raw, table, missing_column, expected_population=expected_population)
            if source is not None
            else ()
        )
        detail = _validation_summary(exc) if isinstance(exc, ValidationError) else str(exc)
        if options:
            reason = f"{detail} Repeat the same analytical request using one of the allowed corrections."
        elif source is None:
            reason = f"Table {table!r} is unavailable in reconciled measurement frames. {detail}"
        elif (
            isinstance(raw, dict)
            and raw.get("population") is not None
            and expected_population is not None
            and raw.get("population") != expected_population
        ):
            reason = f"Measurement grain differs from table {table!r}; expected population={expected_population}. {detail}"
        else:
            reason = f"Invalid measurement contract: {detail}"
        return Evidence("measurement", "invalid", table, required=required, invalid_key="invalid/" + token,
                        repair_options=options, reason=reason, origin="tool")
    try:
        if (source is None or len(source.frame) != source.expected_rows
                or frame_digest(source.frame) != source.fingerprint):
            raise MeasurementError("A reconciled measurement frame is unavailable or changed.")
        result = calculate(spec, source.frame, source.audit)
    except (MeasurementError, ArithmeticError, TypeError, ValueError) as exc:
        reason = str(exc) if isinstance(exc, MeasurementError) else "The measurement could not be computed safely."
        return Evidence("measurement", "failed", table, spec=spec, required=required, reason=reason, origin="tool")
    return Evidence("measurement", "computed" if result.defined else "undefined",
                    table, spec=spec, result=result, fingerprint=source.fingerprint,
                    required=required, reason=result.limitation, origin="tool")


def _replay_one_measurement(
    deps: AnalystDeps,
    target: ReplayTarget,
) -> tuple[Evidence, ReplayFailureKind | None, MeasurementSpec | None]:
    """Deterministically recompute one required measurement against trusted source frames
    bound to the target's historical source fingerprint."""
    try:
        spec = MeasurementSpec.model_validate_json(target.spec_json)
    except (ValidationError, ValueError):
        return (
            Evidence(
                "measurement", "failed", required=True,
                reason="Invalid measurement specification for replay.",
                origin="replay", legacy_count=target.legacy,
                replay_failure_kind="malformed_spec",
            ),
            "malformed_spec",
            None,
        )
    if target.legacy and (spec.grouping is not None or spec.filters or spec.method not in {"row_count", "missing_count"}):
        return (
            Evidence(
                "measurement", "failed", spec.table, spec=spec, required=True,
                reason="Invalid legacy count specification for replay.",
                origin="replay", legacy_count=True,
                replay_failure_kind="malformed_spec",
            ),
            "malformed_spec",
            spec,
        )
    if not target.source_fingerprint:
        return (
            Evidence(
                "measurement", "failed", spec.table, spec=spec, fingerprint=None, required=True,
                reason="Historical source provenance is missing for replay.",
                origin="replay", legacy_count=target.legacy,
                replay_failure_kind="source_incompatible",
            ),
            "source_incompatible",
            spec,
        )
    source = deps.measurement_sources.get(spec.table)
    if (source is None or len(source.frame) != source.expected_rows
            or frame_digest(source.frame) != source.fingerprint):
        return (
            Evidence(
                "measurement", "failed", spec.table, spec=spec, fingerprint=target.source_fingerprint, required=True,
                reason="A reconciled measurement frame is unavailable or changed.",
                origin="replay", legacy_count=target.legacy,
                replay_failure_kind="source_incompatible",
            ),
            "source_incompatible",
            spec,
        )
    if source.fingerprint != target.source_fingerprint:
        return (
            Evidence(
                "measurement", "failed", spec.table, spec=spec, fingerprint=target.source_fingerprint, required=True,
                reason="Source fingerprint differs from the historical measurement provenance.",
                origin="replay", legacy_count=target.legacy,
                replay_failure_kind="source_incompatible",
            ),
            "source_incompatible",
            spec,
        )
    try:
        result = calculate(spec, source.frame, source.audit)
    except (MeasurementError, ArithmeticError, TypeError, ValueError) as exc:
        reason = str(exc) if isinstance(exc, MeasurementError) else "The measurement could not be computed safely."
        return (
            Evidence(
                "measurement", "failed", spec.table, spec=spec, fingerprint=source.fingerprint, required=True,
                reason=reason, origin="replay", legacy_count=target.legacy,
                replay_failure_kind="calculation_failed",
            ),
            "calculation_failed",
            spec,
        )
    record = Evidence(
        "measurement", "computed" if result.defined else "undefined",
        spec.table, spec=spec, result=result, fingerprint=source.fingerprint,
        required=True, reason=result.limitation, origin="replay", legacy_count=target.legacy,
    )
    if target.legacy and record.status == "computed":
        counts = count_and_population(record.result)
        if counts is None:
            record = replace(
                record, status="failed", result=None,
                reason="Expected a defined scalar row count.",
                replay_failure_kind="calculation_failed",
            )
            return record, "calculation_failed", spec
        numerator, denominator = counts
        record = replace(record, missing_column=spec.column, numerator=numerator, denominator=denominator)
    return record, None, spec


def replay_required_measurements(
    deps: AnalystDeps,
    ledger: EvidenceLedger,
    targets: Sequence[ReplayTarget],
    *,
    attempt_number: int,
    duplicates_deduplicated: int = 0,
) -> dict[str, Any]:
    """Recompute previously required measurements locally into the current attempt ledger."""
    merged: dict[tuple[str, bool, str | None], ReplayTarget] = {}
    extra_duplicates = 0
    for target in targets:
        identity = target.identity_key()
        if identity in merged:
            extra_duplicates += 1
            prior = merged[identity]
            combined_ids = tuple(dict.fromkeys((*prior.historical_evidence_ids, *target.historical_evidence_ids)))
            merged[identity] = replace(prior, historical_evidence_ids=combined_ids)
        else:
            merged[identity] = target
    unique_targets = sorted(
        merged.values(),
        key=lambda item: (item.spec_json, item.legacy, item.source_fingerprint or ""),
    )

    computed = undefined = failed = 0
    source_incompatible = malformed_specs = calculation_failed = 0
    entries: list[dict[str, Any]] = []
    replay_linkage: dict[str, str] = {}
    entry_by_typed_spec: dict[str, dict[str, Any]] = {}

    for target in unique_targets:
        record, _, spec = _replay_one_measurement(deps, target)
        key = ledger.add(record)
        issued = ledger.records[key]
        failure_kind = issued.replay_failure_kind
        if issued.status == "computed":
            computed += 1
        elif issued.status == "undefined":
            undefined += 1
        else:
            failed += 1
        if failure_kind == "source_incompatible":
            source_incompatible += 1
        elif failure_kind == "malformed_spec":
            malformed_specs += 1
        elif failure_kind == "calculation_failed":
            calculation_failed += 1
        for hist_id in target.historical_evidence_ids:
            replay_linkage[hist_id] = key
        entry = {
            "evidence_id": key,
            "report_refs": report_refs(key, issued),
            "status": issued.status,
            "origin": issued.origin,
            "presentation": "legacy" if target.legacy else "typed",
            "table": issued.table,
            "method": spec.method if spec is not None else None,
            "label": _safe_spec_label(spec) if spec is not None else "required measurement",
            "source_compatible": failure_kind != "source_incompatible",
            "failure_kind": failure_kind,
            "historical_evidence_ids": list(target.historical_evidence_ids),
            "reason": issued.reason,
        }
        entries.append(entry)
        if not target.legacy and spec is not None and target.spec_json not in entry_by_typed_spec:
            entry_by_typed_spec[target.spec_json] = entry

    correction_provenance: dict[str, dict[str, Any]] = {}
    for orig_key, req in ledger.invalid_requests.items():
        if (req.original.required and req.corrected_by is not None
                and req.corrected_spec is not None
                and req.corrected_spec in req.original.repair_options):
            spec_json = req.corrected_spec.model_dump_json()
            matched = entry_by_typed_spec.get(spec_json)
            if matched is not None:
                correction_provenance[orig_key] = {
                    "original_corrected_by": req.corrected_by,
                    "historical_evidence_ids": list(matched["historical_evidence_ids"]),
                    "current_evidence_id": matched["evidence_id"],
                    "current_report_refs": list(matched["report_refs"]),
                    "status": matched["status"],
                    "label": matched["label"],
                }

    unrepaired_invalid = sum(
        1 for req in ledger.invalid_requests.values()
        if req.original.required and req.corrected_by is None
    )
    summary = {
        "attempt": attempt_number,
        "replayed": len(unique_targets),
        "computed": computed,
        "undefined": undefined,
        "failed": failed,
        "duplicates_deduplicated": duplicates_deduplicated + extra_duplicates,
        "unrepaired_invalid_skipped": unrepaired_invalid,
        "source_incompatible": source_incompatible,
        "malformed_specs": malformed_specs,
        "calculation_failed": calculation_failed,
        "replay_linkage": replay_linkage,
        "correction_provenance": correction_provenance,
        "entries": entries,
    }
    logfire.info(
        "measurement_replay",
        attempt=attempt_number,
        replayed=summary["replayed"],
        computed=computed,
        undefined=undefined,
        failed=failed,
        duplicates_deduplicated=summary["duplicates_deduplicated"],
        unrepaired_invalid_skipped=unrepaired_invalid,
        source_incompatible=source_incompatible,
        malformed_specs=malformed_specs,
        calculation_failed=calculation_failed,
    )
    return summary


@analyst_agent.tool
async def measure_table(ctx: RunContext[AnalystDeps], table: str, missing_column: str | None = None,
                        measurement: MeasurementOptions | JsonValue = None, required: bool = True) -> str:
    """Measure trusted rows. Supply measurement for typed scalar statistics, correlations, ranked groups and comparisons.
    Set population='joined_rows' for joined tables and 'analytical_rows' for source tables.
    Supply string operand values matching each column type (use ISO YYYY-MM-DD for date columns and ISO timestamps
    matching column timezone awareness for datetime columns); include grouping.missing ('include' or 'exclude') when grouping
    and denominator_policy ('known' or 'all_eligible') for event_rate.
    Dispersion, quartile and outlier methods (variance_*, std_*, q1, q3, iqr, outlier_*) require a single population
    (use filters per cohort instead of grouping); grouped pearson supports view='rank' without comparison.
    For ratio_of_sums specify numerator_column, denominator_column, missing_policy (complete_pairs or all_eligible)
    and ratio_scale (ratio or percent). Use rank for grouping. Both sums use identical complete pairs.
    Without it, return the legacy row or missing count with explicit :count and :percent report_refs.
    Use existing eligible Current evidence (typed profiler row_count, missing_count, and missing_percent where
    adequate, and deterministically replayed required measurements on retries) directly via their exact current
    report_refs; call measure_table only for new, failed, or unrepaired measurements.
    Use required=false only for optional exploratory questions. Cite exact strings from report_refs.
    Inspect the spec and result in claim. The application constructs the claims for publication.
    Failed, invalid and undefined responses return spec, result and allowed_corrections at the top level.
    """
    if measurement is not None:
        record = await asyncio.to_thread(_measure_scalar, ctx.deps, table, missing_column, measurement, required)
        key = ctx.deps.record(record)
        spec = record.spec.model_dump(mode="json") if record.spec else None
        result = record.result.model_dump(mode="json") if record.result else None
        response = {"evidence_id": key, "report_refs": report_refs(key, record),
                    "status": record.status, "reason": record.reason,
                    "allowed_corrections": [s.model_dump(mode="json") for s in record.repair_options],
                    "label": record.spec.label() if record.spec else None}
        if record.status == "computed":
            # Keep the existing tool response for inspection. Compilation reads the ledger.
            response["claim"] = {"spec": spec, "result": result, "evidence_id": key}
        else:
            # Failed, invalid and undefined measurements keep full diagnostics at the top level.
            response.update({"spec": spec, "result": result, "claim": None})
        return json.dumps(response)
    source = ctx.deps.measurement_sources.get(table)
    population = "joined_rows" if source and source.audit else "analytical_rows"
    options = {"method": "row_count" if missing_column is None else "missing_count",
               "population": population, "column": missing_column}
    record = await asyncio.to_thread(_measure_scalar, ctx.deps, table, None, options, required)
    record = replace(record, legacy_count=True)
    if record.status == "computed":
        counts = count_and_population(record.result)
        if counts is None:
            record = replace(record, status="failed", result=None, reason="Expected a defined scalar row count.")
        else:
            numerator, denominator = counts
            record = replace(record, missing_column=missing_column, numerator=numerator, denominator=denominator)
    key = ctx.deps.record(record)
    payload = {"evidence_id": key, "report_refs": report_refs(key, record),
               "status": record.status, "numerator": record.numerator,
               "denominator": record.denominator, "population": population}
    if record.status != "computed" and record.reason:
        payload["reason"] = record.reason
    return json.dumps(payload)
