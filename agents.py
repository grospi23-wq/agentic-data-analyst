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
from typing import Callable, Dict, Optional, Any, Mapping, get_args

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
    AnalystDraft,
    DraftCorrection,
    CriticReport,
    MultiSheetStrategy,
)
from memory_schema import AnalystMemoryStore
from lib.validation import Evidence, EvidenceLedger
from lib.report_compiler import report_refs
from lib.measurements import MeasurementError, MeasurementOptions, MeasurementSpec, Method, calculate, count_and_population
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

# --- Per-Role Output Limits & Reasoning Effort ---
DEFAULT_CDO_MAX_TOKENS = 8000
DEFAULT_ANALYST_MAX_TOKENS = 8000
DEFAULT_CRITIC_MAX_TOKENS = 5000
DEFAULT_CORRECTION_MAX_TOKENS = 2000
MIN_ROLE_MAX_TOKENS = 1000
MAX_ROLE_MAX_TOKENS = 16000
_CANONICAL_POSITIVE_INT = re.compile(r"^[1-9][0-9]*$")
_EXPLICIT_OPENROUTER_MODEL = re.compile(
    r"^[a-z0-9][a-z0-9._-]*(?:/[a-zA-Z0-9][a-zA-Z0-9._-]*)+(?::[a-zA-Z0-9][a-zA-Z0-9._-]*)?$"
)

ROLE_REASONING_EFFORTS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "CDO": ("none", "low", "medium", "high"),
    "ANALYST": ("none", "low", "medium", "high"),
    "CRITIC": ("none", "low", "medium", "high"),
    "CORRECTION": ("none", "low"),
})


def _is_explicit_reasoning_model(model: str) -> bool:
    """Require an explicit provider/model OpenRouter ID (never openrouter/auto or router aliases)."""
    return (
        bool(model)
        and model.isascii()
        and len(model) <= 200
        and model != DEFAULT_MODEL
        and not model.startswith("openrouter/")
        and _EXPLICIT_OPENROUTER_MODEL.fullmatch(model) is not None
    )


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
        raise ValueError(f"{env_var} must be unset or one of: {', '.join(allowed)}.")
    if not _is_explicit_reasoning_model(model):
        raise ValueError(
            f"{env_var} requires an explicit {model_env_var} in provider/model format (not {DEFAULT_MODEL})."
        )
    return effort


def _role_settings(
    role: str,
    *,
    default_max_tokens: int,
    effort_env: str,
    model_env: str,
    model: str,
    max_tokens_env: str | None = None,
) -> ModelSettings:
    max_tokens = (
        _parse_role_max_tokens(max_tokens_env, default_max_tokens)
        if max_tokens_env is not None
        else default_max_tokens
    )
    settings = ModelSettings(max_tokens=max_tokens)
    effort = _parse_role_reasoning_effort(role, effort_env, model_env, model)
    if effort is not None:
        # OpenAI Chat Completions forwards extra_body as top-level OpenRouter JSON.
        settings["extra_body"] = {"reasoning": {"effort": effort}}
    return settings


# ---------------------------------------------------------------------------
# Agent Definitions
# ---------------------------------------------------------------------------

# Agent 1: Senior Data Analyst (autonomous for single-table; synthesis for relational)
analyst_agent: Agent[AnalystDeps, AnalystDraft] = Agent(
    _configured_model(ANALYST_MODEL),
    deps_type=AnalystDeps,
    output_type=AnalystDraft,
    system_prompt=load_prompt("analyst_synthesis"),
    model_settings=_role_settings(
        "ANALYST",
        default_max_tokens=DEFAULT_ANALYST_MAX_TOKENS,
        max_tokens_env="OPENROUTER_ANALYST_MAX_TOKENS",
        effort_env="OPENROUTER_ANALYST_REASONING_EFFORT",
        model_env="OPENROUTER_ANALYST_MODEL",
        model=ANALYST_MODEL,
    ),
)

# Separate output contract, no Analyst dependencies, conversation history or function tools.
correction_agent: Agent[None, DraftCorrection] = Agent(
    _configured_model(ANALYST_MODEL, single_request=True),
    output_type=DraftCorrection,
    system_prompt=load_prompt("self_validation"),
    model_settings=_role_settings(
        "CORRECTION",
        default_max_tokens=DEFAULT_CORRECTION_MAX_TOKENS,
        effort_env="OPENROUTER_CORRECTION_REASONING_EFFORT",
        model_env="OPENROUTER_ANALYST_MODEL",
        model=ANALYST_MODEL,
    ),
    retries=0,
    output_retries=0,
)

# Agent 2: Critic / Auditor
critic_agent: Agent[None, CriticReport] = Agent(
    _configured_model(CRITIC_MODEL),
    output_type=CriticReport,
    system_prompt=load_prompt("critic_auditor"),
    model_settings=_role_settings(
        "CRITIC",
        default_max_tokens=DEFAULT_CRITIC_MAX_TOKENS,
        max_tokens_env="OPENROUTER_CRITIC_MAX_TOKENS",
        effort_env="OPENROUTER_CRITIC_REASONING_EFFORT",
        model_env="OPENROUTER_CRITIC_MODEL",
        model=CRITIC_MODEL,
    ),
)

# Agent 3: Multi-Sheet/SQL Relational CDO (join and relational planning)
multi_orchestrator_agent: Agent[AgentDeps, MultiSheetStrategy] = Agent(
    _configured_model(CDO_MODEL),
    deps_type=AgentDeps,
    output_type=MultiSheetStrategy,
    system_prompt=load_prompt("cdo_multi_sheet"),
    model_settings=_role_settings(
        "CDO",
        default_max_tokens=DEFAULT_CDO_MAX_TOKENS,
        effort_env="OPENROUTER_CDO_REASONING_EFFORT",
        model_env="OPENROUTER_CDO_MODEL",
        model=CDO_MODEL,
    ),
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


_RECOGNIZED_METHODS = frozenset(get_args(Method))


def _safe_invalid_context(raw: Any, source: MeasurementSource | None) -> Mapping[str, Any] | None:
    """Extract only allowlisted structural context (recognized method and trusted schema column names)."""
    if not isinstance(raw, dict):
        return None
    ctx: dict[str, Any] = {}
    method = raw.get("method")
    if isinstance(method, str) and method in _RECOGNIZED_METHODS:
        ctx["method"] = method
    trusted_cols = {str(col) for col in source.frame.columns} if source is not None else set()

    def trusted_col(val: Any) -> str | None:
        return val if isinstance(val, str) and val in trusted_cols else None

    for field_name in ("column", "second_column", "numerator_column", "denominator_column"):
        col = trusted_col(raw.get(field_name))
        if col is not None:
            ctx[field_name] = col
    event = raw.get("event")
    if isinstance(event, dict):
        ev_col = trusted_col(event.get("column"))
        if ev_col is not None:
            ctx["event_column"] = ev_col
    filters = raw.get("filters")
    if isinstance(filters, (list, tuple)):
        fcols = tuple(dict.fromkeys(
            col for item in filters
            if isinstance(item, dict) and (col := trusted_col(item.get("column"))) is not None
        ))
        if fcols:
            ctx["filter_columns"] = fcols
    grouping = raw.get("grouping")
    if isinstance(grouping, dict) and isinstance(grouping.get("columns"), (list, tuple)):
        gcols = tuple(dict.fromkeys(
            col for item in grouping["columns"]
            if (col := trusted_col(item)) is not None
        ))
        if gcols:
            ctx["grouping_columns"] = gcols
    return MappingProxyType(ctx) if ctx else None


def _measure_scalar(deps, table, missing_column, measurement):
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
        detail = _validation_summary(exc) if isinstance(exc, ValidationError) else str(exc)
        if source is None:
            reason = f"Requested table is unavailable in reconciled measurement frames. {detail}"
        elif (
            isinstance(raw, dict)
            and raw.get("population") is not None
            and expected_population is not None
            and raw.get("population") != expected_population
        ):
            reason = f"Measurement grain differs from table {table!r}; expected population={expected_population}. {detail}"
        else:
            reason = f"Invalid measurement contract: {detail}"
        return Evidence(
            "measurement",
            "invalid",
            table if source is not None else None,
            invalid_key="invalid/" + token,
            invalid_context=_safe_invalid_context(raw, source),
            reason=reason,
            origin="tool",
        )
    try:
        if (source is None or len(source.frame) != source.expected_rows
                or frame_digest(source.frame) != source.fingerprint):
            raise MeasurementError("A reconciled measurement frame is unavailable or changed.")
        result = calculate(spec, source.frame, source.audit)
    except (MeasurementError, ArithmeticError, TypeError, ValueError) as exc:
        reason = str(exc) if isinstance(exc, MeasurementError) else "The measurement could not be computed safely."
        return Evidence("measurement", "failed", table, spec=spec, reason=reason, origin="tool")
    return Evidence("measurement", "computed" if result.defined else "undefined",
                    table, spec=spec, result=result, fingerprint=source.fingerprint,
                    reason=result.limitation, origin="tool")


@analyst_agent.tool
async def measure_table(ctx: RunContext[AnalystDeps], table: str, missing_column: str | None = None,
                        measurement: MeasurementOptions | JsonValue = None) -> str:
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
    Reuse existing eligible Current evidence (typed profiler row_count, missing_count, and missing_percent where
    adequate) directly via exact current report_refs; call measure_table for additional verified statistics.
    Cite exact strings from report_refs. Inspect the spec and result in claim. The application constructs the
    claims for publication. Failed, invalid and undefined responses are non-blocking and return spec, result and
    reason at the top level.
    """
    if measurement is not None:
        record = await asyncio.to_thread(_measure_scalar, ctx.deps, table, missing_column, measurement)
        key = ctx.deps.record(record)
        spec = record.spec.model_dump(mode="json") if record.spec else None
        result = record.result.model_dump(mode="json") if record.result else None
        response = {"evidence_id": key, "report_refs": report_refs(key, record),
                    "status": record.status, "reason": record.reason,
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
    record = await asyncio.to_thread(_measure_scalar, ctx.deps, table, None, options)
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
