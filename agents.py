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
from typing import Callable, Dict, Optional, Any, Mapping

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
from lib.validation import Evidence, EvidenceLedger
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
    return Path(f"prompts/{name}.txt").read_text(encoding="utf-8").strip()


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

# --- Heavy: High-capacity planning and synthesis (CDO, Analyst) ---
# Used for complex schema mapping and long-form report writing.
HEAVY_MODEL = ModelSettings(max_tokens=8000)

# --- Medium: Evaluation and validation (Critic) ---
# Balanced for thorough auditing without excessive verbosity.
MEDIUM_CLAUDE = ModelSettings(max_tokens=5000)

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
    model_settings=HEAVY_MODEL,
)

# Separate output contract, no Analyst dependencies, conversation history or function tools.
correction_agent: Agent[None, DraftCorrection] = Agent(
    _configured_model(ANALYST_MODEL, single_request=True),
    output_type=DraftCorrection,
    system_prompt=load_prompt("self_validation"),
    model_settings=ModelSettings(max_tokens=2000),
    retries=0,
    output_retries=0,
)

# Agent 3: Critic / Auditor
critic_agent: Agent[None, CriticReport] = Agent(
    _configured_model(CRITIC_MODEL),
    output_type=CriticReport,
    system_prompt=load_prompt("critic_auditor"),
    model_settings=MEDIUM_CLAUDE,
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
    """Explore the current attempt. For a bounded aggregate table or summary, set structured=true
    and end with the desired expression. Exploratory outputs cannot support published claims.
    """
    payload = {}
    try:
        if structured:
            if not isinstance(ctx.deps.executor, LocalExecBackend):
                raise RuntimeError("Structured exploration requires the local mission backend.")
            if not ctx.deps.namespace:
                ctx.deps.namespace.update({"dfs": ctx.deps.dfs, "pd": pd, "np": np})
            summary = await ctx.deps.executor.explore(code, ctx.deps.namespace)
            payload["exploration"] = summary
            record = Evidence("python", "unusable" if summary["value"] in (None, {"unsupported": True}) else "computed")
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
    except Exception:
        record = Evidence("python", "failed")
    key = ctx.deps.record(record)
    logfire.info("execute_python_analysis", status=record.status)
    return json.dumps({"evidence_id": key, "status": record.status, "exploratory_scalar": record.scalar, **payload})


def _request_completions(raw, table, missing_column):
    """Enumerate omitted policies and lossless singleton wrappers with fixed analytical operands."""
    if missing_column is not None or not isinstance(raw, dict) or raw.get("table", table) != table:
        return ()
    contract = dict(raw, table=table)
    if isinstance(raw.get("filters"), dict):
        contract["filters"] = [raw["filters"]]
    grouping = raw.get("grouping")
    if isinstance(grouping, dict) and isinstance(grouping.get("columns"), str):
        grouping = dict(grouping, columns=[grouping["columns"]])
        contract["grouping"] = grouping
    candidates = [contract]
    if raw.get("method") == "event_rate" and raw.get("denominator_policy") is None:
        candidates = [dict(c, denominator_policy=p) for c in candidates for p in ("known", "all_eligible")]
    if raw.get("method") == "ratio_of_sums" and raw.get("missing_policy") is None:
        candidates = [dict(c, missing_policy=p) for c in candidates for p in ("complete_pairs", "all_eligible")]
    if isinstance(grouping, dict) and grouping.get("missing") is None:
        candidates = [dict(c, grouping=dict(grouping, missing=p)) for c in candidates for p in ("include", "exclude")]
    if len(candidates) == 1 and contract == dict(raw, table=table):
        return ()
    try:
        return tuple(MeasurementSpec.model_validate(c) for c in candidates)
    except ValidationError:
        return ()


def _measure_scalar(deps, table, missing_column, measurement, required):
    raw = measurement.model_dump(mode="json") if isinstance(measurement, MeasurementOptions) else measurement
    try:
        if missing_column is not None or not isinstance(raw, dict) or raw.get("table", table) != table:
            raise MeasurementError("Conflicting table or column arguments.")
        spec = MeasurementSpec.model_validate({**raw, "table": table})
    except (ValidationError, MeasurementError):
        token = hashlib.sha256(json.dumps([table, missing_column, raw], sort_keys=True).encode()).hexdigest()
        options = _request_completions(raw, table, missing_column)
        reason = ("Repeat the same analytical request using one of the allowed corrections."
                  if options else "Invalid measurement contract. Check method, columns, typed predicates and denominator policy.")
        return Evidence("measurement", "invalid", table, required=required, invalid_key="invalid/" + token,
                        repair_options=options, reason=reason)
    source = deps.measurement_sources.get(table)
    try:
        if (source is None or len(source.frame) != source.expected_rows
                or frame_digest(source.frame) != source.fingerprint):
            raise MeasurementError("A reconciled measurement frame is unavailable or changed.")
        result = calculate(spec, source.frame, source.audit)
    except (MeasurementError, ArithmeticError, TypeError, ValueError) as exc:
        reason = str(exc) if isinstance(exc, MeasurementError) else "The measurement could not be computed safely."
        return Evidence("measurement", "failed", table, spec=spec, required=required, reason=reason)
    return Evidence("measurement", "computed" if result.defined else "undefined",
                    table, spec=spec, result=result, fingerprint=source.fingerprint, required=required, reason=result.limitation)


@analyst_agent.tool
async def measure_table(ctx: RunContext[AnalystDeps], table: str, missing_column: str | None = None,
                        measurement: MeasurementOptions | JsonValue = None, required: bool = True) -> str:
    """Measure trusted rows. Supply measurement for typed scalar statistics, correlations, ranked groups and comparisons.
    For ratio_of_sums specify numerator_column, denominator_column, missing_policy (complete_pairs or all_eligible)
    and ratio_scale (ratio or percent). Use rank for grouping. Both sums use identical complete pairs.
    Without it, return the legacy row or missing count. Repeat all required checks on every retry.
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
    if record.status == "computed":
        counts = count_and_population(record.result)
        if counts is None:
            record = replace(record, status="failed", result=None, reason="Expected a defined scalar row count.")
        else:
            numerator, denominator = counts
            record = replace(record, missing_column=missing_column, numerator=numerator, denominator=denominator)
    key = ctx.deps.record(record)
    return json.dumps({"evidence_id": key, "report_refs": report_refs(key, record),
                       "status": record.status, "numerator": record.numerator,
                       "denominator": record.denominator, "population": population})
