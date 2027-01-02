"""Focused offline regressions for Architecture Simplification V1.

Covers:
1. Route-resolved default planning modes (single-table -> autonomous; multi-sheet & SQL -> cdo)
   through real service, CLI, and GUI entrypoints.
2. Fail-closed rejection of incompatible route/mode pairs without silent fallback.
3. Removal of obsolete single-table CDO dependencies and dead helpers, while preserving
   shared specialist prompts and relational CDO contracts.
4. Decoupled Analyst and Critic model + reasoning configuration through PydanticAI's
   HTTP request serializer (preserving default selections and zero budget routing).
5. End-to-end real service-layer execution with FunctionModel (no mocked agent.run) on both
   single-table autonomous and multi-sheet relational CDO routes.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
from unittest.mock import Mock

import dotenv
import httpx
import pandas as pd
import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.providers import openai

import agents
import lib.mission_utils as mission_utils
import main
import missions
import prompt_builders as pb
import schema
from lib.mission_utils import mission_exit_code
from memory_manager import MemoryManager
from service_layer import run_analysis_pipeline
from test_mission_reliability import runtime, sources  # noqa: F401


def _load_isolated_agents(monkeypatch, *, env=None, http_client=None):
    monkeypatch.setattr(dotenv, "load_dotenv", lambda: False)
    for var in (
        "OPENROUTER_CDO_MODEL",
        "OPENROUTER_ANALYST_MODEL",
        "OPENROUTER_CRITIC_MODEL",
        "OPENROUTER_CDO_REASONING_EFFORT",
        "OPENROUTER_ANALYST_REASONING_EFFORT",
        "OPENROUTER_CRITIC_REASONING_EFFORT",
        "OPENROUTER_CORRECTION_REASONING_EFFORT",
        "OPENROUTER_ANALYST_MAX_TOKENS",
        "OPENROUTER_CRITIC_MAX_TOKENS",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    if env:
        for key, value in env.items():
            if value is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, value)
    if http_client is not None:
        provider = openai.OpenAIProvider

        def mock_provider(**kwargs):
            if "openai_client" not in kwargs:
                kwargs["http_client"] = http_client
            return provider(**kwargs)

        monkeypatch.setenv("OPENROUTER_API_KEY", "offline-placeholder")
        monkeypatch.setattr(openai, "OpenAIProvider", mock_provider)
    name = "_arch_simplification_v1_agents"
    path = Path(__file__).resolve().parents[1] / "agents.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Obsolete single-table CDO dependencies & dead code removed; relational preserved
# ---------------------------------------------------------------------------

def test_obsolete_single_table_cdo_and_dead_helpers_removed_while_relational_preserved():
    repo_root = Path(__file__).resolve().parents[1]

    # Obsolete single-table CDO artifacts removed.
    assert not hasattr(agents, "orchestrator_agent")
    assert not hasattr(agents, "HEAVY_MODEL")
    assert not hasattr(schema, "AnalysisStrategy")
    assert not hasattr(pb, "build_cdo_single_prompt")
    assert not hasattr(missions, "_single_strategy")
    assert not (repo_root / "prompts" / "cdo_strategy.txt").exists()

    # Proven dead helpers in affected scope removed.
    assert not hasattr(pb, "build_self_validation_prompt")
    assert not hasattr(mission_utils, "format_rewrites")
    assert not hasattr(mission_utils, "print_rejection_detail")

    # Relational CDO and shared specialist contracts preserved.
    assert hasattr(agents, "multi_orchestrator_agent")
    assert hasattr(schema, "MultiSheetStrategy")
    assert hasattr(schema, "SheetAnalysisPlan")
    assert hasattr(schema, "SpecialistType")
    assert hasattr(schema, "StrategyExploration")
    assert hasattr(pb, "build_cdo_multisheet_prompt")
    assert hasattr(pb, "build_analyst_mission_prompt")
    assert (repo_root / "prompts" / "cdo_multi_sheet.txt").is_file()
    for specialist in schema.SpecialistType:
        prompt_path = repo_root / "prompts" / "specialists" / f"{specialist.value}.txt"
        assert prompt_path.is_file()
        assert len(missions._load_specialist_prompt(specialist)) > 50


# ---------------------------------------------------------------------------
# 2. Route-resolved default planning modes & fail-closed mismatches
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("kind", "expected_route", "expected_mode", "expect_strategy"),
    [
        ("csv", "single-sheet", "autonomous", False),
        ("one", "single-sheet", "autonomous", False),
        ("selected", "single-sheet", "autonomous", False),
        ("multi", "multi-sheet", "cdo", True),
        ("sql", "sql", "cdo", True),
    ],
)
async def test_route_resolved_default_planning_modes_via_service_layer(
    kind, expected_route, expected_mode, expect_strategy, sources, runtime
):
    result = await run_analysis_pipeline(
        sources[kind],
        target_sheet="Sales" if kind == "selected" else None,
        is_sql=kind == "sql",
        render_presentation=False,
    )
    assert mission_exit_code(result) == 0, result["reason"]
    assert result["route"] == expected_route
    assert result["planning_mode"] == expected_mode
    assert (result["strategy"] is not None) == expect_strategy
    if expect_strategy:
        runtime.multi.assert_awaited_once()
        assert result["analytical_result"].obligations
    else:
        runtime.multi.assert_not_called()
        assert result["analytical_result"].obligations == ()


@pytest.mark.parametrize(
    ("kind", "bad_mode", "expected_route", "expected_fragment"),
    [
        ("csv", "cdo", "single-sheet", "multi-sheet and sql"),
        ("one", "cdo", "single-sheet", "multi-sheet and sql"),
        ("selected", "cdo", "single-sheet", "multi-sheet and sql"),
        ("multi", "autonomous", "multi-sheet", "single-table"),
        ("sql", "autonomous", "sql", "single-table"),
        ("csv", "bogus", "single-sheet", "unsupported planning mode"),
        ("multi", "bogus", "undetermined", "unsupported planning mode"),
        ("sql", "bogus", "sql", "unsupported planning mode"),
    ],
)
async def test_incompatible_or_invalid_planning_mode_fails_closed_with_zero_agent_calls(
    kind, bad_mode, expected_route, expected_fragment, sources, runtime
):
    result = await run_analysis_pipeline(
        sources[kind],
        target_sheet="Sales" if kind == "selected" else None,
        is_sql=kind == "sql",
        planning_mode=bad_mode,  # type: ignore[arg-type]
        render_presentation=False,
    )
    assert mission_exit_code(result) == 1
    assert result["route"] == expected_route
    assert result["analysis_status"] == "incomplete"
    assert expected_fragment in (result["reason"] or "").lower()
    for agent in runtime.agents:
        agent.assert_not_called()


async def test_cli_and_gui_inherit_route_resolved_defaults(sources, runtime, monkeypatch, capsys):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    import gui

    monkeypatch.setattr(main.logfire, "configure", Mock())
    monkeypatch.setattr(sys, "argv", ["main.py", sources["csv"], "--no-pptx"])
    assert await main.main() == 0
    runtime.multi.assert_not_called()
    assert "Analysis: completed" in capsys.readouterr().out

    updates = [item async for item in gui.run_analysis(sources["csv"], "", "", progress=Mock())]
    gui_log, _, _ = updates[-1]
    assert "Analysis: completed" in gui_log
    runtime.multi.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Decoupled Analyst and Critic model & reasoning configuration
# ---------------------------------------------------------------------------

async def test_decoupled_analyst_and_critic_models_and_reasoning_efforts(monkeypatch):
    requests: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "Stop after capture."}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        mod = _load_isolated_agents(
            monkeypatch,
            env={
                "OPENROUTER_ANALYST_MODEL": "openai/gpt-5.4",
                "OPENROUTER_ANALYST_REASONING_EFFORT": "medium",
                "OPENROUTER_ANALYST_MAX_TOKENS": "12000",
                "OPENROUTER_CRITIC_MODEL": "openai/gpt-5.4-mini",
                "OPENROUTER_CRITIC_REASONING_EFFORT": "high",
                "OPENROUTER_CRITIC_MAX_TOKENS": "6000",
                # Leave CDO and Correction effort unset -> CDO stays openrouter/auto (no reasoning),
                # Correction inherits Analyst model (openai/gpt-5.4) with provider default (no reasoning).
            },
            http_client=client,
        )
        expectations = [
            (mod.analyst_agent, "openai/gpt-5.4", 12000, {"effort": "medium"}, mod.AnalystDeps(dfs={})),
            (mod.critic_agent, "openai/gpt-5.4-mini", 6000, {"effort": "high"}, None),
            (mod.correction_agent, "openai/gpt-5.4", 2000, None, None),
            (mod.multi_orchestrator_agent, "openrouter/auto", 8000, None, mod.AgentDeps()),
        ]
        for agent, model_id, cap, reasoning, deps in expectations:
            before = len(requests)
            with pytest.raises(ModelHTTPError, match="status_code: 400"):
                if deps is not None:
                    await agent.run("Synthetic check.", deps=deps)
                else:
                    await agent.run("Synthetic check.")
            body, = requests[before:]
            assert body["model"] == model_id
            assert body["max_completion_tokens"] == cap
            assert "reasoning_effort" not in body
            if reasoning is None:
                assert "reasoning" not in body
            else:
                assert body["reasoning"] == reasoning


def test_default_model_selections_preserved_when_env_unset(monkeypatch):
    mod = _load_isolated_agents(monkeypatch)
    assert mod.DEFAULT_MODEL == "openrouter/auto"
    assert mod.CDO_MODEL == "openrouter/auto"
    assert mod.ANALYST_MODEL == "openrouter/auto"
    assert mod.CRITIC_MODEL == "openrouter/auto"
    assert mod.analyst_agent.model_settings == {"max_tokens": 8000}
    assert mod.critic_agent.model_settings == {"max_tokens": 5000}
    assert mod.correction_agent.model_settings == {"max_tokens": 2000}
    assert mod.multi_orchestrator_agent.model_settings == {"max_tokens": 8000}


# ---------------------------------------------------------------------------
# 4. Real service interfaces end-to-end with FunctionModel (no mocked agent.run)
# ---------------------------------------------------------------------------

async def test_real_service_interface_single_table_and_relational_with_function_models(tmp_path, monkeypatch):
    monkeypatch.setenv("EXECUTION_BACKEND", "local")
    monkeypatch.setattr(missions, "openrouter_provider", Mock())
    monkeypatch.setattr(missions, "OUTPUT_DIR", tmp_path / "outputs")
    memory_path = tmp_path / "memory.sqlite"
    monkeypatch.setattr(missions, "MemoryManager", lambda: MemoryManager(memory_path))

    # 1. Single-table CSV: default autonomous flow through real service_layer + FunctionModel + measure_table.
    csv_path = tmp_path / "Orders.csv"
    pd.DataFrame({"region": ["North", "South", "North"], "amount": [10, 25, 15]}).to_csv(csv_path, index=False)

    def cdo_must_not_run(messages, info):
        raise AssertionError("Relational CDO must not run for single-table CSV")

    def single_analyst_model(messages, info):
        tool_returns = [
            json.loads(p.content) for m in messages for p in m.parts
            if getattr(p, "part_kind", "") == "tool-return" and isinstance(p.content, str)
        ]
        if not tool_returns:
            return ModelResponse(parts=[ToolCallPart(
                "measure_table",
                {"table": "Orders", "measurement": {"method": "sum", "column": "amount", "population": "analytical_rows"}},
                tool_call_id="m_sum",
            )])
        sum_ref = tool_returns[0]["report_refs"][0]
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {
                "selected_evidence": [sum_ref],
                "obligations": [],
                "unsupported_claims": [],
                "material_limitations": ["Observed totals reflect recorded rows only."],
                "validation_notes": ["Verified total amount via measure_table."],
                "hypothesis_validation": f"Total recorded amount across Orders is [[{sum_ref}]].",
                "final_report_markdown": f"Orders total amount is [[{sum_ref}]].",
                "charts": [],
            },
        )])

    critic_payloads: list[dict] = []

    def approve_critic(messages, info):
        user_text = "\n".join(
            str(getattr(p, "content", "")) for m in messages for p in m.parts
            if getattr(p, "part_kind", "") == "user-prompt"
        )
        critic_payloads.append(json.loads(user_text))
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {
                "approved": True,
                "presentation_approved": None,
                "score": 0.91,
                "findings": [],
                "insight_scores": [],
                "structural_failures": [],
                "required_rewrites": [],
                "revision_instructions": None,
                "blocking_resolutions": [],
                "evidence_check_responses": [],
            },
        )])

    with (
        missions.multi_orchestrator_agent.override(model=FunctionModel(cdo_must_not_run)),
        missions.analyst_agent.override(model=FunctionModel(single_analyst_model)),
        missions.critic_agent.override(model=FunctionModel(approve_critic)),
    ):
        single_res = await run_analysis_pipeline(str(csv_path), render_presentation=False)

    assert mission_exit_code(single_res) == 0, single_res["reason"]
    assert single_res["route"] == "single-sheet"
    assert single_res["planning_mode"] == "autonomous"
    assert single_res["strategy"] is None
    assert single_res["analytical_result"].claims[0].result.value == "50"
    assert single_res["analytical_result"].obligations == ()
    assert critic_payloads[-1]["planning_mode"] == "autonomous"

    # 2. Multi-sheet XLSX: default relational CDO join planning through real service_layer + FunctionModel.
    wb_path = tmp_path / "Relational.xlsx"
    with pd.ExcelWriter(wb_path) as writer:
        pd.DataFrame({"order_id": [1, 2], "cust_id": [10, 20], "amount": [40, 60]}).to_excel(
            writer, sheet_name="Orders", index=False
        )
        pd.DataFrame({"cust_id": [10, 20], "tier": ["Gold", "Silver"]}).to_excel(
            writer, sheet_name="Customers", index=False
        )

    def relational_cdo_model(messages, info):
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {
                "business_hypothesis": "Order amounts vary by customer tier.",
                "primary_questions": ["What is total joined order amount?"],
                "analysis_mode": "both",
                "per_sheet_plans": [
                    {
                        "sheet_name": "Orders",
                        "should_profile": True,
                        "id_like_columns": ["order_id", "cust_id"],
                        "excluded_from_profiling": [],
                        "correlation_columns": [],
                        "primary_focus": "Order amounts",
                        "run_correlation_matrix": False,
                        "run_outlier_detection": False,
                    },
                    {
                        "sheet_name": "JoinedOrders",
                        "should_profile": True,
                        "id_like_columns": ["order_id", "cust_id"],
                        "excluded_from_profiling": [],
                        "correlation_columns": [],
                        "primary_focus": "Orders joined with customer tiers",
                        "run_correlation_matrix": False,
                        "run_outlier_detection": False,
                    },
                ],
                "joins_to_execute": [{
                    "left_sheet": "Orders",
                    "right_sheet": "Customers",
                    "on_column": "cust_id",
                    "join_type": "left",
                    "result_name": "JoinedOrders",
                    "expected_cardinality": "one_to_one",
                    "purpose": "Attach customer tier to each order.",
                    "output_grain": "left_row",
                    "preserve": "all_left",
                }],
                "cross_sheet_hypothesis": "Joining Orders with Customers preserves every order row.",
                "reasoning": "One-to-one customer lookup preserves order grain.",
                "specialist_type": "RETAIL",
            },
        )])

    def relational_analyst_model(messages, info):
        tool_returns = [
            json.loads(p.content) for m in messages for p in m.parts
            if getattr(p, "part_kind", "") == "tool-return" and isinstance(p.content, str)
        ]
        if not tool_returns:
            return ModelResponse(parts=[ToolCallPart(
                "measure_table",
                {"table": "JoinedOrders", "measurement": {"method": "sum", "column": "amount", "population": "joined_rows"}},
                tool_call_id="m_joined_sum",
            )])
        sum_ref = tool_returns[0]["report_refs"][0]
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {
                "selected_evidence": [sum_ref],
                "obligations": [
                    {"obligation_id": "H_business", "status": "answered", "evidence_refs": [sum_ref],
                     "summary": f"Joined order total is [[{sum_ref}]]."},
                    {"obligation_id": "H_cross_sheet", "status": "answered", "evidence_refs": [sum_ref],
                     "summary": f"One-to-one join preserved orders totaling [[{sum_ref}]]."},
                    {"obligation_id": "Q1", "status": "answered", "evidence_refs": [sum_ref],
                     "summary": f"Total joined order amount is [[{sum_ref}]]."},
                ],
                "unsupported_claims": [],
                "material_limitations": ["Observed totals reflect the joined sample only."],
                "validation_notes": ["Verified joined order sum on joined_rows population."],
                "hypothesis_validation": f"Joined order total is [[{sum_ref}]].",
                "final_report_markdown": f"Total joined order amount across preserved rows is [[{sum_ref}]].",
                "charts": [],
            },
        )])

    with (
        missions.multi_orchestrator_agent.override(model=FunctionModel(relational_cdo_model)),
        missions.analyst_agent.override(model=FunctionModel(relational_analyst_model)),
        missions.critic_agent.override(model=FunctionModel(approve_critic)),
    ):
        multi_res = await run_analysis_pipeline(str(wb_path), render_presentation=False)

    assert mission_exit_code(multi_res) == 0, multi_res["reason"]
    assert multi_res["route"] == "multi-sheet"
    assert multi_res["planning_mode"] == "cdo"
    assert multi_res["strategy"] is not None
    assert "JoinedOrders" in multi_res["join_audits"]
    assert multi_res["join_audits"]["JoinedOrders"].actual_rows == 2
    assert multi_res["analytical_result"].claims[0].result.value == "100"
    assert [ob.obligation_id for ob in multi_res["analytical_result"].obligations] == [
        "H_business", "H_cross_sheet", "Q1",
    ]
    assert "planning_mode" not in critic_payloads[-1]

    # 3. SQL route: default relational CDO remains functional end-to-end.
    db_path = tmp_path / "rel.sqlite"
    with sqlite3.connect(db_path) as conn:
        pd.DataFrame({"order_id": [1, 2], "cust_id": [10, 20], "amount": [40, 60]}).to_sql("Orders", conn, index=False)
        pd.DataFrame({"cust_id": [10, 20], "tier": ["Gold", "Silver"]}).to_sql("Customers", conn, index=False)

    with (
        missions.multi_orchestrator_agent.override(model=FunctionModel(relational_cdo_model)),
        missions.analyst_agent.override(model=FunctionModel(relational_analyst_model)),
        missions.critic_agent.override(model=FunctionModel(approve_critic)),
    ):
        sql_res = await run_analysis_pipeline(f"sqlite:///{db_path}", is_sql=True, render_presentation=False)

    assert mission_exit_code(sql_res) == 0, sql_res["reason"]
    assert sql_res["route"] == "sql"
    assert sql_res["planning_mode"] == "cdo"
    assert "JoinedOrders" in sql_res["join_audits"]
    assert sql_res["analytical_result"].claims[0].result.value == "100"
