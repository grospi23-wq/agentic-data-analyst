"""Offline contract checks for mission execution and completion reporting."""

import asyncio
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from pptx import Presentation

import agents
import main
import missions
import pptx_renderer
from execution_backend import AsyncSandbox, LocalExecBackend
from memory_manager import MemoryManager
from lib.report_compiler import evidence_ref
from schema import (
    AnalysisStrategy, AnalystDraft, AssertedAssociation, AssociationCheckResponse,
    ComparableSumsCheckResponse, CriticReport, DraftChart, DraftObligation,
    EvidenceCheckResponse, JoinInstruction, MultiSheetStrategy, SheetAnalysisPlan,
    SpecialistType, mission_result,
)
from service_layer import run_analysis_pipeline


def break_layout(monkeypatch, *, omit=None):
    """Make the deterministic layout incomplete so strict resolve_layout validation must fail closed."""
    original = missions.default_layout

    def faulty(sections):
        layout = original(sections)
        target = omit
        if target not in layout.section_order:
            alias_map = {"limitations": "scope", "aggregates": "scope"}
            mapped = alias_map.get(target)
            if mapped and mapped in layout.section_order:
                target = mapped
            elif target == "chart-1":
                target = next((k for k in layout.section_order if any(s.chart is not None for s in sections[k])), layout.section_order[-1])
            else:
                target = layout.section_order[-1]
        layout.section_order.remove(target)
        return layout

    monkeypatch.setattr(missions, "default_layout", faulty)


@pytest.mark.parametrize(("selection", "key", "error"), [
    ("local", "dummy", None),
    (None, "dummy", "EXECUTION_BACKEND"),
    ("other", "", "EXECUTION_BACKEND"),
    ("e2b", "", "E2B_API_KEY"),
    ("e2b", "dummy", "experimental"),
])
def test_backend_policy(monkeypatch, selection, key, error):
    create = AsyncMock()
    monkeypatch.setattr(AsyncSandbox, "create", create)
    if selection is None:
        monkeypatch.delenv("EXECUTION_BACKEND", raising=False)
    else:
        monkeypatch.setenv("EXECUTION_BACKEND", selection)
    monkeypatch.setenv("E2B_API_KEY", key)
    if error:
        with pytest.raises(ValueError, match=error):
            agents.get_execution_backend()
    else:
        assert isinstance(agents.get_execution_backend(), LocalExecBackend)
    create.assert_not_called()


@pytest.fixture
def sources(tmp_path):
    sales = pd.DataFrame({"id": [1, 2], "amount": [2, 5], "cost": [1, 4]})
    regions = pd.DataFrame({"id": [1, 2], "region": ["West", "East"]})
    csv, single, multi = (tmp_path / name for name in ["Sales.csv", "one.xlsx", "two.xlsx"])
    sales.to_csv(csv, index=False)
    sales.to_excel(single, sheet_name="Sales", index=False)
    with pd.ExcelWriter(multi) as writer:
        sales.to_excel(writer, sheet_name="Sales", index=False)
        regions.to_excel(writer, sheet_name="Regions", index=False)
    db = tmp_path / "fixture.sqlite"
    with sqlite3.connect(db) as connection:
        sales.to_sql("Sales", connection, index=False)
        regions.to_sql("Regions", connection, index=False)
    return {"csv": str(csv), "one": str(single), "selected": str(multi),
            "multi": str(multi), "sql": f"sqlite:///{db}"}


def obligations_for_prompt(prompt: str, refs: list[str] | tuple[str, ...] = ()) -> list[DraftObligation]:
    marker = "\nRequired analytical obligations: "
    if marker not in prompt:
        return []
    line = prompt.split(marker, 1)[1].splitlines()[0]
    import json
    return [
        DraftObligation(
            obligation_id=ob["obligation_id"],
            status="answered",
            evidence_refs=list(refs),
            summary="Addressed in reviewed analysis.",
        )
        for ob in json.loads(line)
    ]


def evidence_check_responses_for(payload: dict) -> list[EvidenceCheckResponse]:
    """Build truthful Critic check attestations matching the application's evidence_checks payload."""
    responses: list[EvidenceCheckResponse] = []
    for check in payload.get("evidence_checks") or ():
        kind = check["kind"]
        if kind == "comparable_sums":
            responses.append(ComparableSumsCheckResponse(
                check_id=check["check_id"],
                separate_claim_refs=list(check["claim_refs"]),
                recommendation_respects_scope=True,
                rationale="Comparable sums are reported over their stated row coverage.",
            ))
        elif kind == "association":
            asserted = []
            is_grouped = check.get("grouping") is not None
            for item in check["measured_pairs"]:
                if not is_grouped:
                    asserted.append(AssertedAssociation(
                        columns=[item["columns"][0], item["columns"][1]],
                        direction=item["sign"],
                        claim_refs=[item["claim_ref"]],
                        group_scope="ungrouped",
                    ))
                else:
                    for g in item.get("group_signs", ()):
                        asserted.append(AssertedAssociation(
                            columns=[item["columns"][0], item["columns"][1]],
                            direction=g["sign"],
                            claim_refs=[item["claim_ref"]],
                            group_scope="specific_groups",
                            group_keys=[g["group_key"]],
                        ))
            responses.append(AssociationCheckResponse(
                check_id=check["check_id"],
                asserted_associations=asserted,
                missing_pairs=[],
                rationale="Asserted associations match measured Pearson pairs and directions.",
            ))
    return responses


def draft_for(ref, text="Measurement", *, chart=None, series="measure", obligations=None):
    extra = {"obligations": list(obligations)} if obligations is not None else {}
    return AnalystDraft(
        selected_evidence=[ref], final_report_markdown=f"{text} [[{ref}]]",
        hypothesis_validation="Descriptive only.", validation_notes=["Review assertion."],
        charts=[DraftChart(chart_type=chart, evidence_refs=[ref], group_series=series)] if chart else [],
        **extra,
    )


def corrupt_compiled(monkeypatch, change):
    """Exercise independent validation even though agents cannot submit raw claims anymore."""
    compile_report = missions.compile_report

    def corrupt(draft, ledger, *args, **kwargs):
        report = compile_report(draft, ledger, *args, **kwargs)
        change(report)
        return report

    monkeypatch.setattr(missions, "compile_report", corrupt)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("EXECUTION_BACKEND", "local")
    monkeypatch.setattr(missions, "openrouter_provider", Mock())
    monkeypatch.setenv("E2B_API_KEY", "unused-dummy")
    cloud = AsyncMock(side_effect=AssertionError("Cloud execution is disabled."))
    monkeypatch.setattr(AsyncSandbox, "create", cloud)
    memory_path = tmp_path / "memory.sqlite"
    monkeypatch.setattr(missions, "MemoryManager", lambda: MemoryManager(memory_path))
    monkeypatch.setattr(missions, "OUTPUT_DIR", tmp_path / "outputs")
    single = AnalysisStrategy(
        run_outlier_detection=False, target_columns_for_outliers=[], run_correlation_matrix=True,
        business_hypothesis="Sales vary by cost.", primary_questions=["How do sales vary?"],
        reasoning="Compare measures.", id_like_columns=["id"], excluded_from_profiling=["id"],
        correlation_columns=["amount", "cost"], specialist_type=SpecialistType.RETAIL,
    )
    plan = SheetAnalysisPlan(sheet_name="Sales", should_profile=True, primary_focus="Sales",
                             id_like_columns=["id"], excluded_from_profiling=[], correlation_columns=[])
    multi = MultiSheetStrategy(
        business_hypothesis=single.business_hypothesis, primary_questions=single.primary_questions,
        reasoning=single.reasoning, analysis_mode="both", per_sheet_plans=[plan],
        joins_to_execute=[JoinInstruction(left_sheet="Sales", right_sheet="Regions", on_column="id",
                                          join_type="left", result_name="Joined sales", expected_cardinality="one_to_one",
                                          purpose="Describe sales by region.", output_grain="left_row", preserve="all_left")],
        cross_sheet_hypothesis="Compare regional sales.",
    )
    report = AnalystDraft(selected_evidence=[], validation_notes=["Synthetic fixture."], hypothesis_validation="Inconclusive.",
                           final_report_markdown="Sample report.")
    mocks = []
    for agent, output in [(missions.orchestrator_agent, single), (missions.multi_orchestrator_agent, multi),
                          (missions.analyst_agent, report), (missions.critic_agent, CriticReport(
                              approved=True, presentation_approved=True, score=0.82, findings=[]))]:
        run = AsyncMock(return_value=SimpleNamespace(output=output))
        monkeypatch.setattr(agent, "run", run)
        mocks.append(run)
    async def supported_report(prompt, *, deps):
        key = next(k for k, v in deps.evidence.records.items()
                   if v.source == "profiler" and v.table == "Sales" and v.spec and v.spec.method == "row_count")
        output = report.model_copy(deep=True)
        ref = evidence_ref(key)
        output.final_report_markdown += f" [[{ref}]]"
        output.selected_evidence = [ref]
        return SimpleNamespace(output=output)

    mocks[2].side_effect = supported_report
    runtime_state = SimpleNamespace(auto_obligations=True)
    analyst_mock = mocks[2]

    async def dispatch_analyst(*args, **kwargs):
        res = await analyst_mock(*args, **kwargs)
        output = getattr(res, "output", None)
        if (
            runtime_state.auto_obligations
            and isinstance(output, AnalystDraft)
            and "obligations" not in output.model_fields_set
            and output.selected_evidence
            and args
            and isinstance(args[0], str)
        ):
            items = obligations_for_prompt(args[0], output.selected_evidence[:1])
            if items:
                output = output.model_copy(update={"obligations": items})
                res = SimpleNamespace(output=output)
        return res

    monkeypatch.setattr(missions.analyst_agent, "run", dispatch_analyst)
    correction = AsyncMock(side_effect=AssertionError("Unexpected correction request."))
    monkeypatch.setattr(missions, "correction_agent", SimpleNamespace(run=correction))
    mocks.append(correction)
    validate = Mock(wraps=missions._validate_candidate)
    monkeypatch.setattr(missions, "_validate_candidate", validate)
    # Spy on the real presentation stage; the implementation still runs.
    presentation = AsyncMock(wraps=missions._shared_phase6_formatting)
    monkeypatch.setattr(missions, "_shared_phase6_formatting", presentation)
    runtime_ns = SimpleNamespace(
        single=mocks[0], multi=mocks[1], analyst=mocks[2], critic=mocks[3],
        correction=correction, validate=validate, presentation=presentation,
        agents=mocks, memory=memory_path, auto_obligations=True,
    )
    runtime_state = runtime_ns
    yield runtime_ns
    cloud.assert_not_called()


async def run_route(kind, sources):
    return await run_analysis_pipeline(sources[kind], target_sheet="Sales" if kind == "selected" else None,
                                       is_sql=kind == "sql")


@pytest.mark.parametrize("kind", ["csv", "one", "selected", "multi", "sql"])
async def test_actual_routes(kind, sources, runtime):
    result = await run_route(kind, sources)
    relational = kind in {"multi", "sql"}
    expected_route = {"multi": "multi-sheet", "sql": "sql"}.get(kind, "single-sheet")
    assert (result["route"], result["backend"], result["preflight"]) == (expected_route, "LocalExecBackend", "passed")
    assert (result["analysis_status"], result["critic_decision"], result["critic_score"]) == ("completed", "approved", 0.82)
    assert result["presentation_status"] == "generated"
    deck = Presentation(result["pptx_path"])
    assert 1 <= len(deck.slides) <= 5
    notes_all = "\n".join(s.notes_slide.notes_text_frame.text for s in deck.slides if s.has_notes_slide)
    assert "[C1] Sales [analytical rows]: row count: 2 rows" in notes_all
    assert result["reason"] is None and result["narrative"] == (
        "Critic-reviewed interpretation\n\nSample report. "
        "Sales [analytical rows]: row count: 2 rows (2 eligible of 2 rows, 2 valid, 0 unknown, exact)"
    )
    assert set(result["profile_results"]) == {"Sales"}
    runtime.analyst.assert_awaited_once()
    runtime.correction.assert_not_called()
    deps = runtime.analyst.await_args.kwargs["deps"]
    assert set(deps.namespace["dfs"]) == ({"Sales", "Regions", "Joined sales"} if relational else {"Sales"})
    await deps.executor.run("total = dfs['Sales']['amount'].sum()", deps.namespace)
    assert await deps.executor.run("total", deps.namespace) == "7"
    if relational:
        assert len(deps.dfs["Joined sales"]) == 2
    else:
        strategy = result["strategy"]
        original = runtime.single.return_value.output
        plan, = strategy.per_sheet_plans
        assert plan.should_profile and strategy.analysis_mode == "separate"
        assert plan.primary_focus == strategy.business_hypothesis == original.business_hypothesis
        assert strategy.primary_questions == original.primary_questions
        assert strategy.reasoning == original.reasoning and strategy.specialist_type == original.specialist_type
        assert plan.id_like_columns == plan.excluded_from_profiling == ["id"]
        assert plan.correlation_columns == ["amount", "cost"]
        profile = result["profile_results"]["Sales"]
        assert profile.missing_data.column_stats["id"] == {"count": 0, "pct": 0}
        assert "id" not in profile.correlations


@pytest.mark.parametrize(("expected", "valid"), [({"Empty": 0}, True), ({"Missing": 0}, False),
                                                  ({"Empty": 1}, False), ({}, False)])
async def test_preflight_compares_names_and_counts(expected, valid):
    deps = missions._execution_context({"Empty": pd.DataFrame(columns=["amount"])}, LocalExecBackend())
    if valid:
        await missions._check_data_access(deps, expected)
    else:
        with pytest.raises(missions.DataAvailabilityError):
            await missions._check_data_access(deps, expected)


@pytest.mark.parametrize("entry", ["single", "multi", "sql"])
async def test_bad_preflight_stops_all_agents(entry, sources, runtime, monkeypatch):
    run = AsyncMock(return_value="True 8")
    monkeypatch.setattr(LocalExecBackend, "run", run)
    if entry == "sql":
        result = await missions.execute_sql_mission(sources["sql"])
    elif entry == "multi":
        result = await missions.execute_multi_sheet_mission(sources["multi"])
    else:
        result = await missions.execute_analysis_mission(sources["one"], "Sales")
    assert result["preflight"] == "failed" and result["analysis_status"] == "incomplete"
    assert result["reason"] and result["critic_score"] is None and result["pptx_path"] is None
    run.assert_awaited_once()
    for agent in runtime.agents:
        agent.assert_not_called()
    assert not runtime.memory.exists()


async def test_post_join_preflight_stops_synthesis(sources, runtime, monkeypatch):
    run = AsyncMock(side_effect=["True 7", "False 7"])
    monkeypatch.setattr(LocalExecBackend, "run", run)
    result = await missions.execute_multi_sheet_mission(sources["multi"])
    assert result["preflight"] == "failed" and result["analysis_status"] == "incomplete"
    assert "Joined sales" in run.await_args.args[0]
    runtime.multi.assert_awaited_once()
    runtime.analyst.assert_not_called()


async def test_empty_source_is_accessible(tmp_path, runtime):
    empty = tmp_path / "empty.csv"
    empty.write_text("amount\n")
    result = await missions.execute_analysis_mission(str(empty))
    assert result["preflight"] == "passed" and "zero rows" in result["reason"]
    assert result["analysis_status"] == "incomplete" and result["presentation_status"] == "skipped"
    runtime.single.assert_not_called()


@pytest.mark.parametrize("kind", ["csv", "multi", "sql"])
@pytest.mark.parametrize(("scenario", "analysis", "decision", "score", "presentation"), [
    ("zero", "completed", "approved", 0.0, "generated"),
    ("reject", "rejected", "rejected", 0.2, "skipped"),
    ("no_critic", "incomplete", "unavailable", None, "skipped"),
    ("no_report", "incomplete", "unavailable", None, "skipped"),
    ("format_error", "completed", "approved", 0.82, "failed"),
    ("absent_file", "completed", "approved", 0.82, "failed"),
    ("stale_file", "completed", "approved", 0.82, "failed"),
])
async def test_outcome_matrix(kind, scenario, analysis, decision, score, presentation,
                              sources, runtime, monkeypatch, tmp_path):
    if scenario in {"zero", "reject"}:
        runtime.critic.return_value.output = CriticReport(approved=scenario == "zero", presentation_approved=True, score=score, findings=[])
    elif scenario == "no_report":
        runtime.analyst.side_effect = RuntimeError("Synthetic error.")
    elif scenario == "no_critic":
        runtime.critic.side_effect = RuntimeError("Synthetic error.")
    elif scenario == "format_error":
        monkeypatch.setattr(pptx_renderer, "render_pptx", Mock(side_effect=RuntimeError("Synthetic error.")))
    elif scenario == "absent_file":
        monkeypatch.setattr(pptx_renderer, "render_pptx", lambda spec, path: path)
    elif scenario == "stale_file":
        previous = tmp_path / "prior.pptx"
        Presentation().save(previous)
        monkeypatch.setattr(pptx_renderer, "render_pptx", lambda spec, path: previous)
    result = await run_route(kind, sources)
    assert (result["analysis_status"], result["critic_decision"], result["critic_score"],
            result["presentation_status"]) == (analysis, decision, score, presentation)
    assert (result["analytical_result"] is not None) == (analysis == "completed")
    assert bool(result["pptx_path"]) == (presentation == "generated")
    assert bool(result["reason"]) == (presentation != "generated")
    if presentation == "skipped":
        runtime.presentation.assert_not_called()


async def test_cli_and_gui_use_actual_decisions(sources, runtime, monkeypatch, capsys):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    import gui
    monkeypatch.setattr(main.logfire, "configure", Mock())
    monkeypatch.setattr(sys, "argv", ["main.py", sources["csv"]])
    for approved, score, expected_exit in [(True, 0.82, 0), (False, 0.0, 2)]:
        runtime.critic.return_value.output = CriticReport(approved=approved, presentation_approved=approved, score=score, findings=[])
        assert await main.main() == expected_exit
        terminal = capsys.readouterr().out
        updates = [item async for item in gui.run_analysis(sources["csv"], "", "", progress=Mock())]
        gui_log, _, artifact = updates[-1]
        for value in [f"Score: {score}", "Critic: approved" if approved else "Critic: rejected",
                      "Presentation: generated" if approved else "Presentation: skipped"]:
            assert value in terminal and value in gui_log
        assert bool(artifact) == approved
        if not approved:
            assert "❌ [Mission]" in gui_log and "✅ [Mission]" not in gui_log
    runtime.critic.return_value.output = CriticReport(approved=True, presentation_approved=True, score=0.82, findings=[])
    monkeypatch.setattr(pptx_renderer, "render_pptx", Mock(side_effect=RuntimeError("Synthetic formatting failure.")))
    assert await main.main() == 3
    monkeypatch.setenv("EXECUTION_BACKEND", "invalid")
    monkeypatch.setattr(main, "load_dotenv", Mock())
    assert await main.main() == 1
    assert "Score: N/A" in capsys.readouterr().out
    urls = "postgresql://operator:private-marker@unavailable/fixture"
    updates = [item async for item in gui.run_analysis(None, urls, "", progress=Mock())]
    gui_log, _, artifact = updates[-1]
    assert "EXECUTION_BACKEND" in gui_log and "Score: N/A" in gui_log and artifact is None
    assert "private-marker" not in gui_log + capsys.readouterr().out


async def test_direct_single_excel_selects_only_sheet(sources, runtime):
    result = await missions.execute_analysis_mission(sources["one"])
    assert result["analysis_status"] == "completed" and set(result["profile_results"]) == {"Sales"}


async def test_missing_source_and_invalid_selection(tmp_path, sources, runtime):
    missing = tmp_path / "absent.db"
    result = await missions.execute_sql_mission(f"sqlite:///{missing}")
    assert result["preflight"] == "failed" and not missing.exists()
    result = await missions.execute_analysis_mission(sources["multi"], "Unknown")
    assert result["preflight"] == "failed" and result["critic_score"] is None
    result = await run_analysis_pipeline(str(tmp_path / "absent.xlsx"))
    assert result["route"] == "undetermined" and result["preflight"] == "failed"
    for agent in runtime.agents:
        agent.assert_not_called()


async def test_configuration_errors_stop_before_agents(sources, runtime, monkeypatch):
    monkeypatch.setenv("EXECUTION_BACKEND", "e2b")
    result = await missions.execute_sql_mission(sources["sql"])
    assert result["analysis_status"] == "incomplete" and result["preflight"] == "not_run"
    assert "experimental" in result["reason"] and result["backend"] is None
    monkeypatch.setenv("EXECUTION_BACKEND", "local")
    monkeypatch.setattr(missions, "openrouter_provider", None)
    result = await missions.execute_analysis_mission(sources["one"])
    assert result["preflight"] == "passed" and "OPENROUTER_API_KEY" in result["reason"]
    assert result["critic_score"] is None and result["presentation_status"] == "skipped"
    for agent in runtime.agents:
        agent.assert_not_called()


@pytest.mark.parametrize(("requested", "expected"), [
    (["cost", "amount", "missing", "excluded", "label"], ["cost", "amount"]),
    (["cost", "missing"], []),
    (["cost", "excluded", "id"], []),
    (["cost", "label"], []),
    (["label", "missing"], []),
    (["cost", "cost"], []),
    ([], ["amount", "cost", "other"]),
])
async def test_correlation_scope(requested, expected):
    frame = pd.DataFrame({"amount": [1, 2, 3], "cost": [3, 2, 1], "other": [1, 0, 1],
                          "excluded": [2, 4, 6], "id": [1, 2, 3], "label": ["a", "b", "c"]})
    plan = SheetAnalysisPlan(sheet_name="Sales", should_profile=True, primary_focus="Sales",
                             id_like_columns=["id"], excluded_from_profiling=["excluded"],
                             correlation_columns=requested)
    _, profile = await missions._profile_sheet_async(frame, plan)
    assert profile.correlations == frame[expected].corr().to_dict()


async def test_single_disabled_correlation_scope(sources, runtime):
    runtime.single.return_value.output.run_correlation_matrix = False
    result = await run_route("csv", sources)
    assert result["analysis_status"] == "completed"
    assert result["profile_results"]["Sales"].correlations == {}


@pytest.mark.parametrize(("analysis", "presentation"), [
    ("completed", "generated"),
    ("rejected", "skipped"),
    ("incomplete", "skipped"),
    ("completed", "failed"),
])
async def test_gui_progress_callbacks(monkeypatch, analysis, presentation):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    import gui

    result = mission_result("single-sheet")
    result.update(analysis_status=analysis, presentation_status=presentation)
    if analysis != "incomplete":
        result["critic_decision"] = "rejected" if analysis == "rejected" else "approved"
    if presentation == "generated":
        result["pptx_path"] = "fixture.pptx"
    progress = Mock()
    events = [(1, "Preflight", "done"), (5, "Synthesis", "error")]
    if analysis == "completed":
        events.append((6, "Rendering", "done" if presentation == "generated" else "error"))
    acknowledged = asyncio.Queue()

    async def pipeline(*args, bridge, **kwargs):
        for phase, label, status in events:
            await bridge.emit(phase, label, status, "Fixture event.")
            await acknowledged.get()
        return result

    monkeypatch.setattr(gui, "run_analysis_pipeline", pipeline)
    monkeypatch.setattr(gui, "LOG_UPDATE_INTERVAL", 0)
    stream = gui.run_analysis("fixture.csv", "", "", progress=progress)
    counts = []
    for _ in events:
        await asyncio.wait_for(anext(stream), timeout=5)
        counts.append(progress.call_count)
        acknowledged.put_nowait(None)
    before_return = [call.args[0] for call in progress.call_args_list]
    async for _ in stream:
        pass
    assert counts[0] == 1
    for index, (_, _, status) in enumerate(events[1:], start=1):
        if status == "error":
            assert counts[index] == counts[index - 1]
    assert all(value < 1 for value in before_return)
    terminal = [call.args[0] for call in progress.call_args_list[len(before_return):]]
    assert terminal == ([1.0] if presentation == "generated" else [])
