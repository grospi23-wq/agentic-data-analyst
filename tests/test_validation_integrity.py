"""Deterministic checks for the validation and publication boundary."""
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from pptx import Presentation
from pydantic import ValidationError

import agents
import missions
import pptx_renderer
from execution_backend import LocalExecBackend
from lib.mission_utils import completion_summary, mission_exit_code
from lib.report_compiler import evidence_ref
from schema import ChartDataPoint, ChartSpec, CriticalFinding, CriticReport
# Share the real route fixtures, including their temporary memory and output directories.
from test_mission_reliability import corrupt_compiled, draft_for, run_route, runtime, sources


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan"), float("inf"), -float("inf")])
def test_invalid_score_cannot_be_approved(score):
    with pytest.raises(ValidationError):
        CriticReport(approved=True, score=score, findings=[])


@pytest.mark.parametrize("block", [True, False])
def test_contradictory_approval_becomes_rejection(block):
    finding = dict(finding_type="unsupported_claim", severity="block", affected_insight="Count", reason="Missing.")
    decision = CriticReport(approved=True, score=0.82, findings=[finding] if block else [],
                            structural_failures=[] if block else ["Invalid calculation."])
    assert decision.approved is False


def report_for(key):
    return draft_for(evidence_ref(key), "Coverage:")


def row_key(deps):
    return next(key for key, record in deps.evidence.records.items()
                if record.table == "Sales" and record.source == "profiler"
                and record.spec and record.spec.method == "row_count")


def warning():
    return CriticalFinding(severity="warn", finding_type="missing_limitations",
                           affected_insight="Coverage", reason="Scope is limited.")


@pytest.mark.parametrize("route", ["one", "multi", "sql"])
async def test_missing_required_claims_blocks_review(route, sources, runtime):
    runtime.analyst.side_effect = None
    result = await run_route(route, sources)
    assert result["analysis_status"] == "incomplete" and result["validation_status"] == "failed"
    runtime.critic.assert_not_called()
    runtime.correction.assert_not_called()
    assert result["critic_decision"] == "unavailable" and result["critic_score"] is None
    assert result["pptx_path"] is None and result["presentation_status"] == "skipped"
    assert "Aggregate validation: failed" in completion_summary(result) and mission_exit_code(result) == 1
    runtime.presentation.assert_not_called()
    if runtime.memory.exists():
        with sqlite3.connect(runtime.memory) as conn:
            assert conn.execute("SELECT COUNT(*) FROM join_records").fetchone() == (0,)


@pytest.mark.parametrize("fault", [
    "invented", "stale", "failed_tool", "empty_tool", "unrelated_scalar",
    "wrong_population", "wrong_count", "wrong_percent", "bad_denominator", "chart_value",
    "chart_label", "unsupported", "unreferenced_number", "invalid_marker",
])
async def test_bad_evidence_never_publishes(fault, sources, runtime, monkeypatch):
    first_id = None

    async def analyst(prompt, *, deps):
        nonlocal first_id
        ctx = SimpleNamespace(deps=deps)
        current = row_key(deps)
        if fault == "invented":
            current = "not-in-ledger"
        elif fault == "stale":
            first_id = first_id or current
            current = first_id if first_id != current else "not-in-ledger"
        elif fault in {"failed_tool", "empty_tool", "unrelated_scalar"}:
            code = {"failed_tool": "raise ValueError('sensitive-fixture')",
                    "empty_tool": "x = 1", "unrelated_scalar": "print(2)"}[fault]
            output = await agents.execute_python_analysis(ctx, code)
            evidence = json.loads(output)
            assert evidence["status"] == {"failed_tool": "failed", "empty_tool": "unusable",
                                          "unrelated_scalar": "computed"}[fault]
            assert "sensitive-fixture" not in output
            current = evidence["evidence_id"]
        report = report_for(current)
        if fault == "unsupported":
            report.unsupported_claims = ["The proposed causal conclusion lacks evidence."]
        elif fault == "unreferenced_number":
            report.final_report_markdown += " Another 99 records."
        elif fault == "invalid_marker":
            report.final_report_markdown += " [[999]]"
        return SimpleNamespace(output=report)

    def tamper(report):
        claim = report.claims[0]
        if fault == "wrong_population":
            report.claims[0] = claim.model_copy(update={"spec": claim.spec.model_copy(update={"table": "Regions"})})
        elif fault == "wrong_count":
            report.claims[0] = claim.model_copy(update={"result": claim.result.model_copy(update={"value": "1"})})
        elif fault == "wrong_percent":
            report.claims[0] = claim.model_copy(
                update={"result": claim.result.model_copy(update={"unit": "percent", "value": "50"})}
            )
        elif fault == "bad_denominator":
            report.claims[0] = claim.model_copy(update={"result": claim.result.model_copy(update={"eligible": 4})})
        elif fault.startswith("chart_"):
            point = ChartDataPoint(label=claim.label, value=float(claim.result.value))
            if fault == "chart_value":
                point.value += 1
            else:
                point.label = "Unrelated population"
            report.charts = [ChartSpec(title="Coverage", chart_type="bar", data_points=[point])]

    if fault in {"wrong_population", "wrong_count", "wrong_percent", "bad_denominator", "chart_value", "chart_label"}:
        corrupt_compiled(monkeypatch, tamper)
    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    assert result["critic_decision"] == "unavailable" and result["analysis_status"] == "incomplete"
    assert result["analytical_result"] is None
    runtime.critic.assert_not_called()
    assert runtime.correction.await_count == (4 if fault == "unreferenced_number" else 0)
    runtime.presentation.assert_not_called()


@pytest.mark.parametrize("stage", ["Analyst", "Targeted correction", "Critic", "success"])
async def test_retry_isolation_and_exact_decision(stage, sources, runtime):
    seen = []
    first_evidence = None
    audited = []

    async def analyst(prompt, *, deps):
        nonlocal first_evidence
        assert deps.evidence.attempt_id not in seen
        seen.append(deps.evidence.attempt_id)
        assert deps.dfs["Sales"]["amount"].tolist() == [2, 5]
        if len(seen) == 2:
            assert first_evidence not in prompt and evidence_ref(first_evidence) in prompt and "Recheck the scope." in prompt
        if len(seen) > 1 and stage == "Analyst":
            raise ValueError()
        first_evidence = first_evidence or row_key(deps)
        deps.dfs["Sales"].iloc[0, 1] = 99
        report = draft_for(evidence_ref(row_key(deps)), f"Draft {'A' if len(seen) == 1 else 'B'}")
        if len(seen) > 1 and stage == "Targeted correction":
            report.final_report_markdown += " Literal 42."
        return SimpleNamespace(output=report)

    async def critic(prompt):
        payload = json.loads(prompt)
        assert payload["report"]["validation_notes"] == ["Review assertion."]
        assert payload["report"]["hypothesis_validation"] == "Descriptive only."
        audited.append(payload)
        if len(audited) > 1 and stage == "Critic":
            raise ValueError()
        return SimpleNamespace(output=CriticReport(approved=len(audited) > 1, presentation_approved=len(audited) > 1, score=.2 if len(audited) == 1 else .82,
                               findings=[], revision_instructions="Recheck the scope."))

    runtime.analyst.side_effect, runtime.critic.side_effect = analyst, critic
    runtime.correction.side_effect = RuntimeError("Correction unavailable.")
    result = await run_route("multi", sources)
    with sqlite3.connect(runtime.memory) as db:
        joins, = db.execute("SELECT COUNT(*) FROM join_records").fetchone()
    assert runtime.correction.await_count == (3 if stage == "Targeted correction" else 0)
    if stage == "success":
        assert result["critic_score"] == .82 and result["narrative"].startswith("Critic-reviewed interpretation\n\nDraft B")
        assert result["validation_status"] == "scoped_checks_passed" and joins == 1
        runtime.presentation.assert_awaited_once()
    else:
        assert result["analysis_status"] == "incomplete" and stage in result["reason"]
        assert result["critic_score"] is None and result["critic_decision"] == "unavailable"
        if stage == "Analyst":
            assert result["narrative"] == ""
        else:
            assert "Draft B" in result["narrative"]
        assert joins == 0
        runtime.presentation.assert_not_called()


@pytest.mark.parametrize("part", ["notes", "charts", "claim", "evidence", "selection"])
async def test_modified_report_or_evidence_invalidates_review(part, monkeypatch, sources, runtime):
    original = missions._shared_phase5_synthesis
    async def tamper(*args, **kwargs):
        attempt = await original(*args, **kwargs)
        assert attempt.publication_blocker() is None
        if part == "notes":
            attempt.report.validation_notes.append("New assertion.")
        elif part == "charts":
            attempt.report.charts.append(ChartSpec(title="New chart", chart_type="bar", data_points=[]))
        elif part == "claim":
            claim = attempt.report.claims[0]
            attempt.report.claims[0] = claim.model_copy(
                update={"result": claim.result.model_copy(update={"value": "1"})}
            )
        elif part == "selection":
            attempt.selected_evidence = ()
        else:
            attempt.evidence.records.clear()
        return attempt
    monkeypatch.setattr(missions, "_shared_phase5_synthesis", tamper)
    result = await run_route("multi", sources)
    assert result["critic_score"] is None and result["validation_status"] == "failed"
    runtime.presentation.assert_not_called()
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT COUNT(*) FROM join_records").fetchone() == (0,)


@pytest.mark.parametrize("approved", [True, False])
async def test_warning_persistence_distinguishes_draft_status(approved, runtime, sources):
    runtime.critic.return_value.output = CriticReport(approved=approved, score=0, findings=[warning()])
    result = await run_route("sql", sources)
    assert result["critic_score"] == 0 and result["critic_decision"] == ("approved" if approved else "rejected")
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT COUNT(*) FROM join_records").fetchone() == (int(approved),)
        severity, reason, provenance = db.execute(
            "SELECT severity, reason, provenance FROM quality_warnings_v2"
        ).fetchone()
    assert severity == "warn" and reason == warning().reason
    assert provenance == ("accepted" if approved else "draft")


@pytest.mark.parametrize("layout_change", ["none", "omit", "renderer_loss"])
async def test_measured_percentage_and_native_chart(layout_change, sources, runtime, monkeypatch):
    if layout_change == "renderer_loss":
        monkeypatch.setattr("pptx_renderer._add_native_chart", lambda *args, **kwargs: None)

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        if "measurement_key" not in deps.namespace:
            output = json.loads(await agents.measure_table(ctx, "Sales", "cost"))
            assert output["status"] == "computed"
            deps.namespace["measurement_key"] = output["evidence_id"]
        else:
            assert deps.namespace["measurement_key"] in prompt and '"charts": [{' in prompt
        report = draft_for(evidence_ref(deps.namespace["measurement_key"]) + ":percent", chart="bar")
        return SimpleNamespace(output=report)

    runtime.analyst.side_effect = analyst
    if layout_change == "omit":
        from test_mission_reliability import break_layout
        break_layout(monkeypatch, omit="chart-1")
    result = await run_route("csv", sources)
    assert result["validation_status"] == "scoped_checks_passed"
    payload = json.loads(runtime.critic.await_args.args[0])
    canonical = runtime.validate.call_args.args[0].review_payload()
    assert canonical["evidence"][canonical["report"]["claims"][0]["evidence_id"]]["status"] == "computed"
    assert payload["cited_claims"][0]["evidence_id"] == canonical["report"]["claims"][0]["evidence_id"]
    if layout_change == "none":
        assert result["presentation_status"] == "generated"
        chart, = [s.chart for slide in Presentation(result["pptx_path"]).slides for s in slide.shapes if s.has_chart]
        assert list(chart.series[0].values) == [0]
    else:
        assert result["presentation_status"] == "failed" and result["pptx_path"] is None


async def test_failed_exploratory_measurement_remains_visible_to_critic_across_retry(sources, runtime):
    first = None
    critic_payloads = []

    async def analyst(prompt, *, deps):
        nonlocal first
        if first is None:
            first = deps.evidence.attempt_id
            bad = json.loads(await agents.measure_table(SimpleNamespace(deps=deps), "Sales", "unknown"))
            assert bad["status"] == "failed" and bad["report_refs"] == []
        return SimpleNamespace(output=report_for(row_key(deps)))

    async def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        ok = len(critic_payloads) > 1
        return SimpleNamespace(output=CriticReport(
            approved=ok, presentation_approved=ok, score=0.85 if ok else 0.2,
            findings=[], revision_instructions=None if ok else "Reconfirm coverage.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("multi", sources)
    assert result["validation_status"] == "scoped_checks_passed" and result["critic_decision"] == "approved"
    assert len(critic_payloads) == 2
    assert len(critic_payloads[0]["measurement_audit"]["failed_or_undefined"]) == 1
    prior_failed = critic_payloads[1]["measurement_audit"]["failed_or_undefined"]
    assert len(prior_failed) == 1 and prior_failed[0]["prior_only"] is True and prior_failed[0]["attempts"] == [1]


async def test_unsupported_output_withholds_raw_values():
    deps = missions._execution_context({"Sales": pd.DataFrame({"cost": [None, 2]})}, LocalExecBackend())
    response = await agents.execute_python_analysis(SimpleNamespace(deps=deps), "print('private fixture value')")
    assert "private fixture value" not in response and json.loads(response)["status"] == "unusable"


async def test_ui_reports_validation_failure_before_review(runtime, sources, monkeypatch, capsys):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    import gui
    import main
    import sys
    runtime.analyst.side_effect = None
    monkeypatch.setattr(main.logfire, "configure", Mock())
    monkeypatch.setattr(sys, "argv", ["main.py", sources["one"]])
    assert await main.main() == 1
    output = capsys.readouterr().out
    messages = [msg async for msg in gui.run_analysis(sources["one"], "", "", progress=Mock())]
    for label in ("Analysis: incomplete", "Critic: unavailable", "Aggregate validation: failed", "Presentation: skipped"):
        assert label in output and label in messages[-1][0]
    assert messages[-1][2] is None
    runtime.presentation.assert_not_called()


@pytest.mark.parametrize("contradiction", ["block", "structural", "invalid_score"])
async def test_invalid_decisions_never_reach_presentation(contradiction, runtime, sources):
    decision = runtime.critic.return_value.output
    if contradiction == "block":
        finding = warning()
        finding.severity = "block"
        decision.findings.append(finding)
    elif contradiction == "structural":
        decision.structural_failures.append("Required check failed.")
    else:
        decision.score = float("nan")
    result = await run_route("multi", sources)
    assert result["analysis_status"] == ("incomplete" if contradiction == "invalid_score" else "rejected")
    assert result["validation_status"] == "scoped_checks_passed" and result["presentation_status"] == "skipped"
    runtime.presentation.assert_not_called()
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT COUNT(*) FROM join_records").fetchone() == (0,)


async def test_report_changed_while_presentation_renders(monkeypatch, runtime, sources):
    synthesize = missions._shared_phase5_synthesis
    async def intercept(*args, **kwargs):
        attempt = await synthesize(*args, **kwargs)
        render = pptx_renderer.render_pptx
        def mutating(spec, path):
            attempt.report.hypothesis_validation = "A different assessment."
            return render(spec, path)
        monkeypatch.setattr(pptx_renderer, "render_pptx", mutating)
        return attempt
    monkeypatch.setattr(missions, "_shared_phase5_synthesis", intercept)
    result = await run_route("csv", sources)
    assert result["critic_score"] is None and result["validation_status"] == "failed"
    assert result["analysis_status"] == "incomplete" and result["pptx_path"] is None
    assert result["presentation_status"] == "failed"
    assert result["analytical_result"] is None


async def test_source_frame_and_object_cells_are_isolated(runtime):
    from lib.population import Population, frame_digest

    frame = pd.DataFrame({"values": [["start"], ["other"]]})
    deps = missions._execution_context({"Sales": frame}, LocalExecBackend())
    deps.evidence.source_fingerprints["Sales"] = frame_digest(frame)
    deps.evidence.populations["Sales"] = Population.loaded("sql", len(frame))
    strategy = runtime.multi.return_value.output
    checked = []
    async def analyst(prompt, *, deps):
        values = deps.dfs["Sales"].iloc[0, 0]
        assert deps.evidence.attempt_id not in checked
        checked.append(deps.evidence.attempt_id)
        assert values == ["start"]
        values.append("changed")
        return SimpleNamespace(output=report_for(row_key(deps)))
    runtime.analyst.side_effect = analyst
    runtime.critic.return_value.output.approved = False
    profiles = {"Sales": missions.get_full_profile(frame)}
    attempt = await missions._shared_phase5_synthesis(deps, profiles, strategy)
    assert len(checked) == 4 and attempt.paired_decision().approved is False
    assert frame.iloc[0, 0] == ["start"]


async def test_missing_requested_profile_cannot_be_ignored(runtime, sources):
    plan = runtime.multi.return_value.output.per_sheet_plans[0].model_copy(update={"sheet_name": "Absent"})
    runtime.multi.return_value.output.per_sheet_plans.append(plan)
    result = await run_route("multi", sources)
    assert result["validation_status"] == "failed" and "profile" in result["reason"]
    runtime.presentation.assert_not_called()


async def test_profiler_percentage_uses_source_values_and_rounding(tmp_path, runtime, monkeypatch):
    path = tmp_path / "Sales.csv"
    pd.DataFrame({"amount": [1, 2, 3], "cost": [None, 3, 4]}).to_csv(path, index=False)
    def analyst(prompt, *, deps):
        key = next(k for k, item in deps.evidence.records.items()
                   if item.table == "Sales" and item.source == "profiler"
                   and item.spec and item.spec.method == "missing_percent" and item.spec.column == "cost")
        report = draft_for(evidence_ref(key))
        return SimpleNamespace(output=report)
    runtime.analyst.side_effect = analyst
    result = await missions.execute_analysis_mission(str(path))
    assert result["analysis_status"] == "completed" and "33.33%" in result["narrative"] and "1/3" in result["narrative"]

    original = missions._profile_sheet_async
    async def wrong_profile(*args):
        name, profile = await original(*args)
        profile.missing_data.column_stats["cost"]["count"] = 2
        return name, profile
    monkeypatch.setattr(missions, "_profile_sheet_async", wrong_profile)
    result = await missions.execute_analysis_mission(str(path))
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    runtime.presentation.assert_awaited_once()
