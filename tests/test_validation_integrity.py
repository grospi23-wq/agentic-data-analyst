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
from execution_backend import LocalExecBackend
from lib.mission_utils import completion_summary, mission_exit_code
from schema import AggregateClaim, AnalystOutput, ChartDataPoint, ChartSpec, CriticalFinding, CriticReport, FormatterLayout
# Share the real route fixtures, including their temporary memory and output directories.
from test_mission_reliability import run_route, runtime, sources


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


def report_for(key, value=2):
    return AnalystOutput(
        final_report_markdown="Coverage: [[1]]", hypothesis_validation="Descriptive only.",
        validation_notes=["Review assertion."],
        claims=[AggregateClaim(table="Sales", unit="count", numerator=2, denominator=2,
                               value=value, evidence_id=key)],
    )


def row_key(deps):
    return next(key for key, record in deps.evidence.records.items()
                if record.table == "Sales" and record.source == "profiler" and record.missing_column is None)


def warning():
    return CriticalFinding(severity="warn", finding_type="missing_limitations",
                           affected_insight="Coverage", reason="Scope is limited.")


@pytest.mark.parametrize("route", ["one", "multi", "sql"])
async def test_missing_required_claims_blocks_approved_missions(route, sources, runtime):
    runtime.analyst.side_effect = None
    result = await run_route(route, sources)
    assert result["analysis_status"] == "incomplete" and result["validation_status"] == "failed"
    assert result["critic_decision"] == "approved" and result["critic_score"] == .82
    assert result["pptx_path"] is None and result["presentation_status"] == "skipped"
    assert "Aggregate validation: failed" in completion_summary(result) and mission_exit_code(result) == 1
    runtime.formatter.assert_not_called()
    if runtime.memory.exists():
        with sqlite3.connect(runtime.memory) as conn:
            assert conn.execute("SELECT COUNT(*) FROM join_records").fetchone() == (0,)


@pytest.mark.parametrize("fault", [
    "invented", "stale", "failed_tool", "empty_tool", "unrelated_scalar", "required_failure",
    "wrong_population", "wrong_count", "wrong_percent", "bad_denominator", "chart_value",
    "chart_label", "unsupported", "unreferenced_number", "invalid_marker",
])
async def test_bad_evidence_never_publishes(fault, sources, runtime):
    first_id = None

    async def analyst(prompt, *, deps):
        nonlocal first_id
        ctx = SimpleNamespace(deps=deps)
        current = row_key(deps)
        report = report_for(current)
        claim = report.claims[0]
        if fault == "invented":
            claim.evidence_id = "not-in-ledger"
        elif fault == "stale":
            first_id = first_id or current
            claim.evidence_id = first_id if first_id != current else "not-in-ledger"
        elif fault in {"failed_tool", "empty_tool", "unrelated_scalar"}:
            code = {"failed_tool": "raise ValueError('sensitive-fixture')",
                    "empty_tool": "x = 1", "unrelated_scalar": "print(2)"}[fault]
            output = await agents.execute_python_analysis(ctx, code)
            evidence = json.loads(output)
            assert evidence["status"] == {"failed_tool": "failed", "empty_tool": "unusable",
                                          "unrelated_scalar": "computed"}[fault]
            assert "sensitive-fixture" not in output
            claim.evidence_id = evidence["evidence_id"]
        elif fault == "required_failure":
            await agents.measure_table(ctx, "Sales", "absent")
        elif fault == "wrong_population":
            claim.table = "Regions"
        elif fault == "wrong_count":
            claim.numerator = 1
        elif fault == "wrong_percent":
            claim.unit, claim.value = "percent", 50
        elif fault == "bad_denominator":
            claim.denominator = 4
        elif fault.startswith("chart_"):
            point = ChartDataPoint(label=claim.label, value=claim.value)
            if fault == "chart_value":
                point.value += 1
            else:
                point.label = "Unrelated population"
            report.charts = [ChartSpec(title="Coverage", chart_type="bar", data_points=[point])]
        elif fault == "unsupported":
            report.unsupported_claims = ["The proposed causal conclusion lacks evidence."]
        elif fault == "unreferenced_number":
            report.final_report_markdown += " Another 99 records."
        else:
            report.final_report_markdown += " [[999]]"
        return SimpleNamespace(output=report)

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    assert result["critic_decision"] == "approved" and result["analysis_status"] == "incomplete"
    runtime.formatter.assert_not_called()


@pytest.mark.parametrize("stage", ["Analyst", "Self-validation", "Critic", "success"])
async def test_retry_isolation_and_exact_decision(stage, sources, runtime):
    seen = []
    first_evidence = None
    audited = []

    async def analyst(prompt, *, deps):
        nonlocal first_evidence
        drafting = deps.evidence.attempt_id not in seen
        if drafting:
            seen.append(deps.evidence.attempt_id)
            assert deps.dfs["Sales"]["amount"].tolist() == [2, 5]
            if len(seen) == 2:
                assert first_evidence in prompt and "Recheck the scope." in prompt
            if len(seen) > 1 and stage == "Analyst":
                raise ValueError()
            first_evidence = first_evidence or row_key(deps)
            deps.dfs["Sales"].iloc[0, 1] = 99
        else:
            assert deps.dfs["Sales"].iloc[0, 1] == 99
            assert row_key(deps) in prompt and "Review assertion." in prompt
            if len(seen) > 1 and stage == "Self-validation":
                raise ValueError()
        report = report_for(row_key(deps))
        report.final_report_markdown = f"Draft {'A' if len(seen) == 1 else 'B'} [[1]]"
        return SimpleNamespace(output=report)

    async def critic(prompt):
        payload = json.loads(prompt)
        assert payload["report"]["validation_notes"] == ["Review assertion."]
        assert payload["report"]["hypothesis_validation"] == "Descriptive only."
        audited.append(payload)
        if len(audited) > 1 and stage == "Critic":
            raise ValueError()
        return SimpleNamespace(output=CriticReport(approved=len(audited) > 1, score=.2 if len(audited) == 1 else .82,
                               findings=[], revision_instructions="Recheck the scope."))

    runtime.analyst.side_effect, runtime.critic.side_effect = analyst, critic
    result = await run_route("multi", sources)
    with sqlite3.connect(runtime.memory) as db:
        joins, = db.execute("SELECT COUNT(*) FROM join_records").fetchone()
    if stage == "success":
        assert result["critic_score"] == .82 and result["narrative"].startswith("Critic-reviewed interpretation\n\nDraft B")
        assert result["validation_status"] == "scoped_checks_passed" and joins == 1
        runtime.formatter.assert_awaited_once()
    else:
        assert result["analysis_status"] == "incomplete" and stage in result["reason"]
        assert result["critic_score"] is None and result["critic_decision"] == "unavailable"
        if stage == "Analyst":
            assert result["narrative"] == ""
        else:
            assert "Draft B" in result["narrative"]
        assert joins == 0
        runtime.formatter.assert_not_called()


@pytest.mark.parametrize("part", ["notes", "charts", "claim", "evidence"])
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
            attempt.report.claims[0].value = 1
        else:
            attempt.evidence.records.clear()
        return attempt
    monkeypatch.setattr(missions, "_shared_phase5_synthesis", tamper)
    result = await run_route("multi", sources)
    assert result["critic_score"] is None and result["validation_status"] == "failed"
    runtime.formatter.assert_not_called()
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT COUNT(*) FROM join_records").fetchone() == (0,)


@pytest.mark.parametrize("approved", [True, False])
async def test_warning_persistence_distinguishes_draft_status(approved, runtime, sources):
    runtime.critic.return_value.output = CriticReport(approved=approved, score=0, findings=[warning()])
    result = await run_route("sql", sources)
    assert result["critic_score"] == 0 and result["critic_decision"] == ("approved" if approved else "rejected")
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT COUNT(*) FROM join_records").fetchone() == (int(approved),)
        severity, reason = db.execute("SELECT severity, reason FROM quality_warnings").fetchone()
    assert severity == "warn" and ("Unvalidated draft" in reason) == (not approved)


@pytest.mark.parametrize("formatter_change", ["none", "value", "omit", "renderer_loss"])
async def test_measured_percentage_and_native_chart(formatter_change, sources, runtime, monkeypatch):
    if formatter_change == "renderer_loss":
        monkeypatch.setattr("pptx_renderer._add_native_chart", lambda *args, **kwargs: None)

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        if "measurement_key" not in deps.namespace:
            output = json.loads(await agents.measure_table(ctx, "Sales", "cost"))
            assert output["status"] == "computed"
            deps.namespace["measurement_key"] = output["evidence_id"]
        else:
            assert deps.namespace["measurement_key"] in prompt and '"charts": [{' in prompt
        report = report_for(deps.namespace["measurement_key"])
        claim = report.claims[0]
        claim.unit, claim.missing_column, claim.numerator, claim.value = "percent", "cost", 0, 0
        report.charts.append(ChartSpec(title="Missing cost", chart_type="bar",
                             data_points=[ChartDataPoint(label=claim.label, value=0)]))
        return SimpleNamespace(output=report)

    async def formatter(prompt):
        payload = json.loads(runtime.critic.await_args.args[0])
        assert payload["evidence"][payload["report"]["claims"][0]["evidence_id"]]["status"] == "computed"
        order = json.loads(prompt)["sections"]
        if formatter_change == "value":
            return SimpleNamespace(output=Mock(model_dump=lambda: {"section_order": order, "value": 50}))
        if formatter_change == "omit":
            order.remove("chart-1")
        return SimpleNamespace(output=FormatterLayout(section_order=order))

    runtime.analyst.side_effect, runtime.formatter.side_effect = analyst, formatter
    result = await run_route("csv", sources)
    assert result["validation_status"] == "scoped_checks_passed"
    if formatter_change == "none":
        assert result["presentation_status"] == "generated"
        chart, = [s.chart for slide in Presentation(result["pptx_path"]).slides for s in slide.shapes if s.has_chart]
        assert list(chart.series[0].values) == [0]
    else:
        assert result["presentation_status"] == "failed" and result["pptx_path"] is None


async def test_failed_measurement_cannot_be_dropped_on_retry(sources, runtime):
    first = None
    async def analyst(prompt, *, deps):
        nonlocal first
        if first is None:
            first = deps.evidence.attempt_id
            await agents.measure_table(SimpleNamespace(deps=deps), "Sales", "unknown")
        return SimpleNamespace(output=report_for(row_key(deps)))
    runtime.analyst.side_effect = analyst
    result = await run_route("multi", sources)
    assert result["validation_status"] == "failed" and "measurement" in result["reason"]
    runtime.formatter.assert_not_called()


async def test_unsupported_output_withholds_raw_values():
    deps = missions._execution_context({"Sales": pd.DataFrame({"cost": [None, 2]})}, LocalExecBackend())
    response = await agents.execute_python_analysis(SimpleNamespace(deps=deps), "print('private fixture value')")
    assert "private fixture value" not in response and json.loads(response)["status"] == "unusable"


async def test_ui_reports_approved_but_unpublishable(runtime, sources, monkeypatch, capsys):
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
    for label in ("Analysis: incomplete", "Critic: approved", "Aggregate validation: failed", "Presentation: skipped"):
        assert label in output and label in messages[-1][0]
    assert messages[-1][2] is None
    runtime.formatter.assert_not_called()


@pytest.mark.parametrize("contradiction", ["block", "structural", "invalid_score"])
async def test_invalid_decisions_never_reach_formatter(contradiction, runtime, sources):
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
    runtime.formatter.assert_not_called()
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT COUNT(*) FROM join_records").fetchone() == (0,)


async def test_report_changed_while_formatter_runs(monkeypatch, runtime, sources):
    synthesize = missions._shared_phase5_synthesis
    async def intercept(*args, **kwargs):
        attempt = await synthesize(*args, **kwargs)
        async def formatter(prompt):
            attempt.report.hypothesis_validation = "A different assessment."
            return runtime.formatter.return_value
        runtime.formatter.side_effect = formatter
        return attempt
    monkeypatch.setattr(missions, "_shared_phase5_synthesis", intercept)
    result = await run_route("csv", sources)
    assert result["critic_score"] is None and result["validation_status"] == "failed"
    assert result["analysis_status"] == "incomplete" and result["pptx_path"] is None
    assert result["presentation_status"] == "failed"


async def test_source_frame_and_object_cells_are_isolated(runtime):
    frame = pd.DataFrame({"values": [["start"], ["other"]]})
    deps = missions._execution_context({"Sales": frame}, LocalExecBackend())
    strategy = runtime.multi.return_value.output
    checked = []
    async def analyst(prompt, *, deps):
        values = deps.dfs["Sales"].iloc[0, 0]
        if deps.evidence.attempt_id not in checked:
            checked.append(deps.evidence.attempt_id)
            assert values == ["start"]
            values.append("changed")
        else:
            assert values == ["start", "changed"]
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
    runtime.formatter.assert_not_called()


async def test_profiler_percentage_uses_source_values_and_rounding(tmp_path, runtime, monkeypatch):
    path = tmp_path / "Sales.csv"
    pd.DataFrame({"amount": [1, 2, 3], "cost": [None, 3, 4]}).to_csv(path, index=False)
    def analyst(prompt, *, deps):
        key = next(k for k, item in deps.evidence.records.items()
                   if item.table == "Sales" and item.missing_column == "cost")
        report = report_for(key)
        report.claims = [AggregateClaim(table="Sales", missing_column="cost", unit="percent", value=33.33,
                                        numerator=1, denominator=3, evidence_id=key)]
        return SimpleNamespace(output=report)
    runtime.analyst.side_effect = analyst
    result = await missions.execute_analysis_mission(str(path))
    assert result["analysis_status"] == "completed" and "33.33% (1/3)" in result["narrative"]

    original = missions._profile_sheet_async
    async def wrong_profile(*args):
        name, profile = await original(*args)
        profile.missing_data.column_stats["cost"]["count"] = 2
        return name, profile
    monkeypatch.setattr(missions, "_profile_sheet_async", wrong_profile)
    result = await missions.execute_analysis_mission(str(path))
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    runtime.formatter.assert_awaited_once()
