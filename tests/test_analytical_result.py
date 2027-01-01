"""Offline end-to-end release gates for reviewed analysis and optional presentation."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
from pptx import Presentation
import pytest

import lib.presentation as presentation
from lib.measurements import MeasurementSpec, ScalarClaim, calculate
from lib.mission_utils import mission_exit_code
from lib.report_compiler import evidence_ref
import main
import missions
import pptx_renderer
from schema import AnalystDraft, AnalystOutput, ChartSpec, CriticReport, ObligationResponse
from service_layer import run_analysis_pipeline
from test_mission_reliability import evidence_check_responses_for, runtime, sources
from test_scalar_measurements import measure
from test_validation_integrity import row_key, warning


@pytest.mark.parametrize("kind", ["csv", "one", "multi", "sql"])
async def test_analysis_only_is_reviewed_and_detached(kind, sources, runtime, monkeypatch):
    preview = Mock(side_effect=AssertionError("No preview expected"))
    monkeypatch.setattr(presentation, "build_presentation_preview", preview)
    runtime.critic.return_value.output = CriticReport(approved=True, score=.85, findings=[warning()])
    result = await run_analysis_pipeline(sources[kind], is_sql=kind == "sql", render_presentation=False)
    assert mission_exit_code(result) == 0 and result["reason"] is None
    assert result["presentation_status"] == "skipped" and result["pptx_path"] is None
    assert result["validation_status"] == "scoped_checks_passed"
    assert result["analysis_status"] == "completed" and result["critic_decision"] == "approved"
    preview.assert_not_called()
    runtime.presentation.assert_not_called()
    runtime.critic.assert_awaited_once()
    payload = json.loads(runtime.critic.await_args.args[0])
    assert "proposed_presentation" not in payload
    released = result["analytical_result"]
    attempt = runtime.validate.call_args.args[0]
    assert released.review_digest == attempt.review.digest == attempt.digest()
    assert released.narrative == result["narrative"] and "2 rows" in released.narrative
    assert released.claims[0].result.value == "2"
    assert released.claims[0].evidence_id in attempt.review_payload()["evidence"]
    assert payload["cited_claims"][0]["evidence_id"] == released.claims[0].evidence_id
    assert payload["review_digest"] == attempt.digest()
    assert released.obligations[0].claim_refs == [1]
    assert released.critic_warnings == (warning(),)
    assert released.population_limitations and released.populations["Sales"].included_count == 2
    assert released.source_fingerprints == attempt.evidence.source_fingerprints
    assert "validation_notes" not in released.model_dump() and "revisions" not in released.model_dump()
    assert released.hypothesis_validation == payload["report"]["hypothesis_validation"]
    if kind in {"multi", "sql"}:
        assert released.join_audits["Joined sales"].actual_rows == 2
        assert released.join_limitations == tuple(payload["report"]["join_limitations"])
    before = released.model_dump_json()
    attempt.report.obligations[0].claim_refs.clear()
    attempt.evidence.source_fingerprints.clear()
    result["populations"].clear()
    assert released.model_dump_json() == before and attempt.paired_decision() is None


@pytest.mark.parametrize("render,valid", [(False, True), (True, True), (True, False)])
async def test_mixed_pearson_proposals_do_not_lose_verified_claims(tmp_path, runtime, render, valid):
    path = tmp_path / "Rentals.csv"
    pd.DataFrame({
        "cnt": [10, 20, 30, 40, 50], "temp": [1, 2, 3, 4, 5], "wind": [6, 5, 4, 3, 2],
        "hum": [2, 3, 1, 3, 2], "feels": [5, 7, 9, 11, 13],
    }).to_csv(path, index=False)
    strategy = runtime.single.return_value.output
    strategy.business_hypothesis = "Temperature and demand move together."
    strategy.primary_questions = ["How do weather measurements relate to demand?"]
    strategy.correlation_columns = ["temp", "cnt"]
    strategy.id_like_columns = strategy.excluded_from_profiling = []

    async def analyst(prompt, *, deps):
        refs = []
        for column in ("temp", "wind", "hum", "feels"):
            row = await measure(SimpleNamespace(deps=deps), "pearson", table="Rentals",
                                column=column, second_column="cnt")
            refs.append(row["report_refs"][0])
        text = "Observed associations with demand by weather field: " + ", ".join(f"[[{r}]]" for r in refs)
        proposals = [
            {"chart_type": "bar", "evidence_refs": refs},
            {"chart_type": "bar", "evidence_refs": refs * 2},
            {"chart_type": "PRIVATE_BAD_TYPE", "evidence_refs": refs[:1]},
            {"chart_type": "bar", "group_series": "unsupported", "evidence_refs": refs[:1]},
            {"chart_type": "pie", "evidence_refs": []},
            *[{"chart_type": "bar", "evidence_refs": refs[:1] * 2}] * 10,
        ]
        if valid:
            proposals.append({"chart_type": "bar", "evidence_refs": refs[:1]})
        return SimpleNamespace(output=AnalystDraft.model_validate({
            "selected_evidence": refs[:1], "validation_notes": ["PRIVATE_DIAGNOSTIC"],
            "hypothesis_validation": f"Positive sample association [[{refs[0]}]].",
            "final_report_markdown": text, "material_limitations": ["Associations do not establish causality."],
            "obligations": [
                {"obligation_id": oid, "status": "answered", "summary": text, "evidence_refs": refs}
                for oid in ("H_business", "Q1")
            ],
            "presentation_plan": {"lead_chart_index": 1, "obligation_chart_indices": {"H_business": 1, "Q1": 1}},
            "charts": proposals,
        }))

    def critic(prompt):
        payload = json.loads(prompt)
        assert payload["evidence_checks"] and len(payload["cited_claims"]) == 4
        assert len(payload["publication_charts"]) == int(valid)
        assert ("proposed_presentation" in payload) == render
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True if render else None, score=.84, findings=[],
            evidence_check_responses=evidence_check_responses_for(payload),
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await missions.execute_analysis_mission(path, render_presentation=render)
    assert mission_exit_code(result) == 0, result["reason"]
    runtime.analyst.assert_awaited_once()
    runtime.critic.assert_awaited_once()
    runtime.correction.assert_not_called()
    released = result["analytical_result"]
    assert [float(c.result.value) for c in released.claims] == [1, -1, 0, 1]
    assert released.material_limitations == ("Associations do not establish causality.",)
    assert len(released.skipped_charts) == 9 and "compatible measurements" in released.skipped_charts[0]
    assert released.skipped_charts[-1] == "7 more proposals skipped."
    assert "PRIVATE_" not in released.model_dump_json()
    assert len(released.charts) == int(valid)
    if valid:
        assert released.charts[0].model_dump() == json.loads(runtime.critic.await_args.args[0])["publication_charts"][0]
        assert released.charts[0].claim_refs == [1]
        assert [p.value for p in released.charts[0].data_points] == [1.0]
    if render:
        deck = Presentation(result["pptx_path"])
        charts = [shape.chart for slide in deck.slides for shape in slide.shapes if shape.has_chart]
        assert len(charts) == int(valid)
        if valid:
            assert list(charts[0].series[0].values) == [1.0]


@pytest.mark.parametrize("order", [[1, 2], [2, 1]])
def test_outlier_finding_never_illustrated_by_row_count_subset(order):
    frame = pd.DataFrame({
        "branch": ["East"] * 4 + ["West"] * 4, "status": ["void", "paid"] * 4,
        "amount": [20, 21, 22, 23, 20, 21, 22, 200],
    })
    specs = [
        MeasurementSpec(table="Payments", method="outlier_count", column="amount"),
        MeasurementSpec(table="Payments", method="row_count",
                        grouping={"columns": ["branch", "status"], "missing": "exclude"}),
    ]
    report = AnalystOutput(
        claims=[ScalarClaim(spec=s, result=calculate(s, frame), evidence_id=f"ev{i}") for i, s in enumerate(specs)],
        validation_notes=[], final_report_markdown="Pooled outliers [[1]]. Counts by status [[2]].",
        hypothesis_validation="Unusual amounts exist [[1]].", material_limitations=["Pooled fences only [[1]]."],
        obligations=[
            ObligationResponse(obligation_id="H_business", kind="business_hypothesis", prompt="Any extremes?",
                               claim_refs=[1], summary="Unusual amounts exist [[1]].", status="answered"),
            ObligationResponse(obligation_id="Q3", kind="primary_question", prompt="Which amounts are unusual?",
                               claim_refs=order, summary="Pooled outliers exist [[1]].", status="answered"),
        ],
        charts=[ChartSpec(title="", chart_type="bar", claim_refs=[2])],
    )
    assert report.claims[0].result.value == "1"
    assert presentation.build_table_spec(order, report) is None
    assert presentation.build_table_spec([2], report).claim_refs == [2]
    for suffix in ("", " Context by status [[2]]."):
        report.obligations[1].summary += suffix
        finding = presentation.build_presentation_preview(report)["slides"][1]
        assert "outliers" in finding["title"] and "Pooled fences" in finding["scoped_caveats"][0]
        assert "chart" not in finding and "table" not in finding


@pytest.mark.parametrize("stage", [
    "preview", "missing", "veto", "layout", "changed_slide", "changed_preview", "render", "validate", "publish",
])
async def test_deck_failure_preserves_reviewed_result(stage, runtime, sources, monkeypatch):
    error = Mock(side_effect=ValueError("PRIVATE_ERROR"))
    if stage == "preview":
        monkeypatch.setattr(presentation, "build_presentation_preview", error)
    elif stage in {"veto", "missing"}:
        runtime.critic.return_value.output.presentation_approved = False if stage == "veto" else None
    elif stage == "layout":
        monkeypatch.setattr(missions, "default_layout", error)
    elif stage == "changed_preview":
        original = presentation.build_presentation_preview

        def different_preview(report):
            preview = original(report)
            preview["slides"][0]["title"] = "Different reviewed title"
            return preview

        monkeypatch.setattr(presentation, "build_presentation_preview", different_preview)
    elif stage == "changed_slide":
        def altered(*args):
            sections = presentation.reviewed_sections(*args)
            sections["opening"][0].title = "Unreviewed decision"
            return sections
        monkeypatch.setattr(missions, "reviewed_sections", altered)
    elif stage == "publish":
        monkeypatch.setattr(Path, "replace", error)
    else:
        monkeypatch.setattr(pptx_renderer, "render_pptx" if stage == "render" else "validate_rendered_pptx", error)
    result = await run_analysis_pipeline(sources["csv"])
    assert mission_exit_code(result) == 3 and result["pptx_path"] is None
    assert result["analysis_status"] == "completed" and result["analytical_result"].claims[0].result.value == "2"
    assert not list(missions.OUTPUT_DIR.glob("*.pptx"))
    runtime.critic.assert_awaited_once()
    if stage in {"veto", "missing", "preview"}:
        runtime.presentation.assert_not_called()
    if stage not in {"veto", "missing", "changed_slide", "changed_preview"}:
        error.assert_called_once()
    assert "PRIVATE_ERROR" not in runtime.critic.await_args.args[0] + result["reason"]


@pytest.mark.parametrize("fault", ["fabricated", "unsupported", "omitted", "stale", "mismatch", "rejected", "missing"])
async def test_analysis_only_fails_closed(fault, sources, runtime, monkeypatch):
    async def analyst(prompt, *, deps):
        ref = evidence_ref(row_key(deps))
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[ref], validation_notes=[], hypothesis_validation="Descriptive.",
            final_report_markdown=f"Rows [[{ref}]].", material_limitations=["Source rows only."],
            unsupported_claims=["Unknown revenue."] if fault == "unsupported" else [],
            charts=[{"chart_type": "unknown", "evidence_refs": [ref, "ev:FABRICATED"] if fault == "fabricated" else [ref]}],
        ))
    runtime.analyst.side_effect = analyst
    if fault == "omitted":
        runtime.auto_obligations = False
    if fault == "rejected":
        runtime.critic.return_value.output = CriticReport(approved=False, presentation_approved=True, score=.2, findings=[])
    if fault == "missing":
        runtime.critic.side_effect = RuntimeError("No review")
    if fault in {"stale", "mismatch"}:
        original = missions._shared_phase5_synthesis
        async def change(*args, **kwargs):
            attempt = await original(*args, **kwargs)
            if fault == "stale":
                attempt.report.material_limitations.clear()
            else:
                attempt.review = missions.Review("0" * 64, attempt.review.decision_json)
            return attempt
        monkeypatch.setattr(missions, "_shared_phase5_synthesis", change)
    result = await run_analysis_pipeline(sources["csv"], render_presentation=False)
    assert mission_exit_code(result) == (2 if fault == "rejected" else 1)
    assert result["analytical_result"] is None and result["pptx_path"] is None
    runtime.presentation.assert_not_called()
    if fault in {"fabricated", "unsupported", "omitted"}:
        runtime.critic.assert_not_called()


async def test_presentation_veto_withholds_series_even_when_mechanically_valid(runtime, sources):
    async def analyst(prompt, *, deps):
        ref = evidence_ref(row_key(deps))
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[ref], validation_notes=[], hypothesis_validation="Descriptive.",
            final_report_markdown=f"Rows [[{ref}]].", charts=[{"chart_type": "bar", "evidence_refs": [ref]}],
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.return_value.output.presentation_approved = False
    result = await run_analysis_pipeline(sources["csv"])
    assert len(json.loads(runtime.critic.await_args.args[0])["publication_charts"]) == 1
    assert mission_exit_code(result) == 3 and not result["analytical_result"].charts
    assert "withheld" in result["analytical_result"].skipped_charts[0]
    runtime.presentation.assert_not_called()


async def test_inexact_chart_integer_keeps_exact_analytical_evidence(tmp_path, runtime):
    path = tmp_path / "Totals.csv"
    pd.DataFrame({"amount": [9007199254740992, 1]}).to_csv(path, index=False)
    strategy = runtime.single.return_value.output
    strategy.correlation_columns = strategy.id_like_columns = strategy.excluded_from_profiling = []
    strategy.business_hypothesis = "The total is positive."
    strategy.primary_questions = ["How much was recorded?"]

    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Totals", column="amount")
        ref, = row["report_refs"]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[ref], validation_notes=[], hypothesis_validation="Positive total.",
            final_report_markdown=f"Total [[{ref}]].", charts=[{"chart_type": "bar", "evidence_refs": [ref]}],
        ))

    runtime.analyst.side_effect = analyst
    result = await missions.execute_analysis_mission(path)
    assert result["presentation_status"] == "generated", result["reason"]
    released = result["analytical_result"]
    assert released.claims[0].result.value == "9007199254740993"
    assert not released.charts and "integer" in released.skipped_charts[0]
    assert not any(s.has_chart for slide in Presentation(result["pptx_path"]).slides for s in slide.shapes)


@pytest.mark.parametrize("scenario,exit_code,presentation,deliver", [
    ("render_error", 3, "failed", True),
    ("refused", 3, "failed", True),
    ("no_pptx", 0, "skipped", True),
    ("generated", 0, "generated", False),
    ("rejected", 2, "skipped", False),
    ("unreviewed", 1, "skipped", False),
    ("stale", 1, "failed", False),
])
async def test_cli_reviewed_analysis_delivery(scenario, exit_code, presentation, deliver,
                                              runtime, sources, monkeypatch, capsys):
    monkeypatch.setattr(main.logfire, "configure", Mock())
    flags = ["--no-pptx"] if scenario in {"no_pptx", "unreviewed"} else []
    monkeypatch.setattr(sys, "argv", ["main.py", *flags, sources["csv"]])
    if scenario == "render_error":
        monkeypatch.setattr(pptx_renderer, "render_pptx", Mock(side_effect=RuntimeError("Render failed")))
    elif scenario == "refused":
        runtime.critic.return_value.output.presentation_approved = False
    elif scenario == "rejected":
        runtime.critic.return_value.output.approved = False
    elif scenario == "unreviewed":
        runtime.critic.side_effect = RuntimeError("No decision")
    elif scenario == "stale":
        def change_report(spec, path):
            runtime.validate.call_args.args[0].report.material_limitations.append("Unreviewed change")
            raise RuntimeError("Rendering interrupted")

        monkeypatch.setattr(pptx_renderer, "render_pptx", change_report)

    assert await main.main() == exit_code
    output = capsys.readouterr().out
    assert f"Presentation: {presentation}" in output
    assert ("Output: " in output) == (scenario == "generated")
    if deliver:
        runtime.critic.assert_awaited_once()
        release = json.loads(output[output.index("\n{") + 1:])
        assert release["review_digest"] == runtime.validate.call_args.args[0].review.digest
        assert "Sample report." in release["narrative"]
        assert release["claims"][0]["result"]["value"] == "2"
    else:
        assert '"review_digest"' not in output and "Sample report." not in output
    if scenario in {"no_pptx", "refused", "rejected", "unreviewed"}:
        runtime.presentation.assert_not_called()
