"""Offline checks for model selection, deterministic compilation and independent review."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

import agents
import lib.report_compiler as compiler
import missions
from lib.evidence_charts import publication_chart
from lib.report_compiler import CompilationError, compile_report, draft_catalog, evidence_ref
from lib.validation import Evidence, check_claims, render_claims
from schema import AnalystDraft, DraftChart
from test_mission_reliability import draft_for, run_route, runtime, sources
from test_scalar_measurements import context, measure


async def test_legacy_views_follow_the_evidence_across_reordering_and_removal():
    ctx = context(pd.DataFrame({"amount": [1, None, 2]}))
    ledger = ctx.deps.evidence
    row = json.loads(await agents.measure_table(ctx, "Records", "amount"))
    count, percent = row["report_refs"]
    assert count.endswith(":count") and percent.endswith(":percent")
    assert any(item["report_refs"] == [count, percent] for item in draft_catalog(ledger)["measurements"])
    other = (await measure(ctx, "sum", column="amount"))["report_refs"][0]
    draft = draft_for(percent, "Missing", chart="bar")
    draft.hypothesis_validation = f"Coverage [[{percent}]]"
    draft.material_limitations = [f"Count [[{count}]]"]
    for refs in ([count, other, percent], [percent, count, other], [percent, count]):
        draft.selected_evidence = refs
        draft.final_report_markdown = f"Missing [[{percent}]] or [[{count}]]. Again [[{percent}]]."
        if other in refs:
            draft.final_report_markdown += f" Sum [[{other}]]."
        result = compile_report(draft, ledger)
        assert not check_claims(result, ledger, ctx.frames, set())
        assert render_claims(result.final_report_markdown, result).count("33.33% (1/3)") == 2
        assert "33.33% (1/3)" in render_claims(result.hypothesis_validation, result)
        assert "(count): 1 (1/3)" in render_claims(result.material_limitations[0], result)
        assert publication_chart(result.charts[0], result.claims).data_points[0].value == 33.33
        assert result.charts[0].claim_refs == [refs.index(percent) + 1]
        assert compile_report(draft, ledger) == result


async def test_empty_population_allows_only_the_count_view():
    ctx = context(pd.DataFrame({"v": []}))
    row = json.loads(await agents.measure_table(ctx, "Records"))
    ref, = row["report_refs"]
    assert ref.endswith(":count")
    assert not check_claims(compile_report(draft_for(ref), ctx.deps.evidence), ctx.deps.evidence, ctx.frames, set())
    with pytest.raises(CompilationError):
        compile_report(draft_for(ref.replace(":count", ":percent")), ctx.deps.evidence)


@pytest.mark.parametrize("bad", ["bare", "raw", "case", "suffix", "repeat", "stale", "other_attempt",
                                 "fingerprint", "collision", "typed_percent", "typed_count", "whitespace"])
async def test_reference_resolution_is_exact_and_attempt_local(bad, monkeypatch):
    ctx = context(pd.DataFrame({"v": [1]}))
    ledger = ctx.deps.evidence
    row = json.loads(await agents.measure_table(ctx, "Records"))
    key = row["evidence_id"]
    typed = await measure(ctx, "row_count")
    ref = row["report_refs"][0]
    assert typed["report_refs"] == [evidence_ref(typed["evidence_id"])]
    if bad == "bare":
        ref = evidence_ref(key)
    elif bad == "raw":
        ref = key
    elif bad == "case":
        ref = ref.upper()
    elif bad == "suffix":
        ref += ":percent"
    elif bad == "stale":
        old = context(ctx.frames["Records"])
        ref = json.loads(await agents.measure_table(old, "Records"))["report_refs"][0]
    elif bad == "other_attempt":
        assert isinstance(ledger.records, dict)
        ledger.records[key] = replace(ledger.records[key], attempt_id="previous")
    elif bad == "fingerprint":
        ledger.source_fingerprints["Records"] = "changed"
    elif bad == "collision":
        monkeypatch.setattr(compiler, "evidence_ref", lambda _: evidence_ref(key))
    elif bad in {"typed_percent", "typed_count"}:
        ref = typed["report_refs"][0] + ":" + bad.split("_")[1]
    elif bad == "whitespace":
        ref = typed["report_refs"][0] + " "
    draft = draft_for(ref)
    if bad == "repeat":
        draft.selected_evidence.append(ref)
    with pytest.raises(CompilationError):
        compile_report(draft, ledger)


async def test_non_publishable_tools_issue_no_citable_references():
    ctx = context(pd.DataFrame({"v": [1]}))
    failed = await measure(ctx, "sum", column="absent", required=False)
    invalid = await measure(ctx, "event_rate", required=False)
    assert failed["status"] == "failed" and invalid["status"] == "invalid"
    ledger = ctx.deps.evidence
    for response in (failed, invalid):
        assert response["report_refs"] == []
        with pytest.raises(CompilationError):
            compile_report(draft_for(evidence_ref(response["evidence_id"])), ledger)
    key = ledger.add(Evidence("python", "computed", scalar=1))
    assert any(item["source"] == "python" and item["report_refs"] == [] for item in draft_catalog(ledger)["other"])
    with pytest.raises(CompilationError):
        compile_report(draft_for(evidence_ref(key)), ledger)


@pytest.mark.parametrize("field", ["narrative", "hypothesis", "limitation", "chart", "mixed", "nested", "open"])
async def test_unselected_or_malformed_references_never_bind_to_positions(field):
    ctx = context(pd.DataFrame({"v": [1]}))
    ref, = (await measure(ctx, "sum", column="v"))["report_refs"]
    other, = (await measure(ctx, "row_count"))["report_refs"]
    draft = draft_for(ref)
    if field == "hypothesis":
        draft.hypothesis_validation = f"[[{other}]]"
    elif field == "limitation":
        draft.material_limitations = [f"[[{other}]]"]
    elif field == "chart":
        draft.charts = [DraftChart(chart_type="bar", evidence_refs=[other])]
        report = compile_report(draft, ctx.deps.evidence)
        assert not report.charts and len(report.claims) == 1
        assert report.skipped_charts == ["Chart 1: Evidence outside the analytical selection."]
        return
    else:
        draft.final_report_markdown += {"narrative": f"[[{other}]]", "mixed": "[[1]]",
                                        "nested": f"[[[{ref}]]]", "open": "[[broken"}[field]
    with pytest.raises(CompilationError):
        compile_report(draft, ctx.deps.evidence)


@pytest.mark.parametrize("field", ["claims", "join_limitations", "population_limitations", "numeric_limitations",
                                   "data_points", "claim_refs", "title", "x_label", "y_label"])
def test_agent_cannot_supply_application_owned_fields(field):
    data = draft_for("any", chart="bar").model_dump()
    target = data if field == "claims" or field.endswith("_limitations") else data["charts"][0]
    target[field] = []
    with pytest.raises(ValidationError, match="extra_forbidden"):
        AnalystDraft.model_validate(data)


async def test_retail_ratio_is_compiled_but_undefined_status_requires_a_limitation():
    ctx = context(pd.DataFrame({
        "channel": ["Direct", "Reseller", "Direct", "Reseller"],
        "status": ["Filled", "Filled", "Cancelled", "Filled"],
        "profit": pd.array([2, 3, 0, None], dtype="Int64"), "sales": [10, 10, 0, 50],
    }))
    ledger = ctx.deps.evidence

    async def margin(group):
        return await measure(ctx, "ratio_of_sums", numerator_column="profit", denominator_column="sales",
                             missing_policy="complete_pairs", ratio_scale="percent",
                             grouping={"columns": [group], "missing": "exclude"})

    channel = await margin("channel")
    draft = draft_for(channel["report_refs"][0], chart="bar")
    expected = channel["claim"]["result"]
    # Changing a tool response cannot affect compilation.
    channel["claim"]["result"] = None
    report = compile_report(draft, ledger)
    assert report.claims[0].model_dump(mode="json")["result"] == expected
    assert not check_claims(report, ledger, ctx.frames, set())
    assert [p.value for p in publication_chart(report.charts[0], report.claims).data_points] == [30, 20]
    status = await margin("status")
    assert status["status"] == "undefined" and status["report_refs"] == []
    with pytest.raises(CompilationError):
        compile_report(draft_for(evidence_ref(status["evidence_id"])), ledger)
    assert check_claims(report, ledger, ctx.frames, set())  # Earlier report lacks the disclosure.
    updated = compile_report(draft, ledger)
    assert not check_claims(updated, ledger, ctx.frames, set())
    assert updated.claims == report.claims and updated.charts == report.charts
    note, = updated.numeric_limitations
    assert 'status = text "Cancelled"' in note and "ranking is unavailable" in note
    draft.charts[0].evidence_refs = [evidence_ref(status["evidence_id"])]
    with pytest.raises(CompilationError):
        compile_report(draft, ledger)


async def test_model_schema_and_coverage_are_independent():
    ctx = context(pd.DataFrame({"v": [1, 3]}))
    first, = (await measure(ctx, "sum", column="v"))["report_refs"]
    second, = (await measure(ctx, "mean", column="v"))["report_refs"]
    draft = draft_for(first)
    draft.selected_evidence.append(second)

    def respond(messages, info):
        tool, = info.output_tools
        assert "selected_evidence" in tool.parameters_json_schema["properties"]
        assert "claims" not in tool.parameters_json_schema["properties"]
        return ModelResponse(parts=[ToolCallPart(tool.name, draft.model_dump())])

    with agents.analyst_agent.override(model=FunctionModel(respond)):
        result = await agents.analyst_agent.run("Offline draft.", deps=ctx.deps)
    assert result.output == draft
    report = compile_report(result.output, ctx.deps.evidence)
    assert "Narrative references must cover exactly the reported claims." in check_claims(
        report, ctx.deps.evidence, ctx.frames, set())


async def test_valid_draft_is_compiled_once_and_bound_to_critic(sources, runtime, monkeypatch):
    calls = []
    original = missions.compile_report

    def compile_once(draft, ledger, *args, **kwargs):
        calls.append(draft.model_dump())
        return original(draft, ledger, *args, **kwargs)

    monkeypatch.setattr(missions, "compile_report", compile_once)

    async def analyst(prompt, *, deps):
        catalog = json.loads(prompt.split("Current evidence:\n")[1])
        assert catalog["profiler"]["Sales"]["row_count"]["report_ref"].startswith("ev:")
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        return SimpleNamespace(output=draft_for(row["report_refs"][0], "Measured total"))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated" and "Measured total" in result["narrative"]
    runtime.correction.assert_not_called()
    assert runtime.analyst.await_count == runtime.critic.await_count == len(calls) == 1
    payload = json.loads(runtime.critic.await_args.args[0])
    assert payload["selected_evidence"] == calls[0]["selected_evidence"]
    assert payload["cited_claims"][0]["value"] == "7"
    assert runtime.validate.call_args.args[0].review_payload()["report"]["claims"][0]["result"]["value"] == "7"
    assert payload["report"]["final_report_markdown"] == "Measured total [[1]]"
