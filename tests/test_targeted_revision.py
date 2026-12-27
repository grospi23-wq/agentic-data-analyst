"""Targeted correction, verification and review using synthetic data and mocked transport."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pandas as pd
import pytest
from pydantic import ValidationError
from pydantic_ai.providers.openai import OpenAIProvider
from pptx import Presentation

import agents
import missions
import lib.validation as validation
from lib.report_compiler import compile_report, evidence_ref
from lib.revision import apply_correction, correction_request, revision_diff
from schema import DraftCorrection
from test_mission_reliability import draft_for, run_route, runtime, sources
from test_scalar_measurements import context, measure
from test_validation_integrity import row_key


def literal_draft(prompt, *, deps):
    draft = draft_for(evidence_ref(row_key(deps)), "1. Population")
    draft.final_report_markdown += "\nLeave this sentence unchanged."
    draft.validation_notes = ["Internal note excluded from correction."]
    return SimpleNamespace(output=draft)


def answer(request):
    return {
        "base_digest": request["base_digest"], "reason": "Use verified references only.",
        "edits": [{"target": target, "text": task["line"].replace("1. ", "- ") if "line" in task
                   else f"Measured total [[{task['refs'][0]}]]."} for target, task in request["targets"].items()],
    }


async def group_ratio(deps, *, required=True, scale="percent"):
    return await measure(SimpleNamespace(deps=deps), "ratio_of_sums", table="Sales",
                         numerator_column="cost", denominator_column="amount", ratio_scale=scale,
                         missing_policy="complete_pairs", required=required,
                         grouping={"columns": ["team"], "missing": "exclude"})


@pytest.fixture
def zero_group(sources):
    pd.DataFrame({"team": ["East", "West", "East"], "cost": [3, 0, 1],
                  "amount": [6, 0, 5]}).to_csv(sources["csv"], index=False)
    return sources


async def test_revalidated_limitation_survives_correction_review_and_publication(runtime, zero_group, monkeypatch):
    calculate = Mock(wraps=validation.calculate)
    monkeypatch.setattr(validation, "calculate", calculate)

    async def analyst(prompt, *, deps):
        await group_ratio(deps)
        return literal_draft(prompt, deps=deps)

    def correct(prompt, **kwargs):
        return SimpleNamespace(output=DraftCorrection.model_validate(answer(json.loads(prompt))))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    result = await run_route("csv", zero_group)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.correction.await_count == runtime.critic.await_count == 1
    assert [c.args[0].method for c in calculate.call_args_list].count("ratio_of_sums") == 2
    payload = json.loads(runtime.critic.await_args.args[0])
    strategy = runtime.single.return_value.output
    assert payload["primary_questions"] == strategy.primary_questions
    assert payload["business_hypothesis"] == strategy.business_hypothesis
    attempt = runtime.validate.call_args.args[0]
    note, = attempt.evidence.ratio_limitations()
    assert payload["report"]["numeric_limitations"].count(note) == result["narrative"].count(note) == 1
    text = " ".join(shape.text for slide in Presentation(result["pptx_path"]).slides
                    for shape in slide.shapes if shape.has_text_frame)
    assert text.count("full group ranking is unavailable") == 1
    for field, changed in (("primary_questions", ("Changed?",)), ("business_hypothesis", "Changed."),
                           ("cross_sheet_hypothesis", "Changed.")):
        original = getattr(attempt, field)
        setattr(attempt, field, changed)
        assert attempt.paired_decision() is None and attempt.publication_blocker()
        setattr(attempt, field, original)
    assert attempt.publication_blocker() is None
    attempt.report.numeric_limitations.remove(note)
    assert attempt.structural_blocker() and attempt.paired_decision() is None


@pytest.mark.parametrize("retry", ["repeat", "omit", "optional", "other_scale", "unsupported", "rejected"])
async def test_disclosure_never_waives_a_question_or_subsequent_measurement(retry, runtime, zero_group):
    async def analyst(prompt, *, deps):
        first = runtime.analyst.await_count == 1
        if first or retry != "omit":
            await group_ratio(deps, required=first or retry != "optional",
                              scale="ratio" if not first and retry == "other_scale" else "percent")
        draft = draft_for(evidence_ref(row_key(deps)))
        if retry == "unsupported":
            draft.unsupported_claims = ["The primary question remains unresolved."]
        return SimpleNamespace(output=draft)

    def critic(prompt):
        approved = runtime.critic.await_count > 1 and retry != "rejected"
        decision = runtime.critic.return_value.output.model_copy(update={"approved": approved})
        return SimpleNamespace(output=decision)

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", zero_group)
    runtime.correction.assert_not_called()
    # Deterministic replay recomputes Attempt 1's mandatory zero-denominator ratio and preserves its
    # mandatory disclosure on Attempt 2; unresolved questions (unsupported) and Critic rejections still block.
    replayed_disclosed = retry in {"repeat", "omit", "optional", "other_scale"}
    assert bool(result["pptx_path"]) == replayed_disclosed, result["reason"]
    assert runtime.critic.await_count == {"unsupported": 0, "rejected": 4}.get(retry, 2)
    if replayed_disclosed:
        assert "full group ranking is unavailable" in result["narrative"]
        assert result["measurement_replay"][0]["undefined"] == 1
        # Without the replayed mandatory percent ratio in the ledger, check_claims still rejects omission/downgrade/swap.
        if retry != "repeat":
            ctx_direct = context(pd.read_csv(zero_group["csv"]), "Sales")
            if retry == "optional":
                await group_ratio(ctx_direct.deps, required=False, scale="percent")
            elif retry == "other_scale":
                await group_ratio(ctx_direct.deps, required=True, scale="ratio")
            ok = await measure(ctx_direct, "row_count", table="Sales")
            attempt_final = runtime.validate.call_args.args[0]
            percent_metric = next(
                r.metric() for r in attempt_final.evidence.records.values()
                if r.source == "measurement" and r.spec and r.spec.method == "ratio_of_sums" and r.spec.ratio_scale == "percent"
            )
            direct_issues = validation.check_claims(
                compile_report(draft_for(ok["report_refs"][0]), ctx_direct.deps.evidence),
                ctx_direct.deps.evidence, ctx_direct.frames, {percent_metric},
            )
            assert any(
                issue.startswith("Missing required measurement") and "ratio of sums" in issue and "percent" in issue
                for issue in direct_issues
            )


@pytest.mark.parametrize("outcome", ["success", "invalid_output", "tool", "rate_limit", "server", "timeout"])
async def test_real_correction_agent_makes_one_http_request_per_attempt(outcome, sources, runtime, monkeypatch):
    calls = []

    async def transport(request):
        body = json.loads(request.content)
        calls.append(body)
        if outcome == "timeout":
            raise httpx.ReadTimeout("Simulated failure", request=request)
        if outcome in {"rate_limit", "server"}:
            return httpx.Response(429 if outcome == "rate_limit" else 503, json={"error": "offline"})
        tool, = body["tools"]
        name = "measure_table" if outcome == "tool" else tool["function"]["name"]
        prompt = json.loads(body["messages"][-1]["content"])
        data = answer(prompt) if outcome == "success" else {}
        call = {"id": "synthetic", "type": "function", "function": {"name": name, "arguments": json.dumps(data)}}
        return httpx.Response(200, json={
            "id": "offline", "created": 1, "model": "offline", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "tool_calls": [call]},
                         "finish_reason": "tool_calls"}],
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        provider = OpenAIProvider(base_url="https://offline.invalid/v1", api_key="dummy", http_client=client)
        monkeypatch.setattr(agents, "openrouter_provider", provider)
        model = agents._configured_model("offline", single_request=True)
        assert model is not None and model.client.max_retries == 0
        monkeypatch.setattr(missions, "correction_agent", agents.correction_agent)
        runtime.analyst.side_effect = literal_draft
        with agents.correction_agent.override(model=model):
            result = await run_route("csv", sources)

    assert len(calls) == runtime.analyst.await_count == (1 if outcome == "success" else 4)
    for body in calls:
        tool, = body["tools"]
        assert set(tool["function"]["parameters"]["properties"]) == {"base_digest", "edits", "reason"}
        assert "Leave this sentence" not in str(body) and "Internal note" not in str(body)
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
    if outcome == "success":
        assert result["presentation_status"] == "generated", result["reason"]
        runtime.critic.assert_awaited_once()
    else:
        runtime.critic.assert_not_called()
        assert result["critic_score"] is None and result["pptx_path"] is None
        assert "Targeted correction failed" in result["reason"]


async def test_correction_recompiles_recomputes_and_records_only_authorized_changes(runtime, sources, monkeypatch):
    compile_spy = Mock(wraps=missions.compile_report)
    calculate_spy = Mock(wraps=validation.calculate)
    monkeypatch.setattr(missions, "compile_report", compile_spy)
    monkeypatch.setattr(validation, "calculate", calculate_spy)

    async def analyst(prompt, *, deps):
        draft = literal_draft(prompt, deps=deps).output
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        draft.selected_evidence.extend(row["report_refs"])
        draft.material_limitations = ["Keep this limitation.", "1. Population scope applies."]
        draft.hypothesis_validation = "1. Descriptive only."
        return SimpleNamespace(output=draft)

    def correct(prompt, *, usage_limits):
        assert usage_limits.request_limit == 1 and usage_limits.tool_calls_limit == 0
        request = json.loads(prompt)
        assert "Keep this limitation" not in prompt and "spec" not in prompt
        return SimpleNamespace(output=DraftCorrection.model_validate(answer(request)))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == runtime.correction.await_count == runtime.critic.await_count == 1
    assert compile_spy.call_count == runtime.validate.call_count == 2
    assert calculate_spy.call_count == 4
    before, after = [c.args[0] for c in compile_spy.call_args_list]
    assert before.selected_evidence == after.selected_evidence
    assert before.final_report_markdown.startswith("1. ") and after.final_report_markdown.startswith("- ")
    assert "Leave this sentence unchanged." in after.final_report_markdown
    assert after.material_limitations == ["Keep this limitation.", "- Population scope applies."]
    assert after.hypothesis_validation == "- Descriptive only."
    change, = result["revision_history"]
    assert change["status"] == "validated" and change["before"] != change["after"]
    assert change["added_citations"] == after.selected_evidence[1:]
    assert change["removed_findings"] == [before.final_report_markdown.splitlines()[0]]
    assert len(change["added_findings"]) == 2 and "removed_evidence" not in change
    payload = json.loads(runtime.critic.await_args.args[0])
    assert payload["check_failures"] == [] and payload["revisions"] == json.loads(json.dumps([change]))
    attempt = runtime.validate.call_args.args[0]
    assert attempt.paired_decision() is not None
    attempt.revisions.clear()
    assert attempt.paired_decision() is None


@pytest.mark.parametrize("bad", ["stale", "duplicate", "unrequested", "none", "remove_ref", "new_ref",
                                 "multiline", "extra_field", "empty_reason"])
async def test_only_authorized_correction_is_accepted(bad):
    ctx = context(pd.DataFrame({"amount": [4, 5]}))
    row = await measure(ctx, "sum", column="amount")
    draft = draft_for(row["report_refs"][0], "1. Sales")
    baseline = draft.model_dump_json()
    request = correction_request(draft, compile_report(draft, ctx.deps.evidence))
    data = answer(request)
    edit = data["edits"][0]
    if bad == "stale":
        data["base_digest"] = "another-draft"
    elif bad == "duplicate":
        data["edits"].append(edit)
    elif bad == "none":
        data["edits"].clear()
    elif bad == "unrequested":
        edit["target"] = "hypothesis/0"
    elif bad == "remove_ref":
        edit["text"] = "Remove evidence."
    elif bad == "new_ref":
        edit["text"] += " [[ev:invented]]"
    elif bad == "multiline":
        edit["text"] += "\nUnexpected line."
    elif bad == "extra_field":
        data["selected_evidence"] = []
    else:
        data["reason"] = " "
    with pytest.raises((ValueError, ValidationError)):
        apply_correction(draft, request, DraftCorrection.model_validate(data))
    assert draft.model_dump_json() == baseline


@pytest.mark.parametrize(
    "failure",
    ["unfixed", "unsupported", "missing_profile", "invalid", "undefined", "absent_column", "failed"],
)
async def test_no_review_or_repair_loop_for_unpublishable_candidates(failure, sources, runtime, monkeypatch):
    if failure == "failed":
        real_calculate = agents.calculate
        monkeypatch.setattr(
            agents, "calculate",
            lambda spec, frm, audit=None: (_ for _ in ()).throw(ValueError("Transient compute failure."))
            if spec.method == "sum" and spec.column == "amount" else real_calculate(spec, frm, audit),
        )

    async def analyst(prompt, *, deps):
        draft = literal_draft(prompt, deps=deps).output
        ctx = SimpleNamespace(deps=deps)
        if failure == "unsupported":
            draft.unsupported_claims = ["Open required question."]
        elif failure == "invalid":
            await measure(ctx, "event_rate", table="Sales")
        elif failure == "undefined":
            await measure(ctx, "mean", table="Sales", column="amount",
                          filters=[{"column": "amount", "op": "is_missing"}])
        elif failure == "absent_column":
            await measure(ctx, "sum", table="Sales", column="absent")
        elif failure == "failed":
            await measure(ctx, "sum", table="Sales", column="amount")
        return SimpleNamespace(output=draft)

    if failure == "missing_profile":
        plans = runtime.multi.return_value.output.per_sheet_plans
        plans.append(plans[0].model_copy(update={"sheet_name": "Absent"}))

    def ineffective(prompt, **kwargs):
        data = answer(json.loads(prompt))
        data["edits"][0]["text"] += " 99"
        return SimpleNamespace(output=DraftCorrection.model_validate(data))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = ineffective
    result = await run_route("multi", sources)
    expected_attempts = {"missing_profile": 0, "invalid": 1, "undefined": 1, "absent_column": 1}.get(failure, 4)
    assert runtime.analyst.await_count == expected_attempts
    assert runtime.correction.await_count == (4 if failure == "unfixed" else 0)
    assert runtime.validate.call_count == (8 if failure == "unfixed" else expected_attempts)
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed" and result["critic_decision"] == "unavailable"
    assert result["critic_score"] is None and result["pptx_path"] is None
    assert "No Critic decision" not in result["reason"]
    if failure == "unfixed":
        assert result["revision_history"][-1]["status"] == "invalid"


async def test_diff_preserves_multiplicity_and_distinguishes_rewording_from_moves():
    frames = pd.DataFrame({"amount": [1, 2]})
    first, second = context(frames), context(frames.copy())
    drafts = []
    for ctx in (first, second):
        item = await measure(ctx, "sum", column="amount")
        ref, = item["report_refs"]
        draft = draft_for(ref, "Higher", chart="bar")
        draft.final_report_markdown += "\nOther finding.\nOther finding."
        drafts.append(draft)
    before, after = drafts
    after.final_report_markdown = "\n".join(reversed(after.final_report_markdown.splitlines()))
    ledgers = first.deps.evidence, second.deps.evidence
    assert set(revision_diff(before, after, *ledgers)) == {"before", "after"}
    after.final_report_markdown = after.final_report_markdown.replace("Higher", "Lower").replace("Other finding.\n", "", 1)
    after.charts.clear()
    diff = revision_diff(before, after, *ledgers)
    assert len(diff["removed_findings"]) == 2 and diff["added_findings"][0].startswith("Lower")
    assert "removed_charts" in diff and "removed_evidence" not in diff
    assert "removed_citations" not in diff


async def test_fresh_source_check_after_correction_blocks_review(sources, runtime):
    runtime.analyst.side_effect = literal_draft

    def correct(prompt, **kwargs):
        # Simulate a source mutation after the first successful recomputation.
        frame = runtime.validate.call_args.args[2]["Sales"]
        frame.loc[frame.index[0], "amount"] += 1
        return SimpleNamespace(output=DraftCorrection.model_validate(answer(json.loads(prompt))))

    runtime.correction.side_effect = correct
    result = await run_route("csv", sources)
    runtime.correction.assert_awaited_once()
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed"
    assert "reconciled source population" in result["reason"]
    assert result["revision_history"][0]["status"] == "invalid"


async def test_display_units_and_chart_bindings_are_tracked_across_attempts():
    frame = pd.DataFrame({"v": [1, None]})
    first, second = context(frame), context(frame.copy())
    count, _ = json.loads(await agents.measure_table(first, "Records", "v"))["report_refs"]
    _, percent = json.loads(await agents.measure_table(second, "Records", "v"))["report_refs"]
    before = draft_for(count, "Missing", chart="bar")
    after = draft_for(percent, "Missing", chart="bar")
    diff = revision_diff(before, after, first.deps.evidence, second.deps.evidence)
    assert diff["removed_evidence"] == [count] and diff["added_evidence"] == [percent]
    assert diff["removed_citations"] == [count] and diff["added_citations"] == [percent]
    assert "removed_charts" in diff and "added_charts" in diff
