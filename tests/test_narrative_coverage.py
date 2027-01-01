"""Synthetic regressions for supplementing independently verified narrative coverage."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import missions
from lib.report_compiler import compile_report
from lib.revision import supplement_coverage
from lib.validation import Attempt, REFERENCE, TextIssue, check_claims, describe_claim, render_claims
from schema import AnalystDraft, CriticReport, DraftCorrection, DraftObligation
from test_mission_reliability import obligations_for_prompt, run_route, runtime, sources  # noqa: F401
from test_scalar_measurements import context, measure


async def fixture(claim_count, missing_count):
    frame = pd.DataFrame({f"reading_{i}": [i, i + 1] for i in range(claim_count)})
    ctx = context(frame)
    refs = [(await measure(ctx, "sum", column=c))["report_refs"][0] for c in frame.columns]
    attempt = Attempt(evidence=ctx.deps.evidence, primary_questions=("What was measured?",))
    draft = AnalystDraft(
        selected_evidence=refs, validation_notes=[], hypothesis_validation="Descriptive.",
        final_report_markdown="Observations " + " ".join(f"[[{ref}]]" for ref in refs[:claim_count-missing_count]),
        obligations=[DraftObligation(obligation_id="Q1", status="answered", evidence_refs=refs,
                                     summary="Measured from the source.")])
    return draft, attempt, ctx.frames


async def test_twenty_nine_verified_claims_seven_missing():
    draft, attempt, frames = await fixture(29, 7)
    source = draft.model_dump_json()
    before = compile_report(draft, attempt.evidence, attempt.obligations)
    assert check_claims(before, attempt.evidence, frames, set(), obligations=attempt.obligations) == [TextIssue.COVERAGE]
    missions._validate_candidate(attempt, draft, frames, set(), False)
    report = attempt.report
    assert attempt.issues == ()
    assert report.model_dump(exclude={"final_report_markdown"}) == before.model_dump(exclude={"final_report_markdown"})
    assert report.final_report_markdown.startswith(before.final_report_markdown + "\n\n")
    suffix = report.final_report_markdown[len(before.final_report_markdown):]
    assert REFERENCE.findall(suffix) == [str(i) for i in range(23, 30)]
    assert not any(ch.isdigit() for ch in REFERENCE.sub("", suffix))
    assert render_claims(suffix, report).splitlines()[2:] == [
        "Supplementary evidence", *["- " + describe_claim(c) for c in report.claims[22:]]]
    assert supplement_coverage(report) is None
    assert supplement_coverage(before)[0] == report
    record, = attempt.revisions
    assert record["appended_claim_refs"] == list(range(23, 30)) and record["attempt"] == 1
    assert attempt.coverage_source_json == attempt.snapshot_evidence(1).original_draft_json == source
    assert draft.model_dump_json() == source
    digest = attempt.digest()
    missions._validate_candidate(attempt, draft, frames, set(), False)
    assert attempt.report == report and attempt.issues == () and attempt.revisions == [record]
    assert attempt.digest() == digest


@pytest.mark.parametrize("fault", ["unbound", "unanswered", "foreign_obligation", "stale",
                                   "wrong_display", "tampered_source", "numeric", "mixed", "complete"])
async def test_ineligible_candidates_keep_original_gates(fault):
    draft, attempt, frames = await fixture(3, 2)
    if fault == "unbound":
        draft.obligations[0].evidence_refs.pop()
    elif fault == "unanswered":
        draft.obligations[0].status = "unresolved"
    elif fault == "foreign_obligation":
        draft.obligations[0].obligation_id = "Q2"
    elif fault in {"stale", "wrong_display"}:
        ref = draft.selected_evidence[-1] + ":count" if fault == "wrong_display" else "ev:STALE"
        draft.selected_evidence[-1] = ref
        draft.obligations[0].evidence_refs[-1] = ref
    elif fault == "tampered_source":
        frames["Records"].iloc[0, 0] += 1
    elif fault == "numeric":
        draft.final_report_markdown += " Cost 19."
    elif fault == "mixed":
        draft.final_report_markdown += " [[bad]]"
    elif fault == "complete":
        draft.final_report_markdown += " " + " ".join(f"[[{r}]]" for r in draft.selected_evidence[1:])
    original = draft.model_dump_json()
    missions._validate_candidate(attempt, draft, frames, set(), False)
    assert bool(attempt.issues) == (fault != "complete")
    assert not attempt.revisions and attempt.coverage_source_json is None
    assert "Supplementary evidence" not in attempt.report.final_report_markdown
    assert draft.model_dump_json() == original


@pytest.mark.parametrize("mode", ["approved", "critic_rejects", "revalidation_fails"])
async def test_review_and_recovery_paths(mode, runtime, sources, monkeypatch):
    # The Analyst omits the cited measure from its selection and the bound row count
    # from its narrative. Each change must retain its own provenance.
    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        refs = [(await measure(ctx, "sum", table="Sales", column="amount"))["report_refs"][0],
                (await measure(ctx, "row_count", table="Sales"))["report_refs"][0]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs[1:], final_report_markdown=f"Amount [[{refs[0]}]].",
            obligations=obligations_for_prompt(prompt, refs),
            validation_notes=[], hypothesis_validation="Descriptive."))
    runtime.analyst.side_effect = analyst
    if mode == "critic_rejects":
        runtime.critic.return_value.output = CriticReport(approved=False, score=0.1, findings=[])
    elif mode == "revalidation_fails":
        original_check = missions.check_claims
        def check(report, *args, **kwargs):
            if "Supplementary evidence" in report.final_report_markdown:
                return ["Injected revalidation failure."]
            return original_check(report, *args, **kwargs)
        monkeypatch.setattr(missions, "check_claims", check)

        def correct(prompt, **kwargs):
            request = json.loads(prompt)
            (target, task), = request["targets"].items()
            response = DraftCorrection.model_validate({
                "base_digest": request["base_digest"], "reason": "Cite the existing row count.",
                "edits": [{"target": target, "text": f"Rows [[{task['refs'][0]}]]."}],
            })
            return SimpleNamespace(output=response)
        runtime.correction.side_effect = correct
    result = await run_route("csv", sources)
    attempt = runtime.validate.call_args.args[0]
    if mode == "revalidation_fails":
        assert runtime.correction.await_count == 1
        request = json.loads(runtime.correction.call_args.args[0])
        assert list(request["targets"]) == [f"add/{attempt.selected_evidence[0]}"]
        assert attempt.coverage_source_json is None
        assert all(r["stage"] != "narrative_coverage" for r in attempt.revisions)
        assert runtime.critic.await_count == 1 and result["pptx_path"]
        return
    runtime.correction.assert_not_called()
    assert bool(result["pptx_path"]) == (mode == "approved")
    assert runtime.critic.await_count == runtime.analyst.await_count == (1 if mode == "approved" else 4)
    payload = json.loads(runtime.critic.call_args.args[0])
    assert attempt.review_payload()["report"] == attempt.report.model_dump(mode="json")
    assert payload["report"] == {k: v for k, v in attempt.report.model_dump(mode="json").items() if k != "claims"}
    assert len(payload["cited_claims"]) == len(attempt.report.claims)
    assert payload["revisions"][-1]["stage"] == "narrative_coverage"
    assert attempt.original_draft.selected_evidence != json.loads(attempt.coverage_source_json)["selected_evidence"]
    assert attempt.original_draft.final_report_markdown == json.loads(attempt.coverage_source_json)["final_report_markdown"]
