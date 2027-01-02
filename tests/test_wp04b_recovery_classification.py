"""Offline regressions for mission-level immutable blockers, compilation isolation, and retry context."""

import json
from types import SimpleNamespace

import pandas as pd

import missions
from execution_backend import LocalExecBackend
from generated_modules.data_profiler import get_full_profile
from lib.frame_integrity import frame_digest
from lib.population import Population
from lib.report_compiler import evidence_ref
from lib.validation import Attempt, TextIssue, retry_review_context
from schema import AnalystDraft
from test_mission_reliability import draft_for, run_route, runtime, sources  # noqa: F401
from test_scalar_measurements import context, measure
from test_validation_integrity import row_key


async def test_missing_profile_terminates_before_attempt_one(sources, runtime):
    plans = runtime.multi.return_value.output.per_sheet_plans
    plans.append(plans[0].model_copy(update={"sheet_name": "Absent"}))
    result = await run_route("multi", sources)
    assert runtime.analyst.await_count == 0
    runtime.correction.assert_not_called()
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    assert result["reason"] == "A requested table profile is unavailable."


async def test_mutated_source_frame_terminates_without_retrying(sources, runtime, monkeypatch):
    real_validate = missions._validate_candidate

    def mutate_frame(attempt, draft, frames, *args, **kwargs):
        frames["Sales"].loc[frames["Sales"].index[0], "amount"] += 1
        return real_validate(attempt, draft, frames, *args, **kwargs)

    monkeypatch.setattr(missions, "_validate_candidate", mutate_frame)
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 1
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed"
    assert "reconciled source population" in result["reason"]


async def test_terminal_source_blocker_is_surfaced_first_despite_other_validation_failures(
    sources, runtime, monkeypatch,
):
    real_validate = missions._validate_candidate

    def mutate_frame(attempt, draft, frames, *args, **kwargs):
        frames["Sales"].loc[frames["Sales"].index[0], "amount"] += 1
        return real_validate(attempt, draft, frames, *args, **kwargs)

    async def broken_draft(prompt, *, deps):
        valid_ref = evidence_ref(row_key(deps))
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[valid_ref],
            unsupported_claims=["Open follow-up item."],
            material_limitations=[],
            validation_notes=["Checked."],
            hypothesis_validation=f"Scoped [[{valid_ref}]].",
            final_report_markdown="Broken [[ev:TYPO]].",
            charts=[],
        ))

    monkeypatch.setattr(missions, "_validate_candidate", mutate_frame)
    runtime.analyst.side_effect = broken_draft
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 1
    runtime.critic.assert_not_called()
    attempt = runtime.validate.call_args.args[0]
    assert attempt.issues[0] == result["reason"]
    assert "reconciled source population" in attempt.issues[0]
    assert any("does not identify selected current evidence" in issue for issue in attempt.issues[1:])
    assert any("unsupported_claims" in issue for issue in attempt.issues[1:])


async def test_mid_attempt_source_mutation_during_correction_terminates_after_attempt_one(sources, runtime):
    from schema import DraftCorrection
    from test_targeted_revision import answer, literal_draft

    runtime.analyst.side_effect = literal_draft

    def mutate_during_correction(prompt, **kwargs):
        frame = runtime.validate.call_args.args[2]["Sales"]
        frame.loc[frame.index[0], "amount"] += 1
        return SimpleNamespace(output=DraftCorrection.model_validate(answer(json.loads(prompt))))

    runtime.correction.side_effect = mutate_during_correction
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 1
    assert runtime.correction.await_count == 1
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed"
    assert "reconciled source population" in result["reason"]


async def test_unresolved_unsupported_claims_can_recover_on_retry(sources, runtime):
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        draft = draft_for(row["report_refs"][0], "Total amount")
        if len(prompts) == 1:
            draft.unsupported_claims = ["Pending cost verification."]
        return SimpleNamespace(output=draft)

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 2
    assert result["presentation_status"] == "generated", result["reason"]
    diag = json.loads(prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    assert any("unsupported_claims" in f for f in diag["check_failures"])


async def test_compilation_error_isolated_from_spurious_secondary_diagnostics(sources, runtime):
    pd.DataFrame({"team": ["East", "West"], "cost": [3, 1], "amount": [6, 0]}).to_csv(sources["csv"], index=False)
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        await measure(SimpleNamespace(deps=deps), "ratio_of_sums", table="Sales",
                      numerator_column="cost", denominator_column="amount",
                      missing_policy="complete_pairs", ratio_scale="percent",
                      grouping={"columns": ["team"], "missing": "exclude"})
        valid_ref = evidence_ref(row_key(deps))
        if len(prompts) == 1:
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[valid_ref],
                unsupported_claims=[],
                material_limitations=[],
                validation_notes=["Checked."],
                hypothesis_validation=f"Scoped [[{valid_ref}]].",
                final_report_markdown=f"Count [[{valid_ref}]] and typo [[ev:DOESNOTEXIST]].",
                charts=[],
            ))
        rctx = json.loads(prompt.split("Previous attempt:\n")[1].split("\nCurrent evidence:\n")[0])
        old_ref = rctx["selected_evidence"][0]
        mapped_ref = rctx["historical_profiler_report_ref_to_current_ref"][old_ref]
        assert mapped_ref == valid_ref
        return SimpleNamespace(output=draft_for(mapped_ref, "Recovered count"))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 2
    assert result["presentation_status"] == "generated", result["reason"]

    diag = json.loads(prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    failures = diag["check_failures"]
    assert failures == ["A reference in final_report_markdown does not identify selected current evidence."]
    assert not any("no verified claims" in f for f in failures)
    assert not any(f == TextIssue.LITERALS for f in failures)
    assert not any(f == TextIssue.COVERAGE for f in failures)
    assert not any("numeric limitations" in f for f in failures)


async def test_compilation_error_still_surfaces_unsupported_claims():
    frame = pd.DataFrame({"amount": [2, 5]})
    ctx = context(frame, "Sales")
    ctx.deps.evidence.add_profiles({"Sales": get_full_profile(frame)}, {"Sales": frame})
    valid_ref = evidence_ref(row_key(ctx.deps))
    bad_draft = AnalystDraft(
        selected_evidence=[valid_ref],
        unsupported_claims=["Unresolved question."],
        material_limitations=[],
        validation_notes=["Checked."],
        hypothesis_validation=f"Scoped [[{valid_ref}]].",
        final_report_markdown="Broken [[ev:MISSING]].",
        charts=[],
    )
    attempt = Attempt(evidence=ctx.deps.evidence)
    missions._validate_candidate(attempt, bad_draft, ctx.frames, missing_profile=False)
    assert attempt.issues is not None
    assert any("does not identify selected current evidence" in i for i in attempt.issues)
    assert any("unsupported_claims" in i for i in attempt.issues)
    assert not any("no verified claims" in i for i in attempt.issues)
    assert not any(isinstance(i, TextIssue) for i in attempt.issues)


async def test_retry_review_context_exposes_current_profiler_report_refs_and_historical_measurement_refs():
    frame = pd.DataFrame({"amount": [2, 5]})
    profile = {"Sales": get_full_profile(frame)}
    att1 = Attempt()
    att2 = Attempt()
    for att in (att1, att2):
        att.evidence.source_fingerprints["Sales"] = frame_digest(frame)
        att.evidence.populations["Sales"] = Population.loaded("csv", len(frame))
        att.evidence.add_profiles(profile, {"Sales": frame})
    deps1 = missions._execution_context({"Sales": frame.copy()}, LocalExecBackend())
    deps1.evidence = att1.evidence
    deps1.bind_measurements({"Sales": frame}, att1.evidence)
    m_resp = await measure(SimpleNamespace(deps=deps1), "sum", table="Sales", column="amount")

    ctx = retry_review_context(att1, att2)
    old_row_key = next(
        k for k, r in att1.evidence.records.items()
        if r.source == "profiler" and r.spec and r.spec.method == "row_count"
    )
    new_row_key = ctx["historical_profiler_evidence_to_current_id"][old_row_key]
    ref_map = ctx["historical_profiler_report_ref_to_current_ref"]
    assert ref_map[evidence_ref(old_row_key)] == evidence_ref(new_row_key)
    old_mc_key = next(
        k for k, r in att1.evidence.records.items()
        if r.source == "profiler" and r.spec and r.spec.method == "missing_count"
    )
    old_mp_key = next(
        k for k, r in att1.evidence.records.items()
        if r.source == "profiler" and r.spec and r.spec.method == "missing_percent"
    )
    new_mc_key = ctx["historical_profiler_evidence_to_current_id"][old_mc_key]
    new_mp_key = ctx["historical_profiler_evidence_to_current_id"][old_mp_key]
    assert ref_map[evidence_ref(old_mc_key)] == evidence_ref(new_mc_key)
    assert ref_map[evidence_ref(old_mp_key)] == evidence_ref(new_mp_key)
    assert new_mc_key != new_mp_key
    hist_meas = ctx["historical_evidence"][m_resp["evidence_id"]]
    assert hist_meas["historical_report_refs"] == m_resp["report_refs"]
    assert "not valid for citation" in ctx["historical_context_notice"]
