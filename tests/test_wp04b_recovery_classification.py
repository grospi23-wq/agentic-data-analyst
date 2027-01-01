"""WP04B regression tests: immutable-blocker termination, obligation diagnostics, retry context, and compilation isolation."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import agents
import missions
from execution_backend import LocalExecBackend
from generated_modules.data_profiler import get_full_profile
from lib.frame_integrity import frame_digest
from lib.population import Population
from lib.report_compiler import compile_report, evidence_ref
from lib.validation import (
    Attempt, TextIssue, check_claims, immutable_blocker, retry_review_context,
)
from schema import AnalystDraft, CriticReport
from test_mission_reliability import draft_for, run_route, runtime, sources  # noqa: F401
from test_scalar_measurements import context, measure, pred
from test_validation_integrity import report_for, row_key


# ---------------------------------------------------------------------------
# 1. Early termination for demonstrably immutable blockers ONLY
# ---------------------------------------------------------------------------

async def test_missing_profile_terminates_before_attempt_one(sources, runtime):
    plans = runtime.multi.return_value.output.per_sheet_plans
    plans.append(plans[0].model_copy(update={"sheet_name": "Absent"}))
    result = await run_route("multi", sources)
    runtime.analyst.assert_not_called()
    runtime.correction.assert_not_called()
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed"
    assert result["critic_decision"] == "unavailable"
    assert "table profile is unavailable" in result["reason"]


async def test_mutated_source_frame_terminates_without_retrying(sources, runtime, monkeypatch):
    original = missions._shared_phase5_synthesis

    async def mutate(deps, *args):
        deps.dfs["Sales"].loc[0, "amount"] = 999
        return await original(deps, *args)

    monkeypatch.setattr(missions, "_shared_phase5_synthesis", mutate)
    result = await run_route("csv", sources)
    runtime.analyst.assert_not_called()
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed"
    assert "reconciled source population" in result["reason"]


async def test_verified_undefined_measurement_terminates_after_attempt_one(sources, runtime):
    async def analyst(prompt, *, deps):
        await measure(SimpleNamespace(deps=deps), "mean", table="Sales", column="amount",
                      filters=[pred("id", "eq", "integer", "0")])
        return SimpleNamespace(output=report_for(row_key(deps)))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 1
    runtime.correction.assert_not_called()
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed"
    assert result["reason"].startswith("Required measurement is undefined")


async def test_tampered_undefined_record_is_not_classified_as_immutable():
    ctx = context(pd.DataFrame({"amount": [2, 5]}))
    row = await measure(ctx, "mean", column="amount")
    key = row["evidence_id"]
    rec = ctx.deps.evidence.records[key]
    forged_result = rec.result.model_copy(update={"value": None, "precision": "undefined", "limitation": "Forged."})
    ctx.deps.evidence.records[key] = replace(rec, status="undefined", result=forged_result, reason="Forged.")
    # Because recomputation shows the measure IS defined on the trusted frame, it is NOT an immutable blocker.
    assert immutable_blocker(ctx.deps.evidence, ctx.frames, set()) is None
    issues = check_claims(compile_report(draft_for(evidence_ref(key)), ctx.deps.evidence) if False else
                          missions.unpublished_draft(draft_for("ev:x"), ctx.deps.evidence),
                          ctx.deps.evidence, ctx.frames, set(), compiled=False)
    assert any("differs from its specification or source" in i for i in issues)


async def test_narrow_undefined_ratio_exception_is_not_immutable_and_still_publishes(sources, runtime):
    pd.DataFrame({"team": ["East", "West"], "cost": [3, 1], "amount": [6, 0]}).to_csv(sources["csv"], index=False)

    async def analyst(prompt, *, deps):
        await measure(SimpleNamespace(deps=deps), "ratio_of_sums", table="Sales",
                      numerator_column="cost", denominator_column="amount",
                      missing_policy="complete_pairs", ratio_scale="percent",
                      grouping={"columns": ["team"], "missing": "exclude"})
        return SimpleNamespace(output=report_for(row_key(deps)))

    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        approved = critic_calls > 1
        return SimpleNamespace(output=CriticReport(
            approved=approved, presentation_approved=approved, score=0.82 if approved else 0.3, findings=[],
            revision_instructions=None if approved else "Clarify scope.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 2 and critic_calls == 2
    assert result["presentation_status"] == "generated"
    assert "full group ranking is unavailable" in result["narrative"]
    assert any("full group ranking is unavailable" in note for note in result["analytical_result"].numeric_limitations)


# ---------------------------------------------------------------------------
# 2. Non-immutable failures preserve bounded retry and recover cleanly
# ---------------------------------------------------------------------------

async def test_transient_failed_measurement_recovers_on_retry(sources, runtime, monkeypatch):
    """A failed measurement is not necessarily immutable; repeating the same spec can recover."""
    real_calculate = agents.calculate
    calls = {"sum": 0}

    def flaky_calculate(spec, frame, audit=None):
        if spec.method == "sum":
            calls["sum"] += 1
            if calls["sum"] == 1:
                raise ValueError("Transient calculation error.")
        return real_calculate(spec, frame, audit)

    monkeypatch.setattr(agents, "calculate", flaky_calculate)
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        ref = row["report_refs"][0] if row["status"] == "computed" else evidence_ref(row_key(deps))
        return SimpleNamespace(output=draft_for(ref, "Total amount"))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 2
    assert result["validation_status"] == "scoped_checks_passed"
    assert result["presentation_status"] == "generated", result["reason"]
    # Attempt 2 diagnostics explicitly report the failed measurement from Attempt 1.
    diag = json.loads(prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    assert any(f.startswith("Required measurement failed") for f in diag["check_failures"])


async def test_empty_repair_options_terminates_with_recovery_contract_limitation(sources, runtime):
    """Unrepairable invalid requests terminate early as a recovery-contract limitation, not infeasibility."""
    async def analyst(prompt, *, deps):
        bad = await measure(SimpleNamespace(deps=deps), "event_rate", table="Sales")
        assert bad["status"] == "invalid" and bad["allowed_corrections"] == []
        return SimpleNamespace(output=report_for(row_key(deps)))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 1
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed"
    assert "no automatic recovery contract" in result["reason"]
    assert "does not establish analytical infeasibility" in result["reason"]


async def test_repairable_invalid_request_still_uses_bounded_retries(sources, runtime):
    """A required invalid request WITH repair_options remains retryable rather than terminating early."""
    async def analyst(prompt, *, deps):
        if runtime.analyst.await_count == 1:
            bad = await measure(SimpleNamespace(deps=deps), "event_rate", table="Sales",
                                event=pred("amount", "gt", "integer", "2"))
            assert bad["status"] == "invalid" and len(bad["allowed_corrections"]) == 2
        return SimpleNamespace(output=report_for(row_key(deps)))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 4
    runtime.critic.assert_not_called()
    assert result["validation_status"] == "failed"
    assert result["reason"] == "A required measurement request is invalid and has no matching correction."


@pytest.mark.parametrize("terminal_kind", ["undefined", "unrepairable_invalid", "absent_column"])
async def test_terminal_blocker_is_surfaced_first_despite_other_validation_failures(
    terminal_kind, sources, runtime, monkeypatch,
):
    real_calculate = agents.calculate

    def transient_fail_on_cost(spec, frame, audit=None):
        if spec.method == "sum" and spec.column == "cost":
            raise ValueError("Transient compute error.")
        return real_calculate(spec, frame, audit)

    monkeypatch.setattr(agents, "calculate", transient_fail_on_cost)

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        # Trigger a genuinely transient (non-terminal) failed measurement first.
        await measure(ctx, "sum", table="Sales", column="cost")
        # Then trigger the terminal blocker.
        if terminal_kind == "undefined":
            await measure(ctx, "mean", table="Sales", column="amount",
                          filters=[pred("id", "eq", "integer", "0")])
        elif terminal_kind == "unrepairable_invalid":
            await measure(ctx, "event_rate", table="Sales")
        else:
            await measure(ctx, "sum", table="Sales", column="absent")
        # Also trigger CompilationError AND unsupported_claims in the draft.
        valid_ref = evidence_ref(row_key(deps))
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[valid_ref],
            unsupported_claims=["Open follow-up item."],
            material_limitations=[],
            validation_notes=["Checked."],
            hypothesis_validation=f"Scoped [[{valid_ref}]].",
            final_report_markdown=f"Broken [[ev:TYPO]].",
            charts=[],
        ))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 1
    runtime.critic.assert_not_called()
    attempt = runtime.validate.call_args.args[0]
    if terminal_kind == "undefined":
        assert result["reason"].startswith("Required measurement is undefined")
    elif terminal_kind == "unrepairable_invalid":
        assert "no automatic recovery contract" in result["reason"]
    else:
        assert result["reason"].startswith("Required measurement failed (Sales [analytical rows]: sum(absent))")
    assert attempt.issues[0] == result["reason"]
    # Non-terminal failures remain preserved alongside the terminal blocker.
    assert any("does not identify selected current evidence" in i for i in attempt.issues[1:])
    assert any(i.startswith("Required measurement failed (Sales [analytical rows]: sum(cost))") for i in attempt.issues[1:])
    assert any("unsupported_claims" in i for i in attempt.issues[1:])


async def test_failure_diagnostics_omit_predicate_values_while_retry_context_preserves_full_spec(
    sources, runtime, monkeypatch,
):
    secret_filter = "SECRET_FILTER_VAL_123"
    secret_event = "SECRET_EVENT_VAL_456"
    secret_group = "SECRET_GROUP_VAL_789"
    pd.DataFrame({"team": ["East", "West"], "amount": [2, 5], "tag": ["A", "B"]}).to_csv(sources["csv"], index=False)
    prompts = []
    real_calculate = agents.calculate

    def transient_fail_on_grouped_sum(spec, frame, audit=None):
        if spec.method == "sum" and spec.column == "amount" and spec.grouping is not None:
            raise ValueError("Transient grouped calculation error.")
        return real_calculate(spec, frame, audit)

    monkeypatch.setattr(agents, "calculate", transient_fail_on_grouped_sum)

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        if len(prompts) == 1:
            # Valid measurement on Attempt 1 so Attempt 2 can omit it and trigger Missing diagnostic.
            m_ok = await measure(ctx, "filtered_count", table="Sales",
                                 filters=[pred("tag", "ne", "text", secret_filter)])
            return SimpleNamespace(output=draft_for(m_ok["report_refs"][0], "Filtered count"))
        if len(prompts) == 2:
            # Omit Attempt 1's measurement (missing), plus trigger a transient failed measurement with secret filter/comparison.
            await measure(ctx, "sum", table="Sales", column="amount",
                          filters=[pred("tag", "eq", "text", secret_event)],
                          grouping={"columns": ["team"], "missing": "exclude",
                                    "comparison": {"operation": "difference",
                                                   "baseline": [{"kind": "text", "value": secret_group}],
                                                   "target": [{"kind": "text", "value": "West"}]}})
            return SimpleNamespace(output=report_for(row_key(deps)))
        if len(prompts) == 3:
            # Also check undefined diagnostic omits secret event & filter operand values in final result['reason'].
            await measure(ctx, "event_rate", table="Sales",
                          filters=[pred("tag", "eq", "text", secret_filter)],
                          event=pred("tag", "eq", "text", secret_event),
                          denominator_policy="known")
            return SimpleNamespace(output=report_for(row_key(deps)))
        return SimpleNamespace(output=report_for(row_key(deps)))

    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        return SimpleNamespace(output=CriticReport(approved=False, score=0.3, findings=[], revision_instructions="Retry."))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)

    # Check Attempt 2's validation issues (fed into Attempt 3's diagnostics & retry context):
    assert len(prompts) == 3
    diag3 = json.loads(prompts[2].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    failures_text = "\n".join(diag3["check_failures"])
    assert "Required measurement failed" in failures_text and "filtered on tag eq" in failures_text
    assert "[difference]" in failures_text
    for secret in (secret_filter, secret_event, secret_group):
        assert secret not in failures_text
        assert secret not in json.dumps(diag3)
    # Direct check_claims verification: Missing required measurement diagnostics also omit secret filter values.
    missing_ctx = context(pd.DataFrame({"team": ["East", "West"], "amount": [2, 5], "tag": ["A", "B"]}), "Sales")
    ok_row = await measure(missing_ctx, "row_count", table="Sales")
    missing_spec = json.dumps({
        "method": "filtered_count", "population": "analytical_rows",
        "filters": [pred("tag", "ne", "text", secret_filter)], "column": None,
        "event": None, "denominator_policy": None, "second_column": None, "grouping": None, "table": "Sales",
    })
    missing_issues = check_claims(
        compile_report(draft_for(ok_row["report_refs"][0], "Count"), missing_ctx.deps.evidence),
        missing_ctx.deps.evidence, missing_ctx.frames, {missing_spec},
    )
    assert any("Missing required measurement" in i and "filtered on tag ne" in i for i in missing_issues)
    assert all(secret_filter not in i for i in missing_issues)
    # Attempt 3's terminal undefined diagnostic also omits secret operand values in result['reason'].
    assert result["reason"].startswith("Required measurement is undefined")
    assert "filtered on tag eq" in result["reason"] and "event tag eq" in result["reason"]
    for secret in (secret_filter, secret_event, secret_group):
        assert secret not in result["reason"]
    # Authorized retry context STILL preserves full canonical specs (replayed in Current evidence; failed in repeat).
    repeat_block = prompts[2].split("Measurements to repeat in this attempt: ")[1].split("\nCurrent evidence:")[0]
    current_block = prompts[2].split("\nCurrent evidence:\n")[1]
    assert secret_filter in current_block
    assert secret_event in repeat_block
    assert secret_group in repeat_block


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


# ---------------------------------------------------------------------------
# 3. Distinct, actionable diagnostics for all obligation states (no truncation)
# ---------------------------------------------------------------------------

async def test_distinct_multiple_obligation_diagnostics_without_truncation():
    frame = pd.DataFrame({"amount": [2, 5], "empty": [None, None]})
    ctx = context(frame, "Sales")
    # 1. Missing required measurement (in required_measurements but not measured in current attempt)
    missing_metric = json.dumps({
        "method": "mean", "population": "analytical_rows", "filters": [], "column": "amount",
        "event": None, "denominator_policy": None, "second_column": None, "grouping": None, "table": "Sales",
    })
    # 2. Failed required measurement
    await measure(ctx, "sum", table="Sales", column="absent")
    # 3. Undefined required measurement (outside narrow ratio exception)
    await measure(ctx, "mean", table="Sales", column="empty")
    # 4. Invalid required measurement request
    await measure(ctx, "event_rate", table="Sales")
    # 5. Valid claim + unresolved unsupported_claims
    ok = await measure(ctx, "row_count", table="Sales")
    draft = draft_for(ok["report_refs"][0], "Count")
    draft.unsupported_claims = ["Causal impact remains unverified."]
    compiled = compile_report(draft, ctx.deps.evidence)

    issues = check_claims(compiled, ctx.deps.evidence, ctx.frames, {missing_metric})
    assert any(i.startswith("Missing required measurement") and "mean(amount)" in i for i in issues)
    assert any(i.startswith("Required measurement failed") and "sum(absent)" in i for i in issues)
    assert any(i.startswith("Required measurement is undefined") and "mean(empty)" in i for i in issues)
    assert any("invalid and has no matching correction" in i for i in issues)
    assert any("unsupported_claims (1 item(s))" in i for i in issues)
    # Empty claims must NOT appear because a verified claim WAS reported.
    assert not any("no verified claims" in i for i in issues)


# ---------------------------------------------------------------------------
# 4. Compilation error isolation & clean retry context with current report_refs
# ---------------------------------------------------------------------------

async def test_compilation_error_isolated_from_spurious_secondary_diagnostics(sources, runtime):
    pd.DataFrame({"team": ["East", "West"], "cost": [3, 1], "amount": [6, 0]}).to_csv(sources["csv"], index=False)
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        # Include a verified narrow undefined-ratio limitation to verify unpublished_draft carries it too.
        await measure(SimpleNamespace(deps=deps), "ratio_of_sums", table="Sales",
                      numerator_column="cost", denominator_column="amount",
                      missing_policy="complete_pairs", ratio_scale="percent",
                      grouping={"columns": ["team"], "missing": "exclude"})
        valid_ref = evidence_ref(row_key(deps))
        if len(prompts) == 1:
            # Malformed / unselected reference triggers CompilationError.
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[valid_ref],
                unsupported_claims=[],
                material_limitations=[],
                validation_notes=["Checked."],
                hypothesis_validation=f"Scoped [[{valid_ref}]].",
                final_report_markdown=f"Count [[{valid_ref}]] and typo [[ev:DOESNOTEXIST]].",
                charts=[],
            ))
        # Attempt 2 uses the direct report_ref mapping from retry context to recover cleanly!
        rctx = json.loads(prompt.split("Previous attempt:\n")[1].split("\nMeasurements to repeat")[0])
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
    # No spurious empty-claims, literal-digits, coverage, or numeric-limitation cascade errors.
    assert not any("no verified claims" in f for f in failures)
    assert not any(f == TextIssue.LITERALS for f in failures)
    assert not any(f == TextIssue.COVERAGE for f in failures)
    assert not any("numeric limitations" in f for f in failures)


async def test_compilation_error_still_surfaces_real_blocking_obligation_issues():
    frame = pd.DataFrame({"amount": [2, 5]})
    ctx = context(frame, "Sales")
    ctx.deps.evidence.add_profiles({"Sales": get_full_profile(frame)}, {"Sales": frame})
    await measure(ctx, "sum", table="Sales", column="absent")
    valid_ref = evidence_ref(row_key(ctx.deps))
    bad_draft = AnalystDraft(
        selected_evidence=[valid_ref],
        unsupported_claims=["Unresolved question."],
        material_limitations=[],
        validation_notes=["Checked."],
        hypothesis_validation=f"Scoped [[{valid_ref}]].",
        final_report_markdown=f"Broken [[ev:MISSING]].",
        charts=[],
    )
    attempt = Attempt(evidence=ctx.deps.evidence)
    missions._validate_candidate(attempt, bad_draft, ctx.frames, set(), missing_profile=False)
    assert attempt.issues is not None
    assert any("does not identify selected current evidence" in i for i in attempt.issues)
    assert any(i.startswith("Required measurement failed") and "sum(absent)" in i for i in attempt.issues)
    assert any("unsupported_claims" in i for i in attempt.issues)
    # Still no spurious compiled-artifact secondary failures.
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


async def test_missing_required_measurement_on_retry_is_diagnosed_and_recovers(sources, runtime):
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        if len(prompts) == 1:
            row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
            return SimpleNamespace(output=draft_for(row["report_refs"][0], "Total amount"))
        # Attempt 2 does not re-call sum(amount); deterministic replay already recomputed it locally.
        return SimpleNamespace(output=report_for(row_key(deps)))

    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        approved = critic_calls > 1
        return SimpleNamespace(output=CriticReport(
            approved=approved, presentation_approved=approved, score=0.82 if approved else 0.3, findings=[],
            revision_instructions=None if approved else "Expand explanation.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 2 and critic_calls == 2
    assert result["presentation_status"] == "generated", result["reason"]
    assert result["measurement_replay"][0]["replayed"] == 1
    assert result["measurement_replay"][0]["computed"] == 1
    # Direct verification: check_claims still diagnoses genuinely missing required measurements.
    missing_ctx = context(pd.DataFrame({"amount": [2, 5]}), "Sales")
    ok = await measure(missing_ctx, "row_count", table="Sales")
    missing_metric = json.dumps({
        "method": "sum", "population": "analytical_rows", "filters": [], "column": "amount",
        "event": None, "denominator_policy": None, "second_column": None, "grouping": None, "table": "Sales",
    })
    issues = check_claims(
        compile_report(draft_for(ok["report_refs"][0], "Count"), missing_ctx.deps.evidence),
        missing_ctx.deps.evidence, missing_ctx.frames, {missing_metric},
    )
    assert any(f.startswith("Missing required measurement") and "sum(amount)" in f for f in issues)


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
