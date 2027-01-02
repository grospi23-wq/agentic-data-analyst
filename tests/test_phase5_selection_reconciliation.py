"""Deterministic evidence-selection reconciliation: Run 12 reproduction and adversarial regressions.

Pipeline tests drive the real mission loop, tools, evidence ledger, compiler, independent
verification, targeted correction, Critic binding and publication gates; only model calls are
scripted, and every scripted Analyst takes its references from tools it actually executed.
Unit tests build real ledgers (tool-issued measurements, profiler-shaped evidence) and assert exact
compiler and validator outcomes rather than the mere presence of some error.
"""

from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

import lib.report_compiler as compiler
import lib.selection as selection
import lib.validation as validation
import missions
from lib.measurements import MeasurementSpec, calculate, count_and_population
from lib.report_compiler import CompilationError, compile_report, evidence_ref, report_refs
from lib.revision import _digest
from lib.selection import STAGE, draft_digest, reconcile_selection
from lib.validation import Evidence, TextIssue, check_claims
from schema import AnalyticalObligation, AnalystDraft, CriticReport, DraftChart, DraftCorrection, DraftObligation
from test_mission_reliability import (  # noqa: F401
    corrupt_compiled, evidence_check_responses_for, obligations_for_prompt, run_route, runtime, sources,
)
from test_scalar_measurements import context, measure

MISSING_SELECTION = "A current report_ref cited in {field} is missing from selected_evidence; add it to selected_evidence."
OBLIGATIONS = (AnalyticalObligation(obligation_id="Q1", kind="primary_question", prompt="How do sales vary?"),)


# ---------------------------------------------------------------------------
# Pipeline harness (real tools and ledger, scripted model turns)
# ---------------------------------------------------------------------------

def profiler_counts(deps, table):
    """Typed whole-frame profiler report_refs in ledger order (row_count first, then missing_count)."""
    return [evidence_ref(key) for key, rec in deps.evidence.records.items()
            if rec.source == "profiler" and rec.table == table
            and rec.spec and rec.spec.method in {"row_count", "missing_count"}]


async def run12_draft(prompt, deps, *, table="Sales", selected_measures=1, unused_profiler=3, tail=""):
    """Run 12 Attempt 1 shape: complete answers whose selection omits cited refs and over-selects profiler counts."""
    ctx = SimpleNamespace(deps=deps)
    grain = {"population": "joined_rows"} if table == "Joined sales" else {}
    amount = (await measure(ctx, "sum", table=table, column="amount", **grain))["report_refs"][0]
    cost = (await measure(ctx, "sum", table=table, column="cost", **grain))["report_refs"][0]
    rows = (await measure(ctx, "row_count", table=table, **grain))["report_refs"][0]
    measured = [amount, cost, rows]
    unused = profiler_counts(deps, "Sales")[:unused_profiler]  # Profiles exist for source tables only.
    draft = AnalystDraft(
        selected_evidence=[*unused, *measured[:selected_measures]],
        obligations=obligations_for_prompt(prompt, measured),
        final_report_markdown=f"Amount [[{amount}]]. Cost [[{cost}]]. Rows [[{rows}]].{tail}",
        hypothesis_validation="Descriptive only.",
        validation_notes=["Review assertion."],
    )
    return draft, measured, unused


def script(runtime, **options):
    seen = SimpleNamespace(drafts=[], measured=[], unused=[], deps=[])

    async def analyst(prompt, *, deps):
        draft, measured, unused = await run12_draft(prompt, deps, **options)
        for name, value in (("drafts", draft), ("measured", measured), ("unused", unused), ("deps", deps)):
            getattr(seen, name).append(value)
        return SimpleNamespace(output=draft)

    runtime.analyst.side_effect = analyst
    if runtime.critic.side_effect is None and runtime.critic.return_value.output.approved:
        runtime.critic.side_effect = lambda prompt: SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.82, findings=[],
            evidence_check_responses=evidence_check_responses_for(json.loads(prompt)),
        ))
    return seen


def last_attempt(runtime):
    return runtime.validate.call_args.args[0]


def reconciliations(attempt):
    return [r for r in attempt.revisions if r["stage"] == STAGE]


# ---------------------------------------------------------------------------
# Unit harness (real ledger; profiler evidence has the production shape)
# ---------------------------------------------------------------------------

FRAME = pd.DataFrame({"amount": [2, 5, None], "cost": [1, 4, 2], "units": [1, 1, 1], "void": [None, None, None]})


def add_profiler(ctx, column=None, table="Sales", *, method=None):
    frame = ctx.frames[table]
    resolved_method = method or ("missing_count" if column else "row_count")
    spec = MeasurementSpec(table=table, method=resolved_method,
                           column=column, population="analytical_rows")
    result = calculate(spec, frame, None)
    return ctx.deps.evidence.add(Evidence("profiler", "computed", table, spec=spec, result=result))


async def build_world():
    ctx = context(FRAME, "Sales")
    refs = {}
    for name, method, fields in (("amount", "sum", {"column": "amount"}), ("cost", "sum", {"column": "cost"}),
                                 ("rows", "row_count", {})):
        refs[name] = (await measure(ctx, method, table="Sales", **fields))["report_refs"][0]
    refs["units_optional"] = (await measure(ctx, "sum", table="Sales", column="units"))["report_refs"][0]
    keys = {
        "prof_rows": add_profiler(ctx, None),
        "prof_amount": add_profiler(ctx, "amount"),
        "prof_amount_pct": add_profiler(ctx, "amount", method="missing_percent"),
        "prof_cost": add_profiler(ctx, "cost"),
    }
    refs.update({name: evidence_ref(key) for name, key in keys.items()})
    # Also include a legacy dual-unit profiler-shaped record to verify bare-ref rejection & sibling retention.
    legacy_spec = MeasurementSpec(table="Sales", method="row_count", population="analytical_rows")
    legacy_res = calculate(legacy_spec, FRAME, None)
    count, rows = count_and_population(legacy_res)
    legacy_key = ctx.deps.evidence.add(
        Evidence("profiler", "computed", "Sales", None, count, rows, spec=legacy_spec, result=legacy_res, legacy_count=True)
    )
    keys["legacy_prof_rows"] = legacy_key
    refs["legacy_prof_rows"] = evidence_ref(legacy_key) + ":count"
    return SimpleNamespace(ctx=ctx, ledger=ctx.deps.evidence, frames=ctx.frames, keys=keys, **refs)


def make_draft(w, *, selected, md=None, obligation_refs=None, hypothesis="Descriptive only.", limits=(),
               charts=(), notes=("Review assertion.",), unsupported=(), status="answered"):
    refs = [w.amount, w.cost] if obligation_refs is None else obligation_refs
    return AnalystDraft(
        selected_evidence=list(selected),
        obligations=[DraftObligation(obligation_id="Q1", status=status, evidence_refs=list(refs), summary="Addressed.")],
        final_report_markdown=f"Amount [[{w.amount}]]. Cost [[{w.cost}]]." if md is None else md,
        hypothesis_validation=hypothesis, material_limitations=list(limits),
        validation_notes=list(notes), unsupported_claims=list(unsupported), charts=list(charts),
    )


def reconcile(w, draft, frames=None):
    return reconcile_selection(draft, w.ledger, w.frames if frames is None else frames)


def issues(w, draft, frames=None):
    report = compile_report(draft, w.ledger, OBLIGATIONS)
    return check_claims(report, w.ledger, w.frames if frames is None else frames, obligations=OBLIGATIONS)


# ---------------------------------------------------------------------------
# 1. Run 12 reproduction, fixed end to end
# ---------------------------------------------------------------------------

async def test_run12_shape_both_defects_are_reconciled_and_published_once(runtime, sources):
    seen = script(runtime)
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == runtime.critic.await_count == 1
    runtime.correction.assert_not_called()

    submitted = seen.drafts[0]
    amount, cost, rows = seen.measured[0]
    prof = seen.unused[0]
    assert submitted.selected_evidence == [*prof, amount]

    attempt = last_attempt(runtime)
    record, = reconciliations(attempt)
    assert attempt.selected_evidence == (amount, cost, rows)
    assert attempt.original_draft == submitted and submitted.selected_evidence == [*prof, amount]
    assert [item["ref"] for item in record["added"]] == [cost, rows]
    assert [item["ref"] for item in record["pruned"]] == prof
    assert record["original_selected_evidence"] == [*prof, amount] and record["attempt"] == 1
    assert record["before"] == _digest(submitted) and record["before"] != record["after"]
    assert attempt.publication_blocker() is None and attempt.paired_decision() is not None

    payload = json.loads(runtime.critic.await_args.args[0])
    assert payload["selected_evidence"] == [amount, cost, rows]
    assert [r["stage"] for r in payload["revisions"]] == [STAGE]
    assert "Rows (count)" not in result["narrative"] and result["revision_history"] == attempt.revisions


@pytest.mark.parametrize("kind,table", [("csv", "Sales"), ("multi", "Sales"), ("multi", "Joined sales"), ("sql", "Sales")])
async def test_single_and_multi_table_missions_reconcile_against_their_own_tables(kind, table, runtime, sources):
    seen = script(runtime, table=table)
    result = await run_route(kind, sources)
    assert result["presentation_status"] == "generated", result["reason"]
    record, = reconciliations(last_attempt(runtime))
    assert len(record["added"]) == 2 and len(record["pruned"]) == 3
    assert runtime.analyst.await_count == 1 and all(not ref.endswith((":count", ":percent")) for ref in seen.unused[0])


async def test_pruning_is_verified_by_fresh_recomputation_from_trusted_frames(runtime, sources, monkeypatch):
    calls = Mock(wraps=validation.calculate)
    monkeypatch.setattr(validation, "calculate", calls)
    script(runtime)
    await run_route("csv", sources)
    pruned_before_validation = calls.call_args_list[:3]
    assert [c.args[0].method for c in pruned_before_validation] == ["row_count", "missing_count", "missing_count"]


async def test_correction_receives_only_real_text_defects_on_the_reconciled_draft(runtime, sources):
    """Unreferenced profiler selections used to become add/<ref> correction targets; now only the real defect remains."""
    seen = script(runtime, tail="\n1. Leading list marker")
    requests = []

    def correct(prompt, **kwargs):
        request = json.loads(prompt)
        requests.append(request)
        edits = [{"target": target, "text": task["line"].replace("1. ", "- ")} for target, task in request["targets"].items()]
        return SimpleNamespace(output=DraftCorrection.model_validate(
            {"base_digest": request["base_digest"], "reason": "Remove literal digits.", "edits": edits}))

    runtime.correction.side_effect = correct
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    request, = requests
    assert list(request["targets"]) == ["report/1"] and request["targets"]["report/1"]["issue"] == "literal_digits"
    attempt = last_attempt(runtime)
    record, = reconciliations(attempt)
    assert request["base_digest"] == record["after"] != record["before"]
    stages = [r["stage"] for r in attempt.revisions]
    assert stages == [STAGE, "correction"] and attempt.revisions[1]["before"] == record["after"]
    assert attempt.revisions[1]["status"] == "validated" and attempt.original_draft == seen.drafts[0]
    assert runtime.analyst.await_count == runtime.critic.await_count == runtime.correction.await_count == 1


async def test_profiler_selection_required_by_an_obligation_survives_and_is_rendered_in_supplement(runtime, sources):
    """A profiler ref cited by an obligation but absent from the narrative is meaningful: keep it and render its existing marker."""
    prof = {}

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        amount = (await measure(ctx, "sum", table="Sales", column="amount"))["report_refs"][0]
        prof["ref"] = profiler_counts(deps, "Sales")[0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[prof["ref"], amount], obligations=obligations_for_prompt(prompt, [amount, prof["ref"]]),
            final_report_markdown=f"Amount [[{amount}]].", hypothesis_validation="Descriptive only.",
            validation_notes=["Review assertion."]))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    runtime.correction.assert_not_called()
    attempt = last_attempt(runtime)
    assert reconciliations(attempt) == []
    assert prof["ref"] in attempt.selected_evidence
    assert attempt.report.final_report_markdown.endswith("Supplementary evidence\n- [[1]]")
    assert AnalystDraft.model_validate_json(attempt.coverage_source_json).selected_evidence[0] == prof["ref"]


async def test_no_audit_record_or_preserved_draft_when_nothing_changes(runtime, sources):
    async def analyst(prompt, *, deps):
        ref = (await measure(SimpleNamespace(deps=deps), "row_count", table="Sales"))["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[ref], obligations=obligations_for_prompt(prompt, [ref]),
            final_report_markdown=f"Rows [[{ref}]].", hypothesis_validation="Descriptive only.",
            validation_notes=["Review assertion."]))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    attempt = last_attempt(runtime)
    assert attempt.revisions == [] and attempt.original_draft is None


# ---------------------------------------------------------------------------
# 2. Safeguards that reconciliation must leave fully intact
# ---------------------------------------------------------------------------

async def test_independent_numerical_verification_still_rejects_a_reconciled_draft(runtime, sources, monkeypatch):
    def tamper(report):
        claim = report.claims[0]
        data = claim.model_dump(mode="json")
        data["result"]["value"] = "999"
        report.claims[0] = type(claim).model_validate(data)

    corrupt_compiled(monkeypatch, tamper)
    script(runtime)
    result = await run_route("csv", sources)
    assert result["presentation_status"] != "generated" and runtime.critic.await_count == 0
    attempt = last_attempt(runtime)
    assert reconciliations(attempt) and "Claim 1 differs from the current verified scalar measurement." in attempt.issues


async def test_critic_rejection_still_blocks_a_reconciled_draft(runtime, sources):
    runtime.critic.return_value = SimpleNamespace(output=CriticReport(
        approved=False, score=0.3, findings=[], revision_instructions="Retry."))
    script(runtime)
    result = await run_route("csv", sources)
    assert result["presentation_status"] != "generated" and result["pptx_path"] is None
    assert runtime.analyst.await_count == runtime.critic.await_count == 4
    assert last_attempt(runtime).publication_blocker() == "The Critic decision does not authorize publication."


async def test_unresolved_obligation_is_not_hidden_by_reconciliation(runtime, sources):
    async def analyst(prompt, *, deps):
        draft, _, _ = await run12_draft(prompt, deps)
        obligations = [item.model_copy(update={"status": "unresolved"}) for item in draft.obligations]
        return SimpleNamespace(output=draft.model_copy(update={"obligations": obligations}))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["presentation_status"] != "generated" and runtime.critic.await_count == 0
    attempt = last_attempt(runtime)
    assert reconciliations(attempt) and "Analytical obligation H_business is unresolved." in attempt.issues


async def test_failed_exploratory_measurement_reaches_critic_audit_after_reconciliation(runtime, sources):
    """Selection bookkeeping preserves non-blocking failed exploratory measurements for Critic audit."""
    async def analyst(prompt, *, deps):
        draft, _, _ = await run12_draft(prompt, deps)
        failed = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="absent")
        assert failed["status"] == "failed"
        return SimpleNamespace(output=draft)

    approved = runtime.critic.return_value.output
    runtime.critic.side_effect = lambda prompt: SimpleNamespace(
        output=approved.model_copy(update={"evidence_check_responses": evidence_check_responses_for(json.loads(prompt))})
    )
    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.critic.await_count == 1
    attempt = last_attempt(runtime)
    assert reconciliations(attempt) and attempt.publication_blocker() is None
    critic_payload = json.loads(runtime.critic.await_args.args[0])
    assert len(critic_payload["measurement_audit"]["failed_or_undefined"]) == 1


async def test_retry_cannot_cite_historical_evidence_and_is_not_reconciled(runtime, sources):
    history = {}

    async def analyst(prompt, *, deps):
        draft, measured, _ = await run12_draft(prompt, deps)
        if not history:
            history["cost"] = measured[1]
            return SimpleNamespace(output=draft)
        stale = draft.model_copy(update={"obligations": [
            item.model_copy(update={"evidence_refs": [history["cost"], measured[0]]}) for item in draft.obligations]})
        return SimpleNamespace(output=stale)

    runtime.critic.return_value = SimpleNamespace(output=CriticReport(
        approved=False, score=0.3, findings=[], revision_instructions="Retry."))
    runtime.analyst.side_effect = analyst
    await run_route("csv", sources)
    attempts = [call.args[0] for call in runtime.validate.call_args_list]
    second = attempts[1]
    assert second.issues[0] == "A reference in obligation H_business evidence_refs does not identify selected current evidence."
    assert any("historical evidence reference from a prior attempt" in issue for issue in second.issues)
    assert [r for r in second.revisions if r["attempt"] == 2 and r["stage"] == STAGE] == []
    assert second.original_draft is None


async def test_retry_history_keeps_each_attempts_audit_and_original_draft(runtime, sources):
    seen = script(runtime)
    calls = 0

    def critic(prompt):
        nonlocal calls
        calls += 1
        ev = evidence_check_responses_for(json.loads(prompt))
        if calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.3, findings=[], revision_instructions="Retry.",
                evidence_check_responses=ev,
            ))
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.8, findings=[], evidence_check_responses=ev,
        ))

    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    first, second = (call.args[0] for call in runtime.validate.call_args_list[:2])
    assert first.original_draft == seen.drafts[0] and second.original_draft == seen.drafts[1]
    assert first.original_draft is not second.original_draft
    stages = [(r["stage"], r["attempt"]) for r in second.revisions]
    assert stages == [(STAGE, 1), (STAGE, 2), ("retry", 2)]
    assert first.revisions[0]["before"] == _digest(seen.drafts[0]) != second.revisions[1]["before"]


async def test_digest_binds_the_reconciliation_record_selection_and_original_draft(runtime, sources):
    seen = script(runtime)
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    attempt = last_attempt(runtime)
    assert attempt.paired_decision() is not None
    record = attempt.revisions[0]

    for mutate, restore in (
        (lambda: record["added"].append({"ref": "x", "cited_in": []}), lambda: record["added"].pop()),
        (lambda: record["pruned"].pop(), lambda: record["pruned"].append({"ref": "p", "reason": "r"})),
        (lambda: record.update(before="0" * 64), lambda: record.update(before=_digest(seen.drafts[0]))),
        (lambda: record["original_selected_evidence"].append("y"), lambda: record["original_selected_evidence"].pop()),
    ):
        before = attempt.digest()
        mutate()
        assert attempt.digest() != before and attempt.paired_decision() is None
        assert attempt.publication_blocker() == "No Critic decision is bound to the current report and evidence."
        restore()
    record["pruned"][:] = [{"ref": r["ref"], "reason": r["reason"]} for r in record["pruned"]]

    for field, value in (("original_draft", seen.drafts[0].model_copy(update={"hypothesis_validation": "Other."})),
                         ("original_draft", None),
                         ("selected_evidence", attempt.selected_evidence[:-1])):
        original = getattr(attempt, field)
        setattr(attempt, field, value)
        assert attempt.paired_decision() is None
        setattr(attempt, field, original)


async def test_final_attempt_retains_historical_original_drafts_and_binds_digest(runtime, sources):
    """Final Attempt preserves prior reconciled drafts via evidence_history without exposing them to prompts."""
    from dataclasses import FrozenInstanceError
    import hashlib
    from lib.validation import retry_review_context

    turn = {"n": 0}

    async def analyst(prompt, *, deps):
        turn["n"] += 1
        n = turn["n"]
        if n == 1:
            # Attempt 1: reconciled (omits 2 cited refs, over-selects 3 profiler counts), unique note sentinel.
            draft, _, _ = await run12_draft(prompt, deps)
            draft = draft.model_copy(update={"validation_notes": ["HISTORICAL_DRAFT_SENTINEL_ATTEMPT_1"]})
            return SimpleNamespace(output=draft)
        if n == 2:
            # Attempt 2: clean draft with NO reconciliation (fresh current refs only).
            ctx = SimpleNamespace(deps=deps)
            fresh_refs = [
                (await measure(ctx, "sum", table="Sales", column="amount"))["report_refs"][0],
                (await measure(ctx, "sum", table="Sales", column="cost"))["report_refs"][0],
                (await measure(ctx, "row_count", table="Sales"))["report_refs"][0],
            ]
            labels = ("First", "Second", "Third")
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=fresh_refs,
                obligations=obligations_for_prompt(prompt, fresh_refs),
                final_report_markdown=" ".join(f"{label} [[{ref}]]." for label, ref in zip(labels, fresh_refs, strict=True)),
                hypothesis_validation="Second attempt clean draft.",
                validation_notes=["CLEAN_ATTEMPT_TWO_NOTE"],
            ))
        # Attempt 3: reconciled again on fresh refs + unused profiler counts.
        ctx = SimpleNamespace(deps=deps)
        fresh_refs = [
            (await measure(ctx, "sum", table="Sales", column="amount"))["report_refs"][0],
            (await measure(ctx, "sum", table="Sales", column="cost"))["report_refs"][0],
            (await measure(ctx, "row_count", table="Sales"))["report_refs"][0],
        ]
        unused = profiler_counts(deps, "Sales")[:2]
        labels = ("First", "Second", "Third")
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[*unused, fresh_refs[0]],
            obligations=obligations_for_prompt(prompt, fresh_refs),
            final_report_markdown=" ".join(f"{label} [[{ref}]]." for label, ref in zip(labels, fresh_refs, strict=True)),
            hypothesis_validation="Third attempt reconciled draft.",
            validation_notes=["RECONCILED_ATTEMPT_THREE_NOTE"],
        ))

    runtime.analyst.side_effect = analyst
    critic_calls = 0

    def critic_three(prompt):
        nonlocal critic_calls
        critic_calls += 1
        ev = evidence_check_responses_for(json.loads(prompt))
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(approved=False, score=0.3, findings=[], revision_instructions="Retry 1.", evidence_check_responses=ev))
        if critic_calls == 2:
            return SimpleNamespace(output=CriticReport(approved=False, score=0.4, findings=[], revision_instructions="Retry 2.", evidence_check_responses=ev))
        return SimpleNamespace(output=CriticReport(approved=True, presentation_approved=True, score=0.85, findings=[], evidence_check_responses=ev))

    runtime.critic.side_effect = critic_three

    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == runtime.critic.await_count == 3

    # Inspect ONLY the final Attempt object — independently of captured Attempt 1/2 mocks.
    final_attempt = last_attempt(runtime)
    assert final_attempt.paired_decision() is not None and final_attempt.publication_blocker() is None
    assert len(final_attempt.evidence_history) == 2
    snap1, snap2 = final_attempt.evidence_history

    # Attempt 1 had selection reconciliation: immutable JSON snapshot is preserved and matches Attempt 1's revision digest.
    assert snap1.attempt_number == 1 and isinstance(snap1.original_draft_json, str)
    restored1 = AnalystDraft.model_validate_json(snap1.original_draft_json)
    rec1 = next(r for r in final_attempt.revisions if r["stage"] == STAGE and r["attempt"] == 1)
    assert hashlib.sha256(snap1.original_draft_json.encode()).hexdigest() == rec1["before"]
    assert restored1.selected_evidence == rec1["original_selected_evidence"]
    assert restored1.validation_notes == ["HISTORICAL_DRAFT_SENTINEL_ATTEMPT_1"]
    assert set(snap1.digest_payload()) == set(vars(snap1))

    # Attempt 2 had NO selection reconciliation: original_draft_json must remain None.
    assert snap2.attempt_number == 2 and snap2.original_draft_json is None
    assert snap2.digest_payload()["original_draft_json"] is None

    # Attempt 3 (final) had selection reconciliation: preserved on final_attempt.original_draft.
    assert final_attempt.original_draft is not None
    assert final_attempt.original_draft.validation_notes == ["RECONCILED_ATTEMPT_THREE_NOTE"]

    # Snapshot is immutable.
    with pytest.raises(FrozenInstanceError):
        snap1.original_draft_json = None  # type: ignore[misc]

    # Historical original drafts never leak into review_payload, retry_review_context, Analyst prompts, or Critic prompts.
    review_json = json.dumps(final_attempt.review_payload())
    assert "original_draft_json" not in review_json and "evidence_history" not in review_json
    assert "HISTORICAL_DRAFT_SENTINEL_ATTEMPT_1" not in review_json
    for call in runtime.analyst.await_args_list[1:]:
        prompt_text = call.args[0]
        assert "original_draft_json" not in prompt_text and "evidence_history" not in prompt_text
    assert "HISTORICAL_DRAFT_SENTINEL_ATTEMPT_1" not in runtime.analyst.await_args_list[2].args[0]
    for call in runtime.critic.await_args_list:
        critic_text = call.args[0]
        assert "original_draft_json" not in critic_text and "evidence_history" not in critic_text
    assert "HISTORICAL_DRAFT_SENTINEL_ATTEMPT_1" not in runtime.critic.await_args_list[2].args[0]
    prev_attempt = runtime.validate.call_args_list[1].args[0]
    rctx_json = json.dumps(retry_review_context(prev_attempt, final_attempt))
    assert "original_draft_json" not in rctx_json and "evidence_history" not in rctx_json
    assert "HISTORICAL_DRAFT_SENTINEL_ATTEMPT_1" not in rctx_json

    # Historical references preserved inside original_draft_json are NOT citable in the final attempt.
    stale_ref = restored1.obligations[0].evidence_refs[-1]
    stale_draft = final_attempt.original_draft.model_copy(update={
        "selected_evidence": [stale_ref],
        "final_report_markdown": f"Stale [[{stale_ref}]].",
    })
    assert reconcile_selection(stale_draft, final_attempt.evidence, {}) == (stale_draft, None)
    with pytest.raises(CompilationError, match="Selection lacks matching current aggregate evidence."):
        compile_report(stale_draft, final_attempt.evidence, final_attempt.obligations)

    # Tampering with historical original_draft_json invalidates digest and paired Critic decision.
    orig_history = final_attempt.evidence_history
    baseline_digest = final_attempt.digest()
    tampered_draft_json = restored1.model_copy(update={"hypothesis_validation": "Tampered."}).model_dump_json()
    for mutated_history in (
        (replace(snap1, original_draft_json=tampered_draft_json), snap2),
        (replace(snap1, original_draft_json=None), snap2),
        (snap1, replace(snap2, original_draft_json=snap1.original_draft_json)),
    ):
        final_attempt.evidence_history = mutated_history
        assert final_attempt.digest() != baseline_digest
        assert final_attempt.paired_decision() is None
        assert final_attempt.publication_blocker() == "No Critic decision is bound to the current report and evidence."
        final_attempt.evidence_history = orig_history
    assert final_attempt.digest() == baseline_digest
    assert final_attempt.paired_decision() is not None and final_attempt.publication_blocker() is None


async def test_final_attempt_without_reconciliation_still_retains_prior_reconciled_draft(runtime, sources):
    """When Attempt 1 reconciles and Attempt 2 does not, Attempt 2 has original_draft=None yet keeps Attempt 1's draft."""
    turn = {"n": 0}

    async def analyst(prompt, *, deps):
        turn["n"] += 1
        if turn["n"] == 1:
            draft, _, _ = await run12_draft(prompt, deps)
            return SimpleNamespace(output=draft)
        ctx = SimpleNamespace(deps=deps)
        fresh_refs = [
            (await measure(ctx, "sum", table="Sales", column="amount"))["report_refs"][0],
            (await measure(ctx, "sum", table="Sales", column="cost"))["report_refs"][0],
            (await measure(ctx, "row_count", table="Sales"))["report_refs"][0],
        ]
        labels = ("First", "Second", "Third")
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=fresh_refs,
            obligations=obligations_for_prompt(prompt, fresh_refs),
            final_report_markdown=" ".join(f"{label} [[{ref}]]." for label, ref in zip(labels, fresh_refs, strict=True)),
            hypothesis_validation="Clean retry.",
            validation_notes=["Clean retry note."],
        ))

    runtime.analyst.side_effect = analyst
    critic_two_calls = 0

    def critic_two(prompt):
        nonlocal critic_two_calls
        critic_two_calls += 1
        ev = evidence_check_responses_for(json.loads(prompt))
        if critic_two_calls == 1:
            return SimpleNamespace(output=CriticReport(approved=False, score=0.3, findings=[], revision_instructions="Retry.", evidence_check_responses=ev))
        return SimpleNamespace(output=CriticReport(approved=True, presentation_approved=True, score=0.9, findings=[], evidence_check_responses=ev))

    runtime.critic.side_effect = critic_two

    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    final_attempt = last_attempt(runtime)
    assert final_attempt.original_draft is None
    assert len(final_attempt.evidence_history) == 1
    snap1 = final_attempt.evidence_history[0]
    assert snap1.attempt_number == 1 and isinstance(snap1.original_draft_json, str)
    rec1, = reconciliations(final_attempt)
    assert rec1["attempt"] == 1
    assert AnalystDraft.model_validate_json(snap1.original_draft_json).selected_evidence == rec1["original_selected_evidence"]


# ---------------------------------------------------------------------------
# 3. Valid reconciliation (unit level)
# ---------------------------------------------------------------------------

async def test_unit_run12_shape_reconciles_and_then_passes_every_independent_check():
    w = await build_world()
    draft = make_draft(w, selected=[w.prof_rows, w.prof_amount, w.prof_cost, w.amount])
    with pytest.raises(CompilationError, match=MISSING_SELECTION.format(field="obligation Q1 evidence_refs")):
        compile_report(draft, w.ledger, OBLIGATIONS)
    reconciled, audit = reconcile(w, draft)
    assert reconciled.selected_evidence == [w.amount, w.cost]
    assert audit["added"] == [{"ref": w.cost, "cited_in": ["final_report_markdown", "obligation Q1 evidence_refs"]}]
    assert [item["ref"] for item in audit["pruned"]] == [w.prof_rows, w.prof_amount, w.prof_cost]
    assert issues(w, reconciled) == []
    # Without pruning, adding the cited refs alone would still fail narrative coverage.
    naive = draft.model_copy(update={"selected_evidence": [w.prof_rows, w.prof_amount, w.prof_cost, w.amount, w.cost]})
    assert issues(w, naive) == [TextIssue.COVERAGE]


async def test_unit_every_citation_location_triggers_addition_in_first_appearance_order():
    w = await build_world()
    draft = make_draft(
        w, selected=[w.rows], md=f"Amount [[{w.amount}]].", hypothesis=f"Cost [[{w.cost}]].",
        limits=[f"Units [[{w.units_optional}]]."], obligation_refs=[w.amount, w.cost],
        charts=[DraftChart(chart_type="bar", evidence_refs=[w.prof_rows])],
    )
    _, audit = reconcile(w, draft)
    assert [(a["ref"], a["cited_in"]) for a in audit["added"]] == [
        (w.amount, ["final_report_markdown", "obligation Q1 evidence_refs"]),
        (w.cost, ["hypothesis_validation", "obligation Q1 evidence_refs"]),
        (w.units_optional, ["material_limitations"]),
    ]
    assert audit["pruned"] == []


async def test_unit_verified_measurement_is_eligible_in_narrative_and_obligations():
    w = await build_world()
    ok = make_draft(w, selected=[w.amount, w.cost], md=f"Amount [[{w.amount}]]. Cost [[{w.cost}]]. Units [[{w.units_optional}]].")
    reconciled, audit = reconcile(w, ok)
    assert reconciled.selected_evidence == [w.amount, w.cost, w.units_optional] and issues(w, reconciled) == []

    ob_draft = make_draft(
        w, selected=[w.amount, w.cost],
        md=f"Amount [[{w.amount}]]. Cost [[{w.cost}]]. Units [[{w.units_optional}]].",
        obligation_refs=[w.amount, w.units_optional],
    )
    reconciled_ob, audit_ob = reconcile(w, ob_draft)
    assert audit_ob is not None and reconciled_ob.selected_evidence == [w.amount, w.cost, w.units_optional]
    assert issues(w, reconciled_ob) == []


async def test_unit_idempotent_and_deterministic():
    w = await build_world()
    draft = make_draft(w, selected=[w.prof_rows, w.prof_amount, w.amount])
    first = reconcile(w, draft)
    assert first == reconcile(w, draft) and first[1] is not None
    assert reconcile(w, first[0]) == (first[0], None)
    again, audit = reconcile(w, first[0])
    assert again is first[0] and audit is None


async def test_unit_audit_integrity_original_untouched_and_only_selection_changes():
    w = await build_world()
    draft = make_draft(w, selected=[w.prof_rows, w.amount])
    frozen = draft.model_dump_json()
    reconciled, audit = reconcile(w, draft)
    assert draft.model_dump_json() == frozen and reconciled is not draft
    assert audit["before"] == draft_digest(draft) == _digest(draft)
    assert audit["after"] == draft_digest(reconciled) == _digest(reconciled)
    assert audit["original_selected_evidence"] == draft.selected_evidence and audit["status"] == "applied"
    assert audit["stage"] == STAGE
    changed = {k for k in draft.model_dump() if draft.model_dump()[k] != reconciled.model_dump()[k]}
    assert changed == {"selected_evidence"}
    assert set(audit) == {"stage", "before", "after", "original_selected_evidence", "added", "pruned", "status"}
    assert json.loads(json.dumps(audit)) == audit


# ---------------------------------------------------------------------------
# 4. Invalid, ambiguous and ineligible references: abstain entirely, diagnose exactly
# ---------------------------------------------------------------------------

def bad_ref_cases(w):
    legacy_key = w.keys["legacy_prof_rows"]
    cost_key = next(k for k, r in w.ledger.records.items() if r.source == "measurement" and r.spec.column == "cost")
    return {
        "whitespace": (f" {w.cost}", "obligation", "surrounding whitespace"),
        "casing": (w.cost.upper(), "obligation", "casing differs from the exact current report_ref"),
        "raw_id": (cost_key, "obligation", "Raw evidence_id keys are not citable"),
        "bare_count_ref": (evidence_ref(legacy_key), "obligation", "Whole-frame count evidence requires an explicit"),
        "typed_suffix": (w.cost + ":count", "obligation", "Typed measurement report_refs must be cited exactly"),
        "positional": ("1", "obligation", "Positional numeric markers are not valid"),
        "bracketed": (f"[[{w.cost}]]", "obligation", "must be a bare report_ref without"),
        "unknown": ("ev:NOTAREALREFERENCE", "obligation", "does not identify selected current evidence"),
    }


@pytest.mark.parametrize("name", ["whitespace", "casing", "raw_id", "bare_count_ref", "typed_suffix",
                                  "positional", "bracketed", "unknown"])
async def test_unit_malformed_reference_in_obligation_blocks_all_repair(name):
    w = await build_world()
    ref, _, message = bad_ref_cases(w)[name]
    draft = make_draft(w, selected=[w.prof_rows, w.amount], obligation_refs=[w.amount, ref])
    assert reconcile(w, draft) == (draft, None)
    with pytest.raises(CompilationError, match=message):
        compile_report(draft, w.ledger, OBLIGATIONS)


@pytest.mark.parametrize("name,narrative,message", [
    ("nested_marker", "Cost [[[{cost}]]].", "Malformed evidence marker in final_report_markdown"),
    ("open_marker", "Cost [[broken", "Malformed evidence marker in final_report_markdown"),
    ("unbracketed", "Cost {cost}.", "Unbracketed evidence reference token in final_report_markdown"),
    ("positional", "Cost [[1]].", "Positional numeric markers are not valid in final_report_markdown"),
    ("whitespace", "Cost [[ {cost} ]].", "surrounding whitespace"),
    ("casing", "Cost [[{COST}]].", "casing differs from the exact current report_ref"),
])
async def test_unit_malformed_narrative_marker_blocks_all_repair(name, narrative, message):
    w = await build_world()
    text = f"Amount [[{w.amount}]]. " + narrative.format(cost=w.cost, COST=w.cost.upper())
    draft = make_draft(w, selected=[w.prof_rows, w.amount], md=text, obligation_refs=[w.amount])
    assert reconcile(w, draft) == (draft, None)
    with pytest.raises(CompilationError, match=message):
        compile_report(draft, w.ledger, OBLIGATIONS)


async def test_unit_a_malformed_reference_prevents_partial_repair_of_valid_ones():
    w = await build_world()
    draft = make_draft(w, selected=[w.prof_rows, w.amount], md=f"Amount [[{w.amount}]]. Cost [[{w.cost}]]. Bad [[ {w.rows}]].",
                       obligation_refs=[w.amount, w.cost])
    out, audit = reconcile(w, draft)
    assert out is draft and audit is None and out.selected_evidence == [w.prof_rows, w.amount]


async def test_unit_historical_and_other_attempt_references_are_never_authorized():
    w, old = await build_world(), await build_world()
    assert w.ledger.attempt_id != old.ledger.attempt_id and w.cost != old.cost
    draft = make_draft(w, selected=[w.amount], md=f"Amount [[{w.amount}]]. Cost [[{old.cost}]].",
                       obligation_refs=[w.amount, old.cost])
    assert reconcile(w, draft) == (draft, None)
    with pytest.raises(CompilationError, match="A reference in obligation Q1 evidence_refs does not identify selected current evidence."):
        compile_report(draft, w.ledger, OBLIGATIONS)
    selected = make_draft(w, selected=[old.cost], obligation_refs=[w.amount])
    assert reconcile(w, selected) == (selected, None)
    with pytest.raises(CompilationError, match="Selection lacks matching current aggregate evidence."):
        compile_report(selected, w.ledger, OBLIGATIONS)


async def test_unit_non_publishable_evidence_is_never_added_or_concealed():
    w = await build_world()
    python = evidence_ref(w.ledger.add(Evidence("python", "computed", scalar=1)))
    failed = evidence_ref((await measure(w.ctx, "sum", table="Sales", column="absent"))["evidence_id"])
    undefined_row = await measure(w.ctx, "mean", table="Sales", column="void")
    invalid = evidence_ref((await measure(w.ctx, "event_rate", table="Sales"))["evidence_id"])
    assert undefined_row["status"] == "undefined"
    undefined = evidence_ref(undefined_row["evidence_id"])
    expected = {python: "Exploratory Python evidence cannot be cited", failed: "Non-publishable measurement evidence",
                undefined: "Non-publishable measurement evidence", invalid: "Non-publishable measurement evidence"}
    for ref, message in expected.items():
        draft = make_draft(w, selected=[w.prof_rows, w.amount], obligation_refs=[w.amount, ref])
        assert reconcile(w, draft) == (draft, None)
        with pytest.raises(CompilationError, match=message):
            compile_report(draft, w.ledger, OBLIGATIONS)


async def test_unit_analytical_duplicates_abstain_but_duplicate_chart_refs_do_not():
    w = await build_world()
    dup_selection = make_draft(w, selected=[w.prof_rows, w.amount, w.amount])
    dup_obligation = make_draft(w, selected=[w.amount], obligation_refs=[w.amount, w.cost, w.cost])
    dup_chart = make_draft(w, selected=[w.amount], charts=[DraftChart(chart_type="bar", evidence_refs=[w.cost, w.cost])])
    for draft, message in ((dup_selection, "Selected evidence references must be distinct."),
                           (dup_obligation, "Evidence references for obligation Q1 must be distinct.")):
        assert reconcile(w, draft) == (draft, None)
        with pytest.raises(CompilationError, match=message):
            compile_report(draft, w.ledger, OBLIGATIONS)
    reconciled, audit = reconcile(w, dup_chart)
    assert audit and reconciled.selected_evidence == [w.amount, w.cost]
    report = compile_report(reconciled, w.ledger, OBLIGATIONS)
    assert not report.charts and report.skipped_charts


async def test_unit_malformed_obligation_accounting_abstains():
    w = await build_world()
    dup_id = make_draft(w, selected=[w.prof_rows, w.amount])
    dup_id.obligations.append(dup_id.obligations[0].model_copy())
    assert reconcile(w, dup_id) == (dup_id, None)
    with pytest.raises(CompilationError, match=MISSING_SELECTION.format(field="obligation Q1 evidence_refs")):
        compile_report(dup_id, w.ledger, OBLIGATIONS)
    forced_dup = dup_id.model_copy(update={"selected_evidence": [w.amount, w.cost]})
    with pytest.raises(CompilationError, match="Duplicate obligation accounting for Q1."):
        compile_report(forced_dup, w.ledger, OBLIGATIONS)

    undeclared_summary = make_draft(w, selected=[w.prof_rows, w.amount], obligation_refs=[w.amount])
    undeclared_summary.obligations[0] = undeclared_summary.obligations[0].model_copy(
        update={"summary": f"Mentions [[{w.cost}]]."}
    )
    assert reconcile(w, undeclared_summary) == (undeclared_summary, None)
    forced = undeclared_summary.model_copy(update={"selected_evidence": [w.amount, w.cost]})
    with pytest.raises(CompilationError, match="Summary for obligation Q1 cites evidence absent from its evidence_refs."):
        compile_report(forced, w.ledger, OBLIGATIONS)


async def test_unit_ambiguous_reference_mapping_abstains(monkeypatch):
    w = await build_world()
    draft = make_draft(w, selected=[w.prof_rows, w.amount])
    constant = lambda _key: w.amount  # noqa: E731 - every issued key now claims the same reference
    monkeypatch.setattr(compiler, "evidence_ref", constant)
    monkeypatch.setattr(selection, "evidence_ref", constant)
    assert reconcile(w, draft) == (draft, None)
    with pytest.raises(CompilationError, match="Ambiguous evidence reference in the current attempt."):
        compile_report(draft, w.ledger, OBLIGATIONS)


@pytest.mark.parametrize("fault", ["attempt_id", "record_fingerprint", "ledger_fingerprint"])
async def test_unit_provenance_mismatch_abstains_even_when_other_repairs_are_valid(fault):
    w = await build_world()
    cost_key = next(k for k, r in w.ledger.records.items() if r.source == "measurement" and r.spec.column == "cost")
    if fault == "attempt_id":
        w.ledger.records[cost_key] = replace(w.ledger.records[cost_key], attempt_id="previous")
    elif fault == "record_fingerprint":
        w.ledger.records[cost_key] = replace(w.ledger.records[cost_key], fingerprint="changed")
    else:
        w.ledger.source_fingerprints["Sales"] = "changed"
    draft = make_draft(w, selected=[w.prof_rows, w.amount])
    assert reconcile(w, draft) == (draft, None)
    if fault == "ledger_fingerprint":  # Even the existing selection no longer matches the ledger's source binding.
        with pytest.raises(CompilationError, match="Selection lacks matching current aggregate evidence or an allowed"):
            compile_report(draft, w.ledger, OBLIGATIONS)
    else:
        with pytest.raises(CompilationError, match=MISSING_SELECTION.format(field="obligation Q1 evidence_refs")):
            compile_report(draft, w.ledger, OBLIGATIONS)
    forced = draft.model_copy(update={"selected_evidence": [w.amount, w.cost]})
    with pytest.raises(CompilationError, match="Selection lacks matching current aggregate evidence or an allowed"):
        compile_report(forced, w.ledger, OBLIGATIONS)


async def test_unit_an_ineligible_existing_selection_blocks_reconciliation():
    w = await build_world()
    w.ledger.records[w.keys["prof_rows"]] = replace(w.ledger.records[w.keys["prof_rows"]], fingerprint="changed")
    draft = make_draft(w, selected=[w.prof_rows, w.amount])
    assert reconcile(w, draft) == (draft, None)
    with pytest.raises(CompilationError, match="Selection lacks matching current aggregate evidence"):
        compile_report(draft, w.ledger, OBLIGATIONS)


# ---------------------------------------------------------------------------
# 5. Pruning is conservative
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("where", ["narrative", "hypothesis", "limitation", "obligation", "chart", "notes",
                                   "unsupported", "upper_note"])
async def test_unit_only_chart_mentions_allow_pruning_of_unused_profiler_selection(where):
    w = await build_world()
    mention = {"narrative": dict(md=f"Amount [[{w.amount}]]. Cost [[{w.cost}]]. Rows [[{w.prof_rows}]]."),
               "hypothesis": dict(hypothesis=f"Rows [[{w.prof_rows}]]."),
               "limitation": dict(limits=[f"Rows [[{w.prof_rows}]]."]),
               "obligation": dict(obligation_refs=[w.amount, w.cost, w.prof_rows]),
               "chart": dict(charts=[DraftChart(chart_type="bar", evidence_refs=[w.prof_rows])]),
               "notes": dict(notes=[f"Considered {w.prof_rows}."]),
               "unsupported": dict(unsupported=[f"Checked {w.prof_rows}."]),
               "upper_note": dict(notes=[f"Considered {w.prof_rows.upper()}."])}[where]
    draft = make_draft(w, selected=[w.prof_rows, w.amount, w.cost], **mention)
    out, audit = reconcile(w, draft)
    if where == "chart":
        assert audit and audit["pruned"][0]["ref"] == w.prof_rows
        assert w.prof_rows not in out.selected_evidence
    else:
        assert w.prof_rows in out.selected_evidence and (audit is None or audit["pruned"] == [])


async def test_unit_percent_citation_keeps_the_sibling_count_selection():
    w = await build_world()
    percent = w.legacy_prof_rows.replace(":count", ":percent")
    draft = make_draft(w, selected=[w.legacy_prof_rows, percent, w.amount, w.cost],
                       md=f"Amount [[{w.amount}]]. Cost [[{w.cost}]]. Share [[{percent}]].")
    out, audit = reconcile(w, draft)
    assert audit is None and out.selected_evidence == [w.legacy_prof_rows, percent, w.amount, w.cost]
    assert issues(w, out) == [TextIssue.COVERAGE]


async def test_unit_measurements_are_never_pruned_required_or_optional():
    w = await build_world()
    draft = make_draft(w, selected=[w.rows, w.units_optional, w.prof_rows, w.amount], obligation_refs=[w.amount, w.cost])
    out, audit = reconcile(w, draft)
    assert out.selected_evidence == [w.rows, w.units_optional, w.amount, w.cost]
    assert [a["ref"] for a in audit["pruned"]] == [w.prof_rows] and [a["ref"] for a in audit["added"]] == [w.cost]
    # The unreferenced measurements remain: the existing coverage gate routes them to targeted correction.
    assert issues(w, out) == [TextIssue.COVERAGE]


async def test_unit_tampered_profiler_evidence_is_kept_so_the_defect_stays_visible():
    w = await build_world()
    record = w.ledger.records[w.keys["prof_amount"]]
    w.ledger.records[w.keys["prof_amount"]] = replace(record, result=record.result.model_copy(update={"valid": 0}))
    draft = make_draft(w, selected=[w.prof_amount, w.prof_rows, w.amount, w.cost])
    out, audit = reconcile(w, draft)
    assert [a["ref"] for a in audit["pruned"]] == [w.prof_rows]
    assert w.prof_amount in out.selected_evidence
    found = issues(w, out)
    assert "Claim 1 differs from the current verified scalar measurement." in found and TextIssue.COVERAGE in found


async def test_unit_changed_source_frames_disable_pruning():
    w = await build_world()
    draft = make_draft(w, selected=[w.prof_rows, w.amount, w.cost])
    out, audit = reconcile(w, draft, frames={"Sales": FRAME.iloc[:2]})
    assert (out, audit) == (draft, None)
    changed = FRAME.copy()
    changed.loc[0, "cost"] = 99
    assert reconcile(w, draft, frames={"Sales": changed}) == (draft, None)
    assert reconcile(w, draft, frames={}) == (draft, None)


async def test_unit_pruning_that_would_empty_the_selection_is_declined():
    w = await build_world()
    draft = make_draft(w, selected=[w.prof_rows, w.prof_amount], md="No citations.", obligation_refs=[])
    assert reconcile(w, draft) == (draft, None)
    assert issues(w, draft) == [TextIssue.COVERAGE]  # The unreferenced selections stay visible to the existing gates.


async def test_unit_reconciliation_never_creates_text_or_changes_obligation_accounting():
    w = await build_world()
    draft = make_draft(w, selected=[w.prof_rows, w.amount], status="infeasible")
    out, audit = reconcile(w, draft)
    assert audit is not None and out.obligations == draft.obligations and out.obligations[0].status == "infeasible"
    assert out.final_report_markdown == draft.final_report_markdown and out.material_limitations == draft.material_limitations
    assert ("Analytical obligation Q1 is reported infeasible; all original CDO obligations must be resolved for publication."
            in issues(w, out))
