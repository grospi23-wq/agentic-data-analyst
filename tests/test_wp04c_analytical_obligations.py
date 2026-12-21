"""WP04C regression tests: structured CDO obligation accounting, evidence binding, revision integrity, and retry protection."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

import agents
import missions
from execution_backend import LocalExecBackend
from lib.report_compiler import CompilationError, compile_report, evidence_ref
from lib.revision import apply_correction, correction_request, revision_diff
from lib.validation import Attempt, TextIssue, check_claims, immutable_blocker, obligations_for
from schema import (
    AnalystDraft, CriticalFinding, CriticReport, DraftCorrection, DraftObligation,
)
from test_mission_reliability import (  # noqa: F401
    corrupt_compiled, draft_for, obligations_for_prompt, run_route, runtime, sources,
)
from test_scalar_measurements import context, measure
from test_targeted_revision import answer
from test_validation_integrity import row_key


# ---------------------------------------------------------------------------
# 1. Stable obligation identity
# ---------------------------------------------------------------------------

def test_obligations_for_produces_stable_ids_and_scopes_cross_sheet_hypothesis():
    single = obligations_for(["What drives sales?", "  ", "Which columns are keys?"], "Sales vary by cost.", "", "separate")
    assert [(o.obligation_id, o.kind, o.prompt) for o in single] == [
        ("H_business", "business_hypothesis", "Sales vary by cost."),
        ("Q1", "primary_question", "What drives sales?"),
        ("Q2", "primary_question", "Which columns are keys?"),
    ]
    joined = obligations_for(["Compare regions."], "Sales vary.", "West leads East.", "both")
    assert [o.obligation_id for o in joined] == ["H_business", "H_cross_sheet", "Q1"]
    # Cross-sheet hypothesis is omitted in separate mode or when N/A.
    assert [o.obligation_id for o in obligations_for(["Q?"], "H.", "Ignored in separate.", "separate")] == ["H_business", "Q1"]
    for na in ("", "   ", "N/A", "na", "None", "Not Applicable"):
        assert [o.obligation_id for o in obligations_for(["Q?"], "H.", na, "joined")] == ["H_business", "Q1"]


# ---------------------------------------------------------------------------
# 2. Positive end-to-end: quantitative + qualitative obligations (no forced quantitative tool call)
# ---------------------------------------------------------------------------

async def test_complete_accounting_supports_qualitative_questions_and_compiles_in_canonical_order(sources, runtime):
    runtime.auto_obligations = False
    runtime.multi.return_value.output.primary_questions = [
        "What is total sales amount?",
        "Which columns act as identifiers versus measures?",
    ]

    async def analyst(prompt, *, deps):
        assert "\nRequired analytical obligations: " in prompt
        total = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        ref = total["report_refs"][0]
        # Submit obligations intentionally out of order; Q2 is purely qualitative (evidence_refs=[]).
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[ref],
            obligations=[
                DraftObligation(
                    obligation_id="Q2",
                    status="answered",
                    evidence_refs=[],
                    summary="Identifier and measure roles are distinguished from schema context without averaging keys.",
                ),
                DraftObligation(
                    obligation_id="Q1",
                    status="answered",
                    evidence_refs=[ref],
                    summary=f"Total sales amount is verified by [[{ref}]].",
                ),
                DraftObligation(
                    obligation_id="H_cross_sheet",
                    status="answered",
                    evidence_refs=[ref],
                    summary=f"Cross-sheet comparison is scoped to [[{ref}]].",
                ),
                DraftObligation(
                    obligation_id="H_business",
                    status="answered",
                    evidence_refs=[ref],
                    summary=f"Business hypothesis evaluated using [[{ref}]].",
                ),
            ],
            unsupported_claims=[],
            material_limitations=[],
            validation_notes=["Verified total sales amount."],
            hypothesis_validation=f"Scoped assessment [[{ref}]].",
            final_report_markdown=f"Verified sales total [[{ref}]].",
            charts=[],
        ))

    runtime.analyst.side_effect = analyst
    result = await run_route("multi", sources)
    assert result["validation_status"] == "scoped_checks_passed"
    assert result["presentation_status"] == "generated", result["reason"]
    reviewed = json.loads(runtime.critic.await_args.args[0])
    assert [o["obligation_id"] for o in reviewed["obligations"]] == ["H_business", "H_cross_sheet", "Q1", "Q2"]
    assert [o["obligation_id"] for o in reviewed["report"]["obligations"]] == ["H_business", "H_cross_sheet", "Q1", "Q2"]
    by_id = {o["obligation_id"]: o for o in reviewed["report"]["obligations"]}
    assert by_id["Q1"]["claim_refs"] == [1] and "[[1]]" in by_id["Q1"]["summary"]
    assert by_id["Q2"]["claim_refs"] == [] and by_id["Q2"]["status"] == "answered"
    assert by_id["Q1"]["prompt"] == "What is total sales amount?"


# ---------------------------------------------------------------------------
# 3. Negative: omitted obligations block before Critic, and can recover on retry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("route,omit_id", [("csv", "Q2"), ("csv", "H_business"), ("multi", "H_cross_sheet")])
async def test_omitted_obligation_blocks_before_critic(route, omit_id, sources, runtime):
    runtime.auto_obligations = False
    runtime.single.return_value.output.primary_questions = ["Q one?", "Q two?"]
    runtime.multi.return_value.output.primary_questions = ["Q one?", "Q two?"]

    async def analyst(prompt, *, deps):
        ref = evidence_ref(row_key(deps)) + ":count"
        all_obs = [ob for ob in obligations_for_prompt(prompt, [ref]) if ob.obligation_id != omit_id]
        return SimpleNamespace(output=draft_for(ref, "Coverage", obligations=all_obs))

    runtime.analyst.side_effect = analyst
    result = await run_route(route, sources)
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed"
    assert result["critic_decision"] == "unavailable"
    assert f"Missing analytical obligation accounting for: {omit_id}." == result["reason"]


async def test_omitted_obligation_recovers_on_retry(sources, runtime):
    runtime.auto_obligations = False
    runtime.single.return_value.output.primary_questions = ["Q one?", "Q two?"]
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        ref = evidence_ref(row_key(deps)) + ":count"
        all_obs = obligations_for_prompt(prompt, [ref])
        if len(prompts) == 1:
            all_obs = [ob for ob in all_obs if ob.obligation_id != "Q2"]
        return SimpleNamespace(output=draft_for(ref, "Coverage", obligations=all_obs))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 2
    assert result["presentation_status"] == "generated", result["reason"]
    diag2 = json.loads(prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    assert "Missing analytical obligation accounting for: Q2." in diag2["check_failures"]


# ---------------------------------------------------------------------------
# 4. Unresolved vs infeasible obligations: distinct diagnostics, both block publication
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status,expected_phrase", [
    ("unresolved", "Analytical obligation Q2 is unresolved."),
    ("infeasible", "Analytical obligation Q2 is reported infeasible; all original CDO obligations must be resolved for publication."),
])
async def test_unresolved_and_infeasible_obligations_block_without_partial_publication(status, expected_phrase, sources, runtime):
    runtime.auto_obligations = False
    runtime.single.return_value.output.primary_questions = ["What is row count?", "What is causal discount lift?"]

    async def analyst(prompt, *, deps):
        ref = evidence_ref(row_key(deps)) + ":count"
        obs = obligations_for_prompt(prompt, [ref])
        updated = [
            ob.model_copy(update={"status": status, "evidence_refs": [], "summary": "Cannot establish from data."})
            if ob.obligation_id == "Q2" else ob
            for ob in obs
        ]
        return SimpleNamespace(output=draft_for(ref, "Coverage", obligations=updated))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    # Neither model-asserted status triggers immutable_blocker early termination, and neither publishes partially.
    assert runtime.analyst.await_count == 4
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed"
    assert result["pptx_path"] is None
    assert result["reason"] == expected_phrase


# ---------------------------------------------------------------------------
# 5. Evidence binding, schema closedness, and tampering defense-in-depth
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_field", ["kind", "prompt", "claim_refs"])
def test_draft_obligation_forbids_application_owned_fields(bad_field):
    data = {"obligation_id": "Q1", "status": "answered", "evidence_refs": [], "summary": "Done.", bad_field: "x"}
    with pytest.raises(ValidationError, match="extra_forbidden"):
        DraftObligation.model_validate(data)


@pytest.mark.parametrize("fault", ["unknown_id", "duplicate_id", "duplicate_ref", "unselected_ref", "python_ref", "malformed_marker"])
async def test_invalid_obligation_bindings_fail_compilation(fault):
    ctx = context(pd.DataFrame({"amount": [2, 5]}), "Sales")
    ctx.deps.executor = LocalExecBackend()
    ref, = (await measure(ctx, "sum", table="Sales", column="amount"))["report_refs"]
    other, = (await measure(ctx, "row_count", table="Sales"))["report_refs"]
    py = json.loads(await agents.execute_python_analysis(ctx, "1 + 1"))
    obs = obligations_for(["Total sales?"], "Sales exist.")

    items = [
        DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref], summary="Supported."),
        DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref], summary="Supported."),
    ]
    if fault == "unknown_id":
        items.append(DraftObligation(obligation_id="Q99", status="answered", evidence_refs=[ref], summary="Extra."))
    elif fault == "duplicate_id":
        items.append(items[1])
    elif fault == "duplicate_ref":
        items[1] = items[1].model_copy(update={"evidence_refs": [ref, ref]})
    elif fault == "unselected_ref":
        items[1] = items[1].model_copy(update={"evidence_refs": [other]})
    elif fault == "python_ref":
        items[1] = items[1].model_copy(update={"evidence_refs": [evidence_ref(py["evidence_id"])]})
    elif fault == "malformed_marker":
        items[1] = items[1].model_copy(update={"summary": "Broken [[marker."})

    draft = draft_for(ref, "Sales", obligations=items)
    with pytest.raises(CompilationError):
        compile_report(draft, ctx.deps.evidence, obs)


async def test_tampered_compiled_obligations_fail_validation_and_invalidate_digest(sources, runtime, monkeypatch):
    runtime.auto_obligations = False

    async def analyst(prompt, *, deps):
        ref = evidence_ref(row_key(deps)) + ":count"
        return SimpleNamespace(output=draft_for(ref, "Coverage", obligations=obligations_for_prompt(prompt, [ref])))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated"
    attempt = runtime.validate.call_args.args[0]
    assert attempt.paired_decision() is not None and attempt.publication_blocker() is None

    # Mutating a compiled obligation prompt or status invalidates both structural_blocker and paired_decision.
    original_prompt = attempt.report.obligations[0].prompt
    attempt.report.obligations[0].prompt = "Altered question?"
    assert attempt.structural_blocker() is not None and attempt.paired_decision() is None
    attempt.report.obligations[0].prompt = original_prompt
    assert attempt.publication_blocker() is None

    attempt.report.obligations[0].status = "unresolved"
    assert attempt.structural_blocker() is not None and attempt.paired_decision() is None


# ---------------------------------------------------------------------------
# 6. Targeted text correction & revision diff for obligations
# ---------------------------------------------------------------------------

async def test_targeted_correction_repairs_literal_digits_in_obligation_summary(sources, runtime):
    runtime.auto_obligations = False

    async def analyst(prompt, *, deps):
        ref = evidence_ref(row_key(deps)) + ":count"
        obs = obligations_for_prompt(prompt, [ref])
        obs[0] = obs[0].model_copy(update={"summary": f"1. Verified population [[{ref}]]."})
        return SimpleNamespace(output=draft_for(ref, "Coverage", obligations=obs))

    def correct(prompt, **kwargs):
        req = json.loads(prompt)
        assert "obligation-0/0" in req["targets"]
        return SimpleNamespace(output=DraftCorrection.model_validate(answer(req)))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    runtime.correction.assert_awaited_once()
    runtime.critic.assert_awaited_once()
    change, = result["revision_history"]
    assert change["status"] == "validated"
    assert "removed_obligations" in change and "added_obligations" in change


async def test_revision_diff_ignores_unchanged_obligations_across_attempts_and_flags_swaps():
    frame = pd.DataFrame({"amount": [2, 5], "cost": [1, 4]})
    first, second = context(frame, "Sales"), context(frame.copy(), "Sales")
    a1, = (await measure(first, "sum", table="Sales", column="amount"))["report_refs"]
    a2, = (await measure(second, "sum", table="Sales", column="amount"))["report_refs"]
    c2, = (await measure(second, "sum", table="Sales", column="cost"))["report_refs"]

    ob1 = [DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[a1], summary=f"Total [[{a1}]].")]
    ob2_same = [DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[a2], summary=f"Total [[{a2}]].")]
    ob2_swapped = [DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[c2], summary=f"Cost [[{c2}]].")]

    d1 = draft_for(a1, "Total", obligations=ob1)
    d2_same = draft_for(a2, "Total", obligations=ob2_same)
    d2_swapped = draft_for(c2, "Total", obligations=ob2_swapped)

    assert "removed_obligations" not in revision_diff(d1, d2_same, first.deps.evidence, second.deps.evidence)
    diff = revision_diff(d1, d2_swapped, first.deps.evidence, second.deps.evidence)
    assert "removed_obligations" in diff and "added_obligations" in diff


# ---------------------------------------------------------------------------
# 7. Substantive obligation protection vs optional finding withdrawal across retries
# ---------------------------------------------------------------------------

async def test_optional_exploratory_finding_can_be_withdrawn_while_mandatory_obligation_stays_protected(sources, runtime):
    runtime.auto_obligations = False
    calls = {"n": 0}

    async def analyst(prompt, *, deps):
        calls["n"] += 1
        ctx = SimpleNamespace(deps=deps)
        # Mandatory measurement supporting Q1 & H_business.
        mandatory = await measure(ctx, "sum", table="Sales", column="amount", required=True)
        m_ref = mandatory["report_refs"][0]
        obs = obligations_for_prompt(prompt, [m_ref])
        if calls["n"] == 1:
            # Optional exploratory side finding (required=False), NOT bound to an obligation.
            optional = await measure(ctx, "mean", table="Sales", column="cost", required=False)
            o_ref = optional["report_refs"][0]
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[m_ref, o_ref],
                obligations=obs,
                unsupported_claims=[],
                material_limitations=[],
                validation_notes=["Measured sales total and optional mean cost."],
                hypothesis_validation=f"Sales total [[{m_ref}]].",
                final_report_markdown=f"Sales total [[{m_ref}]]. Optional side note [[{o_ref}]].",
                charts=[],
            ))
        # Attempt 2 legitimately withdraws the optional finding per Critic feedback while preserving mandatory Q1.
        return SimpleNamespace(output=draft_for(m_ref, "Sales total", obligations=obs))

    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.4, findings=[],
                revision_instructions="Withdraw the off-topic optional cost side note.",
            ))
        payload = json.loads(prompt)
        # Revision diff clearly shows the withdrawn optional finding while obligations remain intact.
        assert "removed_obligations" not in payload["revisions"][-1]
        return SimpleNamespace(output=CriticReport(approved=True, score=0.85, findings=[]))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert calls["n"] == 2 and critic_calls == 2
    assert result["presentation_status"] == "generated", result["reason"]


# ---------------------------------------------------------------------------
# 8. Critic semantic judgment preserved (evidence_refs alone never prove adequacy)
# ---------------------------------------------------------------------------

async def test_critic_can_reject_inadequate_obligation_evidence_despite_valid_refs(sources, runtime):
    runtime.auto_obligations = False

    async def analyst(prompt, *, deps):
        # Cites only trivial profiler row count for an analytical question.
        ref = evidence_ref(row_key(deps)) + ":count"
        return SimpleNamespace(output=draft_for(ref, "Row count only", obligations=obligations_for_prompt(prompt, [ref])))

    runtime.analyst.side_effect = analyst
    runtime.critic.return_value.output = CriticReport(
        approved=False,
        score=0.2,
        findings=[
            CriticalFinding(
                finding_type="inadequate_obligation_evidence",
                affected_insight="Q1",
                reason="Row count does not answer how sales vary.",
                severity="block",
            ),
        ],
        structural_failures=["Q1 lacks relevant sales evidence."],
        revision_instructions="Measure sales variation directly.",
    )
    result = await run_route("csv", sources)
    assert result["validation_status"] == "scoped_checks_passed"
    assert result["critic_decision"] == "rejected"
    assert result["analysis_status"] == "rejected"
    assert result["pptx_path"] is None
    runtime.presentation.assert_not_called()

    # Also verify omitted_obligation finding_type is accepted by schema.
    finding = CriticalFinding(
        finding_type="omitted_obligation", affected_insight="Q2", reason="Missing.", severity="block",
    )
    assert finding.finding_type == "omitted_obligation"


# ---------------------------------------------------------------------------
# 9. Narrow verified undefined-ratio exception preserved without waiving obligations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("q1_status", ["unresolved", "answered"])
async def test_narrow_undefined_ratio_exception_preserves_obligation_boundary(q1_status, sources, runtime):
    runtime.auto_obligations = False
    pd.DataFrame({"team": ["East", "West"], "cost": [3, 1], "amount": [6, 0]}).to_csv(sources["csv"], index=False)

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        await measure(ctx, "ratio_of_sums", table="Sales",
                      numerator_column="cost", denominator_column="amount",
                      missing_policy="complete_pairs", ratio_scale="percent",
                      grouping={"columns": ["team"], "missing": "exclude"})
        ref = evidence_ref(row_key(deps)) + ":count"
        obs = obligations_for_prompt(prompt, [ref])
        if q1_status == "unresolved":
            obs = [
                ob.model_copy(update={"status": "unresolved", "evidence_refs": [], "summary": "Full ranking unavailable."})
                if ob.obligation_id == "Q1" else ob
                for ob in obs
            ]
        return SimpleNamespace(output=draft_for(ref, "Scoped finding", obligations=obs))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    if q1_status == "unresolved":
        runtime.critic.assert_not_called()
        assert result["validation_status"] == "failed" and result["pptx_path"] is None
        assert result["reason"] == "Analytical obligation Q1 is unresolved."
    else:
        assert result["presentation_status"] == "generated", result["reason"]
        assert "full group ranking is unavailable" in result["narrative"]


# ---------------------------------------------------------------------------
# 10. WP04C review refinements: summary-ref consistency, required=False guard,
#     uncompiled historical retry context, and value-free unknown-ID errors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("declared_kind", ["empty", "other_ref"])
async def test_obligation_summary_cannot_cite_evidence_absent_from_evidence_refs(declared_kind):
    ctx = context(pd.DataFrame({"revenue": [100, 250], "cost": [60, 120]}), "Sales")
    rev_ref, = (await measure(ctx, "sum", table="Sales", column="revenue"))["report_refs"]
    cost_ref, = (await measure(ctx, "sum", table="Sales", column="cost"))["report_refs"]
    obs = obligations_for(["What is total revenue?"], "Revenue exceeds cost.")

    declared = [] if declared_kind == "empty" else [cost_ref]
    draft = AnalystDraft(
        selected_evidence=[rev_ref, cost_ref],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[rev_ref, cost_ref],
                            summary=f"Revenue [[{rev_ref}]] exceeds cost [[{cost_ref}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=declared,
                            summary=f"Total revenue is [[{rev_ref}]]."),
        ],
        unsupported_claims=[], material_limitations=[], validation_notes=["Checked."],
        hypothesis_validation=f"Revenue [[{rev_ref}]] vs cost [[{cost_ref}]].",
        final_report_markdown=f"Revenue [[{rev_ref}]], cost [[{cost_ref}]].",
        charts=[],
    )
    with pytest.raises(CompilationError, match="absent from its evidence_refs"):
        compile_report(draft, ctx.deps.evidence, obs)

    # Also verify check_claims catches tampered compiled ObligationResponse whose summary cites an undeclared claim.
    valid_draft = draft.model_copy(update={
        "obligations": [
            draft.obligations[0],
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[rev_ref, cost_ref],
                            summary=f"Total revenue is [[{rev_ref}]]."),
        ],
    })
    compiled = compile_report(valid_draft, ctx.deps.evidence, obs)
    assert not check_claims(compiled, ctx.deps.evidence, ctx.frames, set(), obligations=obs)
    compiled.obligations[1].claim_refs = [2]  # summary cites [[1]], but claim_refs only declares [2]
    issues = check_claims(compiled, ctx.deps.evidence, ctx.frames, set(), obligations=obs)
    assert any("summary cites claims absent from its claim_refs" in i for i in issues)


async def test_optional_measurement_cannot_support_mandatory_obligation_and_recovers_with_required_true(sources, runtime):
    runtime.auto_obligations = False
    runtime.single.return_value.output.primary_questions = ["What is total sales revenue?"]
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        # Attempt 1 mistakenly measures Q1's revenue with required=False; Attempt 2 re-measures with required=True.
        rev = await measure(ctx, "sum", table="Sales", column="amount", required=len(prompts) > 1)
        rev_ref = rev["report_refs"][0]
        # Include an unrelated optional cost average (required=False) on Attempt 1 only, cited in narrative, not obligations.
        if len(prompts) == 1:
            opt_cost = await measure(ctx, "mean", table="Sales", column="cost", required=False)
            opt_ref = opt_cost["report_refs"][0]
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[rev_ref, opt_ref],
                obligations=obligations_for_prompt(prompt, [rev_ref]),
                unsupported_claims=[], material_limitations=[], validation_notes=["Measured sales."],
                hypothesis_validation=f"Sales total [[{rev_ref}]].",
                final_report_markdown=f"Sales total [[{rev_ref}]]. Optional side cost [[{opt_ref}]].",
                charts=[],
            ))
        return SimpleNamespace(output=draft_for(rev_ref, "Sales total", obligations=obligations_for_prompt(prompt, [rev_ref])))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 2
    assert result["presentation_status"] == "generated", result["reason"]
    diag2 = json.loads(prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    assert any("optional measurement (required=false)" in f for f in diag2["check_failures"])


async def test_uncompiled_obligation_responses_are_preserved_in_retry_context_after_compilation_error(sources, runtime):
    runtime.auto_obligations = False
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        total = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        ref = total["report_refs"][0]
        obs = [
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref],
                            summary=f"Sales vary with recorded total [[{ref}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref],
                            summary=f"Measured sales total [[{ref}]]."),
        ]
        if len(prompts) == 1:
            # Trigger CompilationError in final_report_markdown while obligations carry substantive draft work.
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[ref],
                obligations=obs,
                unsupported_claims=[], material_limitations=[], validation_notes=["Checked."],
                hypothesis_validation=f"Scoped [[{ref}]].",
                final_report_markdown=f"Total [[{ref}]] with typo [[ev:UNSELECTED]].",
                charts=[],
            ))
        return SimpleNamespace(output=draft_for(ref, "Verified total", obligations=obs))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 2
    assert result["presentation_status"] == "generated", result["reason"]
    rctx = json.loads(prompts[1].split("Previous attempt:\n")[1].split("\nMeasurements to repeat")[0])
    # Uncompiled AnalystOutput keeps obligations=[], while historical_draft_obligations preserves prior work.
    assert rctx["report"]["obligations"] == []
    hist_obs = rctx["historical_draft_obligations"]
    assert [o["obligation_id"] for o in hist_obs] == ["H_business", "Q1"]
    assert "Sales vary with recorded total" in hist_obs[0]["summary"]
    assert "not valid for citation" in rctx["historical_context_notice"]
    # Compiled Critic payload does not duplicate historical_draft_obligations.
    critic_payload = json.loads(runtime.critic.await_args.args[0])
    assert "historical_draft_obligations" not in critic_payload
    assert [o["obligation_id"] for o in critic_payload["report"]["obligations"]] == ["H_business", "Q1"]


async def test_unknown_obligation_id_is_not_echoed_in_errors(sources, runtime):
    runtime.auto_obligations = False
    secret_id = "SECRET_OBLIGATION_TOKEN_999"

    async def analyst(prompt, *, deps):
        ref = evidence_ref(row_key(deps)) + ":count"
        bad_obs = [
            *obligations_for_prompt(prompt, [ref]),
            DraftObligation(obligation_id=secret_id, status="answered", evidence_refs=[ref], summary="Extra."),
        ]
        return SimpleNamespace(output=draft_for(ref, "Coverage", obligations=bad_obs))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    runtime.critic.assert_not_called()
    assert result["validation_status"] == "failed"
    assert "unknown obligation_id" in result["reason"]
    assert secret_id not in result["reason"]

    # Also verify check_claims does not echo an unknown obligation_id from a tampered compiled output.
    ctx = context(pd.DataFrame({"amount": [2, 5]}), "Sales")
    ref, = (await measure(ctx, "sum", table="Sales", column="amount"))["report_refs"]
    obs = obligations_for(["Total sales?"], "Sales exist.")
    compiled = compile_report(
        draft_for(ref, "Sales", obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref], summary="Ok."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref], summary="Ok."),
        ]),
        ctx.deps.evidence,
        obs,
    )
    compiled.obligations[1].obligation_id = secret_id
    compiled.obligations[1].status = "unresolved"
    issues = check_claims(compiled, ctx.deps.evidence, ctx.frames, set(), obligations=obs)
    assert any("does not match the original CDO obligations" in i for i in issues)
    assert all(secret_id not in i for i in issues)

