"""Offline regression tests for targeted post-Critic revision and review continuity."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pandas as pd
import pytest
from pydantic import ValidationError
from pydantic_ai.providers.openai import OpenAIProvider

import agents
import missions
import lib.validation as validation
from lib.report_compiler import DRAFT_MARKER, compile_report, evidence_ref
from lib.revision import apply_post_critic_revision, plan_post_critic_revision
from lib.validation import Attempt, Review, obligations_for
from schema import (
    AnalystDraft, BlockingFindingResolution, CriticalFinding, CriticReport, DraftChart,
    DraftCorrection, DraftObligation, InsightScore, RevisionRewrite,
)
from test_mission_reliability import (  # noqa: F401
    draft_for, evidence_check_responses_for, run_route, runtime, sources,
)
from test_scalar_measurements import context, measure
from test_validation_integrity import row_key


@pytest.fixture
def synthetic_retail_csv(sources, runtime):
    """Sanitized synthetic dataset reproducing the structural shape of status + correlation findings."""
    with pd.ExcelWriter(sources["multi"]) as writer:
        pd.DataFrame({
            "status": ["Completed", "Completed", "Completed", "Voided", "Voided"],
            "group_name": ["Alpha", "Beta", "Alpha", "Alpha", "Beta"],
            "units": [10, 20, 15, 2, 1],
            "sales": [100, 300, 180, 0, 0],
            "profit": [40, 150, 72, 0, 0],
        }).to_excel(writer, sheet_name="Sales", index=False)
        pd.DataFrame({"note_id": [1, 2]}).to_excel(writer, sheet_name="Notes", index=False)
    multi = runtime.multi.return_value.output
    multi.analysis_mode = "separate"
    multi.joins_to_execute = []
    multi.per_sheet_plans[0].id_like_columns = []
    multi.per_sheet_plans[0].excluded_from_profiling = []
    return sources


async def _build_run17_shaped_draft(deps, strategy):
    """Create a structurally valid synthetic draft with obligations, chart, status and correlation lines."""
    ctx = SimpleNamespace(deps=deps)
    status_sales = await measure(
        ctx, "sum", table="Sales", column="sales",
        grouping={"columns": ["status"], "missing": "exclude"},
    )
    status_profit = await measure(
        ctx, "sum", table="Sales", column="profit",
        grouping={"columns": ["status"], "missing": "exclude"},
    )
    corr_us = await measure(ctx, "pearson", table="Sales", column="units", second_column="sales")
    corr_sp = await measure(ctx, "pearson", table="Sales", column="sales", second_column="profit")

    r_ss = status_sales["report_refs"][0]
    r_sp = status_profit["report_refs"][0]
    r_cu = corr_us["report_refs"][0]
    r_cs = corr_sp["report_refs"][0]

    obligations = obligations_for(
        strategy.primary_questions,
        strategy.business_hypothesis,
        getattr(strategy, "cross_sheet_hypothesis", ""),
        getattr(strategy, "analysis_mode", "separate"),
    )
    draft_obs = [
        DraftObligation(
            obligation_id=ob.obligation_id,
            status="answered",
            evidence_refs=[r_ss, r_sp] if idx == 0 else [r_cu, r_cs],
            summary=(
                f"Recorded sales and profit by status are concentrated in completed rows ([[{r_ss}]], [[{r_sp}]])."
                if idx == 0
                else f"Pairwise associations quantify co-movement across fields ([[{r_cu}]], [[{r_cs}]])."
            ),
        )
        for idx, ob in enumerate(obligations)
    ]

    narrative = "\n".join([
        "# Synthetic performance review",
        "",
        "## Overview",
        f"Status separates outcomes cleanly: voided orders carry no recorded sales or profit, while completed orders contain the economic activity in the table ([[{r_ss}]], [[{r_sp}]]).",
        "",
        "## Margin and association signals",
        f"Units are moderately associated with sales ([[{r_cu}]]), while sales and profit are tightly aligned ([[{r_cs}]]).",
        "",
        "## Implications",
        "Focus operational review on completed orders and review descriptive co-movement carefully.",
        "",
        "## Data limitations",
        "Correlations are descriptive associations only and do not establish causation.",
    ])

    return AnalystDraft(
        selected_evidence=[r_ss, r_sp, r_cu, r_cs],
        obligations=draft_obs,
        unsupported_claims=[],
        material_limitations=["Correlations are descriptive associations only and do not establish causation."],
        validation_notes=["Internal validation note excluded from targeted revision."],
        hypothesis_validation=f"Descriptive status and association evidence address the hypothesis ([[{r_ss}]]).",
        final_report_markdown=narrative,
        charts=[DraftChart(chart_type="bar", evidence_refs=[r_ss], group_series="measure")],
    )


def _run17_shaped_critic_rejection(payload: dict | None = None) -> CriticReport:
    """Sanitized Critic rejection matching Run 17 Attempt 1's structure, including mismatched insight_id."""
    return CriticReport(
        approved=False,
        score=0.84,  # Clamped to 0.30 by schema.py because of the block finding.
        structural_failures=[
            "The report overstates the scope of the voided-order finding by implying voided rows lack economic activity beyond recorded sales and profit columns."
        ],
        findings=[
            CriticalFinding(
                finding_type="missing_limitations",
                affected_insight="Margin and association signals / Implications",
                reason="Repeat the complete-pair scope caveat inline in the discussion section.",
                severity="warn",
            ),
            CriticalFinding(
                finding_type="weak_signal_overstatement",
                affected_insight="Units are moderately associated with sales, while sales and profit are tightly aligned.",
                reason="Keep correlation wording strictly associative rather than implying alignment beyond association.",
                severity="warn",
            ),
            CriticalFinding(
                finding_type="unsupported_claim",
                affected_insight="Voided orders carry no recorded sales or profit, while completed orders contain the economic activity in the table.",
                reason=(
                    "The evidence shows completed rows account for the recorded sales and profit in this table, "
                    "not that all underlying economic activity exists only in completed orders."
                ),
                severity="block",
            ),
        ],
        insight_scores=[
            InsightScore(
                insight_id="insight_1",
                insight_summary="Alpha and Beta product groups differ in total unit volume across the catalog.",
                statistical_strength=0.9,
                novelty_score=0.6,
                decision_leverage=0.7,
            ),
            InsightScore(
                insight_id="insight_2",
                insight_summary="Voided rows have zero recorded sales and profit while completed rows account for recorded totals.",
                statistical_strength=0.8,
                novelty_score=0.5,
                decision_leverage=0.7,
            ),
        ],
        required_rewrites=[
            RevisionRewrite(
                insight_id="insight_1",  # Deliberately mismatched (points to product groups, not voided orders).
                issue_type="hallucination",
                fix_instruction=(
                    "Revise the voided-order statement to state only that voided rows have zero recorded sales "
                    "and profit in this table; remove the broader claim about economic activity."
                ),
            ),
        ],
        revision_instructions=(
            "Revise the voided-order sentence to state only what the table records, and keep correlation "
            "framing explicitly associative."
        ),
        evidence_check_responses=evidence_check_responses_for(payload) if payload is not None else [],
    )


def _cf_a1_correction(request: dict) -> DraftCorrection:
    edits = []
    for target, task in request["targets"].items():
        refs = task["refs"]
        if task["severity"] == "block":
            edits.append({
                "target": target,
                "text": (
                    f"Status separates recorded monetary outcomes: voided rows have zero recorded sales and "
                    f"profit in this table, while completed rows account for recorded sales and profit "
                    f"([[{refs[0]}]], [[{refs[1]}]])."
                ),
            })
        else:
            edits.append({
                "target": target,
                "text": (
                    f"Pairwise correlations are strictly associative: units show a moderate association with "
                    f"sales ([[{refs[0]}]]), and sales and profit are strongly associated ([[{refs[1]}]])."
                ),
            })
    return DraftCorrection.model_validate({
        "base_digest": request["base_digest"],
        "reason": "Narrow status wording to recorded columns and keep correlation phrasing explicitly associative.",
        "edits": edits,
    })


# ---------------------------------------------------------------------------
# 1. End-to-end Run 17 Attempt 1 + CF-A1 localized post-Critic revision
# ---------------------------------------------------------------------------

async def test_localized_post_critic_revision_succeeds_without_full_regeneration(
    runtime, synthetic_retail_csv, monkeypatch
):
    compile_spy = Mock(wraps=missions.compile_report)
    calculate_spy = Mock(wraps=validation.calculate)
    monkeypatch.setattr(missions, "compile_report", compile_spy)
    monkeypatch.setattr(validation, "calculate", calculate_spy)

    captured_requests: list[dict] = []
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        return SimpleNamespace(output=draft)

    def correct(prompt, *, usage_limits):
        assert usage_limits.request_limit == 1 and usage_limits.tool_calls_limit == 0
        req = json.loads(prompt)
        captured_requests.append(req)
        return SimpleNamespace(output=_cf_a1_correction(req))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        if len(critic_payloads) == 1:
            assert "revision_resolution_request" not in payload
            return SimpleNamespace(output=_run17_shaped_critic_rejection(payload))
        res_req = payload["revision_resolution_request"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.88,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id=item["finding_id"],
                    resolved=True,
                    rationale="Revised line narrows status wording strictly to recorded sales and profit.",
                )
                for item in res_req["blocking_findings"]
            ],
            evidence_check_responses=evidence_check_responses_for(payload),
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)

    # Converged on Attempt 2 via targeted revision + fresh Critic 2, with ZERO full Analyst regeneration.
    assert result["presentation_status"] == "generated", result["reason"]
    assert result["analysis_status"] == "completed"
    assert result["critic_decision"] == "approved"
    assert result["critic_score"] == 0.88
    assert runtime.analyst.await_count == 1
    assert runtime.correction.await_count == 1
    assert runtime.critic.await_count == 2
    assert result["measurement_replay"] == []  # No retry replay or extra measurements needed.

    # Targeted request scoped strictly to the two matched lines (not unrelated lines or validation notes).
    req, = captured_requests
    assert req["mode"] == "post_critic_revision"
    assert sorted(req["targets"]) == ["report/3", "report/6"]
    assert "Internal validation note" not in json.dumps(req)
    assert "Focus operational review" not in json.dumps(req)
    assert len(req["evidence"]) == 4

    # Both compilations and independent frame recomputations ran (Attempt 1 + Attempt 2 revalidation).
    assert compile_spy.call_count == 2
    assert calculate_spy.call_count >= 8  # 4 claims recomputed independently on Attempt 1 and Attempt 2.
    before_draft, after_draft = [call.args[0] for call in compile_spy.call_args_list]
    assert after_draft.selected_evidence == before_draft.selected_evidence
    assert after_draft.charts == before_draft.charts
    assert after_draft.obligations == before_draft.obligations
    assert after_draft.material_limitations == before_draft.material_limitations
    assert after_draft.hypothesis_validation == before_draft.hypothesis_validation
    assert DRAFT_MARKER.findall(after_draft.final_report_markdown) == DRAFT_MARKER.findall(before_draft.final_report_markdown)
    assert "economic activity" not in after_draft.final_report_markdown
    assert "Focus operational review" in after_draft.final_report_markdown

    # Full audit trail preserved & bound into Critic 2's review payload and digest.
    rev, = result["revision_history"]
    assert rev["stage"] == "post_critic_revision"
    assert rev["attempt"] == 2
    assert rev["source_attempt"] == 1
    assert rev["source_draft_digest"] == req["base_digest"]
    assert rev["source_critic_score"] == 0.30
    assert rev["targeting_method"] == "exact_draft_text"
    assert rev["ignored_mismatched_insight_ids"] == ["insight_1"]
    assert rev["untouched_warnings"] == [{"finding_type": "missing_limitations", "reason": "no_draft_line_match"}]
    assert rev["status"] == "validated"
    assert rev["remaining_issues"] == ()
    assert len(rev["proposed_edits"]) == 2
    assert rev["before"] != rev["after"]

    # Critic 2 received the revised narrative, full revision audit entry, AND structured resolution checklist.
    assert critic_payloads[1]["revisions"] == json.loads(json.dumps([rev]))
    assert "economic activity" not in critic_payloads[1]["report"]["final_report_markdown"]
    res_req = critic_payloads[1]["revision_resolution_request"]
    assert res_req["source_attempt"] == 1
    assert res_req["revision_attempt"] == 2
    assert res_req["source_draft_digest"] == req["base_digest"]
    assert res_req["source_review_digest"] == rev["source_review_digest"]
    assert res_req["revised_draft_digest"] == rev["after"]
    assert [item["finding_id"] for item in res_req["blocking_findings"]] == ["BF1"]
    assert "economic activity" in res_req["blocking_findings"][0]["original_text"]
    assert "economic activity" not in res_req["blocking_findings"][0]["revised_text"]

    final_attempt = runtime.validate.call_args.args[0]
    assert final_attempt.original_draft is not None
    assert final_attempt.original_draft.model_dump_json() == before_draft.model_dump_json()
    assert final_attempt.paired_decision() is not None
    assert final_attempt.paired_decision().blocking_resolutions[0].finding_id == "BF1"
    assert final_attempt.review.digest != rev["source_review_digest"]

    # Complete original Attempt 1 rejection decision is retained in application-owned evidence_history & digest-bound.
    assert len(final_attempt.evidence_history) == 1
    att1_snap = final_attempt.evidence_history[0]
    assert att1_snap.review_digest == rev["source_review_digest"]
    assert att1_snap.review_decision_json is not None
    saved_orig_decision = CriticReport.model_validate_json(att1_snap.review_decision_json)
    assert saved_orig_decision.approved is False and saved_orig_decision.score == 0.30
    assert len(saved_orig_decision.findings) == 3

    # Tampering with original draft, resolution checklist, or retained original rejection invalidates bound review.
    saved_orig = final_attempt.original_draft
    final_attempt.original_draft = None
    assert final_attempt.paired_decision() is None and final_attempt.publication_blocker()
    final_attempt.original_draft = saved_orig
    assert final_attempt.publication_blocker() is None

    saved_res_req = final_attempt.revision_resolution_request
    final_attempt.revision_resolution_request = {**saved_res_req, "blocking_findings": []}
    assert final_attempt.paired_decision() is None and final_attempt.publication_blocker()
    final_attempt.revision_resolution_request = saved_res_req
    assert final_attempt.publication_blocker() is None

    from dataclasses import replace as dc_replace
    tampered_snap = dc_replace(att1_snap, review_decision_json=CriticReport(approved=True, score=0.9, findings=[]).model_dump_json())
    saved_history = final_attempt.evidence_history
    final_attempt.evidence_history = (tampered_snap,)
    assert final_attempt.paired_decision() is None and final_attempt.publication_blocker()
    final_attempt.evidence_history = saved_history
    assert final_attempt.publication_blocker() is None


# ---------------------------------------------------------------------------
# 2. Eligibility & unambiguous targeting negative controls
# ---------------------------------------------------------------------------

async def _sample_draft_and_report():
    df = pd.DataFrame({
        "status": ["Completed", "Completed", "Voided"],
        "units": [10, 20, 1],
        "sales": [100, 200, 0],
        "profit": [40, 80, 0],
    })
    ctx = context(df, "Sales")
    m1 = await measure(ctx, "sum", table="Sales", column="sales")
    m2 = await measure(ctx, "pearson", table="Sales", column="units", second_column="sales")
    r1, r2 = m1["report_refs"][0], m2["report_refs"][0]
    draft = AnalystDraft(
        selected_evidence=[r1, r2],
        obligations=[],
        unsupported_claims=[],
        material_limitations=["Correlations are descriptive only."],
        validation_notes=["Checked."],
        hypothesis_validation=f"Summary hypothesis line backed by totals ([[{r1}]]).",
        final_report_markdown="\n".join([
            "# Analysis",
            "## Section One",
            f"Completed orders contain the entire economic activity across all markets ([[{r1}]]).",
            f"Units drive sales growth directly across periods ([[{r2}]]).",
            "Uncited broad claim without any evidence reference attached.",
            "Repeated sentence appearing identically in two places for ambiguity testing.",
            "Repeated sentence appearing identically in two places for ambiguity testing.",
        ]),
        charts=[],
    )
    report = compile_report(draft, ctx.deps.evidence)
    return df, draft, report


@pytest.mark.parametrize("case", [
    "insight_id_only",
    "ambiguous_two_lines",
    "heading_only_block",
    "uncited_unsupported_claim",
    "unaligned_rewrite",
    "id_column_misuse",
    "missing_data_inflation",
    "outlier_misinterpretation",
    "omitted_obligation",
    "inadequate_obligation_evidence",
    "math_error_rewrite",
    "direction_error_rewrite",
    "new_measurement_requested",
    "stratification_requested",
    "chart_work_requested",
    "contradicts_data",
    "warn_only_rejection",
    "no_findings",
    "extra_structural_failures",
    "too_many_targets",
])
async def test_ineligible_critic_rejections_fail_closed(case):
    df, draft, report = await _sample_draft_and_report()
    base_finding = CriticalFinding(
        finding_type="unsupported_claim",
        affected_insight="Completed orders contain the entire economic activity across all markets.",
        reason="Narrow wording to recorded sales in this table.",
        severity="block",
    )
    decision = CriticReport(approved=False, score=0.3, findings=[base_finding])

    if case == "insight_id_only":
        decision = CriticReport(approved=False, score=0.3, findings=[
            base_finding.model_copy(update={"affected_insight": "insight_1"}),
        ])
    elif case == "ambiguous_two_lines":
        decision = CriticReport(approved=False, score=0.3, findings=[
            base_finding.model_copy(update={
                "finding_type": "redundancy",
                "affected_insight": "Repeated sentence appearing identically in two places for ambiguity testing.",
            }),
        ])
    elif case == "heading_only_block":
        decision = CriticReport(approved=False, score=0.3, findings=[
            CriticalFinding(
                finding_type="missing_limitations",
                affected_insight="Section One / Overview heading",
                reason="Add caveats to section.",
                severity="block",
            ),
        ])
    elif case == "uncited_unsupported_claim":
        decision = CriticReport(approved=False, score=0.3, findings=[
            base_finding.model_copy(update={
                "affected_insight": "Uncited broad claim without any evidence reference attached.",
            }),
        ])
    elif case == "unaligned_rewrite":
        decision = CriticReport(
            approved=False, score=0.3, findings=[base_finding],
            required_rewrites=[RevisionRewrite(
                insight_id="insight_9",
                issue_type="hallucination",
                fix_instruction="Rewrite the unrelated inventory turnover paragraph about warehouse queues.",
            )],
        )
    elif case in {"id_column_misuse", "missing_data_inflation", "outlier_misinterpretation",
                  "omitted_obligation", "inadequate_obligation_evidence"}:
        decision = CriticReport(approved=False, score=0.3, findings=[
            base_finding.model_copy(update={"finding_type": case}),
        ])
    elif case == "math_error_rewrite":
        decision = CriticReport(
            approved=False, score=0.3, findings=[base_finding],
            required_rewrites=[RevisionRewrite(
                insight_id="insight_1",
                issue_type="math_error",
                fix_instruction="Fix the completed orders economic activity calculation.",
            )],
        )
    elif case == "direction_error_rewrite":
        decision = CriticReport(
            approved=False, score=0.3, findings=[base_finding],
            required_rewrites=[RevisionRewrite(
                insight_id="insight_1",
                issue_type="direction_error",
                fix_instruction="Fix the direction on completed orders economic activity.",
            )],
        )
    elif case == "new_measurement_requested":
        decision = CriticReport(
            approved=False, score=0.3, findings=[base_finding],
            revision_instructions="Run a new measurement with measure_table for completed orders.",
        )
    elif case == "stratification_requested":
        decision = CriticReport(
            approved=False, score=0.3, findings=[base_finding],
            revision_instructions="Stratify by product family and channel before concluding.",
        )
    elif case == "chart_work_requested":
        decision = CriticReport(
            approved=False, score=0.3, findings=[base_finding],
            revision_instructions="Add a chart showing sales by status.",
        )
    elif case == "contradicts_data":
        decision = CriticReport(
            approved=False, score=0.3, findings=[
                base_finding.model_copy(update={"reason": "This contradicts the measured data for sales."}),
            ],
        )
    elif case == "warn_only_rejection":
        decision = CriticReport(approved=False, score=0.45, findings=[
            base_finding.model_copy(update={"severity": "warn"}),
        ])
    elif case == "no_findings":
        decision = CriticReport(approved=False, score=0.3, findings=[], revision_instructions="Improve depth.")
    elif case == "extra_structural_failures":
        decision = CriticReport(
            approved=False, score=0.3, findings=[base_finding],
            structural_failures=["Failure one.", "Second unmapped structural failure."],
        )
    elif case == "too_many_targets":
        decision = CriticReport(approved=False, score=0.3, findings=[
            base_finding,
            CriticalFinding(
                finding_type="correlation_causation_error",
                affected_insight="Units drive sales growth directly across periods.",
                reason="Rephrase associatively.",
                severity="block",
            ),
        ])

    max_targets = 1 if case == "too_many_targets" else 5
    plan = plan_post_critic_revision(draft, report, decision, frames={"Sales": df}, max_targets=max_targets)
    assert not plan.eligible, f"Expected case={case!r} to be ineligible, got {plan}"
    assert plan.request is None


# ---------------------------------------------------------------------------
# 3. Atomic edit validation & rejection (apply_post_critic_revision)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    "stale_digest",
    "tampered_line_text",
    "unrequested_target",
    "missing_target",
    "duplicate_target",
    "add_target_forbidden",
    "citation_removed",
    "citation_added",
    "citation_mutated",
    "raw_token_leak",
    "multiline_injection",
    "heading_injection",
    "noop_blocking_edit",
    "empty_reason",
    "wrong_mode",
])
async def test_apply_post_critic_revision_rejects_unauthorized_edits_atomically(bad):
    df, draft, report = await _sample_draft_and_report()
    baseline = draft.model_dump_json()
    decision = CriticReport(approved=False, score=0.3, findings=[
        CriticalFinding(
            finding_type="unsupported_claim",
            affected_insight="Completed orders contain the entire economic activity across all markets.",
            reason="Narrow wording to recorded sales in this table.",
            severity="block",
        ),
    ])
    plan = plan_post_critic_revision(draft, report, decision, frames={"Sales": df})
    assert plan.eligible and plan.request is not None
    req = json.loads(json.dumps(plan.request))
    target, task = next(iter(req["targets"].items()))
    ref = task["refs"][0]
    payload = {
        "base_digest": req["base_digest"],
        "reason": "Narrow scope to recorded sales in this table.",
        "edits": [{"target": target, "text": f"Completed orders account for recorded sales in this table ([[{ref}]])."}],
    }

    if bad == "stale_digest":
        payload["base_digest"] = "0" * 64
    elif bad == "tampered_line_text":
        req["targets"][target]["line"] = "Different authorized text."
    elif bad == "unrequested_target":
        payload["edits"][0]["target"] = "hypothesis/0"
    elif bad == "missing_target":
        payload["edits"] = []
    elif bad == "duplicate_target":
        payload["edits"].append(dict(payload["edits"][0]))
    elif bad == "add_target_forbidden":
        req["targets"]["add/" + ref] = {"issue": "critic_revision", "line": "", "refs": [ref], "severity": "warn"}
        payload["edits"].append({"target": "add/" + ref, "text": f"Extra line ([[{ref}]])."})
    elif bad == "citation_removed":
        payload["edits"][0]["text"] = "Completed orders account for recorded sales in this table."
    elif bad == "citation_added":
        payload["edits"][0]["text"] = f"Completed orders account for sales ([[{ref}]], [[{ref}]])."
    elif bad == "citation_mutated":
        payload["edits"][0]["text"] = "Completed orders account for recorded sales ([[ev:FORGEDREF1234567]])."
    elif bad == "raw_token_leak":
        payload["edits"][0]["text"] = f"Completed orders {ref} account for recorded sales ([[{ref}]])."
    elif bad == "multiline_injection":
        payload["edits"][0]["text"] += "\nInjected second line."
    elif bad == "heading_injection":
        payload["edits"][0]["text"] = f"# Injected heading ([[{ref}]])"
    elif bad == "noop_blocking_edit":
        payload["edits"][0]["text"] = task["line"]
    elif bad == "empty_reason":
        payload["reason"] = "   "
    elif bad == "wrong_mode":
        req["mode"] = "correction"

    with pytest.raises((ValueError, ValidationError)):
        apply_post_critic_revision(draft, req, DraftCorrection.model_validate(payload))
    assert draft.model_dump_json() == baseline


# ---------------------------------------------------------------------------
# 4. Safe fallback, single-use cap, fresh Critic requirement, no nested loops
# ---------------------------------------------------------------------------

async def test_analytical_critic_rejection_retains_full_analyst_recovery(runtime, synthetic_retail_csv):
    analyst_calls = 0

    async def analyst(prompt, *, deps):
        nonlocal analyst_calls
        analyst_calls += 1
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        if analyst_calls >= 2:
            # Genuinely add the requested stratified breakdown by group_name and status.
            ctx = SimpleNamespace(deps=deps)
            strat = await measure(
                ctx, "sum", table="Sales", column="sales",
                grouping={"columns": ["group_name", "status"], "missing": "exclude"},
            )
            r_strat = strat["report_refs"][0]
            draft.selected_evidence.append(r_strat)
            draft.obligations[0] = draft.obligations[0].model_copy(update={
                "evidence_refs": [*draft.obligations[0].evidence_refs, r_strat],
                "summary": (
                    f"Recorded sales and profit by status and group_name stratify completed versus voided rows "
                    f"([[{draft.obligations[0].evidence_refs[0]}]], [[{draft.obligations[0].evidence_refs[1]}]], [[{r_strat}]])."
                ),
            })
            draft.final_report_markdown += (
                f"\n\nStratified sales by group_name and status confirm subgroup totals directly ([[{r_strat}]])."
            )
        return SimpleNamespace(output=draft)

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        ev = evidence_check_responses_for(payload)
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.3,
                findings=[CriticalFinding(
                    finding_type="inadequate_obligation_evidence",
                    affected_insight="H_business",
                    reason="Compute a stratified breakdown by group_name and status before concluding.",
                    severity="block",
                )],
                revision_instructions="Compute a stratified breakdown by group_name and status.",
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        assert any(
            claim.get("grouping", {}).get("columns") == ["group_name", "status"]
            for claim in payload["cited_claims"]
            if isinstance(claim.get("grouping"), dict)
        )
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.86, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1",
                    resolved=True,
                    rationale="Attempt 2 added verified sales stratification by group_name and status.",
                ),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("multi", synthetic_retail_csv)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 2
    runtime.correction.assert_not_called()
    assert runtime.critic.await_count == 2


@pytest.mark.parametrize("failure_mode", ["rejected_edit", "literal_digit_revalidation", "critic_rejects_again"])
async def test_failed_or_rejected_post_critic_revision_never_publishes_and_falls_back_safely(
    failure_mode, runtime, synthetic_retail_csv
):
    analyst_prompts: list[str] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        return SimpleNamespace(output=draft)

    def correct(prompt, *, usage_limits):
        req = json.loads(prompt)
        if failure_mode == "rejected_edit":
            # Unauthorized citation removal -> atomic rejection.
            bad_edits = [{"target": t, "text": "Removed all citations."} for t in req["targets"]]
            return SimpleNamespace(output=DraftCorrection(
                base_digest=req["base_digest"], edits=bad_edits, reason="Attempted edit."
            ))
        if failure_mode == "literal_digit_revalidation":
            # Preserves citations, but injects literal digit -> fails revalidation (no nested correction!).
            corr = _cf_a1_correction(req)
            corr.edits[0].text = "Total 999 " + corr.edits[0].text
            return SimpleNamespace(output=corr)
        return SimpleNamespace(output=_cf_a1_correction(req))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        ev = evidence_check_responses_for(payload)
        if failure_mode == "critic_rejects_again":
            # Reject Attempt 1 AND reject Attempt 2 (post-Critic revision) with eligible findings ->
            # Attempt 3 MUST use full Analyst recovery (at most ONE targeted post-Critic revision per mission!).
            if critic_calls == 1:
                return SimpleNamespace(output=_run17_shaped_critic_rejection(payload))
            if critic_calls == 2:
                return SimpleNamespace(output=_run17_shaped_critic_rejection(payload).model_copy(update={
                    "blocking_resolutions": [
                        BlockingFindingResolution(finding_id="BF1", resolved=False, rationale="Still overstates scope.")
                    ],
                }))
            res_req = payload["revision_resolution_request"]
            assert res_req["mode"] == "full_recovery"
            return SimpleNamespace(output=CriticReport(
                approved=True, presentation_approved=True, score=0.87, findings=[],
                blocking_resolutions=[
                    BlockingFindingResolution(finding_id=item["finding_id"], resolved=True, rationale="Resolved on full recovery.")
                    for item in res_req["blocking_findings"]
                ],
                evidence_check_responses=ev,
            ))
        # For rejected_edit and literal_digit_revalidation, Attempt 2 must NOT reach Critic;
        # Attempt 3 (full Analyst recovery) reaches Critic 2 with BF1 still active and explicitly resolves it.
        if critic_calls == 1:
            return SimpleNamespace(output=_run17_shaped_critic_rejection(payload))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [item["finding_id"] for item in res_req["blocking_findings"]] == ["BF1"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.89, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Resolved in full recovery draft.")
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.correction.await_count == 1  # Never nested and never more than 1 per mission!
    assert runtime.analyst.await_count == 2  # Attempt 1 + Attempt 3 full fallback.
    assert runtime.critic.await_count == (3 if failure_mode == "critic_rejects_again" else 2)

    rev = next(r for r in result["revision_history"] if r["stage"] == "post_critic_revision")
    assert rev["attempt"] == 2
    if failure_mode == "rejected_edit":
        assert rev["status"] == "rejected"
        assert "preserve the requested line and its citations" in rev["rejection_reason"]
        # Attempt 3 received Attempt 1's unresolved Critic feedback distinctly from Attempt 2's error!
        diag = json.loads(analyst_prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
        assert diag["failure"] == "Targeted post-Critic revision failed on attempt 2."
        assert diag["decision"] is None
        assert diag["unresolved_critic_feedback"]["attempt"] == 1
        assert diag["unresolved_critic_feedback"]["decision"]["approved"] is False
    elif failure_mode == "literal_digit_revalidation":
        assert rev["status"] == "invalid"
        assert any("Numeric literals" in str(i) for i in rev["remaining_issues"])
        diag = json.loads(analyst_prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
        assert any("Numeric literals" in f for f in diag["check_failures"])
        assert diag["unresolved_critic_feedback"]["attempt"] == 1
    else:
        assert rev["status"] == "validated"


async def test_prior_critic_review_cannot_be_transferred_to_revised_attempt():
    df, draft, report = await _sample_draft_and_report()
    ctx = context(df, "Sales")
    m1 = await measure(ctx, "sum", table="Sales", column="sales")
    r1 = m1["report_refs"][0]
    d1 = draft_for(r1, "Initial wording")
    a1 = Attempt(evidence=ctx.deps.evidence)
    a1.selected_evidence = tuple(d1.selected_evidence)
    a1.report = compile_report(d1, a1.evidence)
    a1.issues = ()
    approved = CriticReport(approved=True, score=0.9, findings=[])
    a1.review = Review(a1.digest(), approved.model_dump_json())
    assert a1.publication_blocker() is None

    # Revised attempt with cloned evidence and altered wording has a distinct digest; transferring review fails closed.
    d2 = draft_for(r1, "Revised wording")
    a2 = Attempt(evidence=missions._clone_evidence_ledger(a1.evidence), original_draft=d1.model_copy(deep=True))
    a2.selected_evidence = tuple(d2.selected_evidence)
    a2.report = compile_report(d2, a2.evidence)
    a2.issues = ()
    a2.review = a1.review
    assert a2.digest() != a1.digest()
    assert a2.paired_decision() is None
    assert a2.publication_blocker() == "No Critic decision is bound to the current report and evidence."


async def test_source_mutation_during_post_critic_revision_blocks_review_and_publication(
    runtime, synthetic_retail_csv
):
    async def analyst(prompt, *, deps):
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        return SimpleNamespace(output=draft)

    def correct(prompt, *, usage_limits):
        # Tamper with trusted source frame during post-Critic revision.
        frame = runtime.validate.call_args.args[2]["Sales"]
        frame.loc[frame.index[0], "sales"] += 1
        return SimpleNamespace(output=_cf_a1_correction(json.loads(prompt)))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    runtime.critic.side_effect = lambda prompt: SimpleNamespace(
        output=_run17_shaped_critic_rejection(json.loads(prompt))
    )

    result = await run_route("multi", synthetic_retail_csv)
    runtime.correction.assert_awaited_once()
    assert runtime.critic.await_count == 1  # Never called Critic 2 after frame tamper.
    runtime.presentation.assert_not_called()
    assert result["validation_status"] == "failed"
    assert "reconciled source population" in result["reason"]


async def test_attempt4_rejection_respects_synthesis_attempt_ceiling(runtime, synthetic_retail_csv):
    """Eligible Critic rejection on Attempt 4 must NOT exceed the 4-attempt synthesis ceiling."""
    calls = 0

    async def analyst(prompt, *, deps):
        nonlocal calls
        calls += 1
        if calls < 4:
            raise RuntimeError(f"Simulated failure on attempt {calls}")
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        return SimpleNamespace(output=draft)

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = lambda prompt: SimpleNamespace(
        output=_run17_shaped_critic_rejection(json.loads(prompt))
    )

    result = await run_route("multi", synthetic_retail_csv)
    assert runtime.analyst.await_count == 4
    runtime.correction.assert_not_called()
    assert runtime.critic.await_count == 1
    assert result["critic_decision"] == "rejected"
    assert result["pptx_path"] is None


# ---------------------------------------------------------------------------
# 5. Review continuity across Attempt 2 stage_error into Attempt 3 (& Attempt 4)
# ---------------------------------------------------------------------------

async def test_review_continuity_preserves_critic_feedback_and_validated_context_across_stage_error(
    runtime, synthetic_retail_csv
):
    """Reproduce Run 17 Attempt 1 Critic rejection -> Attempt 2 stage_error -> Attempt 3 continuity."""
    analyst_prompts: list[str] = []
    attempt1_refs: list[str] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        call_num = len(analyst_prompts)
        if call_num == 1:
            draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
            attempt1_refs.extend(draft.selected_evidence)
            return SimpleNamespace(output=draft)
        if call_num == 2:
            raise RuntimeError("Simulated Attempt 2 UnexpectedModelBehavior / 16k truncation")
        # Attempt 3 succeeds using current replayed refs plus requested stratified breakdown for Q1.
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        ctx = SimpleNamespace(deps=deps)
        strat = await measure(
            ctx, "sum", table="Sales", column="sales",
            grouping={"columns": ["group_name", "status"], "missing": "exclude"},
        )
        r_strat = strat["report_refs"][0]
        draft.selected_evidence.append(r_strat)
        draft.final_report_markdown += f"\n\nStratified sales by group_name and status address the primary question directly ([[{r_strat}]])."
        return SimpleNamespace(output=draft)

    critic_calls = 0
    attempt1_rejection = CriticReport(
        approved=False,
        score=0.3,
        findings=[
            CriticalFinding(
                finding_type="inadequate_obligation_evidence",
                affected_insight="Q1",
                reason="Provide stronger stratified breakdown for Q1.",
                severity="block",
            ),
        ],
        revision_instructions="Address Q1 with stratified evidence.",
    )

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        ev = evidence_check_responses_for(payload)
        if critic_calls == 1:
            return SimpleNamespace(output=attempt1_rejection.model_copy(update={"evidence_check_responses": ev}))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        assert any(
            claim.get("grouping", {}).get("columns") == ["group_name", "status"]
            for claim in payload["cited_claims"]
            if isinstance(claim.get("grouping"), dict)
        )
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.9,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1",
                    resolved=True,
                    rationale="Attempt 3 supplied verified stratified sales by group_name and status for Q1.",
                ),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 3
    assert runtime.critic.await_count == 2
    runtime.correction.assert_not_called()

    # Inspect Attempt 3's retry prompt (index 2):
    p3 = analyst_prompts[2]
    diag3 = json.loads(p3.split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    ctx3 = json.loads(p3.split("Previous attempt:\n")[1].split("\nCurrent evidence:\n")[0])

    # Latest execution error is kept strictly distinct from unresolved Attempt 1 Critic feedback.
    assert diag3["failure"] == "Analyst failed on attempt 2."
    assert diag3["decision"] is None
    assert diag3["unresolved_critic_feedback"]["attempt"] == 1
    assert diag3["unresolved_critic_feedback"]["decision"]["revision_instructions"] == "Address Q1 with stratified evidence."
    assert diag3["unresolved_critic_feedback"]["decision"]["findings"][0]["affected_insight"] == "Q1"

    # Obligations are NOT falsely wiped to all-outstanding; only Critic-flagged Q1 is outstanding.
    assert diag3["outstanding_obligations"] == ["Q1"]

    # Validated Attempt 1 draft context survives with historical context & distinct stage error metadata.
    assert ctx3["validated_context_attempt"] == 1
    assert ctx3["latest_execution_error"] == {"attempt": 2, "error": "Analyst failed on attempt 2.", "check_failures": None}
    assert ctx3["report"] is not None and len(ctx3["report"]["claims"]) == 4
    assert "not valid for citation" in ctx3["historical_context_notice"]
    hist_refs = {
        r
        for rec in ctx3["historical_evidence"].values()
        for r in rec.get("historical_report_refs", ())
    }
    assert set(attempt1_refs).issubset(hist_refs)


async def test_historical_validated_context_cannot_authorize_citations_after_stage_error(
    runtime, synthetic_retail_csv
):
    """Attempt 3 citing Attempt 1's historical refs from preserved context must still fail compilation,
    and Attempt 1's unresolved Critic feedback must survive into Attempt 4."""
    analyst_prompts: list[str] = []
    attempt1_draft_box: list[AnalystDraft] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        n = len(analyst_prompts)
        if n == 1:
            draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
            attempt1_draft_box.append(draft.model_copy(deep=True))
            return SimpleNamespace(output=draft)
        if n == 2:
            raise RuntimeError("Attempt 2 stage error")
        if n == 3:
            # Illegally reuse Attempt 1's historical draft & historical ev:... tokens verbatim!
            return SimpleNamespace(output=attempt1_draft_box[0].model_copy(deep=True))
        return SimpleNamespace(output=await _build_run17_shaped_draft(deps, runtime.multi.return_value.output))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        ev = evidence_check_responses_for(payload)
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.3,
                findings=[CriticalFinding(
                    finding_type="omitted_obligation",
                    affected_insight="Q1",
                    reason="Address Q1 completely.",
                    severity="block",
                )],
                revision_instructions="Address Q1 completely.",
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        assert any(ob["obligation_id"] == "Q1" and ob["status"] == "answered" for ob in payload["report"]["obligations"])
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.88, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1",
                    resolved=True,
                    rationale="Attempt 4 addresses Q1 with verified current evidence.",
                ),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 4
    assert runtime.critic.await_count == 2  # Attempt 3 never reached Critic!

    # Attempt 4 sees BOTH Attempt 3's historical-ref compilation failure AND Attempt 1's unresolved Critic feedback!
    p4 = analyst_prompts[3]
    diag4 = json.loads(p4.split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    assert any("historical evidence reference" in f or "lacks matching current aggregate evidence" in f
               for f in diag4["check_failures"])
    assert diag4["unresolved_critic_feedback"]["attempt"] == 1
    assert diag4["unresolved_critic_feedback"]["decision"]["revision_instructions"] == "Address Q1 completely."


# ---------------------------------------------------------------------------
# 6. Real correction_agent single-request HTTP transport check
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("outcome", ["success", "server_error"])
async def test_real_correction_agent_post_critic_revision_single_http_call(
    outcome, runtime, synthetic_retail_csv, monkeypatch
):
    http_calls: list[dict] = []

    async def transport(request):
        body = json.loads(request.content)
        http_calls.append(body)
        if outcome == "server_error":
            return httpx.Response(503, json={"error": "offline"})
        tool, = body["tools"]
        req = json.loads(body["messages"][-1]["content"])
        data = _cf_a1_correction(req).model_dump()
        call = {"id": "synth", "type": "function", "function": {"name": tool["function"]["name"], "arguments": json.dumps(data)}}
        return httpx.Response(200, json={
            "id": "offline", "created": 1, "model": "offline", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "tool_calls": [call]}, "finish_reason": "tool_calls"}],
        })

    async def analyst(prompt, *, deps):
        return SimpleNamespace(output=await _build_run17_shaped_draft(deps, runtime.multi.return_value.output))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        ev = evidence_check_responses_for(payload)
        if critic_calls == 1:
            return SimpleNamespace(output=_run17_shaped_critic_rejection(payload))
        res_req = payload.get("revision_resolution_request")
        resolutions = [
            BlockingFindingResolution(finding_id=item["finding_id"], resolved=True, rationale="Resolved wording.")
            for item in (res_req["blocking_findings"] if res_req else [])
        ]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.91, findings=[], blocking_resolutions=resolutions,
            evidence_check_responses=ev,
        ))

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        provider = OpenAIProvider(base_url="https://offline.invalid/v1", api_key="dummy", http_client=client)
        monkeypatch.setattr(agents, "openrouter_provider", provider)
        model = agents._configured_model("offline", single_request=True)
        assert model is not None and model.client.max_retries == 0
        monkeypatch.setattr(missions, "correction_agent", agents.correction_agent)
        runtime.analyst.side_effect = analyst
        runtime.critic.side_effect = critic
        with agents.correction_agent.override(model=model):
            result = await run_route("multi", synthetic_retail_csv)

    assert len(http_calls) == 1  # Strictly one HTTP call (max_retries=0, at most once per mission).
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.critic.await_count == 2
    assert runtime.analyst.await_count == (1 if outcome == "success" else 2)
    assert "Internal validation note" not in str(http_calls[0])


async def test_citation_reordering_is_rejected_atomically():
    df = pd.DataFrame({"status": ["Completed", "Voided"], "sales": [100, 0], "profit": [40, 0]})
    ctx = context(df, "Sales")
    m1 = await measure(ctx, "sum", table="Sales", column="sales")
    m2 = await measure(ctx, "sum", table="Sales", column="profit")
    r1, r2 = m1["report_refs"][0], m2["report_refs"][0]
    draft = AnalystDraft(
        selected_evidence=[r1, r2],
        obligations=[],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=["Checked."],
        hypothesis_validation=f"Summary ([[{r1}]]).",
        final_report_markdown=f"Completed rows contain all economic activity across sales and profit ([[{r1}]], [[{r2}]]).",
        charts=[],
    )
    baseline = draft.model_dump_json()
    report = compile_report(draft, ctx.deps.evidence)
    decision = CriticReport(approved=False, score=0.3, findings=[
        CriticalFinding(
            finding_type="unsupported_claim",
            affected_insight="Completed rows contain all economic activity across sales and profit.",
            reason="Narrow wording to recorded sales and profit.",
            severity="block",
        ),
    ])
    plan = plan_post_critic_revision(draft, report, decision, frames={"Sales": df})
    assert plan.eligible and plan.request is not None
    target = next(iter(plan.request["targets"]))
    swapped = DraftCorrection(
        base_digest=plan.request["base_digest"],
        reason="Swapped citation order.",
        edits=[{
            "target": target,
            "text": f"Completed rows account for recorded profit and sales ([[{r2}]], [[{r1}]]).",
        }],
    )
    with pytest.raises(ValueError, match="preserve the requested line and its citations"):
        apply_post_critic_revision(draft, plan.request, swapped)
    assert draft.model_dump_json() == baseline


async def test_supplemented_coverage_draft_falls_back_to_full_recovery(runtime, synthetic_retail_csv):
    """When supplement_coverage altered compiled markdown (coverage_source_json set), retain full recovery."""
    async def analyst(prompt, *, deps):
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        # Drop the last citation from prose while keeping it in an answered obligation -> triggers supplement_coverage.
        if runtime.analyst.await_count == 1:
            r_last = draft.selected_evidence[-1]
            draft.final_report_markdown = draft.final_report_markdown.replace(f" ([[{r_last}]])", "")
        else:
            draft.final_report_markdown = draft.final_report_markdown.replace(
                "while completed orders contain the economic activity in the table",
                "while completed orders account for recorded sales and profit in this table",
            )
        return SimpleNamespace(output=draft)

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        ev = evidence_check_responses_for(payload)
        if critic_calls == 1:
            return SimpleNamespace(output=_run17_shaped_critic_rejection(payload))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        assert "economic activity" not in payload["report"]["final_report_markdown"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.87, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1",
                    resolved=True,
                    rationale="Full recovery narrowed status wording strictly to recorded sales and profit.",
                ),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 2  # Fell back to full Analyst recovery.
    runtime.correction.assert_not_called()
    assert runtime.critic.await_count == 2
    assert any(r["stage"] == "narrative_coverage" for r in result["revision_history"])
    assert not any(r["stage"] == "post_critic_revision" for r in result["revision_history"])


async def test_post_critic_revision_preserves_relational_provenance_and_memory(runtime, sources):
    """Relational route with joins preserves join_audits/populations and persists fresh Critic 2 score."""
    import sqlite3

    async def analyst(prompt, *, deps):
        strategy = runtime.multi.return_value.output
        ctx = SimpleNamespace(deps=deps)
        m1 = await measure(ctx, "sum", table="Sales", column="amount")
        m2 = await measure(ctx, "row_count", table="Sales")
        r1, r2 = m1["report_refs"][0], m2["report_refs"][0]
        obs = obligations_for(
            strategy.primary_questions, strategy.business_hypothesis,
            strategy.cross_sheet_hypothesis, strategy.analysis_mode,
        )
        draft_obs = [
            DraftObligation(
                obligation_id=ob.obligation_id, status="answered",
                evidence_refs=[r1, r2],
                summary=f"Recorded amount and row counts address this obligation ([[{r1}]], [[{r2}]]).",
            )
            for ob in obs
        ]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[r1, r2],
            obligations=draft_obs,
            unsupported_claims=[],
            material_limitations=["Scope is limited to recorded rows."],
            validation_notes=["Verified."],
            hypothesis_validation=f"Recorded totals support the descriptive summary ([[{r1}]]).",
            final_report_markdown=(
                f"Active records contain all broader economic activity across the enterprise ([[{r1}]], [[{r2}]])."
            ),
            charts=[DraftChart(chart_type="bar", evidence_refs=[r1], group_series="measure")],
        ))

    def correct(prompt, *, usage_limits):
        req = json.loads(prompt)
        target, task = next(iter(req["targets"].items()))
        r1, r2 = task["refs"]
        return SimpleNamespace(output=DraftCorrection(
            base_digest=req["base_digest"],
            reason="Narrow scope to recorded table columns only.",
            edits=[{
                "target": target,
                "text": f"Active records account for the recorded amount and row count in this table ([[{r1}]], [[{r2}]]).",
            }],
        ))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.82,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="Active records contain all broader economic activity across the enterprise.",
                    reason="Restrict statement wording to recorded table totals only.",
                    severity="block",
                )],
                structural_failures=["Overstates scope of active records beyond recorded table totals."],
                required_rewrites=[RevisionRewrite(
                    insight_id="insight_wrong",
                    issue_type="hallucination",
                    fix_instruction="Revise the active records economic activity statement to state only recorded totals.",
                )],
                revision_instructions="Revise the active records sentence to state only recorded table totals.",
            ))
        payload = json.loads(prompt)
        res_req = payload["revision_resolution_request"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.92,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id=item["finding_id"],
                    resolved=True,
                    rationale="Scoped strictly to recorded table totals.",
                )
                for item in res_req["blocking_findings"]
            ],
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    runtime.critic.side_effect = critic

    result = await run_route("sql", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 1
    assert runtime.correction.await_count == 1
    assert runtime.critic.await_count == 2
    assert result["critic_score"] == 0.92
    assert result["memory_status"] == "updated"
    assert result["join_audits"]
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT total_runs FROM run_log").fetchall() == [(1,)]
        assert db.execute("SELECT critic_score FROM join_records").fetchall() == [(0.92,)]


# ---------------------------------------------------------------------------
# 7. V2 Adversarial Eligibility Counterexamples & Positive-Evidence Gates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("v2_case", [
    "counterexample_1_calculate_median_no_article",
    "counterexample_1_calculate_median_in_reason",
    "counterexample_1_calculate_median_in_rewrite",
    "counterexample_1_report_median_no_calculate_verb",
    "counterexample_2_join_duplicates_matching_count",
    "counterexample_2_join_double_counting_topic_overlap",
    "unrelated_structural_failure_matching_count_1_of_1",
    "unrelated_structural_failure_matching_count_2_of_2",
    "no_positive_textual_repair_evidence",
    "unsupported_population_denominator_change",
    "contradictory_delete_finding_instruction",
    "unaligned_revision_instructions",
    "structural_failure_lacks_positive_textual_evidence",
    "rewrite_lacks_positive_textual_evidence",
])
async def test_v2_fail_closed_eligibility_rejects_counterexamples_and_analytical_work(v2_case):
    df, draft, report = await _sample_draft_and_report()
    block_1 = CriticalFinding(
        finding_type="unsupported_claim",
        affected_insight="Completed orders contain the entire economic activity across all markets.",
        reason="Narrow wording to recorded sales in this table.",
        severity="block",
    )
    block_2 = CriticalFinding(
        finding_type="correlation_causation_error",
        affected_insight="Units drive sales growth directly across periods.",
        reason="Rephrase associatively because correlations are descriptive, not causal.",
        severity="block",
    )

    if v2_case == "counterexample_1_calculate_median_no_article":
        decision = CriticReport(
            approved=False, score=0.3, findings=[block_1],
            revision_instructions="Calculate median profit for each region using only completed orders.",
        )
    elif v2_case == "counterexample_1_calculate_median_in_reason":
        decision = CriticReport(
            approved=False, score=0.3, findings=[
                block_1.model_copy(update={
                    "reason": "Narrow scope and calculate median profit for each region using only completed orders."
                }),
            ],
        )
    elif v2_case == "counterexample_1_calculate_median_in_rewrite":
        decision = CriticReport(
            approved=False, score=0.3, findings=[block_1],
            required_rewrites=[RevisionRewrite(
                insight_id="insight_1",
                issue_type="hallucination",
                fix_instruction="Calculate median profit for each region using only completed orders for economic activity.",
            )],
        )
    elif v2_case == "counterexample_1_report_median_no_calculate_verb":
        decision = CriticReport(
            approved=False, score=0.3, findings=[
                block_1.model_copy(update={
                    "reason": "Narrow scope: report median profit across regions on completed rows only."
                }),
            ],
        )
    elif v2_case == "counterexample_2_join_duplicates_matching_count":
        # Exact reproduced counterexample: matching count (1 structural_failure == 1 block finding).
        decision = CriticReport(
            approved=False, score=0.3, findings=[block_1],
            structural_failures=["The join duplicates customers and inflates totals."],
        )
    elif v2_case == "counterexample_2_join_double_counting_topic_overlap":
        # Variant sharing words with block_1 ("completed", "orders", "sales") while describing a join defect.
        decision = CriticReport(
            approved=False, score=0.3, findings=[block_1],
            structural_failures=["The join causes double counting of completed orders in recorded sales."],
        )
    elif v2_case == "unrelated_structural_failure_matching_count_1_of_1":
        decision = CriticReport(
            approved=False, score=0.3, findings=[block_1],
            structural_failures=["Warehouse inventory lead times overstate seasonal backlog scope."],
        )
    elif v2_case == "unrelated_structural_failure_matching_count_2_of_2":
        decision = CriticReport(
            approved=False, score=0.3, findings=[block_1, block_2],
            structural_failures=[
                "Completed orders overstate economic activity beyond recorded sales in this table.",
                "Regional shipping fees lack a documented currency conversion caveat.",
            ],
        )
    elif v2_case == "no_positive_textual_repair_evidence":
        decision = CriticReport(
            approved=False, score=0.3, findings=[
                block_1.model_copy(update={"reason": "Completed orders economic activity needs attention."}),
            ],
        )
    elif v2_case == "unsupported_population_denominator_change":
        decision = CriticReport(
            approved=False, score=0.3, findings=[
                block_1.model_copy(update={"reason": "Switch the denominator to fulfilled orders only for this scope."}),
            ],
        )
    elif v2_case == "contradictory_delete_finding_instruction":
        decision = CriticReport(
            approved=False, score=0.3, findings=[block_1],
            required_rewrites=[RevisionRewrite(
                insight_id="insight_1",
                issue_type="hallucination",
                fix_instruction="Delete this entire finding about completed orders economic activity.",
            )],
        )
    elif v2_case == "unaligned_revision_instructions":
        decision = CriticReport(
            approved=False, score=0.3, findings=[block_1],
            revision_instructions="Qualify wording on shipping lead times and warehouse returns.",
        )
    elif v2_case == "structural_failure_lacks_positive_textual_evidence":
        decision = CriticReport(
            approved=False, score=0.3, findings=[block_1],
            structural_failures=["Completed orders recorded sales across markets remain unverified."],
        )
    else:  # rewrite_lacks_positive_textual_evidence
        decision = CriticReport(
            approved=False, score=0.3, findings=[block_1],
            required_rewrites=[RevisionRewrite(
                insight_id="insight_1",
                issue_type="hallucination",
                fix_instruction="Rework completed orders economic activity across markets.",
            )],
        )

    plan = plan_post_critic_revision(draft, report, decision, frames={"Sales": df})
    assert not plan.eligible, f"Expected v2_case={v2_case!r} to be rejected fail-closed, got {plan}"
    assert plan.request is None


# ---------------------------------------------------------------------------
# 8. V2 Substantive Change Enforcement (Cosmetic & Partial Blocking Edits)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cosmetic", [
    "trailing_space",
    "double_internal_space",
    "punctuation_only",
    "casing_only",
    "markdown_bold_formatting",
    "citation_reposition_only",
    "only_one_of_two_blocking_targets_changed",
])
async def test_v2_cosmetic_and_partial_blocking_edits_are_rejected_atomically(cosmetic):
    df, draft, report = await _sample_draft_and_report()
    baseline = draft.model_dump_json()
    decision = CriticReport(
        approved=False,
        score=0.3,
        findings=[
            CriticalFinding(
                finding_type="unsupported_claim",
                affected_insight="Completed orders contain the entire economic activity across all markets.",
                reason="Narrow wording to recorded sales in this table.",
                severity="block",
            ),
            CriticalFinding(
                finding_type="correlation_causation_error",
                affected_insight="Units drive sales growth directly across periods.",
                reason="Rephrase associatively because correlations are descriptive, not causal.",
                severity="block",
            ),
        ],
    )
    plan = plan_post_critic_revision(draft, report, decision, frames={"Sales": df})
    assert plan.eligible and plan.request is not None
    req = plan.request
    t1, t2 = sorted(req["targets"])
    line1, r1 = req["targets"][t1]["line"], req["targets"][t1]["refs"][0]
    line2, r2 = req["targets"][t2]["line"], req["targets"][t2]["refs"][0]

    good_edit_1 = f"Completed orders account for recorded sales in this table ([[{r1}]])."
    good_edit_2 = f"Units are descriptively associated with sales across periods ([[{r2}]])."

    if cosmetic == "trailing_space":
        e1, e2 = line1 + " ", good_edit_2
    elif cosmetic == "double_internal_space":
        e1, e2 = line1.replace(" ", "  ", 1), good_edit_2
    elif cosmetic == "punctuation_only":
        e1, e2 = line1.rstrip(".") + "!", good_edit_2
    elif cosmetic == "casing_only":
        e1, e2 = line1.replace("Completed", "completed"), good_edit_2
    elif cosmetic == "markdown_bold_formatting":
        e1, e2 = line1.replace("economic activity", "**economic activity**"), good_edit_2
    elif cosmetic == "citation_reposition_only":
        e1, e2 = f"([[{r1}]]) " + line1.replace(f" ([[{r1}]])", ""), good_edit_2
    else:  # only_one_of_two_blocking_targets_changed
        e1, e2 = good_edit_1, line2

    corr = DraftCorrection(
        base_digest=req["base_digest"],
        reason="Attempted cosmetic or partial edit.",
        edits=[{"target": t1, "text": e1}, {"target": t2, "text": e2}],
    )
    with pytest.raises(ValueError, match="substantive textual change to every blocking target"):
        apply_post_critic_revision(draft, req, corr)
    assert draft.model_dump_json() == baseline


# ---------------------------------------------------------------------------
# 9. V2 Explicit Structured Critic Resolution & Meaningless Rewrite Rejection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_resolution", [
    "missing_resolution",
    "unknown_resolution_id",
    "unresolved_true_approved_contradiction",
    "unresolved_false_blocks",
    "resolved_true_but_critic_still_blocks",
    "mismatched_revised_digest_in_request",
])
async def test_v2_resolution_enforcement_blocks_publication(bad_resolution):
    df, draft, report = await _sample_draft_and_report()
    ctx = context(df, "Sales")
    m1 = await measure(ctx, "sum", table="Sales", column="sales")
    r1 = m1["report_refs"][0]
    d1 = draft_for(r1, "Original economic activity wording")
    d2 = draft_for(r1, "Revised recorded sales wording")

    from lib.selection import draft_digest
    att = Attempt(evidence=ctx.deps.evidence, original_draft=d1.model_copy(deep=True))
    att.selected_evidence = tuple(d2.selected_evidence)
    att.report = compile_report(d2, att.evidence)
    att.issues = ()
    att.revisions = [{
        "stage": "post_critic_revision",
        "attempt": 2,
        "source_attempt": 1,
        "source_review_digest": "src-review-digest",
        "before": draft_digest(d1),
        "after": draft_digest(d2),
        "status": "validated",
    }]
    att.revision_resolution_request = {
        "revision_attempt": 2,
        "source_attempt": 1,
        "source_draft_digest": draft_digest(d1),
        "source_review_digest": "src-review-digest",
        "revised_draft_digest": "wrong-digest" if bad_resolution == "mismatched_revised_digest_in_request" else draft_digest(d2),
        "blocking_findings": [{
            "finding_id": "BF1",
            "target": "report/0",
            "finding_type": "unsupported_claim",
            "severity": "block",
            "affected_insight": "Original economic activity wording",
            "reason": "Narrow wording to recorded sales.",
            "fix_instructions": [],
            "original_text": "Original economic activity wording ([[1]])",
            "revised_text": "Revised recorded sales wording ([[1]])",
        }],
    }

    if bad_resolution == "missing_resolution":
        decision = CriticReport(approved=True, score=0.9, findings=[], blocking_resolutions=[])
    elif bad_resolution == "unknown_resolution_id":
        decision = CriticReport(
            approved=True, score=0.9, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Resolved."),
                BlockingFindingResolution(finding_id="BF99", resolved=True, rationale="Invented ID."),
            ],
        )
    elif bad_resolution == "unresolved_true_approved_contradiction":
        # Model claims approved=True while marking BF1 resolved=False -> schema clamps approved=False & blocks.
        decision = CriticReport(
            approved=True, score=0.9, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=False, rationale="Still overstates scope."),
            ],
        )
        assert decision.approved is False and decision.score <= 0.30
    elif bad_resolution == "unresolved_false_blocks":
        decision = CriticReport(
            approved=False, score=0.3, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=False, rationale="Still unresolved."),
            ],
        )
    elif bad_resolution == "resolved_true_but_critic_still_blocks":
        # Never trust resolution=True alone when Critic's independent review still blocks!
        decision = CriticReport(
            approved=False, score=0.3,
            findings=[CriticalFinding(
                finding_type="unsupported_claim",
                affected_insight="Revised recorded sales wording",
                reason="Introduced a new unsupported claim.",
                severity="block",
            )],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Old wording changed."),
            ],
        )
    else:  # mismatched_revised_digest_in_request
        decision = CriticReport(
            approved=True, score=0.9, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Resolved."),
            ],
        )

    att.review = Review(att.digest(), decision.model_dump_json())
    assert att.publication_blocker() is not None


def test_v2_duplicate_blocking_resolution_ids_rejected_by_schema():
    with pytest.raises(ValidationError, match="unique"):
        CriticReport(
            approved=True,
            score=0.9,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="First."),
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Duplicate."),
            ],
        )


@pytest.mark.parametrize("scenario", ["meaningless_append_unresolved", "missing_resolution_in_approved_verdict"])
@pytest.mark.parametrize("attempt3_mode", ["unsafe_generic_approval_blocked", "legitimate_explicit_resolution_publishes"])
async def test_v2_meaningless_rewrite_or_missing_resolution_blocks_and_preserves_compact_audit(
    scenario, attempt3_mode, runtime, synthetic_retail_csv
):
    """V3 update: demonstrates BOTH (a) the blocked unsafe path where regenerating the rejected narrative
    and receiving generic approval without resolving BF1 is blocked, AND (b) the legitimate full-recovery
    path where BF1 is explicitly resolved against current evidence, while preserving compact audit."""
    analyst_prompts: list[str] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        if len(analyst_prompts) >= 2 and attempt3_mode == "legitimate_explicit_resolution_publishes":
            # Legitimate full recovery removes the unsupported economic-activity phrasing cleanly.
            draft.final_report_markdown = draft.final_report_markdown.replace(
                "while completed orders contain the economic activity in the table",
                "while completed orders account for the recorded sales and profit in this table",
            )
        return SimpleNamespace(output=draft)

    def correct(prompt, *, usage_limits):
        req = json.loads(prompt)
        if scenario == "meaningless_append_unresolved":
            edits = [
                {"target": target, "text": task["line"].rstrip(".") + " with additional contextual phrasing."}
                for target, task in req["targets"].items()
            ]
            return SimpleNamespace(output=DraftCorrection(
                base_digest=req["base_digest"],
                reason="Appended contextual phrasing.",
                edits=edits,
            ))
        return SimpleNamespace(output=_cf_a1_correction(req))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        ev = evidence_check_responses_for(payload)
        if critic_calls == 1:
            return SimpleNamespace(output=_run17_shaped_critic_rejection(payload))
        if critic_calls == 2:
            assert payload["revision_resolution_request"]["mode"] == "targeted_revision"
            if scenario == "meaningless_append_unresolved":
                return SimpleNamespace(output=CriticReport(
                    approved=False,
                    score=0.3,
                    findings=[],
                    blocking_resolutions=[
                        BlockingFindingResolution(
                            finding_id="BF1",
                            resolved=False,
                            rationale="Appended filler words did not remove the unsupported economic-activity claim.",
                        ),
                    ],
                    revision_instructions="Actually remove the unsupported economic-activity wording.",
                    evidence_check_responses=ev,
                ))
            # Contradictory/incomplete verdict: approved=True while omitting required BF1 resolution!
            return SimpleNamespace(output=CriticReport(
                approved=True, score=0.9, findings=[], blocking_resolutions=[],
                evidence_check_responses=ev,
            ))

        res_req = payload["revision_resolution_request"]
        assert [item["finding_id"] for item in res_req["blocking_findings"]] == ["BF1"]
        if attempt3_mode == "unsafe_generic_approval_blocked":
            # Unsafe generic approval without explicit BF1 resolution must NEVER publish!
            return SimpleNamespace(output=CriticReport(
                approved=True, score=0.9, findings=[], blocking_resolutions=[],
                evidence_check_responses=ev,
            ))
        if scenario == "missing_resolution_in_approved_verdict":
            # Phase 1B Critic-only retry on Attempt 2 (targeted_revision) repairs the omitted BF1 resolution.
            assert res_req["mode"] == "targeted_revision"
            assert "critic_protocol_correction" in payload
        else:
            assert res_req["mode"] == "full_recovery"
            assert "economic activity" not in payload["report"]["final_report_markdown"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.9,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1",
                    resolved=True,
                    rationale="Current report scopes status strictly to recorded sales and profit.",
                ),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)
    assert runtime.correction.await_count == 1

    if attempt3_mode == "unsafe_generic_approval_blocked":
        # Generic approval omitting BF1 NEVER clears BF1 and NEVER publishes; Phase 1B exhausts without extra Analyst retries.
        assert result["presentation_status"] == "skipped"
        assert result["pptx_path"] is None
        assert result["critic_decision"] == "rejected"
        assert result["analysis_status"] == "rejected"
        assert "missing required blocking finding resolution(s): BF1" in result["reason"]
        if scenario == "missing_resolution_in_approved_verdict":
            assert runtime.analyst.await_count == 1  # Exhausted on Attempt 2 targeted revision without Attempt 3/4.
            assert runtime.critic.await_count == 3
        else:
            assert runtime.analyst.await_count == 2  # Attempts 1 and 3; exhausted on Attempt 3 without Attempt 4.
            assert runtime.critic.await_count == 4
        runtime.presentation.assert_not_called()
        return

    # Legitimate recovery path publishes cleanly.
    assert result["presentation_status"] == "generated", result["reason"]
    if scenario == "missing_resolution_in_approved_verdict":
        # Phase 1B repaired the omitted BF1 resolution via 1 Critic-only retry on Attempt 2 without a new Analyst attempt.
        assert runtime.analyst.await_count == 1
        assert runtime.critic.await_count == 3
        assert any(r["stage"] == "critic_protocol_retry" and r["status"] == "repaired" for r in result["revision_history"])
        return

    assert runtime.analyst.await_count == 2  # Attempt 1 + Attempt 3 recovery.
    assert runtime.critic.await_count == 3

    final_attempt = runtime.validate.call_args.args[0]
    assert len(final_attempt.evidence_history) == 2
    assert final_attempt.evidence_history[0].review_decision_json is not None  # Attempt 1 original rejection.
    assert final_attempt.evidence_history[1].review_decision_json is not None  # Attempt 2 fresh review + resolutions.
    assert final_attempt.evidence_history[1].revision_resolution_request is not None
    post_rev_review = next(r for r in result["revision_history"] if r["stage"] == "post_critic_review")
    assert post_rev_review["attempt"] == 2
    assert post_rev_review["unresolved_finding_ids"] == ["BF1"]
    assert "remain unresolved: BF1" in post_rev_review["resolution_blocker"]

    # Subsequent Analyst retry prompt (Attempt 3) carries compact outstanding_blockers without raw payload duplication.
    p3 = analyst_prompts[1]
    diag3 = json.loads(p3.split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    ctx3 = json.loads(p3.split("Previous attempt:\n")[1].split("\nCurrent evidence:\n")[0])
    assert "resolution_failure" in diag3
    assert [b["finding_id"] for b in diag3["outstanding_blockers"]] == ["BF1"]
    assert "revision_resolution_request" not in ctx3
    assert "proposed_edits" not in json.dumps(ctx3["revisions"])


# ---------------------------------------------------------------------------
# 10. V3 Blocker Persistence, Full Info Propagation & Mixed-Request Hardening
# ---------------------------------------------------------------------------

async def test_v3_missing_resolution_followed_by_stage_error_retains_blockers_into_attempt4(
    runtime, synthetic_retail_csv
):
    """Attempt 1 rejects BF1 -> Attempt 2 omits BF1 resolution -> Attempt 3 crashes (stage_error) ->
    Attempt 4 still carries BF1 in Analyst diagnostics and Critic resolution checklist."""
    analyst_prompts: list[str] = []
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        if len(analyst_prompts) == 2:
            # Attempt 3 crashes with stage_error!
            raise RuntimeError("Simulated Attempt 3 stage_error")
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        if len(analyst_prompts) == 3:
            draft.final_report_markdown = draft.final_report_markdown.replace(
                "while completed orders contain the economic activity in the table",
                "while completed orders account for recorded sales and profit in this table",
            )
        return SimpleNamespace(output=draft)

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        ev = evidence_check_responses_for(payload)
        if len(critic_payloads) == 1:
            return SimpleNamespace(output=_run17_shaped_critic_rejection(payload))
        if len(critic_payloads) == 2:
            # Attempt 2 Critic rejects AND omits BF1 resolution (mixed failure -> routes to Attempt 3 without Critic-only retry).
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.3, findings=[], blocking_resolutions=[],
                evidence_check_responses=ev,
            ))
        # Attempt 4 Critic MUST still receive BF1 despite Attempt 3 stage_error!
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.91, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Resolved on Attempt 4.")
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = lambda prompt, **kw: SimpleNamespace(output=_cf_a1_correction(json.loads(prompt)))
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 3  # Attempts 1, 3 (stage_error), 4.
    assert runtime.correction.await_count == 1  # Attempt 2.
    assert runtime.critic.await_count == 3  # Attempts 1, 2, 4.

    # Attempt 4 diagnostics preserved BF1 AND kept Attempt 3's stage_error distinct.
    p4 = analyst_prompts[2]
    diag4 = json.loads(p4.split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    assert diag4["failure"] == "Analyst failed on attempt 3."
    assert [b["finding_id"] for b in diag4["outstanding_blockers"]] == ["BF1"]


@pytest.mark.parametrize("resolution_strategy", ["corrected_wording_new_position", "removed_assertion", "supported_replacement"])
async def test_v3_legitimate_full_recovery_resolution_modes_publish_without_historical_positions(
    resolution_strategy, runtime, synthetic_retail_csv
):
    """Full recovery may resolve an outstanding blocker via correction at a different position,
    complete removal of the unsupported sentence, or replacement with supported analysis."""
    calls = 0

    async def analyst(prompt, *, deps):
        nonlocal calls
        calls += 1
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        if calls == 2:
            r_ss, r_sp, r_cu, r_cs = draft.selected_evidence
            if resolution_strategy == "corrected_wording_new_position":
                # Completely different structure and line index; fresh current refs only.
                draft.final_report_markdown = "\n".join([
                    "# Rebuilt performance summary",
                    f"Pairwise correlations summarize associations across fields ([[{r_cu}]], [[{r_cs}]]).",
                    "Additional context paragraph shifting line indices.",
                    f"Recorded sales and profit in this table belong exclusively to completed rows ([[{r_ss}]], [[{r_sp}]]).",
                ])
            elif resolution_strategy == "removed_assertion":
                # Removes the unsupported economic-activity clause altogether while citing current totals neutrally.
                draft.final_report_markdown = "\n".join([
                    "# Rebuilt performance summary",
                    f"Observed totals by status are documented directly ([[{r_ss}]], [[{r_sp}]]).",
                    f"Observed descriptive associations are documented directly ([[{r_cu}]], [[{r_cs}]]).",
                ])
            else:  # supported_replacement
                ctx = SimpleNamespace(deps=deps)
                grp = await measure(ctx, "sum", table="Sales", column="units",
                                    grouping={"columns": ["status"], "missing": "exclude"})
                r_units = grp["report_refs"][0]
                draft.selected_evidence.append(r_units)
                draft.final_report_markdown = "\n".join([
                    "# Rebuilt performance summary",
                    f"Completed and voided unit volumes, sales, and profit are reported strictly as recorded columns ([[{r_units}]], [[{r_ss}]], [[{r_sp}]]).",
                    f"Descriptive correlations are strictly associative ([[{r_cu}]], [[{r_cs}]]).",
                ])
        return SimpleNamespace(output=draft)

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        ev = evidence_check_responses_for(payload)
        if critic_calls == 1:
            return SimpleNamespace(output=_run17_shaped_critic_rejection(payload))
        if critic_calls == 2:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.3, findings=[],
                blocking_resolutions=[
                    BlockingFindingResolution(finding_id="BF1", resolved=False, rationale="Still unresolved.")
                ],
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert "target" not in res_req["blocking_findings"][0]  # No brittle line-position requirement!
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.92, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1", resolved=True,
                    rationale=f"Resolved cleanly via {resolution_strategy} against current evidence.",
                ),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = lambda prompt, **kw: SimpleNamespace(output=_cf_a1_correction(json.loads(prompt)))
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)
    assert result["presentation_status"] == "generated", result["reason"]
    assert result["critic_score"] == 0.92

    # Tampering with full-recovery resolution checklist invalidates Critic 3's bound review!
    final_attempt = runtime.validate.call_args.args[0]
    saved_req = final_attempt.revision_resolution_request
    final_attempt.revision_resolution_request = {**saved_req, "current_draft_digest": "tampered"}
    assert final_attempt.paired_decision() is None and final_attempt.publication_blocker()
    final_attempt.revision_resolution_request = saved_req
    assert final_attempt.publication_blocker() is None


@pytest.mark.parametrize("partial_mode", ["complete_partial_with_new_finding", "incomplete_omits_bf2"])
async def test_v3_multiple_outstanding_blockers_partial_resolution_and_stable_ids(
    partial_mode, runtime, synthetic_retail_csv
):
    """Two blocking findings (BF1, BF2): partial resolution blocks Attempt 2, keeps BF2's exact ID,
    assigns BF3 to any newly raised blocker (never renumbering), and incomplete reviews clear neither."""
    analyst_prompts: list[str] = []
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        if len(analyst_prompts) == 2:
            draft.final_report_markdown = draft.final_report_markdown.replace(
                "while completed orders contain the economic activity in the table",
                "while completed orders account for recorded sales and profit in this table",
            ).replace(
                "while sales and profit are tightly aligned",
                "while sales and profit are descriptively associated",
            )
        return SimpleNamespace(output=draft)

    two_block_rejection = CriticReport(
        approved=False,
        score=0.3,
        findings=[
            CriticalFinding(
                finding_type="unsupported_claim",
                affected_insight="Voided orders carry no recorded sales or profit, while completed orders contain the economic activity in the table.",
                reason="Narrow wording to recorded sales and profit in this table.",
                severity="block",
            ),
            CriticalFinding(
                finding_type="weak_signal_overstatement",
                affected_insight="Units are moderately associated with sales, while sales and profit are tightly aligned.",
                reason="Keep correlation wording explicitly associative rather than implying alignment.",
                severity="block",
            ),
        ],
    )

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        ev = evidence_check_responses_for(payload)
        if len(critic_payloads) == 1:
            return SimpleNamespace(output=two_block_rejection.model_copy(update={"evidence_check_responses": ev}))
        if len(critic_payloads) == 2:
            assert [b["finding_id"] for b in payload["revision_resolution_request"]["blocking_findings"]] == ["BF1", "BF2"]
            if partial_mode == "complete_partial_with_new_finding":
                # BF1 resolved, BF2 unresolved, PLUS brand-new blocking finding -> must get stable ID BF3!
                return SimpleNamespace(output=CriticReport(
                    approved=False,
                    score=0.3,
                    findings=[
                        CriticalFinding(
                            finding_type="missing_limitations",
                            affected_insight="Focus operational review on completed orders.",
                            reason="Qualify operational recommendation scope explicitly.",
                            severity="block",
                        ),
                    ],
                    blocking_resolutions=[
                        BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="BF1 narrowed cleanly."),
                        BlockingFindingResolution(finding_id="BF2", resolved=False, rationale="BF2 still overstated."),
                    ],
                    evidence_check_responses=ev,
                ))
            # Incomplete review: marks BF1 resolved but OMITS BF2 -> neither BF1 nor BF2 may clear!
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.3,
                findings=[],
                blocking_resolutions=[
                    BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="BF1 narrowed."),
                ],
                evidence_check_responses=ev,
            ))
        # Attempt 3 Critic: verify exact stable IDs carried forward!
        res_req = payload["revision_resolution_request"]
        ids = [b["finding_id"] for b in res_req["blocking_findings"]]
        expected = ["BF2", "BF3"] if partial_mode == "complete_partial_with_new_finding" else ["BF1", "BF2"]
        assert ids == expected
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.9,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id=fid, resolved=True, rationale=f"Resolved {fid} on Attempt 3.")
                for fid in ids
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = lambda prompt, **kw: SimpleNamespace(output=_cf_a1_correction(json.loads(prompt)))
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)
    assert result["presentation_status"] == "generated", result["reason"]
    diag3 = json.loads(analyst_prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    expected_ids = ["BF2", "BF3"] if partial_mode == "complete_partial_with_new_finding" else ["BF1", "BF2"]
    assert [b["finding_id"] for b in diag3["outstanding_blockers"]] == expected_ids


async def test_v3_structural_failure_reaches_both_correction_and_critic_resolution(
    runtime, synthetic_retail_csv
):
    """Exact independent-review reproduction: aligned structural_failure must propagate to BOTH
    the correction request AND the Critic resolution checklist (and persist into Attempt 3 on failure)."""
    sf_text = "Qualify the voided and completed orders statement because returns were excluded from recorded sales."
    captured_corr_reqs: list[dict] = []
    critic_payloads: list[dict] = []
    analyst_prompts: list[str] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        return SimpleNamespace(output=await _build_run17_shaped_draft(deps, runtime.multi.return_value.output))

    def correct(prompt, *, usage_limits):
        req = json.loads(prompt)
        captured_corr_reqs.append(req)
        return SimpleNamespace(output=_cf_a1_correction(req))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        ev = evidence_check_responses_for(payload)
        if len(critic_payloads) == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.3,
                structural_failures=[sf_text],
                findings=[
                    CriticalFinding(
                        finding_type="unsupported_claim",
                        affected_insight="Voided orders carry no recorded sales or profit, while completed orders contain the economic activity in the table.",
                        reason="Narrow wording to recorded sales and profit in this table.",
                        severity="block",
                    ),
                ],
                required_rewrites=[
                    RevisionRewrite(
                        insight_id="insight_wrong",
                        issue_type="hallucination",
                        fix_instruction="Qualify the voided and completed orders statement to state only recorded sales and profit.",
                    ),
                ],
                revision_instructions="Qualify the voided and completed orders statement to recorded sales and profit only.",
                evidence_check_responses=ev,
            ))
        if len(critic_payloads) == 2:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.3, findings=[],
                blocking_resolutions=[
                    BlockingFindingResolution(finding_id="BF1", resolved=False, rationale="Returns caveat still missing.")
                ],
                evidence_check_responses=ev,
            ))
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.9, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Returns caveat added.")
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)
    assert result["presentation_status"] == "generated", result["reason"]

    # 1. Reached correction_agent request!
    corr_req, = captured_corr_reqs
    block_target = next(t for t in corr_req["targets"].values() if t["severity"] == "block")
    assert sf_text in block_target["critic_feedback"][0]["structural_failures"]
    assert "Qualify the voided and completed orders statement" in corr_req["revision_instructions"]

    # 2. Reached Attempt 2 fresh Critic resolution checklist!
    res_req_2 = critic_payloads[1]["revision_resolution_request"]
    assert sf_text in res_req_2["blocking_findings"][0]["aligned_structural_failures"]
    assert "Qualify the voided and completed orders statement" in res_req_2["source_revision_instructions"]

    # 3. Persisted into Attempt 3 Analyst diagnostics AND Attempt 3 Critic full-recovery checklist!
    diag3 = json.loads(analyst_prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    assert sf_text in diag3["outstanding_blockers"][0]["aligned_structural_failures"]
    res_req_3 = critic_payloads[2]["revision_resolution_request"]
    assert sf_text in res_req_3["blocking_findings"][0]["aligned_structural_failures"]


async def test_v3_mixed_analytical_and_textual_request_rejected_and_preserved_if_misrouted(
    runtime, synthetic_retail_csv, monkeypatch
):
    """Exact independent-review reproduction: mixed textual + analytical request is rejected by
    plan_post_critic_revision; AND even if a fallible classifier ever misrouted a mixed request,
    the full original instructions propagate to Correction, Critic 2, and Attempt 3 without disappearing."""
    df, draft, report = await _sample_draft_and_report()
    mixed_text = "Rephrase the completed orders statement and derive median profit by region."
    mixed_decision = CriticReport(
        approved=False,
        score=0.3,
        findings=[
            CriticalFinding(
                finding_type="unsupported_claim",
                affected_insight="Completed orders contain the entire economic activity across all markets.",
                reason="Narrow wording to recorded sales in this table.",
                severity="block",
            ),
        ],
        revision_instructions=mixed_text,
    )
    # 1. Eligibility prefers full recovery on the exact reproduced mixed analytical/textual request.
    plan = plan_post_critic_revision(draft, report, mixed_decision, frames={"Sales": df})
    assert not plan.eligible and plan.request is None

    # 2. Defense-in-depth: even if a fallible classifier misroutes a mixed request whose analytical part
    # uses unusual phrasing, the full original instruction propagates to Correction, Critic 2, and Attempt 3,
    # and a wording-only edit cannot silently discharge it.
    unusual_mixed = (
        "Narrow the voided and completed orders wording to recorded sales, and also supply a fresh "
        "regional profitability cross-check on completed orders."
    )
    orig_plan_fn = missions.plan_post_critic_revision

    def simulate_fallible_classifier(d, r, dec, **kw):
        # Force eligibility on the first rejection to verify defense-in-depth when classification errs.
        clean_dec = dec.model_copy(update={"revision_instructions": "Narrow the voided and completed orders wording to recorded sales in this table."})
        p = orig_plan_fn(d, r, clean_dec, **kw)
        assert p.eligible and p.request is not None
        p.request["revision_instructions"] = unusual_mixed
        p.metadata["source_revision_instructions"] = unusual_mixed
        p.metadata["blocking_findings"][0]["source_revision_instructions"] = unusual_mixed
        return p

    monkeypatch.setattr(missions, "plan_post_critic_revision", simulate_fallible_classifier)
    captured_corr: list[dict] = []
    critic_payloads: list[dict] = []
    analyst_prompts: list[str] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        return SimpleNamespace(output=await _build_run17_shaped_draft(deps, runtime.multi.return_value.output))

    def correct(prompt, *, usage_limits):
        req = json.loads(prompt)
        captured_corr.append(req)
        return SimpleNamespace(output=_cf_a1_correction(req))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        ev = evidence_check_responses_for(payload)
        if len(critic_payloads) == 1:
            return SimpleNamespace(output=_run17_shaped_critic_rejection(payload).model_copy(
                update={"revision_instructions": unusual_mixed}
            ))
        if len(critic_payloads) == 2:
            # Wording-only edit did NOT satisfy the analytical part -> Critic 2 marks resolved=False!
            assert payload["revision_resolution_request"]["source_revision_instructions"] == unusual_mixed
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.3, findings=[],
                blocking_resolutions=[
                    BlockingFindingResolution(
                        finding_id="BF1", resolved=False,
                        rationale="Wording-only edit left the regional profitability cross-check unsatisfied.",
                    ),
                ],
                evidence_check_responses=ev,
            ))
        # Attempt 3 Critic still sees the preserved mixed instruction verbatim!
        assert payload["revision_resolution_request"]["blocking_findings"][0]["source_revision_instructions"] == unusual_mixed
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.9, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Full recovery satisfied all requirements.")
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)
    assert result["presentation_status"] == "generated", result["reason"]
    assert captured_corr[0]["revision_instructions"] == unusual_mixed
    diag3 = json.loads(analyst_prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    assert diag3["outstanding_blockers"][0]["source_revision_instructions"] == unusual_mixed


# ---------------------------------------------------------------------------
# 11. V4 Blocker Reconciliation Transition Matrix & Shared Requirements
# ---------------------------------------------------------------------------

def _make_paired_attempt(
    decision: CriticReport | None,
    *,
    outstanding_blockers: list[dict] | None = None,
    shared_requirements: list[dict] | None = None,
    review_attempt: int = 2,
    with_resolution_req: bool = True,
) -> Attempt:
    """Create a minimal Attempt with provenance-bound blockers and an optional paired CriticReport."""
    from lib.revision import build_full_recovery_resolution_request
    from lib.validation import build_blocker_bindings
    from schema import AnalystOutput

    blockers = list(outstanding_blockers or ())
    shared = list(shared_requirements or ())
    bindings, shared_digest = build_blocker_bindings(blockers, shared)
    att = Attempt(
        outstanding_blocker_ids=tuple(fid for fid, _ in bindings),
        outstanding_blocker_bindings=bindings,
        shared_requirements_digest=shared_digest,
    )
    att.report = AnalystOutput(
        claims=[],
        obligations=[],
        validation_notes=["ok"],
        hypothesis_validation="ok",
        final_report_markdown="ok",
    )
    att.issues = ()
    if with_resolution_req and blockers:
        att.revision_resolution_request = build_full_recovery_resolution_request(
            blockers,
            review_attempt=review_attempt,
            current_draft_digest=f"d{review_attempt}",
            shared_requirements=shared,
        )
    if decision is not None:
        att.review = Review(att.digest(), decision.model_dump_json())
    return att


def _blocker_record(fid: str, ftype: str, target: str, reason: str) -> dict:
    return {
        "finding_id": fid,
        "source_attempt": 1,
        "source_review_digest": "rev1",
        "finding_type": ftype,
        "severity": "block",
        "affected_insight": target,
        "reason": reason,
        "aligned_structural_failures": [],
        "fix_instructions": [],
        "source_revision_instructions": None,
        "original_text": target,
    }


@pytest.mark.parametrize("case,active_ids,resolutions,new_findings,expected_ids,expected_next_seq", [
    (
        "missing_bf1_resolution_plus_new_blocker",
        ["BF1"],
        [],
        [CriticalFinding(finding_type="missing_limitations", affected_insight="Margin paragraph", reason="State complete-pair exclusion.", severity="block")],
        ["BF1", "BF2"],
        3,
    ),
    (
        "incomplete_resolution_plus_multiple_new_blockers",
        ["BF1", "BF2"],
        [BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Fixed BF1.")],
        [
            CriticalFinding(finding_type="missing_limitations", affected_insight="Margin paragraph", reason="State complete-pair exclusion.", severity="block"),
            CriticalFinding(finding_type="correlation_causation_error", affected_insight="Correlation paragraph", reason="Avoid causal claim.", severity="block"),
        ],
        ["BF1", "BF2", "BF3", "BF4"],
        5,
    ),
    (
        "unknown_resolution_id_plus_valid_new_finding",
        ["BF1"],
        [
            BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Fixed BF1."),
            BlockingFindingResolution(finding_id="BF99", resolved=True, rationale="Unknown."),
        ],
        [CriticalFinding(finding_type="missing_limitations", affected_insight="Margin paragraph", reason="State complete-pair exclusion.", severity="block")],
        ["BF1", "BF2"],
        3,
    ),
    (
        "complete_partial_resolution_plus_new_findings",
        ["BF1", "BF2"],
        [
            BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Fixed BF1."),
            BlockingFindingResolution(finding_id="BF2", resolved=False, rationale="BF2 still open."),
        ],
        [
            CriticalFinding(finding_type="missing_limitations", affected_insight="Margin paragraph", reason="State complete-pair exclusion.", severity="block"),
            CriticalFinding(finding_type="redundancy", affected_insight="Duplicate summary", reason="Remove duplicate line.", severity="block"),
        ],
        ["BF2", "BF3", "BF4"],
        5,
    ),
    (
        "distinct_blockers_same_type_and_target_different_reason",
        ["BF1"],
        [],
        [CriticalFinding(
            finding_type="unsupported_claim",
            affected_insight="Completed orders target",
            reason="Returns were excluded from recorded net sales without disclosure.",
            severity="block",
        )],
        ["BF1", "BF2"],
        3,
    ),
    (
        "exact_duplicate_restatement_deduplicated",
        ["BF1"],
        [],
        [CriticalFinding(
            finding_type="unsupported_claim",
            affected_insight="Completed orders target",
            reason="Overstates economic activity beyond recorded sales.",
            severity="block",
        )],
        ["BF1"],
        2,
    ),
    (
        "unavailable_critic_decision_preserves_state",
        ["BF1"],
        None,
        [],
        ["BF1"],
        2,
    ),
])
def test_v4_reconcile_outstanding_blockers_transition_matrix(
    case, active_ids, resolutions, new_findings, expected_ids, expected_next_seq
):
    seed = {
        "BF1": _blocker_record(
            "BF1", "unsupported_claim", "Completed orders target",
            "Overstates economic activity beyond recorded sales.",
        ),
        "BF2": _blocker_record(
            "BF2", "weak_signal_overstatement", "Correlation target",
            "Keep correlation strictly associative.",
        ),
    }
    outstanding = [seed[fid] for fid in active_ids]
    start_seq = len(active_ids) + 1
    existing_shared = [{
        "source_attempt": 1,
        "source_review_digest": "rev1",
        "linked_finding_ids": list(active_ids),
        "structural_failures": ["Existing shared scope requirement."],
        "required_rewrites": [],
    }]

    if resolutions is None:
        att = _make_paired_attempt(None, outstanding_blockers=outstanding, shared_requirements=existing_shared, review_attempt=2)
    else:
        decision = CriticReport(
            approved=False, score=0.3, findings=new_findings, blocking_resolutions=resolutions,
        )
        att = _make_paired_attempt(decision, outstanding_blockers=outstanding, shared_requirements=existing_shared, review_attempt=2)

    updated, shared_out, next_seq = missions._reconcile_outstanding_blockers(
        outstanding, att, 2, start_seq, existing_shared,
    )
    assert [b["finding_id"] for b in updated] == expected_ids
    assert next_seq == expected_next_seq
    # Existing shared requirements survive whenever any linked blocker remains active.
    assert len(shared_out) >= 1


def test_v4_shared_review_requirements_attributed_or_preserved_across_partial_resolution():
    """Unambiguously attributable requirements bind directly; ambiguous review-level requirements
    are preserved in shared_requirements without invented attribution and survive partial resolution."""
    bf1 = _blocker_record("BF1", "unsupported_claim", "Completed orders target", "Overstates economic activity.")
    sf_direct = "Margin paragraph lacks complete-pair exclusion disclosure."
    sf_shared = "Reconcile cross-section scope caveats across both findings before publication."
    rw_direct = RevisionRewrite(
        insight_id="i1", issue_type="hallucination",
        fix_instruction="Add complete-pair exclusion disclosure to the margin paragraph.",
    )
    rw_shared = RevisionRewrite(
        insight_id="i2", issue_type="hallucination",
        fix_instruction="Align cross-section scope caveats across the entire report.",
    )
    decision_att2 = CriticReport(
        approved=False,
        score=0.3,
        findings=[
            CriticalFinding(
                finding_type="missing_limitations",
                affected_insight="Margin paragraph",
                reason="State complete-pair exclusion explicitly.",
                severity="block",
            ),
            CriticalFinding(
                finding_type="correlation_causation_error",
                affected_insight="Association paragraph",
                reason="Avoid causal phrasing in descriptive correlations.",
                severity="block",
            ),
        ],
        structural_failures=[sf_direct, sf_shared],
        required_rewrites=[rw_direct, rw_shared],
        blocking_resolutions=[],  # Omitted BF1 -> BF1 stays active AND BF2, BF3 recorded!
    )
    att2 = _make_paired_attempt(decision_att2, outstanding_blockers=[bf1], shared_requirements=[], review_attempt=2)
    blockers, shared, next_seq = missions._reconcile_outstanding_blockers([bf1], att2, 2, 2, [])
    assert [b["finding_id"] for b in blockers] == ["BF1", "BF2", "BF3"]
    assert next_seq == 4

    by_id = {b["finding_id"]: b for b in blockers}
    # Direct attribution succeeded unambiguously for BF2 (margin paragraph).
    assert sf_direct in by_id["BF2"]["aligned_structural_failures"]
    assert rw_direct.fix_instruction in by_id["BF2"]["fix_instructions"]
    # Ambiguous requirements were NOT invented onto BF2 or BF3, and were preserved at review level!
    assert sf_shared not in by_id["BF2"]["aligned_structural_failures"]
    assert sf_shared not in by_id["BF3"]["aligned_structural_failures"]
    assert len(shared) == 1
    assert shared[0]["structural_failures"] == [sf_shared]
    assert shared[0]["required_rewrites"] == [{"issue_type": "hallucination", "fix_instruction": rw_shared.fix_instruction}]
    assert shared[0]["linked_finding_ids"] == ["BF1", "BF2", "BF3"]

    # Partial resolution on Attempt 3 clears BF1 and BF2 while leaving BF3 open -> shared requirement MUST survive!
    decision_att3 = CriticReport(
        approved=False,
        score=0.3,
        findings=[],
        blocking_resolutions=[
            BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Fixed BF1."),
            BlockingFindingResolution(finding_id="BF2", resolved=True, rationale="Fixed BF2."),
            BlockingFindingResolution(finding_id="BF3", resolved=False, rationale="BF3 still open."),
        ],
    )
    att3 = _make_paired_attempt(decision_att3, outstanding_blockers=blockers, shared_requirements=shared, review_attempt=3)
    blockers3, shared3, _ = missions._reconcile_outstanding_blockers(blockers, att3, 3, next_seq, shared)
    assert [b["finding_id"] for b in blockers3] == ["BF3"]
    assert len(shared3) == 1 and shared3[0]["structural_failures"] == [sf_shared]

    # Once BF3 is also resolved, shared requirement clears cleanly.
    decision_att4 = CriticReport(
        approved=True,
        score=0.9,
        findings=[],
        blocking_resolutions=[BlockingFindingResolution(finding_id="BF3", resolved=True, rationale="Fixed BF3.")],
    )
    att4 = _make_paired_attempt(decision_att4, outstanding_blockers=blockers3, shared_requirements=shared3, review_attempt=4)
    blockers4, shared4, _ = missions._reconcile_outstanding_blockers(blockers3, att4, 4, next_seq, shared3)
    assert blockers4 == [] and shared4 == []


@pytest.mark.parametrize("recovery_path", ["resolve_only_bf1_blocked", "stage_error_then_complete_resolution_publishes"])
async def test_v4_missing_resolution_plus_new_blockers_end_to_end(
    recovery_path, runtime, synthetic_retail_csv
):
    """End-to-end reproduction of the V3 review defects:
    Attempt 1 rejects BF1 -> Attempt 2 omits BF1 resolution and raises 2 distinct new blockers + shared
    structural_failure/rewrite -> Attempt 3 resolving only BF1 or giving generic approval CANNOT publish,
    while intermediate stage_error preserves all active blockers + shared requirements and complete
    explicit resolution on Attempt 4 publishes (with full digest tamper protection)."""
    analyst_prompts: list[str] = []
    critic_payloads: list[dict] = []
    shared_sf = "Reconcile cross-section scope caveats across both new findings."
    shared_rw = "Ensure every section reflects consistent scope caveats."

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        if recovery_path == "stage_error_then_complete_resolution_publishes" and len(analyst_prompts) == 2:
            raise RuntimeError("Simulated Attempt 3 stage_error")
        draft = await _build_run17_shaped_draft(deps, runtime.multi.return_value.output)
        if len(analyst_prompts) >= 2:
            draft.final_report_markdown = draft.final_report_markdown.replace(
                "while completed orders contain the economic activity in the table",
                "while completed orders account for recorded sales and profit in this table",
            )
        return SimpleNamespace(output=draft)

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        call_n = len(critic_payloads)
        ev = evidence_check_responses_for(payload)
        if call_n == 1:
            return SimpleNamespace(output=_run17_shaped_critic_rejection(payload))
        if call_n == 2:
            # Attempt 2 Critic omits BF1 resolution AND raises two new distinct blocking findings + shared requirements!
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.3,
                findings=[
                    CriticalFinding(
                        finding_type="unsupported_claim",
                        affected_insight="Voided orders carry no recorded sales or profit, while completed orders contain the economic activity in the table.",
                        reason="Returns were excluded from recorded sales without explicit disclosure.",
                        severity="block",
                    ),
                    CriticalFinding(
                        finding_type="missing_limitations",
                        affected_insight="Focus operational review on completed orders.",
                        reason="Qualify operational recommendation scope explicitly.",
                        severity="block",
                    ),
                ],
                structural_failures=[shared_sf],
                required_rewrites=[RevisionRewrite(insight_id="i9", issue_type="hallucination", fix_instruction=shared_rw)],
                blocking_resolutions=[],  # Missing BF1 resolution!
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1", "BF2", "BF3"]
        assert res_req["shared_requirements"][0]["structural_failures"] == [shared_sf]
        assert res_req["shared_requirements"][0]["required_rewrites"][0]["fix_instruction"] == shared_rw
        if recovery_path == "resolve_only_bf1_blocked":
            if call_n == 3:
                # Resolving ONLY BF1 while omitting BF2 and BF3 MUST NOT authorize publication!
                return SimpleNamespace(output=CriticReport(
                    approved=True, score=0.92, findings=[],
                    blocking_resolutions=[
                        BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Fixed BF1 only.")
                    ],
                    evidence_check_responses=ev,
                ))
            # Attempt 4 generic approval MUST ALSO fail!
            return SimpleNamespace(output=CriticReport(
                approved=True, score=0.95, findings=[], blocking_resolutions=[],
                evidence_check_responses=ev,
            ))
        # Legitimate complete explicit resolution of BF1, BF2, BF3 on Attempt 4 publishes!
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.93,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id=fid, resolved=True, rationale=f"Explicitly resolved {fid}.")
                for fid in ("BF1", "BF2", "BF3")
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = lambda prompt, **kw: SimpleNamespace(output=_cf_a1_correction(json.loads(prompt)))
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)

    if recovery_path == "resolve_only_bf1_blocked":
        assert result["presentation_status"] == "skipped"
        assert result["pptx_path"] is None
        assert result["critic_decision"] == "rejected"
        assert "missing required blocking finding resolution(s): BF1, BF2, BF3" in result["reason"]
        runtime.presentation.assert_not_called()
        # Attempt 3 Analyst diagnostics received all 3 blockers AND shared requirements.
        diag3 = json.loads(analyst_prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
        assert [b["finding_id"] for b in diag3["outstanding_blockers"]] == ["BF1", "BF2", "BF3"]
        assert diag3["shared_outstanding_requirements"][0]["structural_failures"] == [shared_sf]
        return

    # stage_error_then_complete_resolution_publishes: Attempt 3 stage_error preserved all state into Attempt 4!
    assert result["presentation_status"] == "generated", result["reason"]
    assert result["critic_score"] == 0.93
    diag4 = json.loads(analyst_prompts[2].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    assert diag4["failure"] == "Analyst failed on attempt 3."
    assert [b["finding_id"] for b in diag4["outstanding_blockers"]] == ["BF1", "BF2", "BF3"]
    assert diag4["shared_outstanding_requirements"][0]["structural_failures"] == [shared_sf]

    # Tampering with shared_requirements inside Attempt 4's resolution checklist invalidates Critic 4's bound review!
    final_attempt = runtime.validate.call_args.args[0]
    saved_req = final_attempt.revision_resolution_request
    final_attempt.revision_resolution_request = {**saved_req, "shared_requirements": []}
    assert final_attempt.paired_decision() is None and final_attempt.publication_blocker()
    final_attempt.revision_resolution_request = saved_req
    assert final_attempt.publication_blocker() is None


async def test_targeted_post_critic_revision_blocks_when_critic2_omits_evidence_checks(
    runtime, synthetic_retail_csv
):
    """Evidence checks are enforced consistently on targeted post-Critic revision (Attempt 2) and full recovery."""
    async def analyst(prompt, *, deps):
        return SimpleNamespace(output=await _build_run17_shaped_draft(deps, runtime.multi.return_value.output))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        ev = evidence_check_responses_for(payload)
        if critic_calls == 1:
            return SimpleNamespace(output=_run17_shaped_critic_rejection(payload))
        res_req = payload["revision_resolution_request"]
        resolutions = [
            BlockingFindingResolution(finding_id=item["finding_id"], resolved=True, rationale="Wording resolved.")
            for item in res_req["blocking_findings"]
        ]
        if critic_calls == 2:
            # Attempt 2 (targeted revision) resolves BF1 but OMITS evidence_check_responses -> MUST BLOCK!
            return SimpleNamespace(output=CriticReport(
                approved=True, score=0.9, findings=[], blocking_resolutions=resolutions,
                evidence_check_responses=[],
            ))
        # Attempt 3 (full recovery) supplies BOTH resolutions and evidence_check_responses -> PUBLISHES!
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.91, findings=[], blocking_resolutions=resolutions,
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = lambda prompt, **kw: SimpleNamespace(output=_cf_a1_correction(json.loads(prompt)))
    runtime.critic.side_effect = critic

    result = await run_route("multi", synthetic_retail_csv)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.correction.await_count == 1
    # Phase 1B repairs Attempt 2's omitted evidence_check_responses via 1 Critic-only retry without a full Analyst retry.
    assert runtime.analyst.await_count == 1
    assert runtime.critic.await_count == 3
    retry_rec = next(r for r in result["revision_history"] if r["stage"] == "critic_protocol_retry")
    assert retry_rec["attempt"] == 2 and retry_rec["call_path"] == "targeted_revision" and retry_rec["status"] == "repaired"
    assert "missing required evidence check response(s)" in retry_rec["initial_error"]
