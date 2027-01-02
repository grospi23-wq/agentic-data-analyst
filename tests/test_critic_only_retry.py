"""Phase 1B regressions: bounded Critic-only protocol retry and per-kind evidence check guidance."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.usage import UsageLimits

import missions
from agents import load_prompt, measure_table
from lib.critic_review import critic_protocol_error, safe_critic_exception_summary
from lib.evidence_checks import classify_evidence_check_responses, verify_evidence_check_responses
from lib.measurements import MeasurementSpec, ScalarClaim, calculate
from lib.validation import Attempt, Evidence, EvidenceLedger
from schema import (
    AnalystDraft,
    AnalystOutput,
    AssertedAssociation,
    AssociationCheckResponse,
    BlockingFindingResolution,
    ComparableSumsCheckResponse,
    CorrectedLine,
    CriticalFinding,
    CriticReport,
    DraftCorrection,
    RevisionRewrite,
)
from test_mission_reliability import (
    evidence_check_responses_for,
    obligations_for_prompt,
    runtime,  # noqa: F401
)


def _sanitized_k5_frame() -> pd.DataFrame:
    """Synthetic 3-column frame reproducing K5's two adjacent Pearson correlations (units-sales, sales-cost)."""
    return pd.DataFrame({
        "units": [10, 20, 30, 40, 50],
        "sales": [100, 210, 290, 410, 500],
        "cost": [80, 170, 230, 330, 405],
    })


async def _k5_analyst_draft(prompt: str, *, deps, planning_mode: str, table: str = "InvoicesK5") -> AnalystDraft:
    ctx = SimpleNamespace(deps=deps)
    r1 = json.loads(await measure_table(
        ctx, table, measurement={"method": "pearson", "column": "units", "second_column": "sales"}
    ))
    r2 = json.loads(await measure_table(
        ctx, table, measurement={"method": "pearson", "column": "sales", "second_column": "cost"}
    ))
    ref1, ref2 = r1["report_refs"][0], r2["report_refs"][0]
    obs = obligations_for_prompt(prompt, [ref1, ref2]) if planning_mode == "cdo" else []
    return AnalystDraft(
        selected_evidence=[ref1, ref2],
        obligations=obs,
        material_limitations=["Direct correlation between units and cost was not measured."],
        validation_notes=["Verified pairwise Pearson correlations."],
        hypothesis_validation=(
            f"Units correlate positively with sales [[{ref1}]] and sales correlate positively with cost [[{ref2}]]; "
            "no direct units-to-cost correlation is asserted."
        ),
        final_report_markdown=(
            "## Findings\n"
            f"- Units and sales move together [[{ref1}]], and sales and cost move together [[{ref2}]]. "
            "Direct units-to-cost correlation is neither measured nor asserted."
        ),
        charts=[],
    )


def _valid_association_response(payload: dict) -> list[AssociationCheckResponse]:
    chk = payload["evidence_checks"][0]
    assert chk["kind"] == "association"
    asserted = [
        AssertedAssociation(
            columns=list(m["columns"]),
            direction=m["sign"],
            group_scope="ungrouped",
            claim_refs=[m["claim_ref"]],
        )
        for m in chk["measured_pairs"]
    ]
    return [AssociationCheckResponse(
        check_id=chk["check_id"],
        asserted_associations=asserted,
        missing_pairs=[],
        rationale="Report cites both measured Pearson pairs and disclaims direct units-to-cost correlation.",
    )]


# ---------------------------------------------------------------------------
# 1. K5 omitted EC1 repaired in-place via 1 Critic-only retry (cdo & autonomous)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("planning_mode", ["cdo", "autonomous"])
async def test_k5_omitted_ec1_repaired_by_single_critic_only_retry_both_modes(planning_mode, tmp_path, runtime):
    if planning_mode == "cdo":
        source_path = tmp_path / "InvoicesK5.xlsx"
        with pd.ExcelWriter(source_path) as writer:
            _sanitized_k5_frame().to_excel(writer, sheet_name="InvoicesK5", index=False)
            pd.DataFrame({"note_id": [1, 2]}).to_excel(writer, sheet_name="Notes", index=False)
        multi = runtime.multi.return_value.output
        multi.analysis_mode = "separate"
        multi.joins_to_execute = []
        multi.business_hypothesis = "Units, sales, and cost move together pairwise."
        multi.primary_questions = ["How do units and sales, and sales and cost, correlate?"]
        multi.per_sheet_plans = [
            multi.per_sheet_plans[0].model_copy(update={
                "sheet_name": "InvoicesK5",
                "id_like_columns": [],
                "excluded_from_profiling": [],
                "correlation_columns": ["units", "sales", "cost"],
            })
        ]
    else:
        source_path = tmp_path / "InvoicesK5.csv"
        _sanitized_k5_frame().to_csv(source_path, index=False)

    critic_payloads: list[dict] = []
    critic_kwargs: list[dict] = []

    async def analyst(prompt, *, deps):
        return SimpleNamespace(output=await _k5_analyst_draft(prompt, deps=deps, planning_mode=planning_mode))

    def critic(prompt, **kwargs):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        critic_kwargs.append(kwargs)
        if len(critic_payloads) == 1:
            # K5 Attempt 2 failure: Critic approves at 0.93 but omits EC1.
            return SimpleNamespace(output=CriticReport(
                approved=True, presentation_approved=None, score=0.93, findings=[],
                evidence_check_responses=[],
            ))
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.93, findings=[],
            evidence_check_responses=_valid_association_response(payload),
        ))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    if planning_mode == "cdo":
        result = await missions.execute_multi_sheet_mission(str(source_path), render_presentation=False)
    else:
        result = await missions.execute_analysis_mission(
            str(source_path), render_presentation=False, planning_mode="autonomous"
        )

    assert result["analysis_status"] == "completed", result["reason"]
    assert result["critic_decision"] == "approved"
    assert runtime.analyst.await_count == 1  # NO extra Analyst attempt!
    assert result["measurement_replay"] == []  # NO measurement replay!
    assert runtime.critic.await_count == 2  # 1 initial + 1 Critic-only corrective retry.
    assert critic_payloads[0]["review_digest"] == critic_payloads[1]["review_digest"]
    assert result["analytical_result"].review_digest == critic_payloads[0]["review_digest"]

    # Corrective retry enforces 1-request UsageLimits (no multiplied SDK retries).
    assert critic_kwargs[0] == {}
    assert critic_kwargs[1]["usage_limits"] == UsageLimits(request_limit=1, tool_calls_limit=0)

    # Targeted protocol feedback includes exact per-kind guidance & absent_adjacent_pairs distinction.
    corr = critic_payloads[1]["critic_protocol_correction"]
    assert corr["review_digest"] == critic_payloads[0]["review_digest"]
    assert "EC1" in corr["protocol_error"]
    req_ec = corr["required_evidence_checks"][0]
    assert req_ec["check_id"] == "EC1" and req_ec["kind"] == "association"
    assert "recommendation_respects_scope" in req_ec["forbidden_fields"]
    assert req_ec["absent_adjacent_pairs_input_only"] == [["cost", "units"]]
    assert "absent_adjacent_pairs" in req_ec["note"] and "missing_pairs=[]" in req_ec["note"]

    # Audit trail records the repair without mutating candidate digest.
    retry_audit = next(r for r in result["revision_history"] if r["stage"] == "critic_protocol_retry")
    assert retry_audit["attempt"] == 1
    assert retry_audit["call_path"] == "standard"
    assert retry_audit["status"] == "repaired"
    assert retry_audit["review_digest"] == critic_payloads[0]["review_digest"]


# ---------------------------------------------------------------------------
# 2. Targeted post-Critic revision call path repairs protocol omission in-place
# ---------------------------------------------------------------------------


async def test_targeted_post_critic_revision_call_path_repairs_omitted_ec1_in_place(tmp_path, runtime):
    csv_path = tmp_path / "InvoicesK5Rev.csv"
    _sanitized_k5_frame().to_csv(csv_path, index=False)

    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        draft = await _k5_analyst_draft(prompt, deps=deps, planning_mode="autonomous", table="InvoicesK5Rev")
        draft.final_report_markdown = draft.final_report_markdown.replace(
            "Direct units-to-cost correlation is neither measured nor asserted.",
            "This pattern holds across every market nationwide while direct units-to-cost correlation is not measured.",
        )
        return SimpleNamespace(output=draft)

    def correction(prompt, *, usage_limits):
        req = json.loads(prompt)
        (target, task), = req["targets"].items()
        fixed = task["line"].replace(
            "This pattern holds across every market nationwide while direct units-to-cost correlation is not measured.",
            "Direct units-to-cost correlation is neither measured nor asserted.",
        )
        return SimpleNamespace(output=DraftCorrection(
            base_digest=req["base_digest"],
            edits=[CorrectedLine(target=target, text=fixed)],
            reason="Rephrase wording to scope strictly to recorded rows.",
        ))

    def critic(prompt, **kwargs):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        if len(critic_payloads) == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                presentation_approved=None,
                score=0.35,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="This pattern holds across every market nationwide",
                    reason="Rephrase the wording to remove the unsupported nationwide claim and scope strictly to recorded rows.",
                    severity="block",
                )],
                structural_failures=["Rephrase the overbroad nationwide wording to match verified recorded rows."],
                required_rewrites=[RevisionRewrite(
                    insight_id="insight_1",
                    issue_type="wording",
                    fix_instruction="Rephrase the bullet to remove 'across every market nationwide' and keep only verified recorded-row phrasing.",
                )],
                revision_instructions="Rephrase the bullet to remove the unsupported nationwide wording.",
                evidence_check_responses=_valid_association_response(payload),
            ))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "targeted_revision"
        resolutions = [
            BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Wording scoped to recorded rows.")
        ]
        if len(critic_payloads) == 2:
            # Targeted revision Critic resolves BF1 but omits EC1 -> triggers Critic-only retry on Attempt 2.
            return SimpleNamespace(output=CriticReport(
                approved=True, presentation_approved=None, score=0.92, findings=[],
                blocking_resolutions=resolutions, evidence_check_responses=[],
            ))
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.92, findings=[],
            blocking_resolutions=resolutions, evidence_check_responses=_valid_association_response(payload),
        ))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correction
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(csv_path), render_presentation=False)
    assert result["analysis_status"] == "completed", result["reason"]
    assert runtime.analyst.await_count == 1
    assert runtime.correction.await_count == 1
    assert runtime.critic.await_count == 3
    assert result["measurement_replay"] == []
    assert critic_payloads[1]["review_digest"] == critic_payloads[2]["review_digest"]
    assert [b["finding_id"] for b in critic_payloads[2]["revision_resolution_request"]["blocking_findings"]] == ["BF1"]
    retry_audit = next(r for r in result["revision_history"] if r["stage"] == "critic_protocol_retry")
    assert retry_audit["call_path"] == "targeted_revision" and retry_audit["status"] == "repaired"


# ---------------------------------------------------------------------------
# 3. Output-protocol exception repair & exhaustion without publication/replay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["repaired", "exhausted_exception", "exhausted_omitted_ec1"])
async def test_critic_protocol_exception_and_exhaustion_fail_closed_without_analyst_retry(mode, tmp_path, runtime):
    csv_path = tmp_path / "InvoicesK5Exh.csv"
    _sanitized_k5_frame().to_csv(csv_path, index=False)

    critic_calls = 0

    async def analyst(prompt, *, deps):
        return SimpleNamespace(output=await _k5_analyst_draft(
            prompt, deps=deps, planning_mode="autonomous", table="InvoicesK5Exh"
        ))

    def critic(prompt, **kwargs):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        if mode == "repaired":
            if critic_calls == 1:
                raise UnexpectedModelBehavior("Exceeded maximum retries (1) for output validation: Extra inputs are not permitted")
            return SimpleNamespace(output=CriticReport(
                approved=True, presentation_approved=None, score=0.91, findings=[],
                evidence_check_responses=_valid_association_response(payload),
            ))
        if mode == "exhausted_exception":
            raise UnexpectedModelBehavior("Exceeded maximum retries (1) for output validation: Extra inputs are not permitted")
        # exhausted_omitted_ec1: omits EC1 on both initial call and corrective retry.
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.93, findings=[],
            evidence_check_responses=[],
        ))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(
        str(csv_path), render_presentation=False, planning_mode="autonomous"
    )

    assert runtime.analyst.await_count == 1  # NEVER triggers a second Analyst attempt!
    assert result["measurement_replay"] == []  # NEVER replays measurements!
    assert runtime.critic.await_count == 2  # Strictly 1 initial + 1 Critic-only retry.

    retry_audit = next(r for r in result["revision_history"] if r["stage"] == "critic_protocol_retry")
    if mode == "repaired":
        assert result["analysis_status"] == "completed", result["reason"]
        assert retry_audit["status"] == "repaired"
    elif mode == "exhausted_exception":
        assert result["analysis_status"] == "incomplete"
        assert result["analytical_result"] is None
        assert result["pptx_path"] is None
        assert "Critic protocol failed after corrective retry" in result["reason"]
        assert "structured output validation" in result["reason"]
        assert retry_audit["status"] == "exhausted" and "structured output validation" in retry_audit["final_error"]
    else:
        assert result["analysis_status"] == "rejected"
        assert result["critic_decision"] == "rejected"
        assert result["analytical_result"] is None
        assert result["pptx_path"] is None
        assert "missing required evidence check response(s): EC1" in result["reason"]
        assert retry_audit["status"] == "exhausted"


# ---------------------------------------------------------------------------
# 4. Substantive rejection, negative evidence verdicts, and mixed failures NEVER retried
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["substantive_rejection", "negative_association_verdict", "mixed_rejection_and_omitted_ec1"])
async def test_substantive_rejection_negative_verdict_and_mixed_failure_never_trigger_critic_retry(
    case, tmp_path, runtime
):
    csv_path = tmp_path / "InvoicesK5Sub.csv"
    _sanitized_k5_frame().to_csv(csv_path, index=False)

    async def analyst(prompt, *, deps):
        return SimpleNamespace(output=await _k5_analyst_draft(
            prompt, deps=deps, planning_mode="autonomous", table="InvoicesK5Sub"
        ))

    def critic(prompt, **kwargs):
        payload = json.loads(prompt)
        ev = _valid_association_response(payload)
        if case == "substantive_rejection":
            return SimpleNamespace(output=CriticReport(
                approved=False, presentation_approved=None, score=0.25,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="Findings",
                    reason="Substantive analytical issue.",
                    severity="block",
                )],
                evidence_check_responses=ev,
            ))
        if case == "negative_association_verdict":
            bad_ev = [AssociationCheckResponse(
                check_id=ev[0].check_id,
                asserted_associations=ev[0].asserted_associations,
                missing_pairs=[["cost", "units"]],
                rationale="Report asserted unmeasured direct units-cost correlation.",
            )]
            return SimpleNamespace(output=CriticReport(
                approved=False, presentation_approved=None, score=0.3,
                findings=[], evidence_check_responses=bad_ev,
            ))
        # mixed_rejection_and_omitted_ec1: substantive rejection AND omitted EC1.
        return SimpleNamespace(output=CriticReport(
            approved=False, presentation_approved=None, score=0.2,
            findings=[CriticalFinding(
                finding_type="unsupported_claim",
                affected_insight="Findings",
                reason="Substantive analytical issue.",
                severity="block",
            )],
            evidence_check_responses=[],
        ))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(
        str(csv_path), render_presentation=False, planning_mode="autonomous"
    )
    assert result["analysis_status"] == "rejected"
    assert result["analytical_result"] is None
    assert runtime.analyst.await_count == 4  # Normal 4-attempt loop (no Critic-only retry!).
    assert runtime.critic.await_count == 4  # Strictly 1 Critic call per attempt; NEVER retried!
    assert not any(r.get("stage") == "critic_protocol_retry" for r in result["revision_history"])


def test_mixed_negative_evidence_verdict_plus_omitted_second_check_is_never_retried():
    """Unit check: if EC1 has a substantive negative verdict and EC2 is omitted, critic_protocol_error returns None."""
    df = pd.DataFrame({
        "a": [10, 20, 30, 40],
        "b": [1, 2, 3, 4],
        "c": [4, 3, 2, 1],
    })
    s_a = MeasurementSpec.model_validate({"table": "T", "method": "sum", "column": "a"})
    s_b = MeasurementSpec.model_validate({"table": "T", "method": "sum", "column": "b"})
    s_p = MeasurementSpec.model_validate({"table": "T", "method": "pearson", "column": "a", "second_column": "b"})
    r_a, r_b, r_p = calculate(s_a, df), calculate(s_b, df), calculate(s_p, df)
    ledger = EvidenceLedger(attempt_id="mix")
    ledger.records["mix/a/1"] = Evidence("measurement", "computed", "T", spec=s_a, result=r_a, origin="tool", attempt_id="mix")
    ledger.records["mix/b/2"] = Evidence("measurement", "computed", "T", spec=s_b, result=r_b, origin="tool", attempt_id="mix")
    ledger.records["mix/p/3"] = Evidence("measurement", "computed", "T", spec=s_p, result=r_p, origin="tool", attempt_id="mix")
    report = AnalystOutput(
        claims=[
            ScalarClaim(spec=s_a, result=r_a, evidence_id="mix/a/1"),
            ScalarClaim(spec=s_b, result=r_b, evidence_id="mix/b/2"),
            ScalarClaim(spec=s_p, result=r_p, evidence_id="mix/p/3"),
        ],
        obligations=[],
        material_limitations=[],
        validation_notes=["Checked."],
        hypothesis_validation="Summary [[1]] [[2]] [[3]].",
        final_report_markdown="Summary [[1]] [[2]] [[3]].",
    )
    attempt = Attempt(evidence=ledger, report=report, render_presentation=False)
    checks = attempt.bind_evidence_checks({"T": df})
    assert len(checks) == 2
    ec_assoc = next(c for c in checks if c["kind"] == "association")

    # Contradictory sign on EC_assoc ("negative" when measured sign is "positive") + omitted EC_sums.
    mixed_decision = CriticReport(
        approved=True,
        score=0.9,
        findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id=ec_assoc["check_id"],
            asserted_associations=[AssertedAssociation(
                columns=["a", "b"], direction="negative", group_scope="ungrouped", claim_refs=[3]
            )],
            missing_pairs=[],
            rationale="Prose stated negative correlation.",
        )],
    )
    assert critic_protocol_error(attempt, mixed_decision) is None


# ---------------------------------------------------------------------------
# 5. Infra errors, cancellations, and budget stops stay distinct (never retried)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exc_factory", [
    lambda: UsageLimitExceeded("Request limit reached"),
    lambda: TimeoutError("Provider timed out"),
    lambda: RuntimeError("Refused: case budget exhausted"),
])
async def test_infra_and_budget_errors_never_trigger_critic_protocol_retry(exc_factory, tmp_path, runtime):
    csv_path = tmp_path / "InvoicesInfra.csv"
    _sanitized_k5_frame().to_csv(csv_path, index=False)

    async def analyst(prompt, *, deps):
        return SimpleNamespace(output=await _k5_analyst_draft(
            prompt, deps=deps, planning_mode="autonomous", table="InvoicesInfra"
        ))

    def critic(prompt, **kwargs):
        raise exc_factory()

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(
        str(csv_path), render_presentation=False, planning_mode="autonomous"
    )
    assert result["analysis_status"] == "incomplete"
    assert result["analytical_result"] is None
    assert runtime.critic.await_count == runtime.analyst.await_count == 4
    assert not any(r.get("stage") == "critic_protocol_retry" for r in result["revision_history"])


async def test_cancellation_propagates_immediately_without_critic_retry(tmp_path, runtime):
    csv_path = tmp_path / "InvoicesCancel.csv"
    _sanitized_k5_frame().to_csv(csv_path, index=False)

    async def analyst(prompt, *, deps):
        return SimpleNamespace(output=await _k5_analyst_draft(
            prompt, deps=deps, planning_mode="autonomous", table="InvoicesCancel"
        ))

    def critic(prompt, **kwargs):
        raise asyncio.CancelledError()

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    with pytest.raises(asyncio.CancelledError):
        await missions.execute_analysis_mission(
            str(csv_path), render_presentation=False, planning_mode="autonomous"
        )
    assert runtime.analyst.await_count == 1
    assert runtime.critic.await_count == 1


# ---------------------------------------------------------------------------
# 6. Critic prompt gives explicit per-kind field & absent_adjacent_pairs guidance
# ---------------------------------------------------------------------------


def test_critic_prompt_distinguishes_check_kinds_and_absent_adjacent_pairs():
    prompt = load_prompt("critic_auditor")
    assert 'kind="comparable_sums" fields ONLY:' in prompt
    assert 'kind="association" fields ONLY:' in prompt
    assert "NEVER include recommendation_respects_scope" in prompt
    assert "Distinguish absent_adjacent_pairs" in prompt
    assert "do NOT copy absent_adjacent_pairs into missing_pairs" in prompt
    assert "symmetric" not in prompt.lower()


# ---------------------------------------------------------------------------
# 7. Mixed single-response comparable_sums contradiction + partition omission
# ---------------------------------------------------------------------------


async def test_mixed_single_response_comparable_sums_false_pairing_and_unclassified_claim_never_retries(
    tmp_path, runtime
):
    """Claims 1,2,3 where 1 & 2 have different row support: falsely pairing [1,2] while leaving 3
    unclassified in ONE response is a substantive contradiction and must NEVER trigger Critic-only retry."""
    df = pd.DataFrame({
        "a": [10.0, 20.0, None],
        "b": [None, 5.0, 15.0],
        "c": [1.0, 2.0, 3.0],
    })
    csv_path = tmp_path / "MixedSums.csv"
    df.to_csv(csv_path, index=False)

    # Unit-level check: classify_evidence_check_responses detects substantive contradiction before partition error.
    specs = [MeasurementSpec.model_validate({"table": "MixedSums", "method": "sum", "column": col}) for col in ("a", "b", "c")]
    results = [calculate(s, df) for s in specs]
    ledger = EvidenceLedger(attempt_id="m1")
    claims = []
    for idx, (s, r) in enumerate(zip(specs, results), 1):
        eid = f"m1/c/{idx}"
        ledger.records[eid] = Evidence("measurement", "computed", "MixedSums", spec=s, result=r, origin="tool", attempt_id="m1")
        claims.append(ScalarClaim(spec=s, result=r, evidence_id=eid))
    report = AnalystOutput(
        claims=claims, obligations=[], material_limitations=[], validation_notes=["Checked."],
        hypothesis_validation="Sums [[1]], [[2]], [[3]].",
        final_report_markdown="Sums [[1]], [[2]], [[3]].",
    )
    attempt = Attempt(evidence=ledger, report=report, render_presentation=False)
    checks = attempt.bind_evidence_checks({"MixedSums": df})
    assert len(checks) == 1 and checks[0]["claim_refs"] == [1, 2, 3]

    mixed_resp = ComparableSumsCheckResponse(
        check_id=checks[0]["check_id"],
        paired_claim_refs=[1, 2],  # Falsely paired despite different row support!
        separate_claim_refs=[],    # Claim 3 left unclassified!
        incomparable_claim_refs=[],
        recommendation_respects_scope=True,
        rationale="Claims 1 and 2 are paired.",
    )
    status, msg = classify_evidence_check_responses(checks, [mixed_resp])
    assert status == "substantive" and msg is not None and "paired/same-row" in msg
    assert verify_evidence_check_responses(checks, [mixed_resp]) is not None
    decision = CriticReport(approved=True, score=0.9, findings=[], evidence_check_responses=[mixed_resp])
    assert critic_protocol_error(attempt, decision) is None

    # Full mocked end-to-end orchestration check: ZERO Critic-only retry, fails closed unpublished!
    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        refs = []
        for col in ("a", "b", "c"):
            r = json.loads(await measure_table(ctx, "MixedSums", measurement={"method": "sum", "column": col}))
            refs.append(r["report_refs"][0])
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=[],
            material_limitations=["Separate non-missing counts across a, b, and c."],
            validation_notes=["Verified sums."],
            hypothesis_validation=f"Sums [[{refs[0]}]], [[{refs[1]}]], [[{refs[2]}]].",
            final_report_markdown=f"## Findings\n- Sums [[{refs[0]}]], [[{refs[1]}]], [[{refs[2]}]].",
            charts=[],
        ))

    def critic(prompt, **kwargs):
        payload = json.loads(prompt)
        cid = payload["evidence_checks"][0]["check_id"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.9, findings=[],
            evidence_check_responses=[ComparableSumsCheckResponse(
                check_id=cid,
                paired_claim_refs=[1, 2],
                separate_claim_refs=[],
                incomparable_claim_refs=[],
                recommendation_respects_scope=True,
                rationale="Claims 1 and 2 are paired.",
            )],
        ))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(
        str(csv_path), render_presentation=False, planning_mode="autonomous"
    )
    assert result["analysis_status"] == "rejected"
    assert result["critic_decision"] == "rejected"
    assert result["analytical_result"] is None
    assert runtime.analyst.await_count == 4
    assert runtime.critic.await_count == 4  # Strictly 1 Critic call per attempt; NO Critic-only retry!
    assert not any(r.get("stage") == "critic_protocol_retry" for r in result["revision_history"])


# ---------------------------------------------------------------------------
# 8. Sentinel non-leakage across corrective prompts, Logfire, history, diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("error_kind", [
    "unexpected_model_behavior",
    "validation_error",
    "extra_forbidden_5000char_key",
    "unknown_check_id",
    "unknown_finding_id",
])
async def test_no_raw_exception_input_or_untrusted_id_leakage_on_initial_and_retry_errors(
    error_kind, tmp_path, runtime, monkeypatch
):
    """Verify synthetic sentinels in initial and retry errors never leak to prompts, Logfire, history, reason, or bridge."""
    csv_path = tmp_path / "InvoicesSentinel.csv"
    _sanitized_k5_frame().to_csv(csv_path, index=False)

    big_key_init = "SENTINELINITKEY" + "A" * 5000
    big_key_retry = "SENTINELRETRYKEY" + "B" * 5000
    sentinels = (
        "SENTINEL_INIT_PROVIDER_BODY_111",
        "SENTINEL_RETRY_PROVIDER_BODY_222",
        "SENTINEL_VALIDATION_INPUT_333",
        "SENTINEL_UNKNOWN_CHECK_ID_444",
        "SENTINEL_UNKNOWN_FINDING_ID_555",
        "SENTINELINITKEY",
        "SENTINELRETRYKEY",
    )

    logfire_events: list[dict] = []
    monkeypatch.setattr(missions.logfire, "warn", lambda msg, **kw: logfire_events.append({"level": "warn", "msg": msg, **kw}))
    monkeypatch.setattr(missions.logfire, "error", lambda msg, **kw: logfire_events.append({"level": "error", "msg": msg, **kw}))

    bridge_events: list[tuple] = []

    class _CaptureBridge:
        async def emit(self, *args, **kwargs):
            bridge_events.append((args, kwargs))

    critic_prompts: list[str] = []
    critic_kwargs: list[dict] = []

    async def analyst(prompt, *, deps):
        return SimpleNamespace(output=await _k5_analyst_draft(
            prompt, deps=deps, planning_mode="autonomous", table="InvoicesSentinel"
        ))

    def critic(prompt, **kwargs):
        critic_prompts.append(prompt)
        critic_kwargs.append(kwargs)
        call_n = len(critic_prompts)
        if error_kind == "unexpected_model_behavior":
            sentinel = sentinels[0] if call_n == 1 else sentinels[1]
            raise UnexpectedModelBehavior(f"Provider rejected payload: {sentinel}", body=f"raw_body={sentinel}")
        if error_kind == "validation_error":
            raw_val = sentinels[2] if call_n == 1 else sentinels[1]
            CriticReport.model_validate({"approved": raw_val, "score": 0.9, "findings": []})
        if error_kind == "extra_forbidden_5000char_key":
            extra_key = big_key_init if call_n == 1 else big_key_retry
            CriticReport.model_validate({
                "approved": True,
                "score": 0.92,
                "findings": [],
                "evidence_check_responses": [{
                    "check_id": "EC1",
                    "kind": "association",
                    "asserted_associations": [],
                    "missing_pairs": [],
                    "rationale": "Checked.",
                    extra_key: True,
                }],
            })
        payload = json.loads(prompt)
        valid_ev = _valid_association_response(payload)[0]
        if error_kind == "unknown_check_id":
            return SimpleNamespace(output=CriticReport(
                approved=True, presentation_approved=None, score=0.92, findings=[],
                evidence_check_responses=[
                    valid_ev,
                    AssociationCheckResponse(
                        check_id=sentinels[3],
                        asserted_associations=[],
                        missing_pairs=[],
                        rationale="Extra unknown check.",
                    ),
                ],
            ))
        # unknown_finding_id: unexpected untrusted Critic-supplied finding_id when no resolution request applies.
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.92, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id=sentinels[4], resolved=True, rationale="Unexpected.")
            ],
            evidence_check_responses=[valid_ev],
        ))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(
        str(csv_path), bridge=_CaptureBridge(), render_presentation=False, planning_mode="autonomous"
    )

    # Strict retry and budget bounds preserved.
    assert runtime.analyst.await_count == 1
    assert runtime.critic.await_count == 2
    assert result["measurement_replay"] == []
    assert critic_kwargs[1]["usage_limits"] == UsageLimits(request_limit=1, tool_calls_limit=0)
    assert result["analytical_result"] is None
    assert isinstance(result["reason"], str) and bool(result["reason"].strip())

    # Check ALL five surfaces for zero sentinel leakage (no exceptions!).
    retry_prompt = critic_prompts[1]
    logfire_blob = json.dumps(logfire_events)
    history_blob = json.dumps(result["revision_history"])
    reason_text = result["reason"]
    bridge_blob = json.dumps(bridge_events, default=str)

    for sentinel in sentinels:
        assert sentinel not in retry_prompt, f"Leaked {sentinel} into corrective prompt"
        assert sentinel not in logfire_blob, f"Leaked {sentinel} into Logfire"
        assert sentinel not in history_blob, f"Leaked {sentinel} into revision_history"
        assert sentinel not in reason_text, f"Leaked {sentinel} into user reason"
        assert sentinel not in bridge_blob, f"Leaked {sentinel} into bridge events"

    # Direct check: safe_critic_exception_summary returns fixed message even for 5000-char extra_forbidden key.
    try:
        CriticReport.model_validate({
            "approved": True,
            "score": 0.9,
            "findings": [],
            "evidence_check_responses": [{
                "check_id": "EC1",
                "kind": "association",
                "asserted_associations": [],
                "missing_pairs": [],
                "rationale": "ok",
                big_key_init: True,
            }],
        })
    except Exception as exc:
        summary = safe_critic_exception_summary(exc)
        assert summary == "Critic output failed schema validation."
        assert "SENTINELINITKEY" not in summary
