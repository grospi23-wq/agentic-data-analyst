"""Offline regression tests for Critic blocker continuity across full recovery and targeted revision."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

import missions
from lib.report_compiler import compile_report, evidence_ref
from lib.revision import build_full_recovery_resolution_request, plan_post_critic_revision
from lib.selection import draft_digest
from lib.validation import Attempt, Review, build_blocker_bindings
from schema import (
    AnalysisStrategy, AnalystDraft, AnalystOutput, BlockingFindingResolution, CriticalFinding,
    CriticReport, DraftCorrection, DraftObligation, RevisionRewrite,
)
from test_mission_reliability import (  # noqa: F401
    draft_for, evidence_check_responses_for, obligations_for_prompt, runtime,
)
from test_scalar_measurements import context, measure


@pytest.fixture
def region_revenue_csv(tmp_path):
    """Exact external reproduction synthetic CSV."""
    path = tmp_path / "RegionalRevenue.csv"
    pd.DataFrame({
        "region": ["N", "S", "N", "S"],
        "revenue": [100, 200, 300, 400],
        "units": [1, 2, 3, 5],
    }).to_csv(path, index=False)
    return path


def _region_strategy() -> AnalysisStrategy:
    return AnalysisStrategy(
        run_outlier_detection=False,
        target_columns_for_outliers=[],
        run_correlation_matrix=False,
        business_hypothesis="Revenue and unit volume differ across regions.",
        primary_questions=["How does revenue compare across regions N and S?"],
        reasoning="Compare overall and regional revenue and units.",
        id_like_columns=[],
        excluded_from_profiling=[],
        correlation_columns=[],
    )


def _current_replayed_refs(deps) -> list[str]:
    return [
        evidence_ref(key)
        for key, rec in deps.evidence.records.items()
        if rec.source == "measurement" and rec.origin == "replay" and rec.status == "computed"
    ]


def _extract_retry_diagnostics(prompt: str) -> dict:
    return json.loads(
        prompt.split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0]
    )


# ---------------------------------------------------------------------------
# 1. External reproduction & substantive analytical stratification recovery
# ---------------------------------------------------------------------------

async def test_analytical_rejection_omitted_resolution_blocks_publication_external_repro(
    runtime, region_revenue_csv
):
    """External reproduction: analytical block finding (inadequate_obligation_evidence on Q1)
    followed by identical content with fresh refs and Critic approval omitting blocking_resolutions
    MUST stay blocked and exhaust attempts without publication."""
    runtime.single.return_value.output = _region_strategy()
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        replayed = _current_replayed_refs(deps)
        if replayed:
            rev_ref = replayed[0]
        else:
            ctx = SimpleNamespace(deps=deps)
            m = await measure(ctx, "sum", table="RegionalRevenue", column="revenue")
            rev_ref = m["report_refs"][0]
        obs = obligations_for_prompt(prompt, [rev_ref])
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[rev_ref],
            obligations=obs,
            unsupported_claims=[],
            material_limitations=["Summary covers total revenue only."],
            validation_notes=["Measured total revenue."],
            hypothesis_validation=f"Total revenue is summarized across all rows ([[{rev_ref}]]).",
            final_report_markdown=f"Total recorded revenue across all rows is reported here ([[{rev_ref}]]).",
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        ev = evidence_check_responses_for(payload)
        if len(critic_payloads) == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.2,
                findings=[CriticalFinding(
                    finding_type="inadequate_obligation_evidence",
                    affected_insight="Q1",
                    reason="Evidence does not answer the question",
                    severity="block",
                )],
                evidence_check_responses=ev,
            ))
        # Fresh approval omitting blocking_resolutions must NOT authorize publication!
        return SimpleNamespace(output=CriticReport(
            approved=True,
            score=0.8,
            findings=[],
            blocking_resolutions=[],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))

    assert result["presentation_status"] == "skipped"
    assert result["pptx_path"] is None
    assert result["critic_decision"] == "rejected"
    assert result["analysis_status"] == "rejected"
    assert "missing required blocking finding resolution(s): BF1" in result["reason"]
    runtime.presentation.assert_not_called()
    runtime.correction.assert_not_called()
    assert runtime.analyst.await_count == 2  # Attempt 1 + Attempt 2; Phase 1B exhausts on Attempt 2 without Attempts 3/4.
    assert len(critic_payloads) == 3
    assert critic_payloads[1]["review_digest"] == critic_payloads[2]["review_digest"]
    assert "critic_protocol_correction" in critic_payloads[2]
    for payload in critic_payloads[1:]:
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        assert res_req["blocking_findings"][0]["finding_type"] == "inadequate_obligation_evidence"
        assert res_req["blocking_findings"][0]["affected_insight"] == "Q1"
        assert res_req["blocking_findings"][0]["reason"] == "Evidence does not answer the question"


async def test_substantive_stratified_analytical_rejection_blocks_without_resolution_and_publishes_after_stratification(
    runtime, region_revenue_csv
):
    """Substantively justified analytical rejection requiring regional stratification:
    Attempt 2 repeating unstratified totals with fresh refs stays blocked; Attempt 3 adding
    grouped regional revenue and receiving explicit BF1 resolution publishes."""
    runtime.single.return_value.output = _region_strategy()
    analyst_calls = 0
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        nonlocal analyst_calls
        analyst_calls += 1
        ctx = SimpleNamespace(deps=deps)
        if analyst_calls == 1:
            m = await measure(ctx, "sum", table="RegionalRevenue", column="revenue")
            refs = [m["report_refs"][0]]
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=refs,
                obligations=obligations_for_prompt(prompt, refs),
                unsupported_claims=[],
                material_limitations=["Unstratified total only."],
                validation_notes=["Measured total revenue."],
                hypothesis_validation=f"Total revenue is summarized across all rows ([[{refs[0]}]]).",
                final_report_markdown=f"Total recorded revenue across all rows is reported ([[{refs[0]}]]).",
                charts=[],
            ))
        replayed = _current_replayed_refs(deps)
        if analyst_calls == 2:
            # Semantically identical unstratified analysis with fresh replayed refs (no new stratification).
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=replayed,
                obligations=obligations_for_prompt(prompt, replayed),
                unsupported_claims=[],
                material_limitations=["Unstratified total only."],
                validation_notes=["Reused total revenue."],
                hypothesis_validation=f"Total revenue is summarized across all rows ([[{replayed[0]}]]).",
                final_report_markdown=f"Total recorded revenue across all rows is reported ([[{replayed[0]}]]).",
                charts=[],
            ))
        # Attempt 3: genuinely measure stratified revenue by region!
        by_region = await measure(
            ctx, "sum", table="RegionalRevenue", column="revenue",
            grouping={"columns": ["region"], "missing": "exclude"},
        )
        r_reg = by_region["report_refs"][0]
        refs = [*replayed, r_reg]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=["Descriptive regional totals only."],
            validation_notes=["Measured regional stratified revenue."],
            hypothesis_validation=f"Regional revenue totals show S exceeds N ([[{r_reg}]]).",
            final_report_markdown=(
                f"Overall revenue is recorded across all rows ([[{replayed[0]}]]), and regional stratification "
                f"directly compares revenue between regions N and S ([[{r_reg}]])."
            ),
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        call_n = len(critic_payloads)
        ev = evidence_check_responses_for(payload)
        if call_n == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.25,
                findings=[CriticalFinding(
                    finding_type="inadequate_obligation_evidence",
                    affected_insight="Q1",
                    reason="Measure revenue stratified by region before comparing N and S.",
                    severity="block",
                )],
                revision_instructions="Stratify revenue by region using measure_table.",
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        if call_n == 2:
            # Attempt 2 still lacks regional stratification -> BF1 remains unresolved!
            assert len(payload["cited_claims"]) == 1
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.25,
                findings=[],
                blocking_resolutions=[
                    BlockingFindingResolution(
                        finding_id="BF1",
                        resolved=False,
                        rationale="Fresh evidence IDs repeat the same unstratified total without regional breakdown.",
                    ),
                ],
                evidence_check_responses=ev,
            ))
        # Attempt 3 has grouped regional revenue -> explicitly resolve BF1 and approve.
        assert len(payload["cited_claims"]) == 2
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.90,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1",
                    resolved=True,
                    rationale="Current verified grouped revenue measurement directly compares regions N and S.",
                ),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))

    assert result["presentation_status"] == "generated", result["reason"]
    assert result["critic_decision"] == "approved"
    assert result["critic_score"] == 0.90
    assert runtime.analyst.await_count == 3
    assert runtime.critic.await_count == 3
    runtime.correction.assert_not_called()


# ---------------------------------------------------------------------------
# 2. Justified reassessment of an erroneous prior finding
# ---------------------------------------------------------------------------

async def test_justified_reassessment_of_erroneous_prior_finding_publishes_without_new_measurements(
    runtime, region_revenue_csv
):
    """When Attempt 1 already measured grouped regional revenue and Critic 1 erroneously flagged Q1
    as missing stratification, Attempt 2 may reuse current replayed verified evidence without
    unnecessary new measurements, and Critic 2 may publish via an explicitly reasoned reassessment."""
    runtime.single.return_value.output = _region_strategy()
    tool_calls_by_attempt: list[int] = []
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        replayed = _current_replayed_refs(deps)
        if not replayed:
            ctx = SimpleNamespace(deps=deps)
            by_region = await measure(
                ctx, "sum", table="RegionalRevenue", column="revenue",
                grouping={"columns": ["region"], "missing": "exclude"},
            )
            refs = [by_region["report_refs"][0]]
            tool_calls_by_attempt.append(1)
        else:
            # Reuse verified replayed grouped measurement with ZERO unnecessary new measure_table calls.
            refs = replayed
            tool_calls_by_attempt.append(0)
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=["Descriptive regional totals only."],
            validation_notes=["Grouped regional revenue verified."],
            hypothesis_validation=f"Grouped regional revenue directly compares N and S ([[{refs[0]}]]).",
            final_report_markdown=f"Verified grouped revenue directly contrasts regions N and S ([[{refs[0]}]]).",
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        ev = evidence_check_responses_for(payload)
        if len(critic_payloads) == 1:
            # Erroneous initial blocking finding overlooking the already-measured grouped revenue claim.
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.25,
                findings=[CriticalFinding(
                    finding_type="inadequate_obligation_evidence",
                    affected_insight="Q1",
                    reason="Regional revenue breakdown appears absent.",
                    severity="block",
                )],
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        # Confirm current verified grouped claim is present in current evidence without historical authorization.
        grouped_claims = [
            c for c in payload["cited_claims"]
            if isinstance(c.get("grouping"), dict)
            and c["grouping"].get("columns") == ["region"]
        ]
        assert len(grouped_claims) == 1
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.91,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1",
                    resolved=True,
                    rationale=(
                        "Reassessment: current verified grouped revenue claim by region directly answers Q1; "
                        "the prior finding overlooked this verified measurement."
                    ),
                ),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))

    assert result["presentation_status"] == "generated", result["reason"]
    assert result["critic_decision"] == "approved"
    assert tool_calls_by_attempt == [1, 0]
    assert runtime.analyst.await_count == 2
    assert runtime.critic.await_count == 2
    runtime.correction.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Intermediate stage failures preserving analytical blockers
# ---------------------------------------------------------------------------

async def test_intermediate_stage_failures_preserve_analytical_blockers_into_attempt4(
    runtime, region_revenue_csv
):
    """Attempt 1 analytical BF1 -> Attempt 2 Analyst error -> Attempt 3 Critic error ->
    Attempt 4 still carries BF1 into Analyst diagnostics and Critic resolution checklist."""
    runtime.single.return_value.output = _region_strategy()
    analyst_prompts: list[str] = []
    critic_calls = 0

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        n = len(analyst_prompts)
        if n == 2:
            raise RuntimeError("Simulated Analyst crash on Attempt 2")
        ctx = SimpleNamespace(deps=deps)
        if n == 1:
            m = await measure(ctx, "sum", table="RegionalRevenue", column="revenue")
            refs = [m["report_refs"][0]]
        else:
            replayed = _current_replayed_refs(deps)
            by_region = await measure(
                ctx, "sum", table="RegionalRevenue", column="revenue",
                grouping={"columns": ["region"], "missing": "exclude"},
            )
            refs = [*replayed, by_region["report_refs"][0]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=["Descriptive totals only."],
            validation_notes=["Measured revenue."],
            hypothesis_validation=f"Revenue summary across regions ([[{refs[-1]}]]).",
            final_report_markdown=" ".join(f"Finding ([[{r}]])." for r in refs),
            charts=[],
        ))

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        ev = evidence_check_responses_for(payload)
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.2,
                findings=[CriticalFinding(
                    finding_type="inadequate_obligation_evidence",
                    affected_insight="Q1",
                    reason="Measure revenue stratified by region.",
                    severity="block",
                )],
                evidence_check_responses=ev,
            ))
        if critic_calls == 2:
            # Attempt 3 Critic stage error!
            assert [b["finding_id"] for b in payload["revision_resolution_request"]["blocking_findings"]] == ["BF1"]
            raise RuntimeError("Simulated Critic transport error on Attempt 3")
        # Attempt 4 Critic still receives BF1!
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert res_req["review_attempt"] == 4
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.89,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1",
                    resolved=True,
                    rationale="Attempt 4 provides stratified regional revenue.",
                ),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))

    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 4
    assert runtime.critic.await_count == 3  # Attempts 1, 3 (error), 4.
    diag3 = _extract_retry_diagnostics(analyst_prompts[2])
    diag4 = _extract_retry_diagnostics(analyst_prompts[3])
    assert diag3["failure"] == "Analyst failed on attempt 2."
    assert [b["finding_id"] for b in diag3["outstanding_blockers"]] == ["BF1"]
    assert diag4["failure"] == "Critic failed on attempt 3."
    assert [b["finding_id"] for b in diag4["outstanding_blockers"]] == ["BF1"]


# ---------------------------------------------------------------------------
# 4. Multiple analytical blockers, partial resolution, dedup, shared reqs & stable IDs
# ---------------------------------------------------------------------------

async def test_multiple_analytical_blockers_partial_resolution_new_finding_dedup_and_stable_ids(
    runtime, region_revenue_csv
):
    """Attempt 1 raises 2 analytical blockers (BF1, BF2) + shared requirement;
    Attempt 2 resolves BF1, leaves BF2 open, duplicates BF2 verbatim (must NOT duplicate or advance ID),
    and raises a brand-new blocker (BF3);
    Attempt 3 receives exact stable IDs ['BF2', 'BF3'] + preserved shared requirement and resolves both."""
    runtime.single.return_value.output = _region_strategy()
    shared_sf = "Ensure regional coverage caveats are consistent across all sections."
    critic_payloads: list[dict] = []
    analyst_prompts: list[str] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        replayed = _current_replayed_refs(deps)
        if not replayed:
            m = await measure(ctx, "sum", table="RegionalRevenue", column="revenue")
            refs = [m["report_refs"][0]]
        elif len(analyst_prompts) == 2:
            by_reg = await measure(
                ctx, "sum", table="RegionalRevenue", column="revenue",
                grouping={"columns": ["region"], "missing": "exclude"},
            )
            refs = [*replayed, by_reg["report_refs"][0]]
        else:
            units_reg = await measure(
                ctx, "sum", table="RegionalRevenue", column="units",
                grouping={"columns": ["region"], "missing": "exclude"},
            )
            refs = [*replayed, units_reg["report_refs"][0]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=["Descriptive regional totals only."],
            validation_notes=["Measured regional metrics."],
            hypothesis_validation=f"Regional outcomes summarized ([[{refs[-1]}]]).",
            final_report_markdown=" ".join(f"Metric summary ([[{r}]])." for r in refs),
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        call_n = len(critic_payloads)
        ev = evidence_check_responses_for(payload)
        if call_n == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.2,
                findings=[
                    CriticalFinding(
                        finding_type="inadequate_obligation_evidence",
                        affected_insight="Q1",
                        reason="Measure revenue stratified by region.",
                        severity="block",
                    ),
                    CriticalFinding(
                        finding_type="inadequate_obligation_evidence",
                        affected_insight="H_business",
                        reason="Measure unit volume stratified by region.",
                        severity="block",
                    ),
                ],
                structural_failures=[shared_sf],
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        if call_n == 2:
            assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1", "BF2"]
            assert res_req["shared_requirements"][0]["structural_failures"] == [shared_sf]
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.25,
                findings=[
                    # Exact duplicate restatement of BF2 -> MUST be deduplicated (no BF3 duplicate).
                    CriticalFinding(
                        finding_type="inadequate_obligation_evidence",
                        affected_insight="H_business",
                        reason="Measure unit volume stratified by region.",
                        severity="block",
                    ),
                    # Distinct new blocking finding -> MUST receive stable ID BF3.
                    CriticalFinding(
                        finding_type="missing_limitations",
                        affected_insight="Regional sample size",
                        reason="Disclose the small four-row sample size explicitly.",
                        severity="block",
                    ),
                ],
                blocking_resolutions=[
                    BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Revenue stratified by region."),
                    BlockingFindingResolution(finding_id="BF2", resolved=False, rationale="Units by region still absent."),
                ],
                evidence_check_responses=ev,
            ))
        # Attempt 3: exact stable IDs BF2 and BF3 (never renumbered to BF1/BF2), shared_sf preserved!
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF2", "BF3"]
        assert res_req["blocking_findings"][0]["source_attempt"] == 1
        assert res_req["blocking_findings"][1]["source_attempt"] == 2
        assert res_req["shared_requirements"][0]["structural_failures"] == [shared_sf]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.92,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF2", resolved=True, rationale="Units stratified by region."),
                BlockingFindingResolution(finding_id="BF3", resolved=True, rationale="Sample size limitation stated."),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))

    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 3
    assert runtime.critic.await_count == 3
    diag3 = _extract_retry_diagnostics(analyst_prompts[2])
    assert [b["finding_id"] for b in diag3["outstanding_blockers"]] == ["BF2", "BF3"]
    assert diag3["shared_outstanding_requirements"][0]["structural_failures"] == [shared_sf]


# ---------------------------------------------------------------------------
# 5. Mixed analytical + textual findings
# ---------------------------------------------------------------------------

async def test_mixed_analytical_and_textual_findings_register_all_blockers_and_use_full_recovery(
    runtime, region_revenue_csv
):
    """Attempt 1 returns BOTH an analytical finding (inadequate_obligation_evidence) and a
    localized textual finding (unsupported_claim). Must skip targeted revision, register BOTH
    blockers (BF1, BF2), and require explicit resolution of BOTH before publication."""
    runtime.single.return_value.output = _region_strategy()
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        replayed = _current_replayed_refs(deps)
        if not replayed:
            m = await measure(ctx, "sum", table="RegionalRevenue", column="revenue")
            refs = [m["report_refs"][0]]
            text = f"Total revenue across the entire global market is captured in this table ([[{refs[0]}]])."
        else:
            by_reg = await measure(
                ctx, "sum", table="RegionalRevenue", column="revenue",
                grouping={"columns": ["region"], "missing": "exclude"},
            )
            refs = [*replayed, by_reg["report_refs"][0]]
            text = (
                f"Recorded table revenue ([[{refs[0]}]]) is stratified across regions N and S ([[{refs[1]}]])."
            )
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=["Recorded rows only."],
            validation_notes=["Measured revenue."],
            hypothesis_validation=f"Recorded revenue summary ([[{refs[-1]}]]).",
            final_report_markdown=text,
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        ev = evidence_check_responses_for(payload)
        if len(critic_payloads) == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.2,
                findings=[
                    CriticalFinding(
                        finding_type="inadequate_obligation_evidence",
                        affected_insight="Q1",
                        reason="Stratify revenue by region.",
                        severity="block",
                    ),
                    CriticalFinding(
                        finding_type="unsupported_claim",
                        affected_insight="Total revenue across the entire global market is captured in this table.",
                        reason="Narrow wording to recorded rows in this table only.",
                        severity="block",
                    ),
                ],
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1", "BF2"]
        assert [b["finding_type"] for b in res_req["blocking_findings"]] == [
            "inadequate_obligation_evidence",
            "unsupported_claim",
        ]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.91,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Stratified revenue measured."),
                BlockingFindingResolution(finding_id="BF2", resolved=True, rationale="Global-market overstatement removed."),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))

    assert result["presentation_status"] == "generated", result["reason"]
    runtime.correction.assert_not_called()
    assert runtime.analyst.await_count == 2
    assert runtime.critic.await_count == 2


# ---------------------------------------------------------------------------
# 6. Targeted revision after cleared analytical blocker vs fallback when prior blocker remains active
# ---------------------------------------------------------------------------

async def test_cleared_analytical_blocker_allows_targeted_revision_for_new_localized_blocker_with_stable_id(
    runtime, region_revenue_csv
):
    """Attempt 1 analytical BF1 -> Attempt 2 clears BF1 cleanly and raises a localized textual blocker ->
    Attempt 3 uses single-use targeted post-Critic revision with stable ID BF2 (never resets to BF1)."""
    runtime.single.return_value.output = _region_strategy()
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        replayed = _current_replayed_refs(deps)
        if not replayed:
            m = await measure(ctx, "sum", table="RegionalRevenue", column="revenue")
            refs = [m["report_refs"][0]]
            md = f"Total recorded revenue across rows is reported ([[{refs[0]}]])."
        else:
            by_reg = await measure(
                ctx, "sum", table="RegionalRevenue", column="revenue",
                grouping={"columns": ["region"], "missing": "exclude"},
            )
            refs = [*replayed, by_reg["report_refs"][0]]
            md = (
                f"Total revenue is recorded ([[{refs[0]}]]).\n"
                f"Regional revenue proves permanent market dominance across all territories ([[{refs[1]}]])."
            )
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=["Descriptive regional rows only."],
            validation_notes=["Verified."],
            hypothesis_validation=f"Regional revenue totals compared ([[{refs[-1]}]]).",
            final_report_markdown=md,
            charts=[],
        ))

    def correct(prompt, *, usage_limits):
        req = json.loads(prompt)
        assert req["mode"] == "post_critic_revision"
        target, task = next(iter(req["targets"].items()))
        assert task["finding_ids"] == ["BF2"]  # Never reset to BF1!
        ref = task["refs"][0]
        return SimpleNamespace(output=DraftCorrection(
            base_digest=req["base_digest"],
            reason="Narrow wording to recorded regional revenue in this table.",
            edits=[{
                "target": target,
                "text": f"Regional revenue in this table is higher in region S than region N ([[{ref}]]).",
            }],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        call_n = len(critic_payloads)
        ev = evidence_check_responses_for(payload)
        if call_n == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.25,
                findings=[CriticalFinding(
                    finding_type="inadequate_obligation_evidence",
                    affected_insight="Q1",
                    reason="Measure revenue stratified by region.",
                    severity="block",
                )],
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        if call_n == 2:
            assert res_req["mode"] == "full_recovery"
            assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.30,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="Regional revenue proves permanent market dominance across all territories.",
                    reason="Narrow wording to recorded regional revenue in this table only.",
                    severity="block",
                )],
                blocking_resolutions=[
                    BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Regional stratification added."),
                ],
                evidence_check_responses=ev,
            ))
        # Attempt 3: targeted revision for BF2 ONLY (BF1 already cleared!).
        assert res_req["mode"] == "targeted_revision"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF2"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.92,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF2", resolved=True, rationale="Wording narrowed to table scope."),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))

    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 2
    assert runtime.correction.await_count == 1
    assert runtime.critic.await_count == 3
    stages = [entry["stage"] for entry in result["revision_history"]]
    assert "post_critic_review" in stages
    assert "post_critic_revision" in stages


async def test_unresolved_prior_analytical_blocker_prevents_targeted_route_and_uses_full_recovery(
    runtime, region_revenue_csv
):
    """Attempt 1 analytical BF1 -> Attempt 2 leaves BF1 unresolved AND raises a localized textual blocker ->
    MUST NOT overwrite BF1 or take targeted revision; falls back to full recovery tracking BOTH BF1 and BF2."""
    runtime.single.return_value.output = _region_strategy()
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        replayed = _current_replayed_refs(deps)
        if not replayed:
            m = await measure(ctx, "sum", table="RegionalRevenue", column="revenue")
            refs = [m["report_refs"][0]]
            md = f"Total recorded revenue across rows is reported ([[{refs[0]}]])."
        elif len(critic_payloads) == 1:
            refs = replayed
            md = f"Total revenue proves permanent market dominance across all territories ([[{refs[0]}]])."
        else:
            by_reg = await measure(
                ctx, "sum", table="RegionalRevenue", column="revenue",
                grouping={"columns": ["region"], "missing": "exclude"},
            )
            refs = [*replayed, by_reg["report_refs"][0]]
            md = f"Recorded totals ([[{refs[0]}]]) and regional revenue ([[{refs[1]}]]) compare N and S."
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=["Recorded rows only."],
            validation_notes=["Measured revenue."],
            hypothesis_validation=f"Revenue summary ([[{refs[-1]}]]).",
            final_report_markdown=md,
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        call_n = len(critic_payloads)
        ev = evidence_check_responses_for(payload)
        if call_n == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.25,
                findings=[CriticalFinding(
                    finding_type="inadequate_obligation_evidence",
                    affected_insight="Q1",
                    reason="Measure revenue stratified by region.",
                    severity="block",
                )],
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        if call_n == 2:
            assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.25,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="Total revenue proves permanent market dominance across all territories.",
                    reason="Narrow wording to recorded revenue in this table.",
                    severity="block",
                )],
                blocking_resolutions=[
                    BlockingFindingResolution(finding_id="BF1", resolved=False, rationale="Still unstratified."),
                ],
                evidence_check_responses=ev,
            ))
        # Attempt 3: full recovery with BOTH BF1 (preserved!) and BF2 (new localized finding)!
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1", "BF2"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.91,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Stratified revenue added."),
                BlockingFindingResolution(finding_id="BF2", resolved=True, rationale="Overstatement removed."),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))

    assert result["presentation_status"] == "generated", result["reason"]
    runtime.correction.assert_not_called()
    assert runtime.analyst.await_count == 3
    assert runtime.critic.await_count == 3


# ---------------------------------------------------------------------------
# 7. Evidence-check failures prevent clearing analytical blockers
# ---------------------------------------------------------------------------

async def test_evidence_check_failure_prevents_clearing_analytical_blocker(runtime, region_revenue_csv):
    """Attempt 1 analytical BF1 -> Attempt 2 Critic marks BF1 resolved=True & approved=True BUT omits
    required evidence_check_responses -> Attempt 2 blocks AND BF1 MUST NOT clear -> Attempt 3 must still
    resolve BF1 and satisfy evidence checks before publishing."""
    runtime.single.return_value.output = _region_strategy()
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        replayed = _current_replayed_refs(deps)
        if not replayed:
            m_rev = await measure(ctx, "sum", table="RegionalRevenue", column="revenue")
            m_units = await measure(ctx, "sum", table="RegionalRevenue", column="units")
            refs = [m_rev["report_refs"][0], m_units["report_refs"][0]]
        else:
            if len(replayed) < 3:
                by_reg = await measure(
                    ctx, "sum", table="RegionalRevenue", column="revenue",
                    grouping={"columns": ["region"], "missing": "exclude"},
                )
                refs = [*replayed, by_reg["report_refs"][0]]
            else:
                refs = replayed
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=["Separately measured sums and regional totals."],
            validation_notes=["Measured sums."],
            hypothesis_validation=f"Revenue and unit totals summarized ([[{refs[0]}]], [[{refs[1]}]]).",
            final_report_markdown=" ".join(f"Observed summary ([[{r}]])." for r in refs),
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        call_n = len(critic_payloads)
        ev = evidence_check_responses_for(payload)
        assert payload.get("evidence_checks"), "Expected comparable_sums evidence check on revenue & units sums"
        if call_n == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.25,
                findings=[CriticalFinding(
                    finding_type="inadequate_obligation_evidence",
                    affected_insight="Q1",
                    reason="Measure revenue stratified by region.",
                    severity="block",
                )],
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        if call_n == 2:
            # Marks BF1 resolved=True & approved=True, but OMITS evidence_check_responses -> MUST NOT clear BF1!
            return SimpleNamespace(output=CriticReport(
                approved=True,
                score=0.90,
                findings=[],
                blocking_resolutions=[
                    BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Stratified revenue measured."),
                ],
                evidence_check_responses=[],
            ))
        # Attempt 3 still carries BF1 because Attempt 2 failed evidence checks!
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.92,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Stratified revenue verified."),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))

    assert result["presentation_status"] == "generated", result["reason"]
    # Phase 1B repairs Attempt 2's omitted evidence_check_responses via 1 Critic-only retry while keeping BF1 intact.
    assert runtime.analyst.await_count == 2
    assert runtime.critic.await_count == 3
    assert critic_payloads[1]["review_digest"] == critic_payloads[2]["review_digest"]
    assert "critic_protocol_correction" in critic_payloads[2]
    assert [b["finding_id"] for b in critic_payloads[2]["revision_resolution_request"]["blocking_findings"]] == ["BF1"]


# ---------------------------------------------------------------------------
# 8. Active blockers with accidentally omitted resolution request fail closed
# ---------------------------------------------------------------------------

async def test_omitted_resolution_request_cannot_bypass_active_mission_blockers_mission_level(
    runtime, region_revenue_csv, monkeypatch
):
    """Defense-in-depth: even if build_full_recovery_resolution_request were accidentally omitted/None
    while mission-level blockers are active, Attempt.outstanding_blocker_ids still blocks publication."""
    runtime.single.return_value.output = _region_strategy()
    monkeypatch.setattr(missions, "build_full_recovery_resolution_request", lambda *a, **kw: None)

    async def analyst(prompt, *, deps):
        replayed = _current_replayed_refs(deps)
        if replayed:
            refs = replayed
        else:
            m = await measure(SimpleNamespace(deps=deps), "sum", table="RegionalRevenue", column="revenue")
            refs = [m["report_refs"][0]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=[],
            validation_notes=["Measured revenue."],
            hypothesis_validation=f"Revenue summary ([[{refs[0]}]]).",
            final_report_markdown=f"Revenue total ([[{refs[0]}]]).",
            charts=[],
        ))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        ev = evidence_check_responses_for(json.loads(prompt))
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.2,
                findings=[CriticalFinding(
                    finding_type="inadequate_obligation_evidence",
                    affected_insight="Q1",
                    reason="Evidence does not answer the question",
                    severity="block",
                )],
                evidence_check_responses=ev,
            ))
        return SimpleNamespace(output=CriticReport(
            approved=True, score=0.95, findings=[], blocking_resolutions=[], evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))

    assert result["presentation_status"] == "skipped"
    assert result["pptx_path"] is None
    assert result["critic_decision"] == "rejected"
    assert "Active mission blocking finding(s) require an explicit resolution request" in result["reason"]
    runtime.presentation.assert_not_called()


# ---------------------------------------------------------------------------
# 9. Resolution enforcement unit matrix: missing, duplicate, unknown, stale, malformed, omitted request
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", [
    "omitted_request_with_active_blocker",
    "partial_request_missing_active_blocker",
    "extra_request_blocker_not_active",
    "unexpected_resolution_without_request",
    "missing_resolution_id",
    "unknown_resolution_id",
    "duplicate_resolution_bypassed",
    "stale_current_draft_digest",
    "stale_review_attempt",
    "stale_source_attempt",
    "malformed_request_not_dict",
    "malformed_finding_id_whitespace",
    "malformed_active_blocker_id",
    "tampered_active_blocker_ids_invalidates_digest",
])
async def test_resolution_blocker_fails_closed_on_missing_duplicate_unknown_stale_and_malformed(case):
    df = pd.DataFrame({"region": ["N", "S"], "revenue": [100, 200]})
    ctx = context(df, "Sales")
    m = await measure(ctx, "sum", table="Sales", column="revenue")
    r1 = m["report_refs"][0]
    d1 = draft_for(r1, "Attempt one revenue")
    d2 = draft_for(r1, "Attempt two revenue")

    att1 = Attempt(evidence=ctx.deps.evidence)
    att1.selected_evidence = tuple(d1.selected_evidence)
    att1.report = compile_report(d1, att1.evidence)
    att1.issues = ()
    att1_rej = CriticReport(
        approved=False,
        score=0.2,
        findings=[CriticalFinding(
            finding_type="inadequate_obligation_evidence",
            affected_insight="Q1",
            reason="Evidence does not answer the question",
            severity="block",
        )],
    )
    att1.review = Review(att1.digest(), att1_rej.model_dump_json())
    snap1 = att1.snapshot_evidence(1)

    blocker_entry = {
        "finding_id": "BF1",
        "source_attempt": 1,
        "source_review_digest": att1.review.digest,
        "finding_type": "inadequate_obligation_evidence",
        "severity": "block",
        "affected_insight": "Q1",
        "reason": "Evidence does not answer the question",
        "aligned_structural_failures": [],
        "fix_instructions": [],
        "source_revision_instructions": None,
        "original_text": "Q1",
    }
    bindings, shared_digest = build_blocker_bindings([blocker_entry])

    att = Attempt(
        evidence=ctx.deps.evidence,
        evidence_history=(snap1,),
        outstanding_blocker_ids=("BF1",),
        outstanding_blocker_bindings=bindings,
        shared_requirements_digest=shared_digest,
    )
    att.selected_evidence = tuple(d2.selected_evidence)
    att.report = compile_report(d2, att.evidence)
    att.issues = ()
    att.revisions = [{"stage": "retry", "attempt": 2, "before": draft_digest(d1), "after": draft_digest(d2)}]
    att.revision_resolution_request = build_full_recovery_resolution_request(
        [blocker_entry],
        review_attempt=2,
        current_draft_digest=draft_digest(d2),
    )
    valid_decision = CriticReport(
        approved=True,
        score=0.9,
        findings=[],
        blocking_resolutions=[
            BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Resolved with grouped revenue."),
        ],
    )

    if case == "tampered_active_blocker_ids_invalidates_digest":
        att.review = Review(att.digest(), valid_decision.model_dump_json())
        assert att.publication_blocker() is None
        att.outstanding_blocker_ids = ()
        assert att.paired_decision() is None
        assert att.publication_blocker() is not None
        return

    decision = valid_decision
    if case == "omitted_request_with_active_blocker":
        att.revision_resolution_request = None
        decision = CriticReport(approved=True, score=0.9, findings=[], blocking_resolutions=[])
    elif case == "partial_request_missing_active_blocker":
        att.outstanding_blocker_ids = ("BF1", "BF2")
    elif case == "extra_request_blocker_not_active":
        att.revision_resolution_request["blocking_findings"].append({
            **att.revision_resolution_request["blocking_findings"][0], "finding_id": "BF2",
        })
    elif case == "unexpected_resolution_without_request":
        att.outstanding_blocker_ids = ()
        att.outstanding_blocker_bindings = ()
        att.revision_resolution_request = None
    elif case == "missing_resolution_id":
        decision = CriticReport(approved=True, score=0.9, findings=[], blocking_resolutions=[])
    elif case == "unknown_resolution_id":
        decision = CriticReport(
            approved=True, score=0.9, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Resolved."),
                BlockingFindingResolution(finding_id="BF99", resolved=True, rationale="Unknown."),
            ],
        )
    elif case == "duplicate_resolution_bypassed":
        dup = valid_decision.model_copy(deep=True)
        dup.blocking_resolutions.append(
            BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Duplicate.")
        )
        assert att.resolution_blocker(dup) is not None
        return
    elif case == "stale_current_draft_digest":
        att.revision_resolution_request["current_draft_digest"] = draft_digest(d1)
    elif case == "stale_review_attempt":
        att.revision_resolution_request["review_attempt"] = 1
    elif case == "stale_source_attempt":
        att.revision_resolution_request["blocking_findings"][0]["source_attempt"] = 2
    elif case == "malformed_request_not_dict":
        att.revision_resolution_request = ["not-a-dict"]  # type: ignore[assignment]
    elif case == "malformed_finding_id_whitespace":
        att.revision_resolution_request["blocking_findings"][0]["finding_id"] = " BF1 "
    elif case == "malformed_active_blocker_id":
        att.outstanding_blocker_ids = (" BF1 ",)

    att.review = Review(att.digest(), decision.model_dump_json())
    assert att.publication_blocker() is not None


def test_malformed_blocking_finding_resolution_payloads_rejected_by_schema():
    with pytest.raises(ValidationError):
        BlockingFindingResolution.model_validate({"finding_id": "  ", "resolved": True, "rationale": "ok"})
    with pytest.raises(ValidationError):
        BlockingFindingResolution.model_validate({"finding_id": "BF1", "resolved": "yes", "rationale": "ok"})
    with pytest.raises(ValidationError):
        BlockingFindingResolution.model_validate({"finding_id": "BF1", "resolved": True, "rationale": "   "})
    with pytest.raises(ValidationError):
        BlockingFindingResolution.model_validate({"finding_id": "BF1", "resolved": True, "rationale": "ok", "extra": 1})


def test_reconcile_outstanding_blockers_initial_registration_from_empty():
    """Unit check: _reconcile_outstanding_blockers registers analytical/non-localizable blockers even
    when starting from empty active blockers, preserving shared requirements and deduplicating."""
    decision = CriticReport(
        approved=False,
        score=0.2,
        findings=[
            CriticalFinding(
                finding_type="inadequate_obligation_evidence",
                affected_insight="Q1",
                reason="Evidence does not answer Q1.",
                severity="block",
            ),
            CriticalFinding(
                finding_type="inadequate_obligation_evidence",
                affected_insight="Q1",
                reason="Evidence does not answer Q1.",
                severity="block",
            ),
            CriticalFinding(
                finding_type="missing_limitations",
                affected_insight="Minor caveat",
                reason="Optional note.",
                severity="warn",
            ),
        ],
        structural_failures=["Stratify revenue by region before answering Q1."],
        required_rewrites=[
            RevisionRewrite(
                insight_id="i1",
                issue_type="analytical_gap",
                fix_instruction="Measure regional revenue breakdown.",
            ),
        ],
    )
    att = Attempt(
        report=AnalystOutput(
            claims=[], obligations=[], validation_notes=["ok"],
            hypothesis_validation="ok", final_report_markdown="ok",
        ),
        issues=(),
    )
    att.review = Review(att.digest(), decision.model_dump_json())

    blockers, shared, next_seq = missions._reconcile_outstanding_blockers([], att, 1, 1, [])
    assert [b["finding_id"] for b in blockers] == ["BF1"]
    assert blockers[0]["source_attempt"] == 1
    assert blockers[0]["source_review_digest"] == att.review.digest
    assert blockers[0]["finding_type"] == "inadequate_obligation_evidence"
    assert blockers[0]["aligned_structural_failures"] == ["Stratify revenue by region before answering Q1."]
    assert blockers[0]["fix_instructions"] == ["Measure regional revenue breakdown."]
    assert shared == []
    assert next_seq == 2


# ---------------------------------------------------------------------------
# 10. Controls: ordinary first-pass approval & warning-only rejection (unchanged invocation counts)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("control_mode", ["ordinary_first_pass_approval", "warning_only_rejection"])
async def test_warning_only_rejection_and_ordinary_first_pass_approval_controls(
    control_mode, runtime, region_revenue_csv
):
    """Controls: ordinary first-pass approval publishes in 1 pass with no resolution request;
    warning-only rejection creates NO blockers and publishes on Attempt 2 without blocking_resolutions."""
    runtime.single.return_value.output = _region_strategy()
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        replayed = _current_replayed_refs(deps)
        if replayed:
            refs = replayed
        else:
            m = await measure(
                SimpleNamespace(deps=deps), "sum", table="RegionalRevenue", column="revenue",
                grouping={"columns": ["region"], "missing": "exclude"},
            )
            refs = [m["report_refs"][0]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=["Descriptive regional totals only."],
            validation_notes=["Measured regional revenue."],
            hypothesis_validation=f"Regional revenue compares N and S ([[{refs[0]}]]).",
            final_report_markdown=f"Regional revenue directly contrasts regions N and S ([[{refs[0]}]]).",
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        ev = evidence_check_responses_for(payload)
        assert "revision_resolution_request" not in payload
        if control_mode == "warning_only_rejection" and len(critic_payloads) == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.45,
                findings=[CriticalFinding(
                    finding_type="redundancy",
                    affected_insight="Regional revenue directly contrasts regions N and S.",
                    reason="Tighten phrasing slightly.",
                    severity="warn",
                )],
                evidence_check_responses=ev,
            ))
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.90,
            findings=[],
            blocking_resolutions=[],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))

    assert result["presentation_status"] == "generated", result["reason"]
    assert result["critic_decision"] == "approved"
    runtime.correction.assert_not_called()
    if control_mode == "ordinary_first_pass_approval":
        assert runtime.analyst.await_count == 1
        assert runtime.critic.await_count == 1
    else:
        assert runtime.analyst.await_count == 2
        assert runtime.critic.await_count == 2


# ---------------------------------------------------------------------------
# 11. V2 Lossless Deduplication, Targeted Duplicate Handling & Provenance Binding
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pair_kind,reason_a,reason_b", [
    ("case_sensitive_sku", 'Missing verified revenue for SKU "AB".', 'Missing verified revenue for SKU "ab".'),
    ("whitespace_sensitive_sku", 'Missing verified revenue for SKU "A B".', 'Missing verified revenue for SKU "A  B".'),
    ("unicode_sharp_s_vs_ss", 'Missing verified revenue for code "Straße".', 'Missing verified revenue for code "Strasse".'),
    ("boundary_whitespace_literal", 'Missing verified revenue for code "A ".', 'Missing verified revenue for code "A".'),
])
def test_v2_lossless_blocker_deduplication_preserves_distinct_literals(pair_kind, reason_a, reason_b):
    """Distinct case, internal/boundary whitespace, and Unicode literals MUST remain distinct blockers."""
    decision = CriticReport(
        approved=False,
        score=0.2,
        findings=[
            CriticalFinding(
                finding_type="inadequate_obligation_evidence",
                affected_insight="Q1",
                reason=reason_a,
                severity="block",
            ),
            CriticalFinding(
                finding_type="inadequate_obligation_evidence",
                affected_insight="Q1",
                reason=reason_b,
                severity="block",
            ),
        ],
    )
    att = Attempt(
        report=AnalystOutput(
            claims=[], obligations=[], validation_notes=["ok"],
            hypothesis_validation="ok", final_report_markdown="ok",
        ),
        issues=(),
    )
    att.review = Review(att.digest(), decision.model_dump_json())

    blockers, _, next_seq = missions._reconcile_outstanding_blockers([], att, 1, 1, [])
    assert [b["finding_id"] for b in blockers] == ["BF1", "BF2"]
    assert [b["reason"] for b in blockers] == [reason_a, reason_b]
    assert next_seq == 3


async def test_v2_case_and_whitespace_distinct_blockers_end_to_end_require_both_resolutions(
    runtime, region_revenue_csv
):
    """End-to-end: SKU 'AB' vs 'ab' analytical blockers remain distinct (BF1, BF2),
    resolving only BF1 blocks publication, and resolving both publishes."""
    runtime.single.return_value.output = _region_strategy()
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        replayed = _current_replayed_refs(deps)
        if not replayed:
            m = await measure(ctx, "sum", table="RegionalRevenue", column="revenue")
            refs = [m["report_refs"][0]]
        else:
            by_reg = await measure(
                ctx, "sum", table="RegionalRevenue", column="revenue",
                grouping={"columns": ["region"], "missing": "exclude"},
            )
            refs = [*replayed, by_reg["report_refs"][0]] if len(replayed) == 1 else replayed
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=["Descriptive regional totals only."],
            validation_notes=["Measured revenue."],
            hypothesis_validation=f"Revenue summary ([[{refs[-1]}]]).",
            final_report_markdown=" ".join(f"Observed summary ([[{r}]])." for r in refs),
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        call_n = len(critic_payloads)
        ev = evidence_check_responses_for(payload)
        if call_n == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.2,
                findings=[
                    CriticalFinding(
                        finding_type="inadequate_obligation_evidence",
                        affected_insight="Q1",
                        reason='Missing verified revenue for SKU "AB".',
                        severity="block",
                    ),
                    CriticalFinding(
                        finding_type="inadequate_obligation_evidence",
                        affected_insight="Q1",
                        reason='Missing verified revenue for SKU "ab".',
                        severity="block",
                    ),
                ],
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1", "BF2"]
        assert [b["reason"] for b in res_req["blocking_findings"]] == [
            'Missing verified revenue for SKU "AB".',
            'Missing verified revenue for SKU "ab".',
        ]
        if call_n == 2:
            # Resolving only BF1 while omitting BF2 MUST NOT publish or clear BF1!
            return SimpleNamespace(output=CriticReport(
                approved=True,
                score=0.9,
                findings=[],
                blocking_resolutions=[
                    BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Resolved SKU AB."),
                ],
                evidence_check_responses=ev,
            ))
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True,
            score=0.92,
            findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id="BF1", resolved=True, rationale='Verified SKU "AB" coverage.'),
                BlockingFindingResolution(finding_id="BF2", resolved=True, rationale='Verified SKU "ab" coverage.'),
            ],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(region_revenue_csv))
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.critic.await_count == 3


async def test_v2_targeted_revision_deduplicates_identical_findings_and_preserves_distinct_same_line_findings():
    """Targeted revision allocates ONE ID (BF1) for repeated identical findings, keeps distinct findings
    on the same target line separate (BF1, BF2), and falls back to full recovery when duplicate findings
    carry differing structural failures or required rewrites."""
    df = pd.DataFrame({"status": ["Completed", "Voided"], "sales": [100, 0]})
    ctx = context(df, "Sales")
    m = await measure(ctx, "sum", table="Sales", column="sales")
    r1 = m["report_refs"][0]
    line = f"Completed orders contain the entire economic activity across all markets ([[{r1}]])."
    draft = AnalystDraft(
        selected_evidence=[r1],
        obligations=[],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=["ok"],
        hypothesis_validation=f"Summary ([[{r1}]]).",
        final_report_markdown=line,
        charts=[],
    )
    report = compile_report(draft, ctx.deps.evidence)

    dup = CriticalFinding(
        finding_type="unsupported_claim",
        affected_insight="Completed orders contain the entire economic activity across all markets.",
        reason="Narrow wording to recorded sales in this table.",
        severity="block",
    )

    # 1. Exact duplicate localized blocking finding -> single BF1, single critic_feedback entry!
    plan_dup = plan_post_critic_revision(
        draft, report,
        CriticReport(approved=False, score=0.3, findings=[dup, dup.model_copy(deep=True)]),
        frames={"Sales": df},
    )
    assert plan_dup.eligible and plan_dup.request is not None
    assert plan_dup.metadata["blocking_finding_ids"] == ["BF1"]
    target_entry = next(iter(plan_dup.request["targets"].values()))
    assert target_entry["finding_ids"] == ["BF1"]
    assert len(target_entry["critic_feedback"]) == 1

    # 2. Distinct findings sharing the same target line & finding_type (case-distinct literal in reason) -> BF1 & BF2!
    f_upper = dup.model_copy(update={"reason": 'Narrow wording to recorded sales for segment "AB" in this table.'})
    f_lower = dup.model_copy(update={"reason": 'Narrow wording to recorded sales for segment "ab" in this table.'})
    plan_distinct = plan_post_critic_revision(
        draft, report,
        CriticReport(approved=False, score=0.3, findings=[f_upper, f_lower]),
        frames={"Sales": df},
    )
    assert plan_distinct.eligible and plan_distinct.request is not None
    assert plan_distinct.metadata["blocking_finding_ids"] == ["BF1", "BF2"]
    assert next(iter(plan_distinct.request["targets"].values()))["finding_ids"] == ["BF1", "BF2"]

    # 3. Duplicate findings with TWO differing structural failures -> fails closed to full recovery (never discards!).
    plan_diff_sf = plan_post_critic_revision(
        draft, report,
        CriticReport(
            approved=False,
            score=0.3,
            findings=[dup, dup.model_copy(deep=True)],
            structural_failures=[
                "Narrow the completed orders wording to recorded sales in this table.",
                "Qualify completed orders scope to exclude unrecorded offline markets.",
            ],
        ),
        frames={"Sales": df},
    )
    assert not plan_diff_sf.eligible
    assert plan_diff_sf.reason == "unmapped_structural_failures"

    # 4. Duplicate findings with TWO differing required_rewrites -> fails closed to full recovery (never discards!).
    plan_diff_rw = plan_post_critic_revision(
        draft, report,
        CriticReport(
            approved=False,
            score=0.3,
            findings=[dup, dup.model_copy(deep=True)],
            required_rewrites=[
                RevisionRewrite(
                    insight_id="i1", issue_type="unsupported_claim",
                    fix_instruction="Narrow the completed orders wording to recorded sales in this table.",
                ),
                RevisionRewrite(
                    insight_id="i2", issue_type="scope",
                    fix_instruction="Qualify completed orders scope to exclude unrecorded offline markets.",
                ),
            ],
        ),
        frames={"Sales": df},
    )
    assert not plan_diff_rw.eligible
    assert plan_diff_rw.reason == "unmapped_required_rewrites"


def test_v2_duplicate_finding_with_new_differing_requirements_preserved_in_full_recovery():
    """Full recovery: re-emitting an already active blocker with a new differing structural_failure or
    required_rewrite deduplicates the finding ID while preserving the new requirement in shared_requirements."""
    existing_sf = "Initial structural failure on Q1."
    new_sf = "Additional distinct scope caveat required on Q1."
    new_rw = RevisionRewrite(insight_id="i2", issue_type="scope", fix_instruction="Add explicit coverage caveat for Q1.")
    bf1 = {
        "finding_id": "BF1",
        "source_attempt": 1,
        "source_review_digest": "a" * 64,
        "finding_type": "inadequate_obligation_evidence",
        "severity": "block",
        "affected_insight": "Q1",
        "reason": "Evidence does not answer Q1.",
        "aligned_structural_failures": [existing_sf],
        "fix_instructions": [],
        "source_revision_instructions": None,
        "original_text": "Q1",
    }
    dec2 = CriticReport(
        approved=False,
        score=0.25,
        findings=[
            CriticalFinding(
                finding_type="inadequate_obligation_evidence",
                affected_insight="Q1",
                reason="Evidence does not answer Q1.",
                severity="block",
            ),
        ],
        structural_failures=[existing_sf, new_sf],
        required_rewrites=[new_rw],
        blocking_resolutions=[
            BlockingFindingResolution(finding_id="BF1", resolved=False, rationale="Still open."),
        ],
    )
    bindings, shared_digest = build_blocker_bindings([bf1])
    att2 = Attempt(
        report=AnalystOutput(
            claims=[], obligations=[], validation_notes=["ok"],
            hypothesis_validation="ok", final_report_markdown="ok",
        ),
        issues=(),
        outstanding_blocker_ids=("BF1",),
        outstanding_blocker_bindings=bindings,
        shared_requirements_digest=shared_digest,
        revision_resolution_request=build_full_recovery_resolution_request(
            [bf1], review_attempt=2, current_draft_digest="d2",
        ),
    )
    att2.review = Review(att2.digest(), dec2.model_dump_json())

    updated, shared_out, next_seq = missions._reconcile_outstanding_blockers([bf1], att2, 2, 2, [])
    assert [b["finding_id"] for b in updated] == ["BF1"]
    assert next_seq == 2
    assert len(shared_out) == 1
    assert shared_out[0]["structural_failures"] == [new_sf]
    assert shared_out[0]["required_rewrites"] == [{"issue_type": "scope", "fix_instruction": new_rw.fix_instruction}]


@pytest.mark.parametrize("tamper", [
    "bare_finding_id_only_isolated",
    "missing_reason_isolated",
    "missing_source_review_digest_isolated",
    "missing_original_text_isolated",
    "wrong_severity_warn_isolated",
    "wrong_source_attempt_against_history",
    "unrelated_source_review_digest_against_history",
    "substituted_reason_under_valid_id",
    "substituted_affected_insight_under_valid_id",
    "substituted_finding_type_under_valid_id",
    "dropped_aligned_structural_failure",
    "dropped_fix_instruction",
    "altered_source_revision_instructions",
    "dropped_shared_requirements",
    "substituted_shared_requirements",
    "tampered_binding_digest_invalidates_review",
    "wrong_earlier_source_attempt_attempt2_vs_attempt1",
])
async def test_v2_blocker_provenance_binding_blocks_publication_and_prevents_clearing(tamper):
    """Every missing field, substituted substantive field, wrong earlier source_attempt, unrelated
    source_review_digest, or tampered shared requirement MUST fail closed before BOTH publication
    and blocker clearance."""
    df = pd.DataFrame({"region": ["N", "S"], "revenue": [100, 200]})
    ctx = context(df, "Sales")
    m = await measure(ctx, "sum", table="Sales", column="revenue")
    r1 = m["report_refs"][0]
    d1 = draft_for(r1, "Attempt one")
    d2 = draft_for(r1, "Attempt two")
    d3 = draft_for(r1, "Attempt three")

    att1 = Attempt(evidence=ctx.deps.evidence)
    att1.selected_evidence = tuple(d1.selected_evidence)
    att1.report = compile_report(d1, att1.evidence)
    att1.issues = ()
    att1.review = Review(att1.digest(), CriticReport(
        approved=False, score=0.2,
        findings=[CriticalFinding(
            finding_type="inadequate_obligation_evidence", affected_insight="Q1",
            reason="Stratify revenue by region.", severity="block",
        )],
    ).model_dump_json())
    snap1 = att1.snapshot_evidence(1)

    att2_hist = Attempt(evidence=ctx.deps.evidence, evidence_history=(snap1,))
    att2_hist.selected_evidence = tuple(d2.selected_evidence)
    att2_hist.report = compile_report(d2, att2_hist.evidence)
    att2_hist.issues = ()
    att2_hist.review = Review(att2_hist.digest(), CriticReport(
        approved=False, score=0.25,
        findings=[CriticalFinding(
            finding_type="missing_limitations", affected_insight="Scope",
            reason="State sample size explicitly.", severity="block",
        )],
    ).model_dump_json())
    snap2 = att2_hist.snapshot_evidence(2)

    blocker_from_1 = {
        "finding_id": "BF1",
        "source_attempt": 1,
        "source_review_digest": att1.review.digest,
        "finding_type": "inadequate_obligation_evidence",
        "severity": "block",
        "affected_insight": "Q1",
        "reason": "Stratify revenue by region.",
        "aligned_structural_failures": ["Q1 lacks regional stratification."],
        "fix_instructions": ["Measure sum(revenue) grouped by region."],
        "source_revision_instructions": "Stratify revenue by region.",
        "original_text": "Q1",
    }
    blocker_from_2 = {
        **blocker_from_1,
        "source_attempt": 2,
        "source_review_digest": att2_hist.review.digest,
    }
    shared_req = [{
        "source_attempt": 1,
        "source_review_digest": att1.review.digest,
        "linked_finding_ids": ["BF1"],
        "structural_failures": ["Keep regional scope caveats consistent."],
        "required_rewrites": [],
    }]

    use_attempt3 = tamper == "wrong_earlier_source_attempt_attempt2_vs_attempt1"
    authoritative_blocker = blocker_from_2 if use_attempt3 else blocker_from_1
    authoritative_shared = shared_req if tamper in {"dropped_shared_requirements", "substituted_shared_requirements"} else []
    review_attempt = 3 if use_attempt3 else 2
    history = (snap1, snap2) if use_attempt3 else (snap1,)
    cur_draft = d3 if use_attempt3 else d2
    prev_draft = d2 if use_attempt3 else d1

    use_bindings = not tamper.endswith("_isolated") and tamper not in {
        "wrong_source_attempt_against_history",
        "unrelated_source_review_digest_against_history",
    }
    bindings, shared_digest = build_blocker_bindings([authoritative_blocker], authoritative_shared)

    att = Attempt(
        evidence=ctx.deps.evidence,
        evidence_history=history,
        outstanding_blocker_ids=("BF1",),
        outstanding_blocker_bindings=bindings if use_bindings else (),
        shared_requirements_digest=shared_digest if use_bindings else None,
    )
    att.selected_evidence = tuple(cur_draft.selected_evidence)
    att.report = compile_report(cur_draft, att.evidence)
    att.issues = ()
    att.revisions = [{"stage": "retry", "attempt": review_attempt, "before": draft_digest(prev_draft), "after": draft_digest(cur_draft)}]
    req = build_full_recovery_resolution_request(
        [authoritative_blocker],
        review_attempt=review_attempt,
        current_draft_digest=draft_digest(cur_draft),
        shared_requirements=authoritative_shared,
    )

    valid_decision = CriticReport(
        approved=True, score=0.92, findings=[],
        blocking_resolutions=[
            BlockingFindingResolution(finding_id="BF1", resolved=True, rationale="Resolved with verified evidence."),
        ],
    )

    if tamper == "tampered_binding_digest_invalidates_review":
        att.revision_resolution_request = req
        att.review = Review(att.digest(), valid_decision.model_dump_json())
        assert att.publication_blocker() is None
        att.outstanding_blocker_bindings = (("BF1", "0" * 64),)
        assert att.paired_decision() is None
        assert att.publication_blocker() is not None
        return

    item = req["blocking_findings"][0]
    if tamper == "bare_finding_id_only_isolated":
        req["blocking_findings"] = [{"finding_id": "BF1"}]
    elif tamper == "missing_reason_isolated":
        del item["reason"]
    elif tamper == "missing_source_review_digest_isolated":
        del item["source_review_digest"]
    elif tamper == "missing_original_text_isolated":
        del item["original_text"]
    elif tamper == "wrong_severity_warn_isolated":
        item["severity"] = "warn"
    elif tamper == "wrong_source_attempt_against_history":
        item["source_attempt"] = 99
    elif tamper == "unrelated_source_review_digest_against_history":
        item["source_review_digest"] = "f" * 64
    elif tamper == "substituted_reason_under_valid_id":
        item["reason"] = "Minor punctuation tweak only."
    elif tamper == "substituted_affected_insight_under_valid_id":
        item["affected_insight"] = "Unrelated line"
    elif tamper == "substituted_finding_type_under_valid_id":
        item["finding_type"] = "redundancy"
    elif tamper == "dropped_aligned_structural_failure":
        item["aligned_structural_failures"] = []
    elif tamper == "dropped_fix_instruction":
        item["fix_instructions"] = []
    elif tamper == "altered_source_revision_instructions":
        item["source_revision_instructions"] = "Weakened instruction."
    elif tamper == "dropped_shared_requirements":
        req.pop("shared_requirements", None)
    elif tamper == "substituted_shared_requirements":
        req["shared_requirements"][0]["structural_failures"] = ["Weakened shared requirement."]
    elif tamper == "wrong_earlier_source_attempt_attempt2_vs_attempt1":
        # Substitute Attempt 1's valid digest onto a blocker that actually originated on Attempt 2!
        item["source_attempt"] = 1
        item["source_review_digest"] = att1.review.digest

    att.revision_resolution_request = req
    att.review = Review(att.digest(), valid_decision.model_dump_json())

    # 1. Publication MUST fail closed!
    assert att.publication_blocker() is not None

    # 2. Blocker clearance MUST ALSO fail closed (active blocker & shared requirements remain intact)!
    retained, kept_shared, _ = missions._reconcile_outstanding_blockers(
        [authoritative_blocker], att, review_attempt, 2, authoritative_shared,
    )
    assert [b["finding_id"] for b in retained] == ["BF1"]
    assert kept_shared == authoritative_shared
