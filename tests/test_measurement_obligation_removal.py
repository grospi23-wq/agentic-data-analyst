"""Phase 2 offline regressions: removal of irreversible exploratory measurement obligations.

Reproduces the K4–K8 (and K3) failure patterns from paired-c112d31d-v1 and paired-2c7717ad-v1
offline without live inference, demonstrating recovery while preserving:
- independent numerical verification against trusted frames,
- explicit CDO business obligation enforcement (never silently waived),
- Critic compact mission-wide visibility into failed, undefined, invalid, and omitted measurements,
- Phase 1A ranking comparison cues and Phase 1B Critic-only protocol retry, and
- digest-bound publication safeguards.
"""

from dataclasses import replace
import inspect
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import agents
import lib.validation as validation
import missions
from lib.critic_review import critic_review_payload
from lib.report_compiler import compile_report, evidence_ref
from lib.validation import Attempt, Evidence, EvidenceLedger, check_claims, immutable_blocker
from schema import (
    AnalystDraft,
    BlockingFindingResolution,
    CriticalFinding,
    CriticReport,
    DraftObligation,
    MultiSheetStrategy,
    RevisionRewrite,
    SheetAnalysisPlan,
    SpecialistType,
)
from service_layer import run_analysis_pipeline
from test_mission_reliability import (
    corrupt_compiled,
    draft_for,
    evidence_check_responses_for,
    obligations_for_prompt,
    run_route,
    runtime,
    sources,
)
from test_scalar_measurements import context, measure, pred


# ---------------------------------------------------------------------------
# 1. Tool contract & obsolete-surface removal checks
# ---------------------------------------------------------------------------

def test_measure_table_removes_required_flag_and_obsolete_ledger_APIs():
    sig = inspect.signature(agents.measure_table)
    assert "required" not in sig.parameters
    tool = agents.analyst_agent._function_toolset.tools["measure_table"]
    assert "required" not in tool.function_schema.json_schema["properties"]

    # Obsolete obligation / replay surfaces removed cleanly.
    assert not hasattr(agents, "replay_required_measurements")
    assert not hasattr(agents, "_replay_one_measurement")
    assert not hasattr(agents, "_request_completions")
    assert not hasattr(validation, "InvalidRequest")
    assert not hasattr(validation, "ReplayTarget")
    assert not hasattr(validation, "UNREPAIRABLE_INVALID_ISSUE")

    ledger = EvidenceLedger()
    for removed in ("invalid_requests", "requested_measurements", "required_replay_targets",
                    "required_records", "ratio_limitations"):
        assert not hasattr(ledger, removed)
    ev = Evidence("measurement", "computed")
    for removed in ("required", "repair_options", "replay_failure_kind", "ratio_limitation"):
        assert not hasattr(ev, removed)


async def test_measure_table_rejects_unexpected_required_kwarg():
    ctx = context(pd.DataFrame({"amount": [1, 2]}), "Sales")
    with pytest.raises(TypeError, match="required"):
        await agents.measure_table(ctx, "Sales", measurement={"method": "row_count"}, required=True)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 2. K4 pattern (CDO shipments): 3 invalid grouped iqr calls no longer kill Attempt 1
# ---------------------------------------------------------------------------

async def test_k4_pattern_invalid_grouped_iqr_recovers_in_attempt1_and_never_waives_obligations(tmp_path, runtime):
    wb_path = tmp_path / "shipments.xlsx"
    with pd.ExcelWriter(wb_path) as writer:
        pd.DataFrame({
            "hub": ["North", "North", "South", "South"],
            "carrier": ["Oak", "Pine", "Oak", "Pine"],
            "service": ["priority", "standard", "priority", "standard"],
            "transit_days": [2, 4, 2, 6],
            "promised_days": [2, 4, 2, 4],
        }).to_excel(writer, sheet_name="shipments", index=False)
        pd.DataFrame({"note_id": [1, 2]}).to_excel(writer, sheet_name="notes", index=False)

    runtime.multi.return_value.output = MultiSheetStrategy(
        analysis_mode="separate",
        business_hypothesis="Transit times vary by hub, carrier, and service.",
        primary_questions=[
            "How do median transit days vary by hub and service?",
            "What is overall transit_days IQR?",
        ],
        reasoning="Compare transit_days across operational groupings and inspect dispersion.",
        specialist_type=SpecialistType.LOGISTICS,
        per_sheet_plans=[SheetAnalysisPlan(
            sheet_name="shipments",
            should_profile=True,
            id_like_columns=[],
            excluded_from_profiling=[],
            correlation_columns=[],
            primary_focus="Transit times",
            run_correlation_matrix=False,
            run_outlier_detection=False,
            target_columns_for_outliers=[],
        )],
        joins_to_execute=[],
        cross_sheet_hypothesis="",
    )
    runtime.auto_obligations = False
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        # Reproduces K4 candidate failure: 3 invalid grouped IQR calls (single-population contract).
        for col in ("hub", "carrier", "service"):
            bad = await measure(ctx, "iqr", table="shipments", column="transit_days",
                                grouping={"columns": [col], "missing": "exclude"})
            assert bad["status"] == "invalid"
            assert "single filtered population" in bad["reason"]

        # Analyst adapts with valid single-population IQR + grouped medians answering all CDO obligations.
        overall_iqr = await measure(ctx, "iqr", table="shipments", column="transit_days")
        med_hub = await measure(ctx, "median", table="shipments", column="transit_days",
                                grouping={"columns": ["hub"], "missing": "exclude"})
        med_svc = await measure(ctx, "median", table="shipments", column="transit_days",
                                grouping={"columns": ["service"], "missing": "exclude"})
        refs = [overall_iqr["report_refs"][0], med_hub["report_refs"][0], med_svc["report_refs"][0]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=[
                DraftObligation(obligation_id="H_business", status="answered", evidence_refs=refs,
                                summary=f"Transit medians vary by hub [[{refs[1]}]] and service [[{refs[2]}]]."),
                DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[refs[1], refs[2]],
                                summary=f"Median transit days by hub [[{refs[1]}]] and service [[{refs[2]}]]."),
                DraftObligation(obligation_id="Q2", status="answered", evidence_refs=[refs[0]],
                                summary=f"Overall transit_days IQR is [[{refs[0]}]]."),
            ],
            unsupported_claims=[],
            material_limitations=["Grouped IQR is not directly supported; overall IQR and grouped medians are reported."],
            validation_notes=["Verified overall IQR and grouped medians."],
            hypothesis_validation=f"Transit times vary across service and hub [[{refs[1]}]] [[{refs[2]}]].",
            final_report_markdown=(
                f"Overall transit IQR is [[{refs[0]}]]. Median transit days differ by hub [[{refs[1]}]] "
                f"and service [[{refs[2]}]]."
            ),
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.92, findings=[],
            evidence_check_responses=evidence_check_responses_for(payload),
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await run_analysis_pipeline(str(wb_path), planning_mode="cdo", render_presentation=False)
    assert result["analysis_status"] == "completed", result["reason"]
    assert runtime.analyst.await_count == 1 and runtime.critic.await_count == 1
    assert result["measurement_replay"] == []

    # All 3 invalid grouped IQR calls preserve safe structural context (method, column, grouping_columns).
    audit = critic_payloads[0]["measurement_audit"]
    inv = audit["invalid_attempts"]
    assert len(inv) == 3
    assert {tuple(item["grouping_columns"]) for item in inv} == {("hub",), ("carrier",), ("service",)}
    assert all(
        item["table"] == "shipments"
        and item["method"] == "iqr"
        and item["column"] == "transit_days"
        and item["count"] == 1
        and item["attempts"] == [1]
        and "single filtered population" in item["reason"]
        for item in inv
    )

    # Explicit CDO obligations are NEVER silently waived: leaving Q2 unresolved still blocks publication!
    async def analyst_unresolved_q2(prompt, *, deps):
        draft = (await analyst(prompt, deps=deps)).output
        obs = [
            ob.model_copy(update={"status": "unresolved", "evidence_refs": [], "summary": "Not measured."})
            if ob.obligation_id == "Q2" else ob
            for ob in draft.obligations
        ]
        return SimpleNamespace(output=draft.model_copy(update={"obligations": obs}))

    runtime.analyst.reset_mock()
    runtime.critic.reset_mock()
    runtime.analyst.side_effect = analyst_unresolved_q2
    blocked = await run_analysis_pipeline(str(wb_path), planning_mode="cdo", render_presentation=False)
    assert blocked["analysis_status"] == "incomplete"
    assert blocked["reason"] == "Analytical obligation Q2 is unresolved."
    runtime.critic.assert_not_called()


# ---------------------------------------------------------------------------
# 3. K5 pattern (autonomous invoices): text-typed date min/max fails non-blockingly + Phase 1B retry works
# ---------------------------------------------------------------------------

async def test_k5_pattern_text_date_failure_no_replay_loop_and_phase1b_critic_retry_recovers(tmp_path, runtime):
    csv_path = tmp_path / "invoices.csv"
    pd.DataFrame({
        "invoice_date": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
        "units": [10, 20, 30, 40],
        "net_sales_usd": [100, 200, 300, 400],
        "total_cost_usd": [70, 140, 210, 280],
    }).to_csv(csv_path, index=False)

    critic_calls = 0

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        # Reproduces K5 candidate (and baseline K8) trap: min/max on text-typed date column.
        lo = await measure(ctx, "min", table="invoices", column="invoice_date")
        hi = await measure(ctx, "max", table="invoices", column="invoice_date")
        assert lo["status"] == "failed" and "text" in lo["reason"]
        assert hi["status"] == "failed" and "text" in hi["reason"]

        p_us = await measure(ctx, "pearson", table="invoices", column="units", second_column="net_sales_usd")
        p_sc = await measure(ctx, "pearson", table="invoices", column="net_sales_usd", second_column="total_cost_usd")
        r1, r2 = p_us["report_refs"][0], p_sc["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[r1, r2],
            obligations=[],
            unsupported_claims=[],
            material_limitations=[
                "Column `invoice_date` is stored as text; date bounds and temporal trends were not measured.",
                "Direct association between `units` and `total_cost_usd` was not measured and is not asserted.",
            ],
            validation_notes=["Verified pairwise correlations for units-sales and sales-cost only."],
            hypothesis_validation=(
                f"Positive linear associations hold between units and sales [[{r1}]] and between sales and cost [[{r2}]]; "
                "no direct units-to-cost association is claimed."
            ),
            final_report_markdown=(
                f"- Units and net sales move positively together [[{r1}]].\n"
                f"- Net sales and total cost move positively together [[{r2}]].\n"
                "- No direct units-to-cost association is asserted."
            ),
            charts=[],
        ))

    def critic(prompt, **_kwargs):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        # Critic sees both failed text-date calls in measurement_audit (zero replay loop!).
        failed = payload["measurement_audit"]["failed_or_undefined"]
        assert {item["method"] for item in failed} == {"min", "max"}
        assert all(item["column"] == "invoice_date" for item in failed)
        if critic_calls == 1:
            # Trigger Phase 1B Critic-only protocol retry (omit required EC1 response on valid approval).
            return SimpleNamespace(output=CriticReport(
                approved=True, presentation_approved=None, score=0.93, findings=[],
                evidence_check_responses=[],
            ))
        # Phase 1B retry repairs EC1 on the exact unchanged candidate without re-running Analyst!
        assert "critic_protocol_correction" in payload
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.93, findings=[],
            evidence_check_responses=evidence_check_responses_for(payload),
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await run_analysis_pipeline(str(csv_path), planning_mode="autonomous", render_presentation=False)
    assert result["analysis_status"] == "completed", result["reason"]
    assert runtime.analyst.await_count == 1  # Zero wasted Analyst retries!
    assert critic_calls == 2  # Phase 1B Critic-only protocol retry activated and succeeded!
    assert result["measurement_replay"] == []
    assert any(r.get("stage") == "critic_protocol_retry" and r.get("status") == "repaired"
               for r in result["revision_history"])


# ---------------------------------------------------------------------------
# 4. K6 pattern (CDO invoices): 8 invalid grouped outlier_count calls + retry + Phase 1A K6 cue catches contradiction
# ---------------------------------------------------------------------------

async def test_k6_pattern_invalid_grouped_outliers_reach_critic_and_phase1a_catches_contradiction(tmp_path, runtime):
    wb_path = tmp_path / "invoices.xlsx"
    with pd.ExcelWriter(wb_path) as writer:
        pd.DataFrame({
            "channel": ["mkt", "partner", "direct", "mkt", "partner", "direct"],
            "sales_region": ["Central", "Central", "Central", "West", "West", "West"],
            "net_sales_usd": [500, 480, 420, 410, 300, 350],
            "total_cost_usd": [300, 450, 290, 280, 260, 200],
        }).to_excel(writer, sheet_name="invoices", index=False)
        pd.DataFrame({"note_id": [1, 2]}).to_excel(writer, sheet_name="notes", index=False)

    runtime.multi.return_value.output = MultiSheetStrategy(
        analysis_mode="separate",
        business_hypothesis="Channel-region cells differ on total sales, cost, and outlier concentration.",
        primary_questions=[
            "Which channel-region cells lead and lag on net sales and total cost?",
            "How many high-value outlier invoices appear in the mkt channel?",
        ],
        reasoning="Compare grouped sales/cost and check filtered channel outliers.",
        specialist_type=SpecialistType.RETAIL,
        per_sheet_plans=[SheetAnalysisPlan(
            sheet_name="invoices",
            should_profile=True,
            id_like_columns=[],
            excluded_from_profiling=[],
            correlation_columns=[],
            primary_focus="Channel-region totals",
            run_correlation_matrix=False,
            run_outlier_detection=False,
            target_columns_for_outliers=[],
        )],
        joins_to_execute=[],
        cross_sheet_hypothesis="",
    )
    runtime.auto_obligations = False
    analyst_calls = 0
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        nonlocal analyst_calls
        analyst_calls += 1
        ctx = SimpleNamespace(deps=deps)

        if analyst_calls == 1:
            # Reproduces K6 candidate failure: 8 invalid grouped outlier_count calls + Q2 left unresolved.
            for _ in range(4):
                for gcol in ("channel", "sales_region"):
                    bad = await measure(ctx, "outlier_count", table="invoices", column="net_sales_usd",
                                        grouping={"columns": [gcol], "missing": "exclude"})
                    assert bad["status"] == "invalid"
            s = await measure(ctx, "sum", table="invoices", column="net_sales_usd",
                              grouping={"columns": ["channel", "sales_region"], "missing": "exclude", "view": "rank"})
            r_s = s["report_refs"][0]
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[r_s],
                obligations=[
                    DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[r_s],
                                    summary=f"Sales totals vary [[{r_s}]]."),
                    DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[r_s],
                                    summary=f"Sales ranking [[{r_s}]]."),
                    DraftObligation(obligation_id="Q2", status="unresolved", evidence_refs=[],
                                    summary="Grouped outlier_count is unsupported."),
                ],
                unsupported_claims=[], material_limitations=[], validation_notes=["Attempt 1."],
                hypothesis_validation=f"Sales vary [[{r_s}]].",
                final_report_markdown=f"Sales by cell [[{r_s}]].",
            ))

        # Attempt 2: recovers Q2 with single-population filtered outlier_count, but introduces K6 contradiction!
        # Attempt 3: corrects prose so sales and cost leaders/laggards are attributed accurately!
        s = await measure(ctx, "sum", table="invoices", column="net_sales_usd",
                          grouping={"columns": ["channel", "sales_region"], "missing": "exclude", "view": "rank"})
        c = await measure(ctx, "sum", table="invoices", column="total_cost_usd",
                          grouping={"columns": ["channel", "sales_region"], "missing": "exclude", "view": "rank"})
        o_mkt = await measure(ctx, "outlier_count", table="invoices", column="net_sales_usd",
                              filters=[pred("channel", "eq", "text", "mkt")])
        r_s, r_c, r_o = s["report_refs"][0], c["report_refs"][0], o_mkt["report_refs"][0]
        contradicted = analyst_calls == 2
        lead_line = (
            f"- The strongest cell is partner/Central for both total net sales and total cost, while direct/West is weakest for both [[{r_s}]] [[{r_c}]]."
            if contradicted else
            f"- Net sales peak in mkt/Central and trail in partner/West [[{r_s}]], whereas total cost peaks in partner/Central and trails in direct/West [[{r_c}]]."
        )
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[r_s, r_c, r_o],
            obligations=[
                DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[r_s, r_c, r_o],
                                summary=f"Sales [[{r_s}]], cost [[{r_c}]], and mkt outliers [[{r_o}]] verified."),
                DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[r_s, r_c],
                                summary=lead_line.lstrip("- ")),
                DraftObligation(obligation_id="Q2", status="answered", evidence_refs=[r_o],
                                summary=f"Filtered mkt outlier count verified [[{r_o}]]."),
            ],
            unsupported_claims=[], material_limitations=[], validation_notes=["Verified."],
            hypothesis_validation=lead_line.lstrip("- "),
            final_report_markdown=f"## Findings\n{lead_line}\n- Filtered mkt outliers [[{r_o}]].",
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        ev = evidence_check_responses_for(payload)
        # Phase 1A ranking comparison cue fires on BOTH Attempt 2 and Attempt 3!
        cues = payload["ranking_comparison_cues"]
        assert len(cues) == 1 and cues[0]["leaders_differ"] is True and cues[0]["laggards_differ"] is True
        # Attempt 1's 8 repeated invalid calls (4x channel, 4x sales_region) collapse to 2 compact prior-only entries!
        inv = payload["measurement_audit"]["invalid_attempts"]
        assert len(inv) == 2
        assert {tuple(item["grouping_columns"]) for item in inv} == {("channel",), ("sales_region",)}
        assert all(
            item["table"] == "invoices"
            and item["method"] == "outlier_count"
            and item["column"] == "net_sales_usd"
            and item["count"] == 4
            and item["prior_only"] is True
            and item["attempts"] == [1]
            for item in inv
        )

        if len(critic_payloads) == 1:
            # Critic catches the K6 contradiction on Attempt 2!
            return SimpleNamespace(output=CriticReport(
                approved=False, presentation_approved=None, score=0.2,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="The strongest cell is partner/Central for both total net sales and total cost",
                    reason="Claim 1 shows mkt/Central leads net sales and partner/West trails; fix extrema attribution.",
                    severity="block",
                )],
                structural_failures=["Opening bullet contradicts Claim 1 net sales ranking."],
                required_rewrites=[RevisionRewrite(
                    insight_id="insight_1", issue_type="unsupported_claim",
                    fix_instruction="Attribute mkt/Central leader and partner/West laggard to Claim 1 net sales.",
                )],
                revision_instructions="Fix net sales leader/laggard attribution to match Claim 1.",
                evidence_check_responses=ev,
            ))
        assert payload["revision_resolution_request"]["blocking_findings"][0]["finding_id"] == "BF1"
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.94, findings=[],
            blocking_resolutions=[BlockingFindingResolution(
                finding_id="BF1", resolved=True, rationale="Extrema attribution matches Claims 1 and 2.",
            )],
            evidence_check_responses=ev,
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    # Force full recovery on Attempt 3 by making correction unavailable (isolating Attempt 1 -> 2 -> 3 flow).
    runtime.correction.side_effect = RuntimeError("No targeted edit")

    result = await run_analysis_pipeline(str(wb_path), planning_mode="cdo", render_presentation=False)
    assert result["analysis_status"] == "completed", result["reason"]
    # Attempt 1 was NOT killed by immutable_blocker; Q2 unresolved triggered retry, Attempt 2 reached Critic
    # where Phase 1A caught K6 contradiction, Attempt 3 fixed it and published!
    assert analyst_calls == 3 and len(critic_payloads) == 2


# ---------------------------------------------------------------------------
# 5. K8 pattern (autonomous onboarding): 3 invalid event_rate calls immediately self-corrected in Attempt 1
# ---------------------------------------------------------------------------

async def test_k8_pattern_self_corrected_event_rate_publishes_cleanly_on_attempt1(tmp_path, runtime):
    # Balanced 2x2x2 factorial fixture: every variant (A/B), platform (web/ios), and plan (free/pro)
    # has exact 50% (2/4) activation, matching the "no gap" narrative factually on every slice.
    csv_path = tmp_path / "onboarding.csv"
    pd.DataFrame({
        "randomized_variant": ["A", "A", "A", "A", "B", "B", "B", "B"],
        "platform": ["web", "web", "ios", "ios", "web", "web", "ios", "ios"],
        "plan": ["free", "pro", "free", "pro", "free", "pro", "free", "pro"],
        "activated_within_7d": [1, 0, 0, 1, 0, 1, 1, 0],
    }).to_csv(csv_path, index=False)

    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        # Reproduces K8 candidate failure: 3 invalid event_rate calls passing column instead of event predicate.
        for gcol in ("randomized_variant", "platform", "plan"):
            bad = await measure(ctx, "event_rate", table="onboarding", column="activated_within_7d",
                                denominator_policy="known", grouping={"columns": [gcol], "missing": "exclude"})
            assert bad["status"] == "invalid"

        # Immediately self-corrects all 3 calls inside Attempt 1!
        refs = []
        for gcol in ("randomized_variant", "platform", "plan"):
            ok = await measure(ctx, "event_rate", table="onboarding", denominator_policy="known",
                               event=pred("activated_within_7d", "eq", "integer", "1"),
                               grouping={"columns": [gcol], "missing": "exclude"})
            assert ok["status"] == "computed"
            refs.append(ok["report_refs"][0])

        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=[],
            unsupported_claims=[],
            material_limitations=["Descriptive activation rates only; no meaningful gap observed."],
            validation_notes=["Self-corrected event_rate syntax and verified all three slices."],
            hypothesis_validation=f"Activation is identical across variants [[{refs[0]}]], platforms [[{refs[1]}]], and plans [[{refs[2]}]].",
            final_report_markdown=(
                f"- Activation by variant [[{refs[0]}]], platform [[{refs[1]}]], and plan [[{refs[2]}]] shows no gap."
            ),
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.91, findings=[],
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await run_analysis_pipeline(str(csv_path), planning_mode="autonomous", render_presentation=False)
    assert result["analysis_status"] == "completed", result["reason"]
    assert runtime.analyst.await_count == 1 and runtime.critic.await_count == 1
    assert result["measurement_replay"] == []
    cited = critic_payloads[0]["cited_claims"]
    assert len(cited) == 3
    # Verify factual consistency: every group in every slice genuinely has 50% (2/4) activation.
    for claim, expected_col in zip(cited, ("randomized_variant", "platform", "plan"), strict=True):
        assert claim["grouping"]["columns"] == [expected_col]
        assert claim["ranking_summary"]["all_groups_tied"] is True
        assert claim["ranking_summary"]["leaders"]["value"] == "50"
        assert claim["ranking_summary"]["laggards"]["value"] == "50"
        assert len(claim["rows"]) == 2
        assert all("| 50 (" in row and "2/4" in row for row in claim["rows"])
    inv = critic_payloads[0]["measurement_audit"]["invalid_attempts"]
    assert len(inv) == 3
    assert {tuple(item["grouping_columns"]) for item in inv} == {
        ("randomized_variant",), ("platform",), ("plan",),
    }
    assert all(
        item["table"] == "onboarding"
        and item["method"] == "event_rate"
        and item["column"] == "activated_within_7d"
        and item["count"] == 1
        for item in inv
    )


# ---------------------------------------------------------------------------
# 6. K7 clean baseline: zero failed/uncited measurements omits measurement_audit cleanly
# ---------------------------------------------------------------------------

async def test_k7_clean_run_omits_measurement_audit_when_no_uncited_or_failed_calls(tmp_path, runtime):
    csv_path = tmp_path / "onboarding.csv"
    pd.DataFrame({
        "randomized_variant": ["A", "A", "B", "B"],
        "activated_within_7d": [1, 0, 1, 1],
    }).to_csv(csv_path, index=False)

    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        ok = await measure(ctx, "event_rate", table="onboarding", denominator_policy="known",
                           event=pred("activated_within_7d", "eq", "integer", "1"),
                           grouping={"columns": ["randomized_variant"], "missing": "exclude"})
        ref = ok["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[ref],
            obligations=obligations_for_prompt(prompt, [ref]),
            unsupported_claims=[], material_limitations=[], validation_notes=["Clean check."],
            hypothesis_validation=f"Activation by variant [[{ref}]].",
            final_report_markdown=f"Activation by variant [[{ref}]].",
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.91, findings=[],
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await run_analysis_pipeline(str(csv_path), render_presentation=False)
    assert result["analysis_status"] == "completed", result["reason"]
    assert "measurement_audit" not in critic_payloads[0]


# ---------------------------------------------------------------------------
# 7. Concealed material failure (K3 shape) & selective omission / retry-laundering defense
# ---------------------------------------------------------------------------

async def test_k3_concealed_material_failure_is_visible_and_blockable_by_critic(tmp_path, runtime):
    csv_path = tmp_path / "shipments.csv"
    pd.DataFrame({
        "service": ["priority", "priority", "standard", "standard"],
        "hub": ["North", "South", "North", "South"],
        "transit_days": [2, 2, 4, 8],
        "promised_days": [2, 2, 4, 4],
    }).to_csv(csv_path, index=False)

    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        if runtime.analyst.await_count == 1:
            # Reproduces K3: invalid column-vs-column predicate fails, then Analyst conceals gap.
            bad = await measure(ctx, "event_rate", table="shipments", denominator_policy="known",
                                event={"column": "transit_days", "op": "le",
                                       "operands": [{"kind": "integer", "value": "promised_days"}]},
                                grouping={"columns": ["hub"], "missing": "exclude"})
            assert bad["status"] == "invalid"
            avg = await measure(ctx, "mean", table="shipments", column="transit_days")
            r = avg["report_refs"][0]
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[r], obligations=[], unsupported_claims=[], material_limitations=[],
                validation_notes=["Checked mean transit time."],
                hypothesis_validation=f"Shipments show a steady operating pattern [[{r}]].",
                final_report_markdown=f"Shipments show a steady operating pattern [[{r}]].",
            ))
        # Attempt 2: measures standard-service late rate with literal threshold (transit_days > 4) and qualifies scope!
        late_std = await measure(ctx, "event_rate", table="shipments", denominator_policy="known",
                                 filters=[pred("service", "eq", "text", "standard")],
                                 event=pred("transit_days", "gt", "integer", "4"),
                                 grouping={"columns": ["hub"], "missing": "exclude"})
        r_late = late_std["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[r_late], obligations=[], unsupported_claims=[],
            material_limitations=["Late-delivery rate shown for standard service using literal threshold."],
            validation_notes=["Measured standard-service late rate by hub."],
            hypothesis_validation=f"Standard-service lateness concentrates in South [[{r_late}]].",
            final_report_markdown=f"Standard-service late rate by hub [[{r_late}]] shows a concentrated South pocket.",
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        if len(critic_payloads) == 1:
            # Critic receives enough safe structural context to identify the failed transit_days event_rate
            # investigation by hub, WITHOUT exposing the raw operand ("promised_days")!
            inv = payload["measurement_audit"]["invalid_attempts"]
            assert len(inv) == 1
            entry = inv[0]
            assert entry["table"] == "shipments"
            assert entry["method"] == "event_rate"
            assert entry["event_column"] == "transit_days"
            assert entry["grouping_columns"] == ["hub"]
            assert entry["count"] == 1 and entry["attempts"] == [1]
            assert "integer literal" in entry["reason"]
            assert "promised_days" not in json.dumps(inv)
            return SimpleNamespace(output=CriticReport(
                approved=False, presentation_approved=None, score=0.25,
                findings=[CriticalFinding(
                    finding_type="missing_limitations",
                    affected_insight="Shipments show a steady operating pattern",
                    reason="On-time delivery check failed; measure service-stratified literal threshold or narrow claim.",
                    severity="block",
                )],
                structural_failures=["Unqualified steady-pattern claim conceals unmeasured on-time delivery risk."],
                required_rewrites=[RevisionRewrite(
                    insight_id="insight_1", issue_type="missing_limitations",
                    fix_instruction="Measure late rate using service-stratified literal thresholds or explicitly narrow scope.",
                )],
                revision_instructions="Measure late rate via literal thresholds or narrow scope explicitly.",
            ))
        assert payload["revision_resolution_request"]["blocking_findings"][0]["finding_id"] == "BF1"
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.92, findings=[],
            blocking_resolutions=[BlockingFindingResolution(
                finding_id="BF1", resolved=True, rationale="Measured standard-service late rate by hub.",
            )],
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    runtime.correction.side_effect = RuntimeError("Analytical measurement needed")

    result = await run_analysis_pipeline(str(csv_path), planning_mode="autonomous", render_presentation=False)
    assert result["analysis_status"] == "completed", result["reason"]
    assert runtime.analyst.await_count == 2 and len(critic_payloads) == 2


async def test_retry_laundering_adverse_computed_evidence_stays_visible_in_critic_audit(tmp_path, runtime):
    """If Attempt 1 computes an adverse subgroup rate and Attempt 2 drops it without re-measuring,
    Critic still sees it in measurement_audit.uncited_computed (prior_only=True, no raw historical IDs)."""
    csv_path = tmp_path / "shipments.csv"
    pd.DataFrame({
        "hub": ["North", "North", "South", "South"],
        "late": [0, 0, 1, 1],
        "transit_days": [2, 2, 6, 8],
    }).to_csv(csv_path, index=False)

    adverse_id: list[str] = []
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        avg = await measure(ctx, "mean", table="shipments", column="transit_days")
        r_avg = avg["report_refs"][0]
        if runtime.analyst.await_count == 1:
            # Computes adverse hub late rate (South = 100% late) but omits it from selected_evidence!
            adverse = await measure(ctx, "event_rate", table="shipments", denominator_policy="known",
                                    event=pred("late", "eq", "integer", "1"),
                                    grouping={"columns": ["hub"], "missing": "exclude"})
            assert adverse["status"] == "computed"
            adverse_id.append(adverse["evidence_id"])
        # Attempt 2 never even re-calls the adverse late-rate check (retry-laundering attempt).
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[r_avg], obligations=[], unsupported_claims=[], material_limitations=[],
            validation_notes=["Mean transit time checked."],
            hypothesis_validation=f"Average transit time is summarized [[{r_avg}]].",
            final_report_markdown=f"Overall mean transit days [[{r_avg}]].",
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        return SimpleNamespace(output=CriticReport(
            approved=False, presentation_approved=None, score=0.2,
            findings=[CriticalFinding(
                finding_type="unsupported_claim",
                affected_insight="Overall mean transit days",
                reason="Omitted adverse hub late-rate evidence computed in exploration.",
                severity="block",
            )],
            structural_failures=["Selective omission of adverse hub late-rate measurement."],
            required_rewrites=[RevisionRewrite(
                insight_id="insight_1", issue_type="unsupported_claim",
                fix_instruction="Include the verified hub late-rate measurement.",
            )],
            revision_instructions="Do not omit adverse hub late-rate evidence.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    runtime.correction.side_effect = RuntimeError("Analytical evidence needed")

    result = await run_analysis_pipeline(str(csv_path), planning_mode="autonomous", render_presentation=False)
    assert result["analysis_status"] == "rejected"
    assert len(critic_payloads) >= 2

    # Attempt 1 Critic sees adverse measurement in current uncited_computed.
    att1_uncited = critic_payloads[0]["measurement_audit"]["uncited_computed"]
    assert any(item["method"] == "event_rate" for item in att1_uncited)

    # Attempt 2 Critic STILL sees Attempt 1's dropped adverse measurement as prior_only without raw historical IDs!
    att2_uncited = critic_payloads[1]["measurement_audit"]["uncited_computed"]
    prior_adverse = next(item for item in att2_uncited if item["method"] == "event_rate")
    assert prior_adverse["prior_only"] is True
    assert prior_adverse["attempts"] == [1]
    assert "evidence_id" not in prior_adverse
    assert adverse_id[0] not in json.dumps(critic_payloads[1])
    assert any('hub="South" | 100' in row for row in prior_adverse["rows"])


# ---------------------------------------------------------------------------
# 8. Safeguards preserved: independent recomputation, source-tamper kill, digest binding
# ---------------------------------------------------------------------------

async def test_published_claims_still_fail_closed_on_tampered_value_or_source(sources, runtime, monkeypatch):
    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        # Even alongside an exploratory failed call, a tampered cited claim MUST be blocked!
        await measure(ctx, "min", table="Sales", column="nonexistent")
        row = await measure(ctx, "sum", table="Sales", column="amount")
        return SimpleNamespace(output=draft_for(row["report_refs"][0], "Total"))

    def tamper(report):
        c = report.claims[0]
        report.claims[0] = c.model_copy(update={"result": c.result.model_copy(update={"value": "999"})})

    corrupt_compiled(monkeypatch, tamper)
    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    runtime.critic.assert_not_called()
    runtime.presentation.assert_not_called()


async def test_immutable_blocker_fires_only_for_source_integrity_and_missing_profile():
    frame = pd.DataFrame({"amount": [2, 5], "label": ["a", "b"]})
    ctx = context(frame, "Sales")
    ledger = ctx.deps.evidence
    # Exploratory invalid, failed (absent col, dtype mismatch), and undefined probes NEVER trigger immutable_blocker.
    await measure(ctx, "event_rate", table="Sales")
    await measure(ctx, "sum", table="Sales", column="absent")
    await measure(ctx, "min", table="Sales", column="label")
    await measure(ctx, "mean", table="Sales", column="amount", filters=[pred("amount", "is_missing")])
    assert immutable_blocker(ledger, ctx.frames, missing_profile=False) is None

    # True mission-level invariants STILL trigger immutable_blocker immediately!
    assert immutable_blocker(ledger, ctx.frames, missing_profile=True) == "A requested table profile is unavailable."
    ctx.frames["Sales"].loc[0, "amount"] = 999
    assert immutable_blocker(ledger, ctx.frames, missing_profile=False) is not None


@pytest.mark.parametrize("order", ["fail_before_success", "success_before_fail"])
async def test_critic_review_payload_failed_measurement_marks_also_computed_and_cited_regardless_of_order(order):
    frame = pd.DataFrame({"amount": [10, 20], "cost": [3, 4]})
    ctx = context(frame, "Sales")
    from lib.measurements import MeasurementSpec
    spec_sum = MeasurementSpec(table="Sales", method="sum", column="amount", population="analytical_rows")
    spec_uncited = MeasurementSpec(table="Sales", method="mean", column="cost", population="analytical_rows")
    fp = ctx.deps.evidence.source_fingerprints["Sales"]

    if order == "fail_before_success":
        ctx.deps.evidence.add(Evidence(
            "measurement", "failed", "Sales", spec=spec_sum, fingerprint=fp,
            reason="Transient error.", origin="tool",
        ))
        ok = await measure(ctx, "sum", table="Sales", column="amount")
    else:
        ok = await measure(ctx, "sum", table="Sales", column="amount")
        ctx.deps.evidence.add(Evidence(
            "measurement", "failed", "Sales", spec=spec_sum, fingerprint=fp,
            reason="Transient error.", origin="tool",
        ))
    # Also add an uncited failed measurement to verify the flag is omitted when not cited.
    ctx.deps.evidence.add(Evidence(
        "measurement", "failed", "Sales", spec=spec_uncited, fingerprint=fp,
        reason="Uncited error.", origin="tool",
    ))

    compiled = compile_report(draft_for(ok["report_refs"][0], "Total"), ctx.deps.evidence)
    attempt = Attempt(evidence=ctx.deps.evidence, report=compiled, render_presentation=False, issues=())
    projected = critic_review_payload(attempt, {}, review_digest=attempt.digest())
    by_method = {item["method"]: item for item in projected["measurement_audit"]["failed_or_undefined"]}
    assert by_method["sum"]["also_computed_and_cited"] is True
    assert "later_computed" not in by_method["sum"]
    assert by_method["sum"]["attempts"] == [1]
    assert "also_computed_and_cited" not in by_method["mean"]
    assert check_claims(compiled, ctx.deps.evidence, ctx.frames) == []


async def test_targeted_prose_revision_cloned_ledger_does_not_double_count_measurement_audit(tmp_path, runtime):
    """Targeted post-Critic prose revisions clone Attempt 1's EvidenceLedger (same attempt_id and record keys).
    measurement_audit must deduplicate by actual evidence identity so cloned records are NOT double-counted,
    while genuinely repeated calls within Attempt 1 or in a later fresh full-recovery Attempt 3 ARE counted."""
    from schema import CorrectedLine, DraftCorrection

    csv_path = tmp_path / "shipments.csv"
    pd.DataFrame({
        "hub": ["North", "South"],
        "transit_days": [2, 6],
        "label": ["fast", "slow"],
    }).to_csv(csv_path, index=False)

    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        if runtime.analyst.await_count == 1:
            # 1 single invalid call (hub), 2 genuinely repeated invalid calls (label), 1 failed call, 1 uncited computed.
            await measure(ctx, "iqr", table="shipments", column="transit_days",
                          grouping={"columns": ["hub"], "missing": "exclude"})
            for _ in range(2):
                await measure(ctx, "iqr", table="shipments", column="transit_days",
                              grouping={"columns": ["label"], "missing": "exclude"})
            await measure(ctx, "min", table="shipments", column="label")
            await measure(ctx, "max", table="shipments", column="transit_days")
            avg = await measure(ctx, "mean", table="shipments", column="transit_days")
            r = avg["report_refs"][0]
            causal_line = "Hub assignment directly causes faster shipment transit times across recorded rows"
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[r], obligations=[], unsupported_claims=[], material_limitations=[],
                validation_notes=["Checked mean."],
                hypothesis_validation=f"Verified shipment transit duration summary [[{r}]].",
                final_report_markdown=f"{causal_line} [[{r}]].",
            ))
        # Attempt 3 (fresh full recovery after targeted revision also rejected): repeat the hub invalid call ONCE!
        await measure(ctx, "iqr", table="shipments", column="transit_days",
                      grouping={"columns": ["hub"], "missing": "exclude"})
        avg = await measure(ctx, "mean", table="shipments", column="transit_days")
        r = avg["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[r], obligations=[], unsupported_claims=[],
            material_limitations=["Mean transit days only; grouped dispersion was not computed."],
            validation_notes=["Checked mean with scoped wording."],
            hypothesis_validation=f"Overall mean transit time is reported [[{r}]].",
            final_report_markdown=f"- Overall mean transit time across shipments [[{r}]].",
        ))

    def correction(prompt, **_kwargs):
        req = json.loads(prompt)
        target = next(iter(req["targets"]))
        line = req["targets"][target]["line"]
        ref_part = line[line.index("[["):]
        return SimpleNamespace(output=DraftCorrection(
            base_digest=req["base_digest"],
            edits=[CorrectedLine(target=target, text=f"- Overall average transit time across shipments {ref_part}")],
            reason="Scoped prose without overclaiming.",
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        call_no = len(critic_payloads)
        if call_no == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, presentation_approved=None, score=0.3,
                findings=[CriticalFinding(
                    finding_type="correlation_causation_error",
                    affected_insight="Hub assignment directly causes faster shipment transit times across recorded rows",
                    reason="Rephrase causal wording to descriptive non-causal language without claiming hub assignment causes transit times.",
                    severity="block",
                )],
                structural_failures=["Causal wording overstates descriptive shipment transit time evidence."],
                required_rewrites=[RevisionRewrite(
                    insight_id="insight_1", issue_type="correlation_causation_error",
                    fix_instruction="Rephrase the shipment transit time statement using non-causal descriptive wording.",
                )],
                revision_instructions="Rephrase causal shipment transit time wording into descriptive language.",
            ))
        if call_no == 2:
            # Reject targeted prose revision too so we also verify Attempt 3 (with snap(1) + cloned snap(2) in history!).
            return SimpleNamespace(output=CriticReport(
                approved=False, presentation_approved=None, score=0.4,
                findings=[CriticalFinding(
                    finding_type="missing_limitations",
                    affected_insight="Overall average transit time across shipments",
                    reason="Also disclose that grouped dispersion was not computed.",
                    severity="block",
                )],
                structural_failures=["Missing material limitation."],
                required_rewrites=[RevisionRewrite(
                    insight_id="insight_1", issue_type="missing_limitations",
                    fix_instruction="Add a material limitation for unmeasured grouped dispersion.",
                )],
                revision_instructions="Add material limitation.",
                blocking_resolutions=[BlockingFindingResolution(
                    finding_id="BF1", resolved=True, rationale="Removed hub uniformity claim.",
                )],
            ))
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=None, score=0.92, findings=[],
            blocking_resolutions=[BlockingFindingResolution(
                finding_id="BF2", resolved=True, rationale="Added material limitation.",
            )],
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correction
    runtime.critic.side_effect = critic

    result = await run_analysis_pipeline(str(csv_path), planning_mode="autonomous", render_presentation=False)
    assert result["analysis_status"] == "completed", result["reason"]
    assert runtime.analyst.await_count == 2  # Attempt 1 + Attempt 3 (Attempt 2 was targeted prose revision!)
    assert runtime.correction.await_count == 1
    assert len(critic_payloads) == 3

    # Attempt 2 (cloned ledger from Attempt 1): ZERO double-counting!
    att2_audit = critic_payloads[1]["measurement_audit"]
    inv2 = {tuple(item["grouping_columns"]): item for item in att2_audit["invalid_attempts"]}
    assert inv2[("hub",)]["count"] == 1 and inv2[("hub",)]["attempts"] == [1]
    assert inv2[("label",)]["count"] == 2 and inv2[("label",)]["attempts"] == [1]
    fail2, = att2_audit["failed_or_undefined"]
    assert "count" not in fail2 and fail2["attempts"] == [1]
    uncited2, = att2_audit["uncited_computed"]
    assert "count" not in uncited2 and uncited2["attempts"] == [1]

    # Attempt 3 (fresh ledger with snap(1) + cloned snap(2) in evidence_history):
    # - label invalid (2 calls in Attempt 1, cloned in Attempt 2, 0 in Attempt 3) -> STILL count=2, attempts=[1], prior_only=True!
    # - hub invalid (1 call in Attempt 1, cloned in Attempt 2, 1 genuinely new call in Attempt 3) -> count=2, attempts=[1, 3]!
    # - failed min(label) -> STILL count=1 (omitted), attempts=[1], prior_only=True!
    # - uncited max(transit_days) -> STILL count=1 (omitted), attempts=[1], prior_only=True!
    att3_audit = critic_payloads[2]["measurement_audit"]
    inv3 = {tuple(item["grouping_columns"]): item for item in att3_audit["invalid_attempts"]}
    assert inv3[("label",)]["count"] == 2 and inv3[("label",)]["attempts"] == [1] and inv3[("label",)]["prior_only"] is True
    assert inv3[("hub",)]["count"] == 2 and inv3[("hub",)]["attempts"] == [1, 3] and "prior_only" not in inv3[("hub",)]
    fail3, = att3_audit["failed_or_undefined"]
    assert "count" not in fail3 and fail3["attempts"] == [1] and fail3["prior_only"] is True
    uncited3, = att3_audit["uncited_computed"]
    assert "count" not in uncited3 and uncited3["attempts"] == [1] and uncited3["prior_only"] is True


async def test_invalid_measurement_audit_preserves_safe_structure_and_strips_untrusted_input():
    frame = pd.DataFrame({"amount": [10, 20], "hub": ["North", "South"], "region": ["East", "West"]})
    ctx = context(frame, "Sales")

    # 1. Untrusted method, hallucinated column, secret raw operands -> all untrusted tokens stripped!
    bad1 = await agents.measure_table(ctx, "Sales", measurement={
        "method": "INJECT_METHOD_IGNORE_RULES",
        "column": "HALLUCINATED_COL",
        "event": {"column": "amount", "op": "gt", "operands": [{"kind": "text", "value": "SECRET_OPERAND_991"}]},
        "filters": [
            {"column": "region", "op": "eq", "operands": [{"kind": "text", "value": "SECRET_FILTER_777"}]},
            {"column": "UNTRUSTED_FILTER_COL", "op": "eq", "operands": [{"kind": "text", "value": "x"}]},
        ],
        "grouping": {"columns": ["hub", "UNTRUSTED_GROUP_COL", "hub"], "missing": "exclude"},
    })
    assert json.loads(bad1)["status"] == "invalid"

    # 2. Unknown table -> unknown table name, column names, and reason are sanitized; only recognized method is kept.
    bad2 = await agents.measure_table(ctx, "UnknownTable", measurement={
        "method": "sum",
        "column": "SECRET_COL_NAME",
        "grouping": {"columns": ["SECRET_GROUP_NAME"]},
    })
    assert json.loads(bad2)["status"] == "invalid"

    ok = await measure(ctx, "row_count", table="Sales")
    compiled = compile_report(draft_for(ok["report_refs"][0], "Count"), ctx.deps.evidence)
    attempt = Attempt(evidence=ctx.deps.evidence, report=compiled, render_presentation=False, issues=())
    projected = critic_review_payload(attempt, {}, review_digest=attempt.digest())

    audit_json = json.dumps(projected["measurement_audit"])
    catalog_json = json.dumps(ctx.deps.evidence.catalog())
    for forbidden in (
        "INJECT_METHOD_IGNORE_RULES",
        "HALLUCINATED_COL",
        "SECRET_OPERAND_991",
        "SECRET_FILTER_777",
        "UNTRUSTED_FILTER_COL",
        "UNTRUSTED_GROUP_COL",
        "UnknownTable",
        "SECRET_COL_NAME",
        "SECRET_GROUP_NAME",
    ):
        assert forbidden not in audit_json
        assert forbidden not in catalog_json

    by_table = {item["table"]: item for item in projected["measurement_audit"]["invalid_attempts"]}
    sales_entry = by_table["Sales"]
    assert "method" not in sales_entry and "column" not in sales_entry
    assert sales_entry["event_column"] == "amount"
    assert sales_entry["filter_columns"] == ["region"]
    assert sales_entry["grouping_columns"] == ["hub"]  # deduplicated and untrusted column stripped
    unknown_entry = by_table[None]
    assert unknown_entry["method"] == "sum"
    assert "unavailable in reconciled measurement frames" in unknown_entry["reason"]
    assert "column" not in unknown_entry and "grouping_columns" not in unknown_entry


async def test_unknown_table_name_is_sanitized_in_invalid_audit_entry_and_reason():
    """Untrusted/unknown table names must never leak into invalid_attempts.table or .reason,
    both through measure_table() and via defense-in-depth sanitization in critic_review_payload()."""
    frame = pd.DataFrame({"amount": [10, 20]})
    ctx = context(frame, "Sales")
    untrusted_tool_table = "INJECT_TABLE_PROMPT_999"
    untrusted_direct_table = "DIRECT_UNTRUSTED_TABLE_888"

    resp = json.loads(await agents.measure_table(ctx, untrusted_tool_table, measurement={
        "method": "mean",
        "grouping": {"columns": ["SECRET_GROUP"]},
    }))
    assert resp["status"] == "invalid"
    assert untrusted_tool_table not in resp["reason"]
    assert "unavailable in reconciled measurement frames" in resp["reason"]

    # Also test defense-in-depth in critic_review_payload when an Evidence record directly carries an unknown table.
    ctx.deps.evidence.add(Evidence(
        "measurement",
        "invalid",
        untrusted_direct_table,
        invalid_key="invalid/direct",
        reason=f"Table {untrusted_direct_table!r} is unavailable in reconciled measurement frames.",
        origin="tool",
    ))

    ok = await measure(ctx, "row_count", table="Sales")
    compiled = compile_report(draft_for(ok["report_refs"][0], "Count"), ctx.deps.evidence)
    attempt = Attempt(evidence=ctx.deps.evidence, report=compiled, render_presentation=False, issues=())
    projected = critic_review_payload(attempt, {}, review_digest=attempt.digest())

    inv = projected["measurement_audit"]["invalid_attempts"]
    inv_json = json.dumps(inv)
    assert untrusted_tool_table not in inv_json
    assert untrusted_direct_table not in inv_json
    assert all(item["table"] is None for item in inv)
    assert all("unavailable in reconciled measurement frames" in item["reason"] for item in inv)
    assert any(item.get("method") == "mean" for item in inv)
