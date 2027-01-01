"""WP07 — Analyst Reliability & Recovery tests.

Covers all three components:
1. Analyst contract clarification (prompts & schema field descriptions, mixed unsupported_claims vs ratio_limitation).
2. Deterministic multi-error pre-compilation diagnostics (diagnose_draft, valid multi-scalar charts,
   invalid grouped charts, grounded identifiers, context deferral, category-fair bounding, privacy, fail-closed).
3. Compact Analyst retry context (omitting raw internal ID maps only when report_ref coverage is complete,
   compacting cumulative revisions with actionable lost findings/obligations/charts, preserving canonical audit).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import agents
import missions
from execution_backend import LocalExecBackend
from generated_modules.data_profiler import get_full_profile
from lib.measurements import MeasurementSpec, calculate
from lib.population import Population, frame_digest
from lib.report_compiler import (
    CompilationError, compile_report, diagnose_draft, evidence_ref, report_refs,
)
from lib.revision import revision_diff
from lib.validation import (
    Attempt, Evidence, EvidenceLedger, HistoricalAttemptEvidence, TextIssue,
    analyst_retry_context, check_claims, obligations_for, retry_review_context,
)
from schema import AnalystDraft, CriticReport, DraftChart, DraftObligation
from test_mission_reliability import run_route, runtime, sources  # noqa: F401


def _build_ledger(df: pd.DataFrame, *, table: str = "Sales", attempt_id: str = "att-1"):
    fp = frame_digest(df)
    ledger = EvidenceLedger(
        attempt_id=attempt_id,
        populations={table: Population.loaded("csv", len(df))},
        source_fingerprints={table: fp},
    )
    ledger.add_profiles({table: get_full_profile(df)}, {table: df})
    return ledger, fp


def _add_meas(ledger: EvidenceLedger, df: pd.DataFrame, fp: str, spec: MeasurementSpec, *, required: bool = True, origin: str = "tool"):
    res = calculate(spec, df)
    status = "computed" if res.defined else "undefined"
    key = ledger.add(Evidence(
        source="measurement", status=status, table=spec.table, spec=spec, result=res,
        fingerprint=fp, required=required, origin=origin,
    ))
    refs = report_refs(key, ledger.records[key])
    return key, (refs[0] if refs else None)


# ===========================================================================
# Component 1 — Analyst Contract Clarification (Prompts & Schema)
# ===========================================================================

def test_schema_and_prompts_clarify_unsupported_claims_charts_and_retry_retention():
    draft_schema = AnalystDraft.model_json_schema()
    assert "selected_evidence" in draft_schema["properties"]
    assert "selected_evidence" in draft_schema["required"]
    uc_desc = draft_schema["properties"]["unsupported_claims"]["description"].lower()
    ml_desc = draft_schema["properties"]["material_limitations"]["description"].lower()
    assert "blocks publication" in uc_desc and "ratio_of_sums" in uc_desc
    assert "material_limitations" not in ml_desc or "caveat" in ml_desc
    assert "undefined ratio" in ml_desc

    chart_schema = DraftChart.model_json_schema()
    er_desc = chart_schema["properties"]["evidence_refs"]["description"].lower()
    assert "exactly one grouped" in er_desc and "scalar bar chart" in er_desc
    assert chart_schema["properties"]["group_series"]["default"] == "measure"

    root = Path(__file__).resolve().parents[1]
    synth = (root / "prompts/analyst_synthesis.txt").read_text(encoding="utf-8")
    retry = (root / "prompts/analyst_retry.txt").read_text(encoding="utf-8")
    assert "do NOT place a permitted undefined ratio limitation alone in" in synth
    assert "EXACTLY ONE grouped report_ref" in synth
    assert "Scalar bar chart" in synth
    assert "Preserve useful compatible charts" in retry
    assert "Never remove analytical evidence to fit a chart" in retry
    assert "material_limitations instead of" in retry


def test_permitted_undefined_ratio_vs_mixed_unresolved_claim_gate():
    df = pd.DataFrame({
        "status": ["Fulfilled", "Fulfilled", "Cancelled"],
        "sales": [100, 200, 0],
        "profit": [30, 50, 0],
    })
    frames = {"Sales": df}
    ledger, fp = _build_ledger(df)
    _, ref_sales = _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sales", method="sum", column="sales",
        grouping={"columns": ["status"], "missing": "exclude", "view": "rank", "limit": 7},
    ))
    _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sales", method="ratio_of_sums", numerator_column="profit", denominator_column="sales",
        missing_policy="complete_pairs", ratio_scale="percent",
        grouping={"columns": ["status"], "missing": "exclude", "view": "rank", "limit": 7},
    ))
    assert len(ledger.ratio_limitations()) == 1
    required = {r.metric() for r in ledger.records.values() if r.source == "measurement" and r.required}
    obs = obligations_for(["Compare sales and margin by status."], "Status differs.")

    # (a) Disclosing permitted undefined ratio in material_limitations (empty unsupported_claims) passes.
    clean_draft = AnalystDraft(
        selected_evidence=[ref_sales],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref_sales],
                            summary=f"Sales by status measured [[{ref_sales}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref_sales],
                            summary=f"Status sales verified [[{ref_sales}]]."),
        ],
        unsupported_claims=[],
        material_limitations=["Margin ratio for Cancelled orders is undefined due to zero denominator."],
        validation_notes=["Verified status sums; ratio limitation disclosed."],
        hypothesis_validation=f"Status sales vary [[{ref_sales}]].",
        final_report_markdown=f"Observed sales by status [[{ref_sales}]].",
        charts=[DraftChart(chart_type="bar", group_series="measure", evidence_refs=[ref_sales])],
    )
    rep_clean = compile_report(clean_draft, ledger, obs)
    assert check_claims(rep_clean, ledger, frames, required, obligations=obs) == []
    assert rep_clean.numeric_limitations == ledger.ratio_limitations()

    # (b) Mixed entry in unsupported_claims STILL blocks publication fail-closed (never auto-deleted).
    mixed_draft = clean_draft.model_copy(update={
        "unsupported_claims": [
            "Cancelled margin ratio is undefined due to zero denominator, and discount impact was not measured."
        ]
    })
    rep_mixed = compile_report(mixed_draft, ledger, obs)
    issues = check_claims(rep_mixed, ledger, frames, required, obligations=obs)
    assert issues == ["Unresolved analytical obligations remain in unsupported_claims (1 item(s))."]


# ===========================================================================
# Component 2 — Deterministic Multi-Error Pre-Compilation Diagnostics
# ===========================================================================

def test_diagnose_draft_collects_multi_defect_categories_and_stays_fail_closed():
    df = pd.DataFrame({
        "channel": ["Direct", "Direct", "Reseller", "Reseller"],
        "sales": [100, 200, 150, 250],
        "profit": [30, 50, 40, 60],
    })
    frames = {"Sales": df}
    ledger, fp = _build_ledger(df, attempt_id="att-2")
    _, ref_g_sales = _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sales", method="sum", column="sales",
        grouping={"columns": ["channel"], "missing": "exclude", "view": "rank", "limit": 7},
    ))
    _, ref_g_profit = _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sales", method="sum", column="profit",
        grouping={"columns": ["channel"], "missing": "exclude", "view": "rank", "limit": 7},
    ))
    _, ref_opt = _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sales", method="sum", column="sales",
    ), required=False)

    # Prior attempt snapshot for historical ref detection
    hist_ledger, _ = _build_ledger(df, attempt_id="att-1")
    _, hist_ref = _add_meas(hist_ledger, df, fp, MeasurementSpec(table="Sales", method="sum", column="sales"))
    hist_snap = HistoricalAttemptEvidence(
        attempt_number=1, attempt_id="att-1", records=dict(hist_ledger.records),
        invalid_requests={}, source_fingerprints=dict(hist_ledger.source_fingerprints),
    )

    obs = obligations_for(["Compare channel sales and profit."], "Channel performance varies.")
    bad_draft = AnalystDraft(
        selected_evidence=[ref_g_sales, ref_g_sales, ref_opt],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref_opt],
                            summary=f"Sales [[{ref_g_sales}]] and stale [[{hist_ref}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref_g_profit, "ev:??"],
                            summary=f"Profit [[{ref_g_profit}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation=f"Observed [[{ref_g_sales}]] with ungrounded literal 42.",
        final_report_markdown=f"Sales [[{ref_g_sales}]] and profit [[{ref_g_profit}]].",
        charts=[DraftChart(chart_type="bar", group_series="measure", evidence_refs=[ref_g_sales, ref_g_profit])],
    )

    # Fail-closed compilation still raises original CompilationError
    with pytest.raises(CompilationError) as exc_info:
        compile_report(bad_draft, ledger, obs)
    primary = str(exc_info.value)
    assert primary == "Selected evidence references must be distinct."

    attempt = Attempt(
        evidence=ledger, evidence_history=(hist_snap,),
        primary_questions=("Compare channel sales and profit.",),
        business_hypothesis="Channel performance varies.",
    )
    required = {r.metric() for r in ledger.records.values() if r.source == "measurement" and r.required}
    missions._validate_candidate(attempt, bad_draft, frames, required, missing_profile=False)

    # Original primary compilation error preserved, zero verified claims, zero TextIssue enum values.
    assert attempt.report is not None and attempt.report.claims == []
    assert primary in attempt.issues
    assert not any(isinstance(i, TextIssue) for i in attempt.issues)
    joined = "\n".join(attempt.issues)
    assert "historical evidence reference from a prior attempt" in joined
    assert "A grouped series must come from one common measurement." in joined
    assert "missing from selected_evidence" in joined
    assert "Optional measurement evidence cannot back mandatory" in joined
    assert "cites evidence absent from its evidence_refs" in joined
    assert "Unreferenced literal digits detected in hypothesis_validation" in joined
    # Raw ref strings and literal values never leak.
    assert hist_ref not in joined and "ev:??" not in joined and "42" not in joined


def test_diagnose_draft_preserves_valid_multi_scalar_bar_chart_with_default_group_series():
    """Independent review correction: DraftChart.group_series defaults to 'measure' and MUST NOT
    false-flag a valid multi-scalar bar chart."""
    df = pd.DataFrame({
        "channel": ["Direct", "Direct", "Reseller", "Reseller"],
        "sales": [100, 200, 150, 250],
    })
    frames = {"Sales": df}
    ledger, fp = _build_ledger(df)
    _, ref_direct = _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sales", method="sum", column="sales",
        filters=[{"column": "channel", "op": "eq", "operands": [{"kind": "text", "value": "Direct"}]}],
    ))
    _, ref_reseller = _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sales", method="sum", column="sales",
        filters=[{"column": "channel", "op": "eq", "operands": [{"kind": "text", "value": "Reseller"}]}],
    ))
    obs = obligations_for(["Compare Direct vs Reseller sales."], "Sales differ.")

    # Valid 2-scalar bar chart (group_series defaults to "measure") + unrelated missing selection defect.
    draft = AnalystDraft(
        selected_evidence=[ref_direct],  # ref_reseller missing from selected_evidence
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref_direct],
                            summary=f"Direct [[{ref_direct}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref_direct, ref_reseller],
                            summary=f"Direct [[{ref_direct}]] vs Reseller [[{ref_reseller}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation=f"Direct [[{ref_direct}]].",
        final_report_markdown=f"Direct [[{ref_direct}]] and Reseller [[{ref_reseller}]].",
        charts=[DraftChart(chart_type="bar", evidence_refs=[ref_direct, ref_reseller])],
    )
    assert draft.charts[0].group_series == "measure"
    diags = diagnose_draft(draft, ledger, obs, frames=frames)
    assert not any("Chart 1" in d for d in diags), diags
    assert any("missing from selected_evidence" in d for d in diags)


def test_diagnose_draft_flags_invalid_grouped_and_incompatible_scalar_charts():
    df = pd.DataFrame({
        "channel": ["Direct", "Reseller"],
        "sales": [100, 200],
        "profit": [30, 50],
    })
    ledger, fp = _build_ledger(df)
    _, ref_g_sales = _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sales", method="sum", column="sales",
        grouping={"columns": ["channel"], "missing": "exclude", "view": "rank", "limit": 7},
    ))
    _, ref_g_ratio = _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sales", method="ratio_of_sums", numerator_column="profit", denominator_column="sales",
        missing_policy="complete_pairs", ratio_scale="percent",
        grouping={"columns": ["channel"], "missing": "exclude", "view": "rank", "limit": 7},
    ))
    _, ref_s_sales = _add_meas(ledger, df, fp, MeasurementSpec(table="Sales", method="sum", column="sales"))
    _, ref_s_profit = _add_meas(ledger, df, fp, MeasurementSpec(table="Sales", method="mean", column="profit"))

    draft = AnalystDraft(
        selected_evidence=[ref_g_sales],
        obligations=[],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation=f"Sales [[{ref_g_sales}]].",
        final_report_markdown=f"Sales [[{ref_g_sales}]].",
        charts=[
            DraftChart(chart_type="bar", evidence_refs=[ref_g_sales, ref_g_ratio]),  # 2 grouped claims
            DraftChart(chart_type="pie", evidence_refs=[ref_g_ratio]),  # ratio on pie
            DraftChart(chart_type="bar", evidence_refs=[ref_s_sales, ref_s_profit]),  # incompatible scalars
            DraftChart(chart_type="bar", evidence_refs=[ref_g_sales, "ev:UNKNOWNREF000000"]),  # partial grouped
        ],
    )
    diags = diagnose_draft(draft, ledger, (), frames={"Sales": df}, max_issues=20)
    joined = "\n".join(diags)
    assert "Chart 1 (bar) is invalid: A grouped series must come from one common measurement." in joined
    assert "Chart 2 (pie) is invalid: Ratios are not additive parts of a whole." in joined
    assert "Chart 3 (bar) is invalid: This chart needs compatible measurements of one quantity." in joined
    assert "Chart 4 (bar) is invalid: A grouped series must come from one common measurement." in joined


def test_diagnose_draft_respects_grounded_identifiers_and_defers_without_context():
    df = pd.DataFrame({
        "sku": ["SKU-1042", "SKU-2048"],
        "q1_sales": [100, 200],
    })
    frames = {"Sheet1": df}
    ledger, fp = _build_ledger(df, table="Sheet1")
    _, ref_sku = _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sheet1", method="sum", column="q1_sales",
        grouping={"columns": ["sku"], "missing": "exclude", "view": "rank", "limit": 7},
    ))
    obs = obligations_for(["Review q1_sales by sku."], "SKU mix matters.")

    # Grounded role-bound identifiers with digits must NOT trigger literal-digit diagnostics.
    draft_grounded = AnalystDraft(
        selected_evidence=[],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref_sku],
                            summary=f"In obligation `Q1`, table `Sheet1` column `q1_sales` for category `SKU-1042` [[{ref_sku}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation=f"Table `Sheet1` column `q1_sales` [[{ref_sku}]].",
        final_report_markdown=f"In obligation `Q1`, category `SKU-1042` leads [[{ref_sku}]].",
        charts=[],
    )
    diags = diagnose_draft(draft_grounded, ledger, obs, frames=frames)
    assert not any("literal digits" in d.lower() for d in diags), diags

    # When frames is None, literal-digit checks are deferred (no false positives).
    draft_with_digit = draft_grounded.model_copy(update={"hypothesis_validation": f"Raw 999 [[{ref_sku}]]."})
    diags_no_frames = diagnose_draft(draft_with_digit, ledger, obs, frames=None)
    assert not any("literal digits" in d.lower() for d in diags_no_frames)
    diags_with_frames = diagnose_draft(draft_with_digit, ledger, obs, frames=frames)
    assert any("Unreferenced literal digits detected in hypothesis_validation" in d for d in diags_with_frames)


def test_diagnose_draft_category_fair_bounding_truncation_and_privacy():
    df = pd.DataFrame({"channel": ["SECRET_CANARY_999", "Other"], "sales": [100, 200]})
    frames = {"Sales": df}
    ledger, fp = _build_ledger(df)
    _, ref_g = _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sales", method="sum", column="sales",
        grouping={"columns": ["channel"], "missing": "exclude", "view": "rank", "limit": 7},
    ))
    _, ref_g2 = _add_meas(ledger, df, fp, MeasurementSpec(
        table="Sales", method="mean", column="sales",
        grouping={"columns": ["channel"], "missing": "exclude", "view": "rank", "limit": 7},
    ))
    obs = obligations_for(["Question one."], "Hyp one.")

    # Many repeated chart errors + selection dup + unknown obligation + literal digit + sensitive text.
    draft = AnalystDraft(
        selected_evidence=[ref_g, ref_g],
        obligations=[
            DraftObligation(obligation_id="SECRET_OB_ID_XYZ", status="answered", evidence_refs=[ref_g2],
                            summary="PRIVATE_MODEL_TEXT_SENTINEL 777"),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation="PRIVATE_CANARY_VALUE 12345",
        final_report_markdown=f"Sales [[{ref_g}]] and [[ev:FABRICATEDTOKEN1]].",
        charts=[DraftChart(chart_type="bar", evidence_refs=[ref_g, ref_g2]) for _ in range(7)],
    )
    diags = diagnose_draft(
        draft, ledger, obs, frames=frames,
        primary_error="Selected evidence references must be distinct.",
        max_issues=6,
    )
    assert len(diags) == 6
    assert diags[0] == "Selected evidence references must be distinct."
    assert diags[-1].startswith("Additional compilation diagnostics omitted (")
    joined = "\n".join(diags)
    # Round-robin fairness: obligations, charts, and text defects are NOT crowded out by 7 chart errors.
    assert any("obligation" in d.lower() for d in diags)
    assert any("Chart 1" in d for d in diags)
    assert any("literal digits" in d.lower() for d in diags)
    # Strict privacy: zero raw values, secret text, unknown obligation IDs, or raw refs leaked.
    for secret in ("SECRET_CANARY_999", "SECRET_OB_ID_XYZ", "PRIVATE_MODEL_TEXT_SENTINEL",
                   "PRIVATE_CANARY_VALUE", "FABRICATEDTOKEN1", "12345", "777"):
        assert secret not in joined, f"Leaked {secret!r} in {diags}"


# ===========================================================================
# Component 3 — Compact Analyst Retry Context & Canonical Audit Preservation
# ===========================================================================

def test_analyst_retry_context_omits_internal_id_maps_compacts_revisions_and_preserves_canonical():
    df = pd.DataFrame({"channel": ["Direct", "Reseller"], "sales": [100, 200], "cost": [60, 120]})
    frames = {"Sales": df}
    att1 = Attempt(primary_questions=("Compare sales and cost.",), business_hypothesis="Sales exceed cost.")
    att2 = Attempt(primary_questions=("Compare sales and cost.",), business_hypothesis="Sales exceed cost.")
    for att in (att1, att2):
        att.evidence.source_fingerprints["Sales"] = frame_digest(df)
        att.evidence.populations["Sales"] = Population.loaded("csv", len(df))
        att.evidence.add_profiles({"Sales": get_full_profile(df)}, frames)
    spec_s = MeasurementSpec(table="Sales", method="sum", column="sales")
    spec_c = MeasurementSpec(table="Sales", method="sum", column="cost")
    k1_s, ref1_s = _add_meas(att1.evidence, df, frame_digest(df), spec_s, origin="tool")
    k1_c, ref1_c = _add_meas(att1.evidence, df, frame_digest(df), spec_c, origin="tool")
    k2_s, ref2_s = _add_meas(att2.evidence, df, frame_digest(df), spec_s, origin="replay")
    k2_c, ref2_c = _add_meas(att2.evidence, df, frame_digest(df), spec_c, origin="replay")

    d1 = AnalystDraft(
        selected_evidence=[ref1_s, ref1_c],
        obligations=[DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref1_s],
                                     summary=f"UNIQUE_PROSE_BEFORE_SENTINEL [[{ref1_s}]].")],
        unsupported_claims=[], material_limitations=[], validation_notes=[],
        hypothesis_validation=f"Hyp [[{ref1_s}]].",
        final_report_markdown=f"Finding A [[{ref1_s}]].\nFinding B [[{ref1_c}]].",
        charts=[DraftChart(chart_type="bar", evidence_refs=[ref1_s])],
    )
    d2 = AnalystDraft(
        selected_evidence=[ref2_s],
        obligations=[DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref2_s],
                                     summary=f"UNIQUE_PROSE_AFTER_SENTINEL [[{ref2_s}]].")],
        unsupported_claims=[], material_limitations=[], validation_notes=[],
        hypothesis_validation=f"Hyp revised [[{ref2_s}]].",
        final_report_markdown=f"Finding A [[{ref2_s}]].",
        charts=[],
    )
    diff_rec = {"stage": "retry", "attempt": 2, **revision_diff(d1, d2, att1.evidence, att2.evidence)}
    att1.revisions.append(diff_rec)

    # Canonical retry_review_context retains full internal ID maps and raw revisions.
    canonical = retry_review_context(att1, att2)
    assert k1_s in canonical["historical_measurement_evidence_to_current_id"]
    assert canonical["revisions"] == [diff_rec]

    # Analyst-facing analyst_retry_context omits internal ID maps (complete ref coverage verified)
    # and compacts revisions into actionable structural summaries without raw prose.
    analyst_ctx = analyst_retry_context(att1, att2)
    assert "historical_profiler_evidence_to_current_id" not in analyst_ctx
    assert "historical_measurement_evidence_to_current_id" not in analyst_ctx
    assert analyst_ctx["historical_measurement_report_ref_to_current_ref"] == {ref1_s: ref2_s, ref1_c: ref2_c}
    assert len(analyst_ctx["historical_profiler_report_ref_to_current_ref"]) == len(canonical["historical_profiler_report_ref_to_current_ref"])
    assert len(analyst_ctx["revisions"]) == 1
    rev_sum = analyst_ctx["revisions"][0]
    assert rev_sum["stage"] == "retry" and rev_sum["attempt"] == 2
    assert rev_sum["changes"]["findings"]["removed"] == 1 and rev_sum["changes"]["findings"]["added"] == 0
    assert rev_sum["changes"]["charts"]["removed"] == 1 and rev_sum["changes"]["charts"]["added"] == 0
    assert rev_sum["changes"]["charts"]["lost_charts"][0]["current_evidence_refs"] == [ref2_s]
    assert rev_sum["changes"]["evidence"]["lost_items"][0]["current_report_ref"] == ref2_c
    assert rev_sum["changes"]["obligations"]["affected_ids"] == ["Q1"]
    serialized = json.dumps(analyst_ctx)
    assert "UNIQUE_PROSE_BEFORE_SENTINEL" not in serialized
    assert "UNIQUE_PROSE_AFTER_SENTINEL" not in serialized
    assert k1_s not in serialized and k2_s not in serialized
    # Canonical Attempt.revisions and review_payload remain completely untouched.
    assert att1.revisions == [diff_rec]
    assert att1.review_payload()["revisions"] == [diff_rec]


def test_diagnose_draft_ambiguous_bare_legacy_ref_and_char_budget_truncation():
    df = pd.DataFrame({"region": ["North", None], "sales": [100, 200]})
    frames = {"Sales": df}
    ledger, fp = _build_ledger(df)
    # Add legacy whole-frame missing_column measurement (produces :count and :percent refs).
    legacy_spec = MeasurementSpec(table="Sales", method="missing_count", column="region")
    legacy_res = calculate(legacy_spec, df)
    legacy_key = ledger.add(Evidence(
        source="measurement", status="computed", table="Sales", missing_column="region",
        numerator=1, denominator=2, spec=legacy_spec, result=legacy_res, fingerprint=fp, required=True,
    ))
    bare_legacy = evidence_ref(legacy_key)
    _, typed_ref = _add_meas(ledger, df, fp, MeasurementSpec(table="Sales", method="sum", column="sales"))

    draft = AnalystDraft(
        selected_evidence=[bare_legacy, f"{typed_ref}:count"],
        obligations=[],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation=f"Bare [[{bare_legacy}]] and suffixed [[{typed_ref}:count]].",
        final_report_markdown=f"Summary [[{typed_ref}]].",
        charts=[],
    )
    diags = diagnose_draft(draft, ledger, (), frames=frames, max_issues=12, max_total_chars=2400)
    joined = "\n".join(diags)
    assert "Whole-frame count evidence requires an explicit :count or :percent report_ref suffix." in joined
    assert "Typed measurement report_refs must be cited exactly without adding :count or :percent." in joined
    assert bare_legacy not in joined and typed_ref not in joined

    # Tight character budget must still expose explicit truncation notice and stay bounded.
    tight = diagnose_draft(
        draft, ledger, (), frames=frames,
        primary_error="Selection lacks matching current aggregate evidence.",
        max_issues=12, max_total_chars=260,
    )
    assert tight[0] == "Selection lacks matching current aggregate evidence."
    assert tight[-1].startswith("Additional compilation diagnostics omitted (")


def test_diagnose_draft_defers_role_bound_category_digits_when_unresolved_citations_present():
    df = pd.DataFrame({"sku": ["SKU-100", "SKU-200"], "sales": [10, 20]})
    frames = {"Sales": df}
    ledger, fp = _build_ledger(df)
    _, ref_sum = _add_meas(ledger, df, fp, MeasurementSpec(table="Sales", method="sum", column="sales"))
    obs = obligations_for(["Summarize sales."], "Sales are positive.")

    # Draft has an unresolved citation AND a line mentioning category `SKU-9999` (ungrounded in current ledger).
    draft_deferred = AnalystDraft(
        selected_evidence=[ref_sum],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref_sum],
                            summary=f"Total [[{ref_sum}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref_sum],
                            summary=f"Total [[{ref_sum}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation=f"Category `SKU-9999` referenced with [[ev:UNRESOLVED000001]].",
        final_report_markdown=f"Total [[{ref_sum}]].",
        charts=[],
    )
    diags = diagnose_draft(draft_deferred, ledger, obs, frames=frames)
    assert not any("literal digits" in d.lower() for d in diags), diags

    # Plain ungrounded digits (not in role-bound category backticks) are still flagged even with unresolved refs.
    draft_raw_digit = draft_deferred.model_copy(
        update={"final_report_markdown": f"Total [[{ref_sum}]] with raw 888."}
    )
    diags_raw = diagnose_draft(draft_raw_digit, ledger, obs, frames=frames)
    assert any("Unreferenced literal digits detected in final_report_markdown" in d for d in diags_raw)


def test_analyst_retry_context_fallbacks_and_revision_compaction_stages():
    df = pd.DataFrame({"sales": [100, 200]})
    frames = {"Sales": df}
    att1 = Attempt(primary_questions=("Summarize sales.",), business_hypothesis="Sales are positive.")
    att2 = Attempt(primary_questions=("Summarize sales.",), business_hypothesis="Sales are positive.")
    for att in (att1, att2):
        att.evidence.source_fingerprints["Sales"] = frame_digest(df)
        att.evidence.populations["Sales"] = Population.loaded("csv", len(df))
        att.evidence.add_profiles({"Sales": get_full_profile(df)}, frames)
    spec = MeasurementSpec(table="Sales", method="sum", column="sales")
    k1, ref1 = _add_meas(att1.evidence, df, frame_digest(df), spec, origin="tool")
    k2, ref2 = _add_meas(att2.evidence, df, frame_digest(df), spec, origin="replay")

    # Add 5 heterogeneous revision records and verify compaction + max_revisions truncation.
    att1.revisions = [
        {"stage": "selection_reconciliation", "added": [{"ref": ref1, "cited_in": "final_report_markdown"}], "pruned": []},
        {"stage": "narrative_coverage", "appended_claim_refs": [1, 2]},
        {"stage": "correction", "status": "applied", "issues": ["narrative_coverage"],
         "removed_findings": ["OLD_FINDING_SECRET"], "added_findings": ["NEW_FINDING_SECRET"],
         "removed_obligations": [json.dumps(["Q1", "answered", [1], "OLD_OB_PROSE"])],
         "added_obligations": [json.dumps(["Q1", "answered", [1], "NEW_OB_PROSE"])]},
        {"stage": "retry", "attempt": 2, "removed_charts": ["bar:1"], "added_charts": [],
         "removed_hypothesis": ["OLD_HYP"], "added_hypothesis": ["NEW_HYP"]},
    ]
    ctx = analyst_retry_context(att1, att2, max_revisions=3)
    assert ctx["omitted_earlier_revisions"] == 1
    assert len(ctx["revisions"]) == 3
    assert [r["stage"] for r in ctx["revisions"]] == ["narrative_coverage", "correction", "retry"]
    assert ctx["revisions"][0]["appended_claim_refs"] == [1, 2]
    assert ctx["revisions"][1]["changes"]["findings"] == {"removed": 1, "added": 1}
    assert ctx["revisions"][1]["changes"]["obligations"]["affected_ids"] == ["Q1"]
    assert ctx["revisions"][2]["changes"]["charts"]["removed"] == 1
    assert ctx["revisions"][2]["changes"]["charts"]["added"] == 0
    assert ctx["revisions"][2]["changes"]["hypothesis_changed"] is True
    blob = json.dumps(ctx)
    for secret in ("OLD_FINDING_SECRET", "NEW_FINDING_SECRET", "OLD_OB_PROSE", "NEW_OB_PROSE", "OLD_HYP", "NEW_HYP"):
        assert secret not in blob

    # Fail-safe fallback: if previous lacks an EvidenceLedger (cannot verify complete ref coverage), keep ID map.
    fake_prev = SimpleNamespace(
        review_payload=att1.review_payload,
        evidence=None,
        report=None,
        draft_obligations=(),
    )
    fallback_ctx = analyst_retry_context(fake_prev, att2)
    assert "historical_measurement_evidence_to_current_id" in fallback_ctx
    assert fallback_ctx["historical_measurement_evidence_to_current_id"][k1] == k2


async def test_end_to_end_multi_attempt_mission_diagnostics_retry_retention_and_critic_preservation(
    monkeypatch, tmp_path, runtime,
):
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from schema import AnalysisStrategy, SpecialistType

    df = pd.DataFrame({
        "region": ["North", "North", "South", "South"],
        "revenue": [100, 200, 150, 250],
    })
    csv_path = tmp_path / "Sales.csv"
    df.to_csv(csv_path, index=False)

    runtime.single.return_value = SimpleNamespace(output=AnalysisStrategy(
        run_outlier_detection=False,
        target_columns_for_outliers=[],
        run_correlation_matrix=False,
        business_hypothesis="Regional revenue varies.",
        primary_questions=["Compare regional revenue sums and means."],
        reasoning="Compare grouped revenue.",
        id_like_columns=[],
        excluded_from_profiling=[],
        correlation_columns=[],
        specialist_type=SpecialistType.RETAIL,
    ))

    seen_analyst_prompts: list[str] = []
    seen_critic_prompts: list[str] = []
    attempt1_refs: list[str] = []
    attempt_counter = {"n": 0}

    real_agent_run = Agent.run

    async def spying_analyst_run(prompt, *, deps):
        seen_analyst_prompts.append(prompt)
        attempt_counter["n"] += 1
        return await real_agent_run(agents.analyst_agent, prompt, deps=deps)

    monkeypatch.setattr(missions.analyst_agent, "run", spying_analyst_run)

    async def critic_run(prompt):
        seen_critic_prompts.append(prompt)
        return SimpleNamespace(output=CriticReport(approved=True, presentation_approved=True, score=0.91, findings=[]))

    runtime.critic.side_effect = critic_run

    def analyst_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        out_tool = info.output_tools[0].name
        tool_returns = [
            json.loads(p.content) for m in messages for p in m.parts
            if getattr(p, "part_kind", "") == "tool-return" and isinstance(p.content, str)
        ]
        # On attempt 1, run two grouped measurements, then emit a multi-defect draft.
        if attempt_counter["n"] == 1:
            if not tool_returns:
                return ModelResponse(parts=[
                    ToolCallPart("measure_table", {
                        "table": "Sales",
                        "measurement": {
                            "method": "sum", "column": "revenue",
                            "grouping": {"columns": ["region"], "missing": "exclude", "view": "rank", "limit": 7},
                        },
                    }, tool_call_id="m1"),
                    ToolCallPart("measure_table", {
                        "table": "Sales",
                        "measurement": {
                            "method": "mean", "column": "revenue",
                            "grouping": {"columns": ["region"], "missing": "exclude", "view": "rank", "limit": 7},
                        },
                    }, tool_call_id="m2"),
                ])
            refs = [r["report_refs"][0] for r in tool_returns if isinstance(r, dict) and r.get("report_refs")]
            r1, r2 = refs[0], refs[1]
            attempt1_refs[:] = [r1, r2]
            # Multi-defect draft: duplicate selected_evidence, r2 missing from selected_evidence,
            # AND invalid multi-ref grouped bar chart.
            bad_draft = {
                "selected_evidence": [r1, r1],
                "obligations": [
                    {"obligation_id": "H_business", "status": "answered", "evidence_refs": [r1],
                     "summary": f"Revenue by region [[{r1}]]."},
                    {"obligation_id": "Q1", "status": "answered", "evidence_refs": [r1, r2],
                     "summary": f"Sum [[{r1}]] and mean [[{r2}]]."},
                ],
                "unsupported_claims": [],
                "material_limitations": [],
                "validation_notes": ["Measured grouped revenue."],
                "hypothesis_validation": f"Regional revenue varies [[{r1}]].",
                "final_report_markdown": f"Regional sum [[{r1}]] and mean [[{r2}]].",
                "charts": [{"chart_type": "bar", "group_series": "measure", "evidence_refs": [r1, r2]}],
            }
            return ModelResponse(parts=[ToolCallPart(out_tool, bad_draft, tool_call_id="fin1")])

        # Attempt 2: resolve replayed refs purely via historical_measurement_report_ref_to_current_ref!
        retry_p = seen_analyst_prompts[-1]
        prev_marker = "Previous attempt review:\n"
        prev_block = retry_p.split(prev_marker, 1)[1] if prev_marker in retry_p else retry_p.split("Previous attempt:\n", 1)[1]
        dec = json.JSONDecoder()
        prev_ctx, _ = dec.raw_decode(prev_block.lstrip())
        ref_map = prev_ctx["historical_measurement_report_ref_to_current_ref"]
        r1 = ref_map[attempt1_refs[0]]
        r2 = ref_map[attempt1_refs[1]]
        good_draft = {
            "selected_evidence": [r1, r2],
            "obligations": [
                {"obligation_id": "H_business", "status": "answered", "evidence_refs": [r1],
                 "summary": f"Revenue by region [[{r1}]]."},
                {"obligation_id": "Q1", "status": "answered", "evidence_refs": [r1, r2],
                 "summary": f"Sum [[{r1}]] and mean [[{r2}]]."},
            ],
            "unsupported_claims": [],
            "material_limitations": [],
            "validation_notes": ["Recovered cleanly preserving both grouped findings and split charts."],
            "hypothesis_validation": f"Regional revenue varies [[{r1}]].",
            "final_report_markdown": f"Regional sum [[{r1}]] and mean [[{r2}]].",
            "charts": [
                {"chart_type": "bar", "group_series": "measure", "evidence_refs": [r1]},
                {"chart_type": "bar", "group_series": "measure", "evidence_refs": [r2]},
            ],
        }
        return ModelResponse(parts=[ToolCallPart(out_tool, good_draft, tool_call_id="fin2")])

    with agents.analyst_agent.override(model=FunctionModel(analyst_fn)):
        result = await missions.execute_analysis_mission(str(csv_path))

    assert result["analysis_status"] == "completed", result.get("reason")
    assert result["critic_decision"] == "approved"
    assert result["presentation_status"] == "generated"
    assert Path(result["pptx_path"]).exists()
    runtime.correction.assert_not_called()  # Attempt 1 failed compilation -> never invoked Correction
    assert len(seen_analyst_prompts) == 2
    assert len(seen_critic_prompts) == 1

    # Attempt 2 Analyst retry prompt received multi-category diagnostics, compact retry context,
    # AND verified prior_chart_proposals from Attempt 1's failed compilation!
    retry_prompt = seen_analyst_prompts[1]
    assert "Selected evidence references must be distinct." in retry_prompt
    assert "A grouped series must come from one common measurement." in retry_prompt
    assert "missing from selected_evidence" in retry_prompt
    assert "historical_profiler_evidence_to_current_id" not in retry_prompt
    assert "historical_measurement_evidence_to_current_id" not in retry_prompt
    assert "historical_measurement_report_ref_to_current_ref" in retry_prompt
    assert "prior_chart_proposals" in retry_prompt
    prev_block = retry_prompt.split("Previous attempt:\n", 1)[1]
    prev_ctx, _ = json.JSONDecoder().raw_decode(prev_block.lstrip())
    assert len(prev_ctx["prior_chart_proposals"]) == 1
    prop = prev_ctx["prior_chart_proposals"][0]
    assert prop["chart_type"] == "bar" and prop["group_series"] == "measure"
    mapped = prev_ctx["historical_measurement_report_ref_to_current_ref"]
    assert prop["current_evidence_refs"] == [mapped[attempt1_refs[0]], mapped[attempt1_refs[1]]]
    assert [s["method"] for s in prop["scopes"]] == ["sum", "mean"]
    assert [s["grouping"] for s in prop["scopes"]] == [["region"], ["region"]]

    # Critic prompt retains full canonical evidence and both split charts in publication_charts.
    critic_text = seen_critic_prompts[0]
    assert '"publication_charts"' in critic_text
    assert '"evidence"' in critic_text
    assert "Regional sum" in result["narrative"] and "mean" in result["narrative"]
    assert len(result["revision_history"]) >= 1


# ===========================================================================
# WP07 Review-v2 Targeted Regressions (Findings 1, 2, and 3)
# ===========================================================================

def test_retry_context_preserves_actionable_lost_evidence_units_and_chart_proposals_across_attempts():
    """Finding 1: Verify directly on the serialized retry context (no mock model) that an Analyst
    receiving only the retry prompt can distinguish WHICH measurements, presentation units, and
    chart proposals were lost across attempts — including failed-compilation chart proposals —
    without authorizing historical refs, restoring raw prose, or fabricating mappings."""
    df = pd.DataFrame({
        "region": ["North", "North", "South", None],
        "sales": [100, 200, 150, 250],
        "profit": [30, 60, 45, 75],
        "cost": [70, 140, 105, 175],
    })
    frames = {"Sales": df}
    fp = frame_digest(df)
    questions = ("Compare regional sales and profit margin.", "Assess cost and missingness.")
    hypothesis = "Regional margin varies."

    spec_sales_reg = MeasurementSpec(
        table="Sales", method="sum", column="sales",
        grouping={"columns": ["region"], "missing": "exclude", "view": "rank", "limit": 7},
    )
    spec_ratio_reg = MeasurementSpec(
        table="Sales", method="ratio_of_sums", numerator_column="profit", denominator_column="sales",
        missing_policy="complete_pairs", ratio_scale="percent",
        grouping={"columns": ["region"], "missing": "exclude", "view": "rank", "limit": 7},
    )
    spec_cost = MeasurementSpec(table="Sales", method="mean", column="cost")
    spec_opt = MeasurementSpec(table="Sales", method="median", column="sales")
    spec_legacy = MeasurementSpec(table="Sales", method="missing_count", column="region")

    def setup_attempt(aid: str, *, origin: str, include_optional: bool):
        att = Attempt(
            evidence=EvidenceLedger(
                attempt_id=aid,
                populations={"Sales": Population.loaded("csv", len(df))},
                source_fingerprints={"Sales": fp},
            ),
            primary_questions=questions,
            business_hypothesis=hypothesis,
        )
        att.evidence.add_profiles({"Sales": get_full_profile(df)}, frames)
        _, r_sales = _add_meas(att.evidence, df, fp, spec_sales_reg, origin=origin)
        _, r_ratio = _add_meas(att.evidence, df, fp, spec_ratio_reg, origin=origin)
        _, r_cost = _add_meas(att.evidence, df, fp, spec_cost, origin=origin)
        r_opt = None
        if include_optional:
            _, r_opt = _add_meas(att.evidence, df, fp, spec_opt, required=False, origin="tool")
        leg_res = calculate(spec_legacy, df)
        leg_key = att.evidence.add(Evidence(
            source="measurement", status="computed", table="Sales", missing_column="region",
            numerator=1, denominator=4, spec=spec_legacy, result=leg_res, fingerprint=fp,
            required=True, origin=origin,
        ))
        leg_refs = report_refs(leg_key, att.evidence.records[leg_key])
        r_leg_count = next(r for r in leg_refs if r.endswith(":count"))
        r_leg_pct = next(r for r in leg_refs if r.endswith(":percent"))
        return att, {
            "sales_reg": r_sales, "ratio_reg": r_ratio, "cost": r_cost,
            "opt": r_opt, "leg_count": r_leg_count, "leg_pct": r_leg_pct,
        }

    att1, refs1 = setup_attempt("att-1", origin="tool", include_optional=True)
    att2, refs2 = setup_attempt("att-2", origin="replay", include_optional=False)
    att3, refs3 = setup_attempt("att-3", origin="replay", include_optional=False)

    # Attempt 1 proposes two distinct charts (one invalid multi-ref grouped, one valid scalar) and fails compilation.
    draft1 = AnalystDraft(
        selected_evidence=[
            refs1["sales_reg"], refs1["ratio_reg"], refs1["cost"],
            refs1["opt"], refs1["leg_count"], refs1["leg_pct"],
        ],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[refs1["sales_reg"]],
                            summary=f"Sales by region [[{refs1['sales_reg']}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[refs1["sales_reg"], refs1["ratio_reg"]],
                            summary=f"Regional sales [[{refs1['sales_reg']}]] and margin [[{refs1['ratio_reg']}]]."),
            DraftObligation(obligation_id="Q2", status="answered", evidence_refs=[refs1["cost"], refs1["leg_pct"]],
                            summary=f"Cost [[{refs1['cost']}]] and missingness [[{refs1['leg_pct']}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation=f"Regional mix drives margin [[{refs1['ratio_reg']}]].",
        final_report_markdown=(
            f"RAW_PROSE_SALES_1 Regional sales [[{refs1['sales_reg']}]].\n"
            f"RAW_PROSE_RATIO_1 Regional margin ratio [[{refs1['ratio_reg']}]].\n"
            f"RAW_PROSE_COST_1 Mean cost [[{refs1['cost']}]].\n"
            f"RAW_PROSE_OPT_1 Optional median [[{refs1['opt']}]].\n"
            f"RAW_PROSE_MISS_1 Missing region count [[{refs1['leg_count']}]] and percent [[{refs1['leg_pct']}]]."
        ),
        charts=[
            DraftChart(chart_type="bar", group_series="measure", evidence_refs=[refs1["sales_reg"], refs1["ratio_reg"]]),
            DraftChart(chart_type="bar", group_series="measure", evidence_refs=[refs1["cost"]]),
        ],
    )
    att1.selected_evidence = tuple(draft1.selected_evidence)
    att1.draft_obligations = tuple(draft1.obligations)
    att1.draft_charts = tuple(draft1.charts)
    att1.report = None  # failed compilation -> no compiled charts

    # Verify Attempt 2 serialized retry context directly: failed-compilation chart proposals are actionable!
    ctx_att2 = analyst_retry_context(att1, att2)
    assert len(ctx_att2["prior_chart_proposals"]) == 2
    p0, p1 = ctx_att2["prior_chart_proposals"]
    assert p0["chart_type"] == "bar" and p0["group_series"] == "measure"
    assert p0["current_evidence_refs"] == [refs2["sales_reg"], refs2["ratio_reg"]]
    assert [s["method"] for s in p0["scopes"]] == ["sum", "ratio_of_sums"]
    assert p1["current_evidence_refs"] == [refs2["cost"]]
    assert p1["scopes"][0]["method"] == "mean" and p1["scopes"][0]["column"] == "cost"
    # Never authorize Attempt 1 historical refs inside prior_chart_proposals.
    prop_blob = json.dumps(ctx_att2["prior_chart_proposals"])
    for h_ref in refs1.values():
        assert h_ref not in prop_blob

    # Attempt 2 drops ratio_reg, leg_pct (keeps leg_count!), optional median, and the cost chart;
    # rephrases the sales_reg line (same evidence, NOT lost!).
    draft2 = AnalystDraft(
        selected_evidence=[refs2["sales_reg"], refs2["cost"], refs2["leg_count"]],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[refs2["sales_reg"]],
                            summary=f"Sales by region [[{refs2['sales_reg']}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[refs2["sales_reg"]],
                            summary=f"Regional sales [[{refs2['sales_reg']}]]."),
            DraftObligation(obligation_id="Q2", status="answered", evidence_refs=[refs2["cost"], refs2["leg_count"]],
                            summary=f"Cost [[{refs2['cost']}]] and count [[{refs2['leg_count']}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation=f"Regional sales vary [[{refs2['sales_reg']}]].",
        final_report_markdown=(
            f"RAW_PROSE_SALES_2 Rephrased regional sales [[{refs2['sales_reg']}]].\n"
            f"RAW_PROSE_COST_2 Mean cost [[{refs2['cost']}]].\n"
            f"RAW_PROSE_MISS_2 Missing count [[{refs2['leg_count']}]]."
        ),
        charts=[DraftChart(chart_type="bar", group_series="measure", evidence_refs=[refs2["sales_reg"]])],
    )
    att2.selected_evidence = tuple(draft2.selected_evidence)
    att2.draft_obligations = tuple(draft2.obligations)
    att2.draft_charts = tuple(draft2.charts)
    att2.revisions.append({"stage": "retry", "attempt": 2, **revision_diff(draft1, draft2, att1.evidence, att2.evidence)})
    att3.evidence_history = (att1.snapshot_evidence(1), att2.snapshot_evidence(2))

    # Verify Attempt 3 serialized retry context directly (multi-attempt resolution: Att1 -> Att3!).
    ctx_att3 = analyst_retry_context(att2, att3)
    rev = ctx_att3["revisions"][0]
    ev_lost = rev["changes"]["evidence"]["lost_items"]
    by_method_pres = {(it.get("method"), it.get("presentation")): it for it in ev_lost}
    # 1) ratio_of_sums mapped unambiguously to Attempt 3's exact current_report_ref.
    ratio_item = by_method_pres[("ratio_of_sums", "typed")]
    assert ratio_item["current_report_ref"] == refs3["ratio_reg"]
    assert ratio_item["numerator_column"] == "profit" and ratio_item["denominator_column"] == "sales"
    assert ratio_item["grouping"] == ["region"] and ratio_item["unit"] == "percent"
    # 2) Legacy :percent preserved exact unit/presentation identity (mapped to Attempt 3 :percent, NOT :count!).
    pct_item = by_method_pres[("missing_count", "legacy_percent")]
    assert pct_item["current_report_ref"] == refs3["leg_pct"]
    assert pct_item["unit"] == "percent" and pct_item["column"] == "region"
    # 3) Optional median (not in Attempt 3) has NO fabricated current_report_ref!
    opt_item = by_method_pres[("median", "typed")]
    assert "current_report_ref" not in opt_item and opt_item["status"] == "not_in_current_evidence"
    assert opt_item["column"] == "sales"

    # 4) Rephrased sales_reg line must NOT be listed as lost finding evidence!
    find_ch = rev["changes"]["findings"]
    assert refs3["sales_reg"] not in json.dumps(find_ch)
    assert refs3["ratio_reg"] in json.dumps(find_ch)
    # 5) Lost charts identify BOTH Attempt 1 charts with verified Attempt 3 current_evidence_refs.
    lost_charts = rev["changes"]["charts"]["lost_charts"]
    assert len(lost_charts) == 2
    assert lost_charts[0]["current_evidence_refs"] == [refs3["sales_reg"], refs3["ratio_reg"]]
    assert lost_charts[1]["current_evidence_refs"] == [refs3["cost"]]
    assert lost_charts[1]["scopes"][0]["method"] == "mean" and lost_charts[1]["scopes"][0]["column"] == "cost"

    # 6) Zero raw prose and zero historical refs inside compacted revisions; canonical audit unchanged.
    rev_blob = json.dumps(rev)
    for forbidden in ("RAW_PROSE_SALES_1", "RAW_PROSE_RATIO_1", "RAW_PROSE_OPT_1", "RAW_PROSE_SALES_2",
                      refs1["sales_reg"], refs1["ratio_reg"], refs1["cost"], refs1["opt"], refs1["leg_pct"]):
        assert forbidden not in rev_blob
    assert att2.review_payload()["revisions"] == att2.revisions

    # 7) Explicit bounding on lost_items and lost_charts.
    bounded = analyst_retry_context(att2, att3, max_lost_items=2, max_lost_charts=1)
    b_rev = bounded["revisions"][0]
    assert len(b_rev["changes"]["evidence"]["lost_items"]) == 2
    assert b_rev["changes"]["evidence"]["omitted_lost_items"] == 1
    assert len(b_rev["changes"]["charts"]["lost_charts"]) == 1
    assert b_rev["changes"]["charts"]["omitted_lost_charts"] == 1


def test_diagnose_draft_diagnoses_optional_obligation_and_missing_selection_independently():
    """Finding 2: An optional measurement in obligation evidence_refs that is ALSO missing from
    selected_evidence must surface BOTH obligation ineligibility and selection absence independently,
    without recommending adding the optional measurement as sufficient support."""
    df = pd.DataFrame({"sales": [100, 200], "cost": [60, 120]})
    frames = {"Sales": df}
    ledger, fp = _build_ledger(df)
    _, ref_req = _add_meas(ledger, df, fp, MeasurementSpec(table="Sales", method="sum", column="sales"), required=True)
    _, ref_opt = _add_meas(ledger, df, fp, MeasurementSpec(table="Sales", method="mean", column="cost"), required=False)
    obs = obligations_for(["Summarize sales and cost."], "Sales exceed cost.")

    # Both defects simultaneously on Q1: ref_opt is optional AND absent from selected_evidence!
    # Also on H_business: ref_req is required & eligible, absent from selected_evidence.
    draft = AnalystDraft(
        selected_evidence=[],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref_req],
                            summary=f"Sales sum [[{ref_req}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref_opt],
                            summary=f"Cost mean [[{ref_opt}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation=f"Sales [[{ref_req}]].",
        final_report_markdown=f"Sales [[{ref_req}]] and cost [[{ref_opt}]].",
        charts=[],
    )

    with pytest.raises(CompilationError) as exc_info:
        compile_report(draft, ledger, obs)

    attempt = Attempt(
        evidence=ledger,
        primary_questions=("Summarize sales and cost.",),
        business_hypothesis="Sales exceed cost.",
    )
    required = {r.metric() for r in ledger.records.values() if r.source == "measurement" and r.required}
    missions._validate_candidate(attempt, draft, frames, required, missing_profile=False)

    assert attempt.report is not None and attempt.report.claims == []
    assert not any(isinstance(i, TextIssue) for i in attempt.issues)
    joined = "\n".join(attempt.issues)
    # 1) Optional measurement ineligibility is NEVER skipped when also missing from selected_evidence.
    assert "Optional measurement evidence cannot back mandatory obligation Q1 evidence_refs; use required measurements." in joined
    # 2) Selection membership is diagnosed independently WITHOUT telling the Analyst to keep/add the optional ref.
    assert "An evidence reference in obligation Q1 evidence_refs is absent from selected_evidence" in joined
    assert "replace with a required measurement" in joined
    assert "A current report_ref cited in obligation Q1 evidence_refs is missing from selected_evidence; add it to selected_evidence." not in joined
    # 3) Eligible required ref missing from selected_evidence still gets normal add-to-selection guidance.
    assert "A current report_ref cited in obligation H_business evidence_refs is missing from selected_evidence; add it to selected_evidence." in joined


def test_compact_diagnostics_block_untrusted_obligation_ids_cited_in_and_chart_canaries():
    """Finding 3: Adversarial canary strings in untrusted obligation IDs, selection_reconciliation
    cited_in metadata, fabricated refs, and malformed chart proposals must never leak into compact
    Analyst retry summaries while canonical audit records remain intact."""
    df = pd.DataFrame({"sales": [100, 200]})
    frames = {"Sales": df}
    fp = frame_digest(df)
    att1 = Attempt(primary_questions=("Summarize sales.",), business_hypothesis="Sales are positive.")
    att2 = Attempt(primary_questions=("Summarize sales.",), business_hypothesis="Sales are positive.")
    for att in (att1, att2):
        att.evidence.source_fingerprints["Sales"] = fp
        att.evidence.populations["Sales"] = Population.loaded("csv", len(df))
        att.evidence.add_profiles({"Sales": get_full_profile(df)}, frames)
    spec = MeasurementSpec(table="Sales", method="sum", column="sales")
    _, ref1 = _add_meas(att1.evidence, df, fp, spec, origin="tool")
    _, ref2 = _add_meas(att2.evidence, df, fp, spec, origin="replay")

    att1.revisions = [
        {
            "stage": "selection_reconciliation",
            "added": [
                {
                    "ref": ref1,
                    "cited_in": [
                        "obligation CANARY_CITED_OB_ID evidence_refs",
                        "obligation CANARY_CITED_OB_ID summary",
                        "CANARY_ARBITRARY_LOCATION",
                        "obligation Q1 evidence_refs",
                        "final_report_markdown",
                    ],
                },
            ],
            "pruned": [],
        },
        {
            "stage": "retry",
            "attempt": 2,
            "removed_evidence": ["ev:CANARY_FAKE_REF_1"],
            "removed_findings": ["CANARY_RAW_PROSE_SECRET [[ev:CANARY_FAKE_REF_2]]"],
            "removed_charts": [json.dumps(["CANARY_CHART_TYPE", "CANARY_SERIES", ["ev:CANARY_FAKE_REF_3"]])],
            "removed_obligations": [
                json.dumps(["Q1", "answered", [ref1], "CANARY_OB_PROSE_1"]),
                json.dumps(["CANARY_UNTRUSTED_OB_ID_1", "answered", [ref1], "CANARY_OB_PROSE_2"]),
            ],
            "added_obligations": [
                json.dumps(["CANARY_UNTRUSTED_OB_ID_2", "answered", [ref1], "CANARY_OB_PROSE_3"]),
            ],
        },
    ]
    att1.draft_charts = (
        DraftChart(chart_type="bar", group_series="measure", evidence_refs=["ev:CANARY_DRAFT_CHART_REF"]),
    )

    compact_ctx = analyst_retry_context(att1, att2)
    serialized = json.dumps(compact_ctx)
    assert "CANARY_" not in serialized, f"Untrusted canary leaked into compact retry context: {serialized}"

    rec_rev = compact_ctx["revisions"][0]
    assert rec_rev["added_cited_in"] == [[
        "unknown obligation evidence_refs",
        "unknown obligation summary",
        "other_location",
        "obligation Q1 evidence_refs",
        "final_report_markdown",
    ]]

    retry_rev = compact_ctx["revisions"][1]
    assert retry_rev["changes"]["obligations"]["affected_ids"] == ["Q1"]
    assert retry_rev["changes"]["obligations"]["unknown_obligation_id_count"] == 2
    assert retry_rev["changes"]["evidence"]["unresolvable_lost_count"] == 1
    assert retry_rev["changes"]["findings"]["unresolvable_lost_count"] == 1
    lost_ch = retry_rev["changes"]["charts"]["lost_charts"][0]
    assert lost_ch["chart_type"] == "unknown" and lost_ch["group_series"] == "unknown"
    assert lost_ch["current_evidence_refs"] == [] and lost_ch["unmapped_evidence_count"] == 1

    prop = compact_ctx["prior_chart_proposals"][0]
    assert prop["current_evidence_refs"] == [] and prop["unmapped_evidence_count"] == 1

    # Canonical audit records remain completely untouched.
    canonical = retry_review_context(att1, att2)
    assert canonical["revisions"] == att1.revisions
    assert att1.review_payload()["revisions"] == att1.revisions


# ===========================================================================
# WP07 Closeout-v1 Targeted Regressions
# ===========================================================================

def test_chart_allowlists_match_draft_chart_schema_and_sanitize_unsupported_values():
    """Closeout 1: Chart allowlists derive directly from ChartSpec Literals, preserving
    cumulative proposals and sanitizing unsupported scatter/count values to 'unknown'."""
    from lib.validation import _ALLOWED_CHART_TYPES, _ALLOWED_GROUP_SERIES

    assert _ALLOWED_CHART_TYPES == frozenset({"bar", "line", "pie"})
    assert _ALLOWED_GROUP_SERIES == frozenset({"measure", "share", "cumulative"})

    df = pd.DataFrame({"region": ["North", "South"], "sales": [100, 200]})
    frames = {"Sales": df}
    fp = frame_digest(df)
    att1 = Attempt(primary_questions=("Compare sales.",), business_hypothesis="Sales vary.")
    att2 = Attempt(primary_questions=("Compare sales.",), business_hypothesis="Sales vary.")
    for att in (att1, att2):
        att.evidence.source_fingerprints["Sales"] = fp
        att.evidence.populations["Sales"] = Population.loaded("csv", len(df))
        att.evidence.add_profiles({"Sales": get_full_profile(df)}, frames)
    spec = MeasurementSpec(
        table="Sales", method="sum", column="sales",
        grouping={"columns": ["region"], "missing": "exclude", "view": "pareto", "limit": 7},
    )
    _, ref1 = _add_meas(att1.evidence, df, fp, spec, origin="tool")
    _, ref2 = _add_meas(att2.evidence, df, fp, spec, origin="replay")

    att1.draft_charts = (
        DraftChart(chart_type="line", group_series="cumulative", evidence_refs=[ref1]),
    )
    att1.revisions = [{
        "stage": "retry",
        "attempt": 2,
        "removed_charts": [
            json.dumps(["line", "cumulative", [ref1]]),
            json.dumps(["scatter", "count", [ref1]]),
        ],
    }]

    ctx = analyst_retry_context(att1, att2)
    # Valid cumulative chart proposal preserved in both prior_chart_proposals and lost_charts.
    prop = ctx["prior_chart_proposals"][0]
    assert prop["chart_type"] == "line" and prop["group_series"] == "cumulative"
    assert prop["current_evidence_refs"] == [ref2]

    lost = ctx["revisions"][0]["changes"]["charts"]["lost_charts"]
    assert lost[0]["chart_type"] == "line" and lost[0]["group_series"] == "cumulative"
    assert lost[0]["current_evidence_refs"] == [ref2]
    # Unsupported scatter/count sanitized to "unknown".
    assert lost[1]["chart_type"] == "unknown" and lost[1]["group_series"] == "unknown"
    assert lost[1]["current_evidence_refs"] == [ref2]


def test_optional_first_and_optional_only_mandatory_obligation_primary_error_consistency():
    """Closeout 2: Primary CompilationError and supplementary diagnostics must consistently
    require replacing an optional measurement in a mandatory obligation (optional-first and
    optional-only cases), while preserving valid optional narrative citations."""
    df = pd.DataFrame({"sales": [100, 200], "cost": [60, 120]})
    frames = {"Sales": df}
    ledger, fp = _build_ledger(df)
    _, ref_req = _add_meas(ledger, df, fp, MeasurementSpec(table="Sales", method="sum", column="sales"), required=True)
    _, ref_opt = _add_meas(ledger, df, fp, MeasurementSpec(table="Sales", method="mean", column="cost"), required=False)
    obs = obligations_for(["Summarize sales and cost."], "Sales exceed cost.")
    required = {r.metric() for r in ledger.records.values() if r.source == "measurement" and r.required}

    # (a) Optional-first ordering: H_business (first obligation) has optional ref missing from selected_evidence,
    # followed by Q1 with eligible required ref missing from selected_evidence.
    draft_opt_first = AnalystDraft(
        selected_evidence=[],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref_opt],
                            summary=f"Cost mean [[{ref_opt}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref_req],
                            summary=f"Sales sum [[{ref_req}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation=f"Sales [[{ref_req}]].",
        final_report_markdown=f"Sales [[{ref_req}]] and cost [[{ref_opt}]].",
        charts=[],
    )
    with pytest.raises(CompilationError) as exc_first:
        compile_report(draft_opt_first, ledger, obs)
    assert "replace with a required measurement" in str(exc_first.value)
    assert "add it to selected_evidence" not in str(exc_first.value)

    att_first = Attempt(
        evidence=ledger,
        primary_questions=("Summarize sales and cost.",),
        business_hypothesis="Sales exceed cost.",
    )
    missions._validate_candidate(att_first, draft_opt_first, frames, required, missing_profile=False)
    assert att_first.report is not None and att_first.report.claims == []
    assert not any(isinstance(i, TextIssue) for i in att_first.issues)
    assert att_first.issues[0] == str(exc_first.value)
    joined_first = "\n".join(att_first.issues)
    assert "Optional measurement evidence cannot back mandatory obligation H_business evidence_refs; use required measurements." in joined_first
    assert "A current report_ref cited in obligation H_business evidence_refs is missing from selected_evidence; add it to selected_evidence." not in joined_first
    assert "A current report_ref cited in obligation Q1 evidence_refs is missing from selected_evidence; add it to selected_evidence." in joined_first

    # (b) Optional-only case: H_business is valid and selected; ONLY Q1 cites missing optional ref.
    draft_opt_only = AnalystDraft(
        selected_evidence=[ref_req],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref_req],
                            summary=f"Sales sum [[{ref_req}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref_opt],
                            summary=f"Cost mean [[{ref_opt}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=[],
        hypothesis_validation=f"Sales [[{ref_req}]].",
        final_report_markdown=f"Sales [[{ref_req}]].",
        charts=[],
    )
    with pytest.raises(CompilationError) as exc_only:
        compile_report(draft_opt_only, ledger, obs)
    assert "replace with a required measurement" in str(exc_only.value)
    assert "add it to selected_evidence" not in str(exc_only.value)

    att_only = Attempt(
        evidence=ledger,
        primary_questions=("Summarize sales and cost.",),
        business_hypothesis="Sales exceed cost.",
    )
    missions._validate_candidate(att_only, draft_opt_only, frames, required, missing_profile=False)
    assert att_only.report is not None and att_only.report.claims == []
    assert not any(isinstance(i, TextIssue) for i in att_only.issues)
    joined_only = "\n".join(att_only.issues)
    assert "add it to selected_evidence" not in joined_only
    assert "Optional measurement evidence cannot back mandatory obligation Q1 evidence_refs; use required measurements." in joined_only

    # (c) Valid optional narrative citation preserved: required measurement backs mandatory obligations,
    # while optional measurement is selected and cited only in final_report_markdown.
    draft_valid_opt_narrative = AnalystDraft(
        selected_evidence=[ref_req, ref_opt],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref_req],
                            summary=f"Sales sum [[{ref_req}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref_req],
                            summary=f"Sales sum [[{ref_req}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=["Verified required sales sum; included optional cost context in narrative."],
        hypothesis_validation=f"Sales [[{ref_req}]].",
        final_report_markdown=f"Sales sum [[{ref_req}]] alongside optional mean cost context [[{ref_opt}]].",
        charts=[],
    )
    rep_valid = compile_report(draft_valid_opt_narrative, ledger, obs)
    assert check_claims(rep_valid, ledger, frames, required, obligations=obs) == []
