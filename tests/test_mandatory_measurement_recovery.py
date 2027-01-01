"""Offline regression tests for bounded Mandatory Measurement Recovery improvements.

Covers:
1. Lossless predicate operator alias recovery (exact approved aliases only, filters & events,
   wrapper/scalar/policy composition, no silent execution, adversarial rejection).
2. Fail-fast classification for absent or ambiguous columns on intact reconciled frames across
   all MeasurementSpec column roles, without generalizing to other MeasurementError classes or
   breaking transient failure retries, source-tampering checks, or terminal-blocker precedence.
3. End-to-end Cases B, C, D, E, optional exploration controls, and event_rate policy control.
"""

from dataclasses import replace
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import agents
import missions
from lib.measurements import MeasurementSpec, absent_or_ambiguous_columns
from lib.report_compiler import compile_report
from lib.validation import Evidence, check_claims, immutable_blocker
from schema import AnalysisStrategy, AnalystDraft, CriticReport
from test_mission_reliability import (  # noqa: F401
    draft_for, evidence_check_responses_for, obligations_for_prompt, runtime,
)
from test_scalar_measurements import context, measure, pred, report_for
from test_wp04a_measurement_recovery import joined_context


@pytest.fixture
def synthetic_sales_csv(tmp_path):
    """Exact synthetic CSV from the Mandatory Measurement Recovery investigation."""
    path = tmp_path / "Sales.csv"
    pd.DataFrame({
        "region": ["N", "S", "N", "S"],
        "revenue": [100, 200, 300, 400],
        "units": [1, 2, 3, 5],
    }).to_csv(path, index=False)
    return path


def _sales_strategy() -> AnalysisStrategy:
    return AnalysisStrategy(
        run_outlier_detection=False,
        target_columns_for_outliers=[],
        run_correlation_matrix=False,
        business_hypothesis="Revenue and units vary across regions N and S.",
        primary_questions=["What is total revenue and how does it behave across regions N and S?"],
        reasoning="Measure revenue and region-scoped statistics.",
        id_like_columns=[],
        excluded_from_profiling=[],
        correlation_columns=[],
    )


# ---------------------------------------------------------------------------
# 1. Lossless predicate operator alias recovery (filters & events)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("alias,canonical,col,kind,val,expected_sum", [
    ("equals", "eq", "region", "text", "N", "400"),
    ("==", "eq", "region", "text", "N", "400"),
    ("=", "eq", "region", "text", "N", "400"),
    ("!=", "ne", "region", "text", "N", "600"),
    ("<>", "ne", "region", "text", "N", "600"),
    ("<", "lt", "units", "integer", "3", "300"),
    ("<=", "le", "units", "integer", "3", "600"),
    (">", "gt", "units", "integer", "2", "700"),
    (">=", "ge", "units", "integer", "2", "900"),
])
async def test_approved_filter_operator_aliases_recover_through_exact_allowed_corrections(
    alias, canonical, col, kind, val, expected_sum,
):
    frame = pd.DataFrame({"region": ["N", "S", "N", "S"], "revenue": [100, 200, 300, 400], "units": [1, 2, 3, 5]})
    ctx = context(frame, "Sales")
    raw_req = {
        "method": "sum",
        "column": "revenue",
        "filters": [{"column": col, "op": alias, "operands": [{"kind": kind, "value": val}]}],
    }
    snapshot_before = json.dumps(raw_req, sort_keys=True)

    bad = json.loads(await agents.measure_table(ctx, "Sales", measurement=raw_req))
    # Never mutates original request; never executes silently; offers 1 exact allowed correction.
    assert json.dumps(raw_req, sort_keys=True) == snapshot_before
    assert bad["status"] == "invalid" and bad["claim"] is None
    assert len(bad["allowed_corrections"]) == 1
    corr = bad["allowed_corrections"][0]
    assert corr["filters"][0]["op"] == canonical
    assert corr["filters"][0]["column"] == col
    assert corr["filters"][0]["operands"] == [{"kind": kind, "value": val}]
    assert ctx.deps.evidence.invalid_requests[bad["evidence_id"]].corrected_by is None

    # Matching subsequent mandatory call computes and binds InvalidRequest.corrected_by.
    fixed = json.loads(await agents.measure_table(ctx, "Sales", measurement=corr, required=True))
    assert fixed["status"] == "computed" and fixed["claim"]["result"]["value"] == expected_sum
    assert ctx.deps.evidence.invalid_requests[bad["evidence_id"]].corrected_by == fixed["evidence_id"]
    assert not check_claims(report_for(fixed["claim"]), ctx.deps.evidence, ctx.frames, set())


@pytest.mark.parametrize("alias,canonical,col,kind,val,expected_count", [
    ("equals", "eq", "region", "text", "N", "2"),
    ("==", "eq", "region", "text", "N", "2"),
    ("=", "eq", "region", "text", "N", "2"),
    ("!=", "ne", "region", "text", "N", "2"),
    ("<>", "ne", "region", "text", "N", "2"),
    ("<", "lt", "units", "integer", "3", "2"),
    ("<=", "le", "units", "integer", "3", "3"),
    (">", "gt", "units", "integer", "2", "2"),
    (">=", "ge", "units", "integer", "2", "3"),
])
async def test_approved_event_operator_aliases_recover_through_exact_allowed_corrections(
    alias, canonical, col, kind, val, expected_count,
):
    frame = pd.DataFrame({"region": ["N", "S", "N", "S"], "revenue": [100, 200, 300, 400], "units": [1, 2, 3, 5]})
    ctx = context(frame, "Sales")
    bad = json.loads(await agents.measure_table(ctx, "Sales", measurement={
        "method": "event_count",
        "event": {"column": col, "op": alias, "operands": [{"kind": kind, "value": val}]},
    }))
    assert bad["status"] == "invalid" and len(bad["allowed_corrections"]) == 1
    corr = bad["allowed_corrections"][0]
    assert corr["event"]["op"] == canonical
    fixed = json.loads(await agents.measure_table(ctx, "Sales", measurement=corr, required=True))
    assert fixed["status"] == "computed" and fixed["claim"]["result"]["value"] == expected_count
    assert ctx.deps.evidence.invalid_requests[bad["evidence_id"]].corrected_by == fixed["evidence_id"]
    assert not check_claims(report_for(fixed["claim"]), ctx.deps.evidence, ctx.frames, set())


async def test_operator_alias_composes_with_wrappers_typed_scalars_and_omitted_policies_without_silent_selection():
    """Combined wrappers + typed scalars + operator alias + omitted policies preserve ALL valid choices."""
    ctx = joined_context()

    # 1. Joined event_rate: omitted population='joined_rows' + omitted denominator_policy +
    #    event alias 'equals' + singleton operands dict + native bool -> 2 explicit policy choices.
    bad_event = json.loads(await agents.measure_table(ctx, "Lines", measurement={
        "method": "event_rate",
        "event": {"column": "flag", "op": "equals", "operands": {"kind": "boolean", "value": True}},
    }))
    assert bad_event["status"] == "invalid" and len(bad_event["allowed_corrections"]) == 2
    assert {c["population"] for c in bad_event["allowed_corrections"]} == {"joined_rows"}
    assert {c["denominator_policy"] for c in bad_event["allowed_corrections"]} == {"known", "all_eligible"}
    assert all(c["event"]["op"] == "eq" and c["event"]["operands"] == [{"kind": "boolean", "value": "true"}]
               for c in bad_event["allowed_corrections"])
    chosen = next(c for c in bad_event["allowed_corrections"] if c["denominator_policy"] == "known")
    fixed = json.loads(await agents.measure_table(ctx, "Lines", measurement=chosen, required=True))
    assert fixed["status"] == "computed"
    assert ctx.deps.evidence.invalid_requests[bad_event["evidence_id"]].corrected_by == fixed["evidence_id"]

    # 2. ratio_of_sums: singleton filter dict + '>=' alias + native int + omitted missing_policy & ratio_scale -> 4 choices.
    bad_ratio = json.loads(await agents.measure_table(ctx, "Payments", measurement={
        "method": "ratio_of_sums",
        "numerator_column": "cost",
        "denominator_column": "paid",
        "filters": {"column": "paid", "op": ">=", "operands": {"kind": "integer", "value": 10}},
    }))
    assert bad_ratio["status"] == "invalid" and len(bad_ratio["allowed_corrections"]) == 4
    assert {(c["missing_policy"], c["ratio_scale"]) for c in bad_ratio["allowed_corrections"]} == {
        ("complete_pairs", "ratio"),
        ("complete_pairs", "percent"),
        ("all_eligible", "ratio"),
        ("all_eligible", "percent"),
    }
    assert all(c["filters"] == [pred("paid", "ge", "integer", "10")] for c in bad_ratio["allowed_corrections"])


@pytest.mark.parametrize("bad_op", [
    # Excluded missingness & textual aliases
    "is_null", "isnull", "not_null", "notnull", "is_not_null",
    "equal", "not_equals", "not_equal", "EQUALS", " == ", "equals ",
    # Unsupported semantic operators
    "contains", "like", "ilike", "regex", "between", "approx", "starts_with", "in_list", "",
    # Malformed / non-string operators (including unhashable list/dict)
    None, 123, True, ["eq"], {"op": "eq"},
])
async def test_unsupported_aliases_and_malformed_operators_offer_no_repair_options(bad_op):
    frame = pd.DataFrame({"region": ["N", "S"], "revenue": [100, 200], "units": [1, 2]})
    ctx = context(frame, "Sales")
    resp = json.loads(await agents.measure_table(ctx, "Sales", measurement={
        "method": "sum",
        "column": "revenue",
        "filters": [{"column": "region", "op": bad_op, "operands": [{"kind": "text", "value": "N"}]}],
    }))
    assert resp["status"] == "invalid" and resp["allowed_corrections"] == []


async def test_ordered_alias_on_text_operand_and_wrong_population_offer_no_repair_options():
    ctx = joined_context()
    # '<' on text operand is rejected by Predicate.valid_predicate -> 0 allowed corrections.
    bad_ordered = json.loads(await agents.measure_table(ctx, "Payments", measurement={
        "method": "sum",
        "column": "paid",
        "filters": [{"column": "team", "op": "<", "operands": [{"kind": "text", "value": "B"}]}],
    }))
    assert bad_ordered["status"] == "invalid" and bad_ordered["allowed_corrections"] == []

    # Explicit wrong population on joined table Lines + 'equals' alias -> 0 allowed corrections.
    bad_pop = json.loads(await agents.measure_table(ctx, "Lines", measurement={
        "method": "sum",
        "column": "paid",
        "population": "analytical_rows",
        "filters": [{"column": "team", "op": "equals", "operands": [{"kind": "text", "value": "A"}]}],
    }))
    assert bad_pop["status"] == "invalid" and bad_pop["allowed_corrections"] == []


@pytest.mark.parametrize("tamper", [
    "different_column",
    "different_operand",
    "different_op",
    "drop_filter",
    "different_population",
    "different_method",
    "add_grouping",
    "downgrade_optional",
])
async def test_substantive_substitutions_and_optional_downgrade_cannot_discharge_alias_obligation(tamper):
    ctx = joined_context()
    bad = json.loads(await agents.measure_table(ctx, "Payments", measurement={
        "method": "sum",
        "column": "paid",
        "filters": [{"column": "team", "op": "equals", "operands": [{"kind": "text", "value": "A"}]}],
    }))
    assert bad["status"] == "invalid" and len(bad["allowed_corrections"]) == 1

    table = "Payments"
    required = True
    candidate: dict = {
        "method": "sum",
        "column": "paid",
        "filters": [pred("team", "eq", "text", "A")],
    }
    if tamper == "different_column":
        candidate["column"] = "cost"
    elif tamper == "different_operand":
        candidate["filters"] = [pred("team", "eq", "text", "B")]
    elif tamper == "different_op":
        candidate["filters"] = [pred("team", "ne", "text", "A")]
    elif tamper == "drop_filter":
        candidate["filters"] = []
    elif tamper == "different_population":
        table = "Lines"
        candidate["population"] = "joined_rows"
    elif tamper == "different_method":
        candidate["method"] = "mean"
    elif tamper == "add_grouping":
        candidate["grouping"] = {"columns": ["team"], "missing": "exclude"}
    elif tamper == "downgrade_optional":
        required = False

    res = json.loads(await agents.measure_table(ctx, table, measurement=candidate, required=required))
    assert res["status"] == "computed"
    assert ctx.deps.evidence.invalid_requests[bad["evidence_id"]].corrected_by is None
    issues = check_claims(report_for(res["claim"]), ctx.deps.evidence, ctx.frames, set())
    assert "A required measurement request is invalid and has no matching correction." in issues


# ---------------------------------------------------------------------------
# 2. End-to-end Cases B, C, D, E and optional exploratory controls
# ---------------------------------------------------------------------------

async def test_case_b_operator_alias_recovers_in_single_analyst_attempt(runtime, synthetic_sales_csv):
    """Case B: op='equals' recovers via explicit allowed_corrections inside 1 Analyst attempt, 0 replays, 1 Critic."""
    runtime.single.return_value.output = _sales_strategy()
    tool_statuses: list[tuple[str, int]] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        bad = await measure(
            ctx, "sum", table="Sales", column="revenue",
            filters=[{"column": "region", "op": "equals", "operands": [{"kind": "text", "value": "N"}]}],
        )
        tool_statuses.append((bad["status"], len(bad["allowed_corrections"])))
        assert bad["status"] == "invalid" and len(bad["allowed_corrections"]) == 1
        fixed = json.loads(await agents.measure_table(ctx, "Sales", measurement=bad["allowed_corrections"][0], required=True))
        tool_statuses.append((fixed["status"], 0))
        ref = fixed["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[ref],
            obligations=obligations_for_prompt(prompt, [ref]),
            unsupported_claims=[],
            material_limitations=["Descriptive regional total."],
            validation_notes=["Recovered filter predicate via allowed_corrections."],
            hypothesis_validation=f"Region N revenue verified ([[{ref}]]).",
            final_report_markdown=f"Verified revenue for region N ([[{ref}]]).",
            charts=[],
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = lambda prompt: SimpleNamespace(output=CriticReport(
        approved=True, presentation_approved=True, score=0.90, findings=[],
        evidence_check_responses=evidence_check_responses_for(json.loads(prompt)),
    ))

    result = await missions.execute_analysis_mission(str(synthetic_sales_csv))
    assert result["presentation_status"] == "generated", result["reason"]
    assert result["validation_status"] == "scoped_checks_passed"
    assert runtime.analyst.await_count == 1
    assert runtime.critic.await_count == 1
    assert result["measurement_replay"] == []
    assert tool_statuses == [("invalid", 1), ("computed", 0)]


async def test_case_c_absent_column_terminates_after_one_attempt_with_zero_replays_and_zero_critic_calls(
    runtime, synthetic_sales_csv,
):
    """Case C: misspelled column 'revnue' terminates after 1 Analyst attempt, 0 replays, 0 Critic calls,
    even after valid sum(revenue) and row_count succeed, and never suggests a replacement column."""
    runtime.single.return_value.output = _sales_strategy()

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        bad = await measure(ctx, "sum", table="Sales", column="revnue", required=True)
        assert bad["status"] == "failed" and bad["allowed_corrections"] == []
        assert "revenue" not in bad["reason"]  # Never guesses replacement column!
        good = await measure(ctx, "sum", table="Sales", column="revenue", required=True)
        unrelated = await measure(ctx, "row_count", table="Sales", required=True)
        refs = [good["report_refs"][0], unrelated["report_refs"][0]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            obligations=obligations_for_prompt(prompt, refs),
            unsupported_claims=[],
            material_limitations=[],
            validation_notes=["Measured revenue and row count."],
            hypothesis_validation=f"Revenue summarized ([[{refs[0]}]]).",
            final_report_markdown=f"Revenue ([[{refs[0]}]]) across rows ([[{refs[1]}]]).",
            charts=[],
        ))

    runtime.analyst.side_effect = analyst
    result = await missions.execute_analysis_mission(str(synthetic_sales_csv))

    assert result["validation_status"] == "failed"
    assert result["presentation_status"] == "skipped"
    assert result["pptx_path"] is None
    assert runtime.analyst.await_count == 1
    runtime.critic.assert_not_called()
    runtime.correction.assert_not_called()
    assert result["measurement_replay"] == []
    assert result["reason"].startswith("Required measurement failed (Sales [analytical rows]: sum(revnue))")


@pytest.mark.parametrize("case_kind", ["case_d_undefined_variance_sample", "case_e_unsupported_grouped_q1"])
async def test_cases_d_and_e_remain_blocked_after_one_attempt(case_kind, runtime, synthetic_sales_csv):
    """Cases D and E remain blocked under original contracts after 1 Analyst attempt, 0 replays, 0 Critic calls."""
    runtime.single.return_value.output = _sales_strategy()

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        if case_kind == "case_d_undefined_variance_sample":
            bad = await measure(
                ctx, "variance_sample", table="Sales", column="revenue",
                filters=[{"column": "units", "op": "eq", "operands": [{"kind": "integer", "value": "1"}]}],
            )
            assert bad["status"] == "undefined" and bad["allowed_corrections"] == []
            # Subsequent variance_population cannot discharge undefined variance_sample.
            good = await measure(
                ctx, "variance_population", table="Sales", column="revenue",
                filters=[{"column": "units", "op": "eq", "operands": [{"kind": "integer", "value": "1"}]}],
            )
        else:
            bad = await measure(
                ctx, "q1", table="Sales", column="revenue",
                grouping={"columns": ["region"], "missing": "exclude"},
            )
            assert bad["status"] == "invalid" and bad["allowed_corrections"] == []
            # Single-cohort filtered q1 cannot discharge grouped q1.
            good = await measure(
                ctx, "q1", table="Sales", column="revenue",
                filters=[{"column": "region", "op": "eq", "operands": [{"kind": "text", "value": "N"}]}],
            )
        ref = good["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[ref],
            obligations=obligations_for_prompt(prompt, [ref]),
            unsupported_claims=[],
            material_limitations=[],
            validation_notes=["Measured substitute."],
            hypothesis_validation=f"Summary ([[{ref}]]).",
            final_report_markdown=f"Summary ([[{ref}]]).",
            charts=[],
        ))

    runtime.analyst.side_effect = analyst
    result = await missions.execute_analysis_mission(str(synthetic_sales_csv))

    assert result["validation_status"] == "failed"
    assert result["presentation_status"] == "skipped"
    assert runtime.analyst.await_count == 1
    runtime.critic.assert_not_called()
    assert result["measurement_replay"] == []
    if case_kind == "case_d_undefined_variance_sample":
        assert result["reason"].startswith("Required measurement is undefined")
    else:
        assert "no automatic recovery contract" in result["reason"]


@pytest.mark.parametrize("case_kind,bad_kwargs", [
    ("case_b_optional", {"method": "sum", "table": "Sales", "column": "revenue",
                         "filters": [{"column": "region", "op": "equals", "operands": [{"kind": "text", "value": "N"}]}]}),
    ("case_c_optional", {"method": "sum", "table": "Sales", "column": "revnue"}),
    ("case_d_optional", {"method": "variance_sample", "table": "Sales", "column": "revenue",
                         "filters": [{"column": "units", "op": "eq", "operands": [{"kind": "integer", "value": "1"}]}]}),
    ("case_e_optional", {"method": "q1", "table": "Sales", "column": "revenue",
                         "grouping": {"columns": ["region"], "missing": "exclude"}}),
])
async def test_optional_erroneous_calls_preserve_existing_behavior(case_kind, bad_kwargs, runtime, synthetic_sales_csv):
    runtime.single.return_value.output = _sales_strategy()

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        await measure(ctx, **bad_kwargs, required=False)
        good = await measure(ctx, "sum", table="Sales", column="revenue", required=True)
        ref = good["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[ref],
            obligations=obligations_for_prompt(prompt, [ref]),
            unsupported_claims=[],
            material_limitations=[],
            validation_notes=["Verified mandatory revenue."],
            hypothesis_validation=f"Revenue summarized ([[{ref}]]).",
            final_report_markdown=f"Revenue total ([[{ref}]]).",
            charts=[],
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = lambda prompt: SimpleNamespace(output=CriticReport(
        approved=True, presentation_approved=True, score=0.90, findings=[],
        evidence_check_responses=evidence_check_responses_for(json.loads(prompt)),
    ))

    result = await missions.execute_analysis_mission(str(synthetic_sales_csv))
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 1
    assert runtime.critic.await_count == 1


# ---------------------------------------------------------------------------
# 3. Absent/ambiguous column fail-fast: all column roles, non-generalization,
#    non-message matching, provenance/tampering & transient retry preservation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("role,spec_kwargs", [
    ("primary_column", {"method": "sum", "column": "missing_col"}),
    ("second_column", {"method": "pearson", "column": "revenue", "second_column": "missing_col"}),
    ("numerator_column", {"method": "ratio_of_sums", "numerator_column": "missing_col", "denominator_column": "units",
                          "missing_policy": "complete_pairs", "ratio_scale": "ratio"}),
    ("denominator_column", {"method": "ratio_of_sums", "numerator_column": "revenue", "denominator_column": "missing_col",
                            "missing_policy": "complete_pairs", "ratio_scale": "ratio"}),
    ("filter_column", {"method": "filtered_count",
                       "filters": [pred("missing_col", "eq", "text", "N")]}),
    ("event_column", {"method": "event_count",
                      "event": pred("missing_col", "eq", "text", "N")}),
    ("grouping_column", {"method": "row_count",
                         "grouping": {"columns": ["missing_col"], "missing": "exclude"}}),
])
async def test_absent_column_fail_fast_covers_every_column_role(role, spec_kwargs):
    frame = pd.DataFrame({"region": ["N", "S"], "revenue": [100, 200], "units": [1, 2]})
    ctx = context(frame, "Sales")
    resp = await measure(ctx, table="Sales", **spec_kwargs, required=True)
    assert resp["status"] == "failed"
    blocker = immutable_blocker(ctx.deps.evidence, ctx.frames, set())
    assert blocker is not None and blocker.startswith("Required measurement failed")


async def test_ambiguous_duplicate_column_triggers_fail_fast_via_authoritative_check():
    dup_frame = pd.DataFrame([[100, 1], [200, 2]], columns=["revenue", "revenue"])
    ctx = context(dup_frame, "Sales")
    resp = await measure(ctx, "sum", table="Sales", column="revenue", required=True)
    assert resp["status"] == "failed"
    spec = ctx.deps.evidence.records[resp["evidence_id"]].spec
    assert absent_or_ambiguous_columns(spec, dup_frame) == ["revenue"]
    blocker = immutable_blocker(ctx.deps.evidence, ctx.frames, set())
    assert blocker is not None and blocker.startswith("Required measurement failed")


async def test_absent_column_check_uses_frame_schema_never_exception_message_text():
    frame = pd.DataFrame({"region": ["N", "S"], "revenue": [100, 200], "units": [1, 2]})
    ctx = context(frame, "Sales")

    # 1. Absent column with non-standard reason text MUST still classify as immutable via frame check.
    absent_spec = MeasurementSpec.model_validate({"table": "Sales", "method": "sum", "column": "revnue"})
    ctx.deps.evidence.add(Evidence(
        "measurement", "failed", "Sales", spec=absent_spec, required=True,
        reason="Opaque error message with no hint words.", origin="tool",
    ))
    blocker = immutable_blocker(ctx.deps.evidence, ctx.frames, set())
    assert blocker is not None and "Opaque error message" in blocker

    # 2. Existing column whose reason mimics absent-column text MUST NOT be falsely classified as immutable!
    ctx2 = context(frame, "Sales")
    real_spec = MeasurementSpec.model_validate({"table": "Sales", "method": "sum", "column": "revenue"})
    ctx2.deps.evidence.add(Evidence(
        "measurement", "failed", "Sales", spec=real_spec, required=True,
        reason="Measurement column is absent or ambiguous in 'Sales': 'revenue'.", origin="tool",
    ))
    assert immutable_blocker(ctx2.deps.evidence, ctx2.frames, set()) is None


@pytest.mark.parametrize("non_generalized_kind,spec_kwargs", [
    ("non_numeric_column", {"method": "sum", "column": "region"}),
    ("predicate_type_mismatch", {"method": "sum", "column": "revenue",
                                 "filters": [pred("units", "eq", "text", "1")]}),
])
async def test_other_measurement_error_categories_are_not_classified_as_immutable(non_generalized_kind, spec_kwargs):
    """Fail-fast MUST NOT generalize to non-numeric columns or predicate-type mismatches."""
    frame = pd.DataFrame({"region": ["N", "S"], "revenue": [100, 200], "units": [1, 2]})
    ctx = context(frame, "Sales")
    resp = await measure(ctx, table="Sales", **spec_kwargs, required=True)
    assert resp["status"] == "failed"
    assert immutable_blocker(ctx.deps.evidence, ctx.frames, set()) is None


async def test_absent_column_check_preserves_provenance_tampering_and_grain_checks():
    frame = pd.DataFrame({"region": ["N", "S"], "revenue": [100, 200]})
    ctx = context(frame, "Sales")
    resp = await measure(ctx, "sum", table="Sales", column="revnue", required=True)
    key = resp["evidence_id"]

    # 1. Source frame tampering takes precedence over absent-column failure!
    tampered_frames = {"Sales": frame.assign(revenue=[999, 200])}
    assert immutable_blocker(ctx.deps.evidence, tampered_frames, set()) == (
        "The analytical rows differ from the reconciled source population."
    )

    # 2. Conflicting record fingerprint prevents classifying as a clean absent-column failure.
    rec = ctx.deps.evidence.records[key]
    ctx.deps.evidence.records[key] = replace(rec, fingerprint="0" * 64)
    assert immutable_blocker(ctx.deps.evidence, ctx.frames, set()) is None

    # 3. Wrong grain on joined table does NOT trigger absent-column fail-fast even if column is absent.
    jctx = joined_context()
    wrong_grain = await measure(jctx, "sum", table="Lines", column="revnue", population="analytical_rows", required=True)
    assert wrong_grain["status"] == "failed" and "joined_rows" in wrong_grain["reason"]
    assert immutable_blocker(jctx.deps.evidence, jctx.frames, set()) is None


async def test_absent_column_terminal_diagnostic_redacts_predicate_and_comparison_operands(runtime, synthetic_sales_csv):
    secret_filter = "SECRET_FILTER_999"
    secret_base = "SECRET_BASE_888"
    runtime.single.return_value.output = _sales_strategy()

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        await measure(
            ctx, "sum", table="Sales", column="revnue",
            filters=[pred("region", "ne", "text", secret_filter)],
            grouping={"columns": ["region"], "missing": "exclude",
                      "comparison": {"operation": "difference",
                                     "baseline": [{"kind": "text", "value": secret_base}],
                                     "target": [{"kind": "text", "value": "S"}]}},
        )
        good = await measure(ctx, "sum", table="Sales", column="revenue")
        ref = good["report_refs"][0]
        return SimpleNamespace(output=draft_for(ref, "Revenue", obligations=obligations_for_prompt(prompt, [ref])))

    runtime.analyst.side_effect = analyst
    result = await missions.execute_analysis_mission(str(synthetic_sales_csv))
    assert runtime.analyst.await_count == 1
    assert result["reason"].startswith("Required measurement failed (Sales [analytical rows]: sum(revnue)")
    assert "filtered on region ne" in result["reason"]
    assert "[difference]" in result["reason"]
    assert secret_filter not in result["reason"]
    assert secret_base not in result["reason"]
