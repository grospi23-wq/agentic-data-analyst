"""Independent references for paired ratios, join grain and publication integrity."""

from dataclasses import replace
from decimal import Decimal, localcontext
from types import SimpleNamespace

import pandas as pd
from pptx import Presentation
from pptx.shapes.autoshape import Shape
import pytest
from pydantic import ValidationError

from lib.evidence_charts import publication_chart
from lib.joins import JoinInstruction, run_join_plan
from lib.measurements import MeasurementError, MeasurementResult, MeasurementSpec, ScalarClaim, calculate
from lib.report_compiler import compile_report
from lib.validation import check_claims, describe_claim
from schema import ChartSpec
from test_analytical_capabilities import grouped_stat, present, stat
from test_mission_reliability import corrupt_compiled, draft_for, run_route, runtime, sources
from test_scalar_measurements import context, measure, pred, report_for


METHOD = "ratio_of_sums"
FIELDS = dict(numerator_column="gain", denominator_column="base",
              missing_policy="complete_pairs", ratio_scale="percent")


def comparison(operation="percentage_points", limit=2):
    return {"columns": ["team"], "missing": "exclude", "limit": limit,
            "comparison": {"operation": operation, "baseline": [{"kind": "text", "value": "A"}],
                           "target": [{"kind": "text", "value": "B"}]}}


@pytest.mark.parametrize("change", [
    {"numerator_column": None}, {"denominator_column": " "}, {"denominator_column": "gain"},
    {"missing_policy": None}, {"missing_policy": "fill_zero"}, {"ratio_scale": None},
    {"ratio_scale": "basis_points"}, {"column": "gain"}, {"second_column": "base"},
    {"event": pred("gain", "is_missing")}, {"denominator_policy": "known"},
    {"method": "row_count"}, {"method": "sum", "column": "gain"},
    {"grouping": dict(comparison(), view="pareto")}, {"grouping": dict(comparison(), view="contribution")},
    {"ratio_scale": "ratio", "grouping": comparison()},
])
def test_ratio_contract_is_closed(change):
    with pytest.raises(ValidationError):
        MeasurementSpec.model_validate({"table": "Records", "method": METHOD, **FIELDS, **change})


def test_same_pairs_after_filtering_without_zero_imputation():
    frame = pd.DataFrame({
        "gain": [1, 3, -1, 500, None, None, 999, None],
        "base": [2, 10, 0, None, 300, None, -1, 60],
        "active": [True] * 6 + [False, None],
    }, dtype=object, index=[7] * 8)
    fields = dict(FIELDS, filters=[pred("active", "eq", "boolean", "true")])
    result = stat(frame, METHOD, **fields)
    assert (result.source_rows, result.eligible, result.filter_unknown) == (8, 6, 1)
    assert (result.valid, result.unknown, result.value, result.unit) == (3, 3, "25", "percent")
    assert result.numerator is result.denominator is None
    support = present(result.ratio)
    assert (present(support.numerator_sum).value, present(support.denominator_sum).value) == ("3", "12")
    assert (support.missing_numerator, support.missing_denominator, support.missing_both) == (2, 2, 1)
    assert (support.zero_denominators, support.negative_denominators) == (1, 0)
    strict = stat(frame, METHOD, **dict(fields, missing_policy="all_eligible"))
    assert strict.value is None and strict.ratio == support and "all-eligible" in present(strict.limitation)
    assert stat(frame.iloc[:3], METHOD, **dict(fields, missing_policy="all_eligible")).value == "25"


@pytest.mark.parametrize("gain,base,reason", [
    ([], [], "complete pair"), ([None, 10], [10, None], "complete pair"),
    ([1, 2], [0, 0], "zero"), ([1, 2], [-5, -1], "nonnegative"),
    ([1, 2], [-1, 10], "nonnegative"), ([1, 2], [-1, 1], "nonnegative"),
])
async def test_invalid_denominator_or_population_never_issues_a_claim(gain, base, reason):
    row = await measure(context(pd.DataFrame({"gain": gain, "base": base}, dtype=object)), METHOD, **FIELDS)
    assert row["status"] == "undefined" and row["claim"] is None and reason in row["reason"]
    assert row["result"]["value"] is None and row["result"]["precision"] == "undefined"
    if not row["result"]["valid"]:
        assert row["result"]["ratio"]["denominator_sum"] is None


@pytest.mark.parametrize("column", ["gain", "base"])
@pytest.mark.parametrize("invalid", [True, "3", float("inf"), Decimal("-Infinity"), Decimal("0.2")])
def test_each_numeric_column_is_validated_even_on_incomplete_rows(column, invalid):
    frame = pd.DataFrame({"gain": [1, None], "base": [1, None]}, dtype=object)
    frame.at[1, column] = invalid  # A Decimal mixed with integers in one operand is unsupported.
    with pytest.raises(MeasurementError):
        stat(frame, METHOD, **FIELDS)


@pytest.mark.parametrize("names", [["gain", "wrong"], ["gain", "base", "base"], ["gain", "gain", "base"]])
def test_operands_must_resolve_uniquely(names):
    with pytest.raises(MeasurementError, match="absent or ambiguous"):
        stat(pd.DataFrame([[1] * len(names)], columns=names), METHOD, **FIELDS)


@pytest.mark.parametrize("gain,base,expected", [
    ([0], [8], "0"), ([-3], [2], "-1.5"), ([9], [4], "2.25"),
    ([2**63-1, 2**63-1], [2, 0], str(2**63-1)),
    ([Decimal("1.00000000000000000000001"), Decimal("-1")], [1, 1], "0." + "0" * 23 + "5"),
    ([1], [3], "0." + "3" * 34), ([1e16, 1., -1e16], [1, 1, 1], "0." + "3" * 17),
])
def test_unscaled_ratios_preserve_sign_precision_and_large_totals(gain, base, expected):
    with localcontext() as ctx:
        ctx.prec = 3
        result = stat(pd.DataFrame({"gain": gain, "base": base}), METHOD, **dict(FIELDS, ratio_scale="ratio"))
    assert (result.value, result.unit) == (expected, "ratio")
    assert result.precision.startswith("binary" if isinstance(gain[0], float) else "rounded" if base == [3] else "exact")


@pytest.mark.parametrize("operation,scale,value,unit", [
    ("percentage_points", "percent", "-10", "percentage points"),
    ("absolute_difference", "percent", "10", "percentage points"),
    ("relative_change", "percent", "-40", "percent change"),
    ("difference", "ratio", "-0.1", "ratio"),
])
def test_group_comparison_uses_paired_totals_outside_rank_limit(operation, scale, value, unit):
    frame = pd.DataFrame({"team": ["A", "A", "A", "B", "C", None],
                          "gain": [1, 4, 50, 3, 4, 12], "base": [2, 18, None, 20, 5, 0]}, dtype=object)
    fields = dict(FIELDS, grouping=comparison(operation, limit=1), ratio_scale=scale)
    result = grouped_stat(frame, METHOD, **fields)
    assert result.defined and result == grouped_stat(frame.iloc[::-1], METHOD, **fields)
    assert (result.valid, result.unknown, result.missing_key_rows, result.omitted_groups) == (4, 1, 1, 2)
    assert [row.rank for row in result.comparison_groups] == [2, 3]
    assert (present(result.comparison).value, result.comparison_unit) == (value, unit)
    assert result.total is None and result.groups[0].share is None
    strict = grouped_stat(frame, METHOD, **dict(fields, missing_policy="all_eligible"))
    assert not strict.defined and strict.comparison is None
    included = grouped_stat(frame, METHOD, **dict(fields, grouping=dict(fields["grouping"], missing="include")))
    assert not included.defined and "zero" in present(included.limitation)


def test_comparison_and_ranks_precede_rounding():
    n = 10**45
    frame = pd.DataFrame({"team": ["A", "B"], "gain": [n, n+1], "base": [3*n, 3*n]})
    r = grouped_stat(frame, METHOD, grouping=comparison(), **FIELDS)
    a, b = r.comparison_groups
    assert a.measure.value == b.measure.value and (a.rank, b.rank) == (2, 1)
    assert present(r.comparison).value == "0." + "0"*43 + "3"*34


def test_invalid_comparisons_and_mixed_group_types():
    frame = pd.DataFrame({"team": ["A", "B"], "gain": [0, 3], "base": [4, 6]}, dtype=object)
    r = grouped_stat(frame, METHOD, grouping=comparison("relative_change"), **FIELDS)
    assert not r.defined and "positive baseline" in present(r.limitation)
    assert not grouped_stat(frame.iloc[1:], METHOD, grouping=comparison(), **FIELDS).defined
    frame.at[1, "base"] = Decimal("6")
    with pytest.raises(MeasurementError, match="across groups"):
        grouped_stat(frame, METHOD, grouping=comparison(), **FIELDS)


def test_invalid_groups_have_deterministic_diagnostics_even_when_hidden():
    frame = pd.DataFrame({"team": ["A", "B", "C"], "gain": [3, 4, 1], "base": [1, 0, -1]})
    fields = dict(FIELDS, grouping={"columns": ["team"], "missing": "include", "limit": 1})
    result = grouped_stat(frame, METHOD, **fields)
    assert not result.defined and result.omitted_groups == 2
    assert result == grouped_stat(frame.iloc[::-1], METHOD, **fields)
    assert "nonnegative" in present(result.limitation) and "zero" in present(result.limitation)


@pytest.mark.parametrize("scale", ["ratio", "percent"])
async def test_multiple_zero_groups_are_disclosed_once_per_spec_without_numeric_claims(scale):
    frame = pd.DataFrame({"team": ["A", "B", "B", "C"], "year": [2025] * 4,
                          "gain": [0, 9, None, -3], "base": [4, 0, 8, 0]})
    ctx = context(frame)
    ledger = ctx.deps.evidence
    ledger.numeric_limitations.append("Profile limitation.")
    ref, = (await measure(ctx, "row_count"))["report_refs"]
    draft = draft_for(ref)
    fields = dict(FIELDS, grouping={"columns": ["team", "year"], "missing": "include"}, ratio_scale=scale)
    optional = await measure(ctx, METHOD, required=False, **fields)
    assert not ledger.ratio_limitations()
    original = ledger.requested_measurements()
    for _ in range(2):
        row = await measure(ctx, METHOD, **fields)
        assert row["claim"] is None and not row["report_refs"]
        assert row["result"] == optional["result"]
        report = compile_report(draft, ledger)
        for _ in range(2):
            assert not check_claims(report, ledger, ctx.frames, set())
        assert len(report.claims) == 1
        profile, note = report.numeric_limitations
        assert profile == "Profile limitation." and ledger.numeric_limitations == [profile]
        assert 'team = text "B"' in note and 'team = text "C"' in note and "2025" in note
        assert 'team = text "A"' not in note and "complete pairs" in note and scale in note
    assert ledger.requested_measurements() == original | {ledger.records[row["evidence_id"]].metric()}


@pytest.mark.parametrize("case", ["empty", "no_pairs", "negative", "mixed", "all_zero", "omitted",
                                  "missing_key", "comparison", "filtered", "all_eligible", "scalar"])
async def test_undefined_ratios_outside_the_exception_still_block(case):
    frame = pd.DataFrame({"team": ["A", "B", "C"], "gain": [5, 1, 2], "base": [4, 0, 0]}, dtype=object)
    fields = dict(FIELDS, grouping={"columns": ["team"], "missing": "exclude"})
    if case == "empty":
        frame = frame.iloc[:0]
    elif case == "no_pairs":
        frame.at[1, "gain"] = None
    elif case == "negative":
        frame["base"] = [4, -1, 3]
    elif case == "mixed":
        frame.at[2, "base"] = -1
    elif case in ("all_zero", "scalar"):
        frame["base"] = 0
        if case == "scalar":
            del fields["grouping"]
    elif case == "omitted":
        fields["grouping"]["limit"] = 2
    elif case == "missing_key":
        frame.at[2, "team"] = None
    elif case == "comparison":
        fields["grouping"] = comparison(limit=3)
    elif case == "filtered":
        fields["filters"] = [pred("gain", "not_missing")]
    else:
        fields["missing_policy"] = "all_eligible"
    ctx = context(frame)
    ledger = ctx.deps.evidence
    row = await measure(ctx, METHOD, **fields)
    assert row["status"] == "undefined", row
    ref, = (await measure(ctx, "row_count"))["report_refs"]
    report = compile_report(draft_for(ref), ledger)
    assert not report.numeric_limitations
    assert any(issue.startswith("Required measurement is undefined") for issue in check_claims(report, ledger, ctx.frames, set()))


@pytest.mark.parametrize("fault", ["sum", "support", "population", "fingerprint", "attempt", "claim", "conflict",
                                    "missing_limitation", "changed_limitation", "computed"])
async def test_disclosure_cannot_override_measurement_integrity(fault):
    ctx = context(pd.DataFrame({"team": ["A", "B"], "gain": [2, 1], "base": [5, 0]}))
    ledger = ctx.deps.evidence
    row = await measure(ctx, METHOD, grouping={"columns": ["team"], "missing": "include"}, **FIELDS)
    ref, = (await measure(ctx, "row_count"))["report_refs"]
    report = compile_report(draft_for(ref), ledger)
    key = row["evidence_id"]
    record = ledger.records[key]
    assert not check_claims(report, ledger, ctx.frames, set())
    if fault in ("sum", "support", "computed"):
        data = record.result.model_dump()
        measure_data = data["groups"][1]["measure"]
        if fault == "sum":
            measure_data["ratio"]["numerator_sum"]["value"] = "7"
        elif fault == "support":
            measure_data["ratio"]["missing_both"] = 1
        else:
            measure_data["value"] = "0"
            data["limitation"] = None
        ledger.records[key] = replace(record, result=type(record.result).model_validate(data),
                                      status="computed" if fault == "computed" else "undefined")
    elif fault == "population":
        ctx.frames["Records"].loc[1, "base"] = 2
    elif fault == "fingerprint":
        ledger.records[key] = replace(record, fingerprint="changed")
    elif fault == "attempt":
        ledger.records[key] = replace(record, attempt_id="old")
    elif fault == "conflict":
        ledger.records[key] = replace(record, status="failed", result=None)
        ledger.add(record)
        report = compile_report(draft_for(ref), ledger)
    elif fault == "claim":
        report.claims.append(ScalarClaim(spec=record.spec, result=record.result, evidence_id=key))
        report.final_report_markdown += " [[2]]"
    elif fault == "missing_limitation":
        report.numeric_limitations.clear()
    else:
        report.numeric_limitations[0] = "All ratios are available."
    assert check_claims(report, ledger, ctx.frames, set())


async def test_zero_denominator_exception_rechecks_join_lineage():
    frames = {"Plans": pd.DataFrame({"id": [1, 2], "team": ["A", "B"], "budget": [0, 5]}),
              "Steps": pd.DataFrame({"id": [1, 1, 2], "gain": [2, 3, 5], "base": [0, 0, 5]})}
    instruction = JoinInstruction(left_sheet="Plans", right_sheet="Steps", on_column="id", join_type="inner",
                                  result_name="Details", expected_cardinality="one_to_many", preserve="all_right",
                                  output_grain="right_row", purpose="Describe individual steps.")
    batch = run_join_plan(frames, [instruction])
    ctx = context(frames["Steps"], "Steps")
    ledger = ctx.deps.evidence
    ledger.join_audits.update(batch.audits)
    ledger.source_fingerprints.update(batch.fingerprints)
    ctx.deps.bind_measurements(frames, ledger)
    fields = dict(FIELDS, population="joined_rows", grouping={"columns": ["team"], "missing": "include"})
    row = await measure(ctx, METHOD, table="Details", **fields)
    assert row["status"] == "undefined"
    ref, = (await measure(ctx, "row_count", table="Steps"))["report_refs"]
    report = compile_report(draft_for(ref), ledger)
    assert not check_claims(report, ledger, frames, set())
    audit = ledger.join_audits["Details"]
    ledger.join_audits["Details"] = audit.model_copy(update={"lineage": ()})
    assert check_claims(report, ledger, frames, set())
    ledger.join_audits["Details"] = audit
    repeated = await measure(ctx, METHOD, table="Details", **dict(fields, denominator_column="budget"))
    assert repeated["status"] == "failed" and check_claims(report, ledger, frames, set())


def test_pooled_and_filtered_comparisons_use_each_populations_own_totals():
    frame = pd.DataFrame({"team": ["A", "B", "A", "B"], "period": ["early", "early", "late", "late"],
                          "gain": [9, 80, 20, 1], "base": [10, 100, 100, 10]})
    for period in ("early", "late"):
        part = grouped_stat(frame, METHOD, filters=[pred("period", "eq", "text", period)],
                            grouping=comparison(), **FIELDS)
        assert present(part.comparison).value == "-10"
    pooled = grouped_stat(frame, METHOD, grouping=comparison(), **FIELDS)
    assert present(pooled.comparison).value == "47.27272727272727272727272727272727"


def test_join_checks_both_operands_before_filtering_through_multiple_joins():
    frames = {"Plans": pd.DataFrame({"id": [1, 2], "base": [12, 20], "budget": [3, 5]}),
              "Steps": pd.DataFrame({"id": [1, 1, 2], "step": [1, 2, 3], "gain": [2, 3, 5], "base": [5, 10, 5]}),
              "Tags": pd.DataFrame({"step": [1, 2, 3], "team": ["A", "A", "B"]})}
    first = JoinInstruction(left_sheet="Plans", right_sheet="Steps", on_column="id", join_type="inner",
                            result_name="Details", expected_cardinality="one_to_many", preserve="all_right",
                            output_grain="right_row", purpose="Describe individual steps.")
    second = JoinInstruction(left_sheet="Details", right_sheet="Tags", on_column="step", join_type="left",
                             result_name="Tagged", expected_cardinality="one_to_one", preserve="both",
                             output_grain="left_row", purpose="Compare teams.")
    audit = run_join_plan(frames, [first, second]).audits["Tagged"]
    frame = frames["Tagged"]
    fields = dict(FIELDS, denominator_column="base_y", table="Tagged", population="joined_rows", method=METHOD)
    spec = MeasurementSpec.model_validate(fields)
    safe = calculate(spec, frame, audit)
    assert isinstance(safe, MeasurementResult) and safe.value == "50"
    for x, y in (("budget", "base_y"), ("gain", "base_x"), ("budget", "base_x")):
        bad = MeasurementSpec.model_validate(dict(fields, numerator_column=x, denominator_column=y,
                                                  filters=[pred("id", "eq", "integer", "2")],
                                                  grouping={"columns": ["team"], "missing": "include"}))
        with pytest.raises(MeasurementError, match="original table"):
            calculate(bad, frame, audit)
    with pytest.raises(MeasurementError, match="single audited source"):
        calculate(MeasurementSpec.model_validate(dict(fields, denominator_column="id")), frame, audit)
    with pytest.raises(MeasurementError, match="single audited source"):
        calculate(spec, frame, audit.model_copy(update={"lineage": ()}))
    with pytest.raises(MeasurementError, match="grain"):
        calculate(spec, frame)
    with pytest.raises(MeasurementError, match="reconciled"):
        calculate(spec, frame.iloc[:2], audit)
    with pytest.raises(MeasurementError, match="reconciled"):
        calculate(spec.model_copy(update={"table": "Other"}), frame, audit)


async def test_mandatory_policy_repair_preserves_operands_scale_and_grouping():
    ctx = context(pd.DataFrame({"gain": [1, 2], "base": [3, 4], "team": ["A", "B"]}))
    fields = dict(FIELDS, grouping=comparison())
    omitted = fields.copy()
    del omitted["missing_policy"]
    invalid = await measure(ctx, METHOD, **omitted)
    assert invalid["status"] == "invalid"
    assert {s["missing_policy"] for s in invalid["allowed_corrections"]} == {"complete_pairs", "all_eligible"}
    ledger = ctx.deps.evidence
    await measure(ctx, METHOD, required=False, **fields)
    swapped = await measure(ctx, METHOD, **dict(fields, numerator_column="base", denominator_column="gain"))
    assert check_claims(report_for(swapped["claim"]), ledger, ctx.frames, set())
    fixed = await measure(ctx, METHOD, **fields)
    assert ledger.invalid_requests[invalid["evidence_id"]].corrected_by == fixed["evidence_id"]
    assert not check_claims(report_for(fixed["claim"]), ledger, ctx.frames, set())
    assert len(ledger.requested_measurements()) == 2


@pytest.mark.parametrize("change", ["scale", "policy", "column", "sum", "missing", "value", "source"])
async def test_recomputation_rejects_tampering_even_with_matching_ledger(change):
    ctx = context(pd.DataFrame({"gain": [2, 1], "base": [4, 6], "copy": [4, 6]}))
    ctx.deps.dfs["Records"]["gain"] = 100
    row = await measure(ctx, METHOD, **FIELDS)
    claim = row["claim"]
    ledger = ctx.deps.evidence
    assert claim["result"]["value"] == "30"
    assert "sums 3 (exact) / 10 (exact)" in describe_claim(ScalarClaim.model_validate(claim))
    assert not check_claims(report_for(claim), ledger, ctx.frames, set())
    if change == "scale":
        claim["spec"]["ratio_scale"] = "ratio"
    elif change == "policy":
        claim["spec"]["missing_policy"] = "all_eligible"
    elif change == "column":
        claim["spec"]["denominator_column"] = "copy"
    elif change == "sum":
        claim["result"]["ratio"]["denominator_sum"]["value"] = "9"
    elif change == "missing":
        claim["result"]["ratio"]["missing_both"] = 1
    elif change == "value":
        claim["result"]["value"] = "31"
    else:
        ctx.frames["Records"].at[0, "gain"] = 3
    forged = ScalarClaim.model_validate(claim)
    key = row["evidence_id"]
    ledger.records[key] = replace(ledger.records[key], spec=forged.spec, result=forged.result)
    assert check_claims(report_for(claim), ledger, ctx.frames, set())


async def test_offscreen_comparison_support_and_chart_are_canonical():
    frame = pd.DataFrame({"team": ["A", "B", "C"], "gain": [2, 3, 4], "base": [10, 10, 5]})
    ctx = context(frame)
    row = await measure(ctx, METHOD, grouping=comparison(limit=1), **FIELDS)
    claim = ScalarClaim.model_validate(row["claim"])
    text = describe_claim(claim)
    assert "sums 2 (exact) / 10 (exact)" in text and "sums 3 (exact) / 10 (exact)" in text
    assert "10 percentage points" in text
    chart = ChartSpec(chart_type="bar", claim_refs=[1], title="Unsupported prediction")
    checked = publication_chart(chart, [claim])
    assert "sum(gain) / sum(base)" in checked.title and "Unsupported" not in checked.title
    assert [p.value for p in checked.data_points] == [80]
    for update in ({"chart_type": "pie"}, {"group_series": "share"}, {"group_series": "cumulative"}):
        with pytest.raises(ValueError):
            publication_chart(chart.model_copy(update=update), [claim])
    row["claim"]["result"]["comparison_groups"][0]["measure"]["ratio"]["numerator_sum"]["value"] = "8"
    assert check_claims(report_for(row["claim"]), ctx.deps.evidence, ctx.frames, set())


@pytest.mark.parametrize("failure", [None, "altered", "undefined", "missing_support"])
async def test_real_publication_requires_verified_ratio_despite_critic_approval(runtime, sources, failure, monkeypatch):
    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        fields = dict(FIELDS, numerator_column="cost", denominator_column="amount",
                      grouping={"columns": ["id"], "missing": "include"})
        if failure == "undefined":
            bad = await measure(ctx, METHOD, table="Sales", **fields, filters=[pred("id", "is_missing")])
            assert bad["status"] == "undefined"
        row = await measure(ctx, METHOD, table="Sales", **fields)
        return SimpleNamespace(output=draft_for(row["report_refs"][0], chart="bar"))

    def change(report):
        report.charts[0].title = "Unverified title"
        claim = report.claims[0].model_dump()
        if failure == "altered":
            claim["result"]["groups"][0]["measure"]["value"] = "100"
        elif failure == "missing_support":
            del claim["result"]["groups"][0]["measure"]["ratio"]
        report.claims[0] = ScalarClaim.model_validate(claim)

    corrupt_compiled(monkeypatch, change)
    runtime.analyst.side_effect = analyst
    result = await run_route("one", sources)
    assert result["critic_decision"] == ("unavailable" if failure else "approved")
    if failure:
        runtime.critic.assert_not_called()
        runtime.correction.assert_not_called()
        assert result["validation_status"] == "failed" and result["pptx_path"] is None
        runtime.presentation.assert_not_called()
        if failure == "missing_support":
            assert "paired sums unavailable" in result["narrative"] and "differs" in result["reason"]
    else:
        assert result["presentation_status"] == "generated"
        deck = Presentation(result["pptx_path"])
        visible = " ".join(shape.text for slide in deck.slides
                           for shape in slide.shapes if isinstance(shape, Shape) and shape.has_text_frame)
        notes = " ".join(slide.notes_slide.notes_text_frame.text for slide in deck.slides if slide.has_notes_slide)
        assert "sum(cost) / sum(amount)" in notes and "80 percent" in notes and "50 percent" in notes
        assert "Unverified title" not in visible and "Unverified title" not in notes
