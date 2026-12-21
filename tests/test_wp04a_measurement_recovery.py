"""WP04A regression tests: lossless measurement recovery, grain awareness, and safe diagnostics."""

from dataclasses import replace
from decimal import Decimal
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

import agents
import missions
from execution_backend import LocalExecBackend
from lib.data_discovery_lib import load_file_discovery
from lib.frame_integrity import frame_digest
from lib.joins import JoinInstruction, run_join_plan
from lib.measurements import MeasurementError, MeasurementSpec, calculate
from lib.population import Population
from lib.report_compiler import compile_report
from lib.validation import check_claims
from test_mission_reliability import draft_for, run_route, runtime, sources  # noqa: F401
from test_scalar_measurements import context, measure, pred, report_for


def joined_context():
    invoices = pd.DataFrame({
        "id": [1, 2],
        "fee": [30, 60],
        "code": ["01", "02"],
        "price": [Decimal("12.50"), Decimal("25.00")],
    })
    payments = pd.DataFrame({
        "id": [1, 1, 2],
        "paid": [10, 20, 60],
        "cost": [5, 10, 20],
        "flag": [True, False, True],
        "team": ["A", "A", "B"],
    })
    frames = {"Invoices": invoices, "Payments": payments}
    join = JoinInstruction(
        left_sheet="Invoices", right_sheet="Payments", on_column="id", join_type="inner",
        expected_cardinality="one_to_many", result_name="Lines",
        purpose="Associate payments with invoices.", output_grain="right_row", preserve="all_right",
    )
    deps = missions._execution_context({k: v.copy() for k, v in frames.items()}, LocalExecBackend())
    for name, df in frames.items():
        deps.evidence.source_fingerprints[name] = frame_digest(df)
        deps.evidence.populations[name] = Population.loaded("csv", len(df))
    batch = run_join_plan(frames, [join])
    deps.evidence.join_audits.update(batch.audits)
    deps.evidence.source_fingerprints.update(batch.fingerprints)
    deps.dfs["Lines"] = frames["Lines"].copy()
    deps.bind_measurements(frames, deps.evidence)
    return SimpleNamespace(deps=deps, frames=frames)


# ---------------------------------------------------------------------------
# 1. Positive lossless & policy recovery (single & combined)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("omitted", [
    {"ratio_scale"},
    {"missing_policy", "ratio_scale"},
])
async def test_ratio_of_sums_recovers_missing_scale_and_policy(omitted):
    ctx = joined_context()
    full = {
        "numerator_column": "cost",
        "denominator_column": "paid",
        "missing_policy": "complete_pairs",
        "ratio_scale": "percent",
    }
    bad_fields = {k: v for k, v in full.items() if k not in omitted}
    bad = await measure(ctx, "ratio_of_sums", table="Payments", **bad_fields)
    assert bad["status"] == "invalid"
    expected_count = 4 if omitted == {"missing_policy", "ratio_scale"} else 2
    assert len(bad["allowed_corrections"]) == expected_count
    assert {c["ratio_scale"] for c in bad["allowed_corrections"]} == {"ratio", "percent"}
    fixed = await measure(ctx, "ratio_of_sums", table="Payments", **full)
    assert fixed["status"] == "computed"
    assert ctx.deps.evidence.invalid_requests[bad["evidence_id"]].corrected_by == fixed["evidence_id"]
    assert not check_claims(report_for(fixed["claim"]), ctx.deps.evidence, ctx.frames, set())


async def test_combined_repair_options_drop_invalid_combinations_and_preserve_intent():
    ctx = joined_context()
    # Combine: omitted population on joined table Lines, omitted missing_policy, omitted ratio_scale,
    # singleton filters dict, singleton operands dict + native int literal, singleton grouping.columns,
    # omitted grouping.missing, singleton comparison baseline/target dicts, and percentage_points comparison.
    bad_request = {
        "method": "ratio_of_sums",
        "numerator_column": "cost",
        "denominator_column": "paid",
        "filters": {"column": "paid", "op": "ge", "operands": {"kind": "integer", "value": 10}},
        "grouping": {
            "columns": "team",
            "comparison": {
                "operation": "percentage_points",
                "baseline": {"kind": "text", "value": "A"},
                "target": {"kind": "text", "value": "B"},
            },
        },
    }
    bad = json.loads(await agents.measure_table(ctx, "Lines", measurement=bad_request))
    assert bad["status"] == "invalid"
    options = bad["allowed_corrections"]
    # Only ratio_scale='percent' is valid with percentage_points -> 2 missing_policy x 2 grouping.missing = 4.
    assert len(options) == 4
    assert all(opt["population"] == "joined_rows" for opt in options)
    assert all(opt["ratio_scale"] == "percent" for opt in options)
    # Every offered option must independently validate as a MeasurementSpec.
    validated = [MeasurementSpec.model_validate(opt) for opt in options]
    chosen = next(s for s in validated if s.missing_policy == "complete_pairs" and s.grouping and s.grouping.missing == "exclude")
    fixed = json.loads(await agents.measure_table(ctx, "Lines", measurement=chosen.model_dump(mode="json")))
    assert fixed["status"] == "computed"
    assert ctx.deps.evidence.invalid_requests[bad["evidence_id"]].corrected_by == fixed["evidence_id"]
    assert not check_claims(report_for(fixed["claim"]), ctx.deps.evidence, ctx.frames, set())


@pytest.mark.parametrize("bad_fields,fixed_fields,expected_value", [
    (
        {"method": "filtered_count", "filters": [{"column": "paid", "op": "ge", "operands": [{"kind": "integer", "value": 20}]}]},
        {"method": "filtered_count", "filters": [{"column": "paid", "op": "ge", "operands": [{"kind": "integer", "value": "20"}]}]},
        "2",
    ),
    (
        {"method": "filtered_count", "filters": [{"column": "team", "op": "eq", "operands": {"kind": "text", "value": "A"}}]},
        {"method": "filtered_count", "filters": [{"column": "team", "op": "eq", "operands": [{"kind": "text", "value": "A"}]}]},
        "2",
    ),
    (
        {"method": "event_count", "event": {"column": "flag", "op": "eq", "operands": {"kind": "boolean", "value": True}}},
        {"method": "event_count", "event": {"column": "flag", "op": "eq", "operands": [{"kind": "boolean", "value": "true"}]}},
        "2",
    ),
    (
        {"method": "event_count", "event": {"column": "flag", "op": "eq", "operands": [{"kind": "boolean", "value": "True"}]}},
        {"method": "event_count", "event": {"column": "flag", "op": "eq", "operands": [{"kind": "boolean", "value": "true"}]}},
        "2",
    ),
    (
        {"method": "filtered_count", "filters": [{"column": "paid", "op": "ge", "operands": [{"kind": "float", "value": 20.0}]}]},
        {"method": "filtered_count", "filters": [{"column": "paid", "op": "ge", "operands": [{"kind": "float", "value": "20.0"}]}]},
        "2",
    ),
    (
        {"method": "filtered_count", "filters": [{"column": "paid", "op": "lt", "operands": [{"kind": "float", "value": 2**54}]}]},
        {"method": "filtered_count", "filters": [{"column": "paid", "op": "lt", "operands": [{"kind": "float", "value": repr(float(2**54))}]}]},
        "3",
    ),
])
async def test_lossless_wrappers_and_typed_scalars_recover(bad_fields, fixed_fields, expected_value):
    ctx = joined_context()
    bad = json.loads(await agents.measure_table(ctx, "Payments", measurement=bad_fields))
    assert bad["status"] == "invalid" and len(bad["allowed_corrections"]) == 1
    fixed = json.loads(await agents.measure_table(ctx, "Payments", measurement=fixed_fields))
    assert fixed["status"] == "computed" and fixed["claim"]["result"]["value"] == expected_value
    assert ctx.deps.evidence.invalid_requests[bad["evidence_id"]].corrected_by == fixed["evidence_id"]
    assert not check_claims(report_for(fixed["claim"]), ctx.deps.evidence, ctx.frames, set())


async def test_decimal_integer_literal_recovers_losslessly():
    ctx = joined_context()
    bad = json.loads(await agents.measure_table(ctx, "Invoices", measurement={
        "method": "filtered_count",
        "filters": [{"column": "price", "op": "gt", "operands": [{"kind": "decimal", "value": 15}]}],
    }))
    assert bad["status"] == "invalid" and len(bad["allowed_corrections"]) == 1
    fixed = json.loads(await agents.measure_table(ctx, "Invoices", measurement=bad["allowed_corrections"][0]))
    assert fixed["status"] == "computed" and fixed["claim"]["result"]["value"] == "1"
    assert not check_claims(report_for(fixed["claim"]), ctx.deps.evidence, ctx.frames, set())


# ---------------------------------------------------------------------------
# 2. Population-aware recovery vs explicit grain mismatch (including FunctionModel)
# ---------------------------------------------------------------------------

async def test_joined_table_double_trap_and_omitted_population_recover():
    ctx = joined_context()
    # Double trap: omitted population + omitted denominator_policy on joined table Lines.
    bad = json.loads(await agents.measure_table(ctx, "Lines", measurement={
        "method": "event_rate",
        "event": pred("flag", "eq", "boolean", "true"),
    }))
    assert bad["status"] == "invalid" and len(bad["allowed_corrections"]) == 2
    assert {c["population"] for c in bad["allowed_corrections"]} == {"joined_rows"}
    assert {c["denominator_policy"] for c in bad["allowed_corrections"]} == {"known", "all_eligible"}
    known_spec = next(c for c in bad["allowed_corrections"] if c["denominator_policy"] == "known")
    fixed = json.loads(await agents.measure_table(ctx, "Lines", measurement=known_spec))
    assert fixed["status"] == "computed"
    assert ctx.deps.evidence.invalid_requests[bad["evidence_id"]].corrected_by == fixed["evidence_id"]
    assert not check_claims(report_for(fixed["claim"]), ctx.deps.evidence, ctx.frames, set())


async def test_pydantic_ai_tool_call_distinguishes_omitted_vs_explicit_population():
    """Verify MeasurementOptions.model_fields_set preserves omitted vs explicit population via PydanticAI."""
    ctx_omitted = joined_context()
    step = {"n": 0}
    tool_outputs = []

    def respond_omitted(messages, info):
        if step["n"] == 0:
            step["n"] += 1
            return ModelResponse(parts=[ToolCallPart("measure_table", {
                "table": "Lines", "measurement": {"method": "sum", "column": "paid"},
            })])
        if step["n"] == 1:
            step["n"] += 1
            last = json.loads(messages[-1].parts[-1].content)
            tool_outputs.append(last)
            return ModelResponse(parts=[ToolCallPart("measure_table", {
                "table": "Lines", "measurement": last["allowed_corrections"][0],
            })])
        last = json.loads(messages[-1].parts[-1].content)
        tool_outputs.append(last)
        ref = last["report_refs"][0]
        out_tool, = info.output_tools
        return ModelResponse(parts=[ToolCallPart(out_tool.name, draft_for(ref, "Joined total").model_dump())])

    with agents.analyst_agent.override(model=FunctionModel(respond_omitted)):
        res = await agents.analyst_agent.run("Measure joined paid.", deps=ctx_omitted.deps)

    assert tool_outputs[0]["status"] == "invalid" and len(tool_outputs[0]["allowed_corrections"]) == 1
    assert tool_outputs[0]["allowed_corrections"][0]["population"] == "joined_rows"
    assert tool_outputs[1]["status"] == "computed" and tool_outputs[1]["claim"]["result"]["value"] == "90"
    compiled = compile_report(res.output, ctx_omitted.deps.evidence)
    assert not check_claims(compiled, ctx_omitted.deps.evidence, ctx_omitted.frames, set())

    # Now explicitly declare population='analytical_rows' on joined table Lines -> must NOT offer repair_options.
    ctx_explicit = joined_context()
    explicit_outputs = []
    step2 = {"n": 0}

    def respond_explicit(messages, info):
        if step2["n"] == 0:
            step2["n"] += 1
            return ModelResponse(parts=[ToolCallPart("measure_table", {
                "table": "Lines",
                "measurement": {"method": "sum", "column": "paid", "population": "analytical_rows"},
            })])
        if step2["n"] == 1:
            step2["n"] += 1
            explicit_outputs.append(json.loads(messages[-1].parts[-1].content))
            return ModelResponse(parts=[ToolCallPart("measure_table", {
                "table": "Lines",
                "measurement": {"method": "sum", "column": "paid", "population": "joined_rows"},
            })])
        last = json.loads(messages[-1].parts[-1].content)
        explicit_outputs.append(last)
        ref = last["report_refs"][0]
        out_tool, = info.output_tools
        return ModelResponse(parts=[ToolCallPart(out_tool.name, draft_for(ref, "Joined total").model_dump())])

    with agents.analyst_agent.override(model=FunctionModel(respond_explicit)):
        res2 = await agents.analyst_agent.run("Measure explicit wrong population.", deps=ctx_explicit.deps)

    assert explicit_outputs[0]["status"] == "failed" and explicit_outputs[0]["allowed_corrections"] == []
    assert "joined_rows" in explicit_outputs[0]["reason"]
    assert explicit_outputs[1]["status"] == "computed"
    compiled2 = compile_report(res2.output, ctx_explicit.deps.evidence)
    # The explicitly wrong analytical_rows obligation was NOT silently resolved.
    assert any(
        issue.startswith("Required measurement failed")
        for issue in check_claims(compiled2, ctx_explicit.deps.evidence, ctx_explicit.frames, set())
    )


@pytest.mark.parametrize("table,wrong_pop", [
    ("Lines", "analytical_rows"),
    ("Payments", "joined_rows"),
])
async def test_explicit_wrong_population_with_missing_policy_offers_no_repair_options(table, wrong_pop):
    ctx = joined_context()
    bad = json.loads(await agents.measure_table(ctx, table, measurement={
        "method": "event_rate",
        "population": wrong_pop,
        "event": pred("flag", "eq", "boolean", "true"),
    }))
    assert bad["status"] == "invalid" and bad["allowed_corrections"] == []
    assert "Measurement grain differs" in bad["reason"]
    expected = "joined_rows" if table == "Lines" else "analytical_rows"
    assert expected in bad["reason"]
    # Later supplying the correct population does NOT clear the explicit-mismatch invalid obligation.
    other = json.loads(await agents.measure_table(ctx, table, measurement={
        "method": "event_rate",
        "population": expected,
        "event": pred("flag", "eq", "boolean", "true"),
        "denominator_policy": "known",
    }))
    assert other["status"] == "computed"
    assert any(
        "invalid and has no matching correction" in issue and "recovery contract" in issue
        for issue in check_claims(report_for(other["claim"]), ctx.deps.evidence, ctx.frames, set())
    )


async def test_join_repeated_source_safeguard_holds_after_omitted_population_repair():
    ctx = joined_context()
    # Omitted population on repeated left-side column 'fee' -> offers joined_rows, which still fails join fanout guard.
    bad = json.loads(await agents.measure_table(ctx, "Lines", measurement={"method": "sum", "column": "fee"}))
    assert bad["status"] == "invalid" and len(bad["allowed_corrections"]) == 1
    assert bad["allowed_corrections"][0]["population"] == "joined_rows"
    obeyed = json.loads(await agents.measure_table(ctx, "Lines", measurement=bad["allowed_corrections"][0]))
    assert obeyed["status"] == "failed" and "Invoices" in obeyed["reason"] and "original table" in obeyed["reason"]
    source_sum = json.loads(await agents.measure_table(ctx, "Invoices", measurement={"method": "sum", "column": "fee"}))
    assert source_sum["status"] == "computed" and source_sum["claim"]["result"]["value"] == "90"
    issues = check_claims(report_for(source_sum["claim"]), ctx.deps.evidence, ctx.frames, set())
    assert any(issue.startswith("Required measurement failed") for issue in issues)


# ---------------------------------------------------------------------------
# 3. Negative tests: substantive changes, lossy coercions, invalid combos, tampering
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("change", [
    "different_value", "different_op", "drop_filter", "swap_ratio_operands",
    "different_table", "different_method", "downgrade_optional",
])
async def test_substantive_changes_cannot_resolve_invalid_obligation(change):
    ctx = joined_context()
    bad = json.loads(await agents.measure_table(ctx, "Payments", measurement={
        "method": "ratio_of_sums",
        "numerator_column": "cost",
        "denominator_column": "paid",
        "missing_policy": "complete_pairs",
        "filters": {"column": "paid", "op": "ge", "operands": {"kind": "integer", "value": 10}},
    }))
    assert bad["status"] == "invalid" and len(bad["allowed_corrections"]) == 2
    base_fix = {
        "method": "ratio_of_sums",
        "numerator_column": "cost",
        "denominator_column": "paid",
        "missing_policy": "complete_pairs",
        "ratio_scale": "percent",
        "filters": [pred("paid", "ge", "integer", "10")],
    }
    table = "Payments"
    required = True
    if change == "different_value":
        base_fix["filters"] = [pred("paid", "ge", "integer", "20")]
    elif change == "different_op":
        base_fix["filters"] = [pred("paid", "gt", "integer", "10")]
    elif change == "drop_filter":
        base_fix["filters"] = []
    elif change == "swap_ratio_operands":
        base_fix["numerator_column"], base_fix["denominator_column"] = "paid", "cost"
    elif change == "different_table":
        table = "Lines"
        base_fix["population"] = "joined_rows"
    elif change == "different_method":
        base_fix = {"method": "sum", "column": "cost", "filters": [pred("paid", "ge", "integer", "10")]}
    elif change == "downgrade_optional":
        required = False
    candidate = json.loads(await agents.measure_table(ctx, table, measurement=base_fix, required=required))
    assert candidate["status"] == "computed"
    assert ctx.deps.evidence.invalid_requests[bad["evidence_id"]].corrected_by is None
    issues = check_claims(report_for(candidate["claim"]), ctx.deps.evidence, ctx.frames, set())
    assert "A required measurement request is invalid and has no matching correction." in issues


@pytest.mark.parametrize("raw_request", [
    # Cross-type or precision-losing operand coercions must NEVER be offered as repair options.
    {"method": "filtered_count", "filters": [{"column": "code", "op": "eq", "operands": [{"kind": "text", "value": 1}]}]},
    {"method": "filtered_count", "filters": [{"column": "paid", "op": "eq", "operands": [{"kind": "integer", "value": True}]}]},
    {"method": "filtered_count", "filters": [{"column": "paid", "op": "eq", "operands": [{"kind": "integer", "value": 1.0}]}]},
    {"method": "filtered_count", "filters": [{"column": "price", "op": "eq", "operands": [{"kind": "decimal", "value": 0.1}]}]},
    {"method": "filtered_count", "filters": [{"column": "paid", "op": "eq", "operands": [{"kind": "float", "value": 2**53 + 1}]}]},
    {"method": "filtered_count", "filters": [{"column": "paid", "op": "eq", "operands": [{"kind": "float", "value": 10**400}]}]},
    {"method": "filtered_count", "filters": [{"column": "paid", "op": "eq", "operands": [{"kind": "float", "value": -10**400}]}]},
    {"method": "filtered_count", "filters": [{"column": "paid", "op": "eq", "operands": [{"kind": ["integer"], "value": 10}]}]},
    {"method": "filtered_count", "filters": [{"column": "paid", "op": "eq", "operands": [{"kind": {"k": "integer"}, "value": 10}]}]},
    {"method": "event_count", "event": {"column": "flag", "op": "eq", "operands": [{"kind": "boolean", "value": 1}]}},
    {"method": "filtered_count", "filters": [{"column": "paid", "op": "eq", "value": "10"}]},
    # Structurally invalid combination (mean cannot use pareto shares even if grouping.missing is completed).
    {"method": "mean", "column": "paid", "grouping": {"columns": ["team"], "view": "pareto"}},
    # Same numerator and denominator column remains invalid even when policies are omitted.
    {"method": "ratio_of_sums", "numerator_column": "paid", "denominator_column": "paid"},
])
async def test_lossy_coercions_and_invalid_combinations_offer_no_repair_options(raw_request):
    ctx = joined_context()
    table = "Invoices" if "code" in str(raw_request) or "price" in str(raw_request) else "Payments"
    resp = json.loads(await agents.measure_table(ctx, table, measurement=raw_request))
    assert resp["status"] == "invalid" and resp["allowed_corrections"] == []


async def test_validation_summary_withholds_malformed_calendar_and_extra_key_inputs():
    ctx = joined_context()
    secret_date = "SECRET_DATE_TOKEN_404"
    bad_ts = "2025-99-99T00:00:00"
    secret_key = "SECRET_EXTRA_KEY_808"
    secret_pop = "SECRET_POP_TOKEN_777"
    cases = [
        (secret_date, {
            "method": "sum", "column": "paid",
            "grouping": {
                "columns": ["team"], "missing": "exclude",
                "comparison": {
                    "operation": "difference",
                    "baseline": [{"kind": "date", "value": secret_date}],
                    "target": [{"kind": "date", "value": "2025-01-02"}],
                },
            },
        }),
        (bad_ts, {
            "method": "sum", "column": "paid",
            "grouping": {
                "columns": ["team"], "missing": "exclude",
                "comparison": {
                    "operation": "difference",
                    "baseline": [{"kind": "datetime", "value": bad_ts}],
                    "target": [{"kind": "datetime", "value": "2025-01-02T00:00:00"}],
                },
            },
        }),
        (secret_key, {"method": "row_count", secret_key: 1}),
        (secret_key, {"method": "row_count", "grouping": {"columns": ["team"], "missing": "exclude", secret_key: 1}}),
        (secret_pop, {
            "method": "event_rate",
            "population": secret_pop,
            "event": pred("flag", "eq", "boolean", "true"),
        }),
    ]
    for token, request in cases:
        resp = json.loads(await agents.measure_table(ctx, "Payments", measurement=request))
        assert resp["status"] == "invalid" and resp["allowed_corrections"] == []
        assert token not in resp["reason"] and token not in json.dumps(resp)
        assert resp["reason"]
        if token == secret_pop:
            assert "expected population=analytical_rows" in resp["reason"]


async def test_unknown_table_offers_no_repair_options():
    ctx = joined_context()
    resp = json.loads(await agents.measure_table(ctx, "NoSuchTable", measurement={
        "method": "event_rate",
        "event": pred("flag", "eq", "boolean", "true"),
    }))
    assert resp["status"] == "invalid" and resp["allowed_corrections"] == []
    assert "NoSuchTable" in resp["reason"]


async def test_tampered_invalid_request_resolution_cannot_bypass_check_claims():
    ctx = joined_context()
    bad = json.loads(await agents.measure_table(ctx, "Payments", measurement={
        "method": "event_rate", "event": pred("flag", "eq", "boolean", "true"),
    }))
    other = await measure(ctx, "row_count", table="Payments")
    other_spec = ctx.deps.evidence.records[other["evidence_id"]].spec
    req = ctx.deps.evidence.invalid_requests[bad["evidence_id"]]
    # Even if corrected_by is forged with an incompatible spec (or None), check_claims rejects it.
    for forged in (replace(req, corrected_by=other["evidence_id"], corrected_spec=None),
                   replace(req, corrected_by=other["evidence_id"], corrected_spec=other_spec)):
        ctx.deps.evidence.invalid_requests[bad["evidence_id"]] = forged
        issues = check_claims(report_for(other["claim"]), ctx.deps.evidence, ctx.frames, set())
        assert "A required measurement request is invalid and has no matching correction." in issues


# ---------------------------------------------------------------------------
# 4. Narrow verified undefined-ratio exception preserved under recovery
# ---------------------------------------------------------------------------

async def test_narrow_undefined_ratio_exception_survives_scale_recovery():
    frame = pd.DataFrame({"team": ["A", "B"], "cost": [3, 1], "base": [6, 0]})
    ctx = context(frame)
    bad = await measure(ctx, "ratio_of_sums", numerator_column="cost", denominator_column="base",
                        missing_policy="complete_pairs", grouping={"columns": ["team"], "missing": "exclude"})
    assert bad["status"] == "invalid" and len(bad["allowed_corrections"]) == 2
    fixed = await measure(ctx, "ratio_of_sums", numerator_column="cost", denominator_column="base",
                          missing_policy="complete_pairs", ratio_scale="percent",
                          grouping={"columns": ["team"], "missing": "exclude"})
    assert fixed["status"] == "undefined"
    row_ref, = (await measure(ctx, "row_count"))["report_refs"]
    compiled = compile_report(draft_for(row_ref), ctx.deps.evidence)
    assert not check_claims(compiled, ctx.deps.evidence, ctx.frames, set())
    assert len(compiled.numeric_limitations) == 1 and "zero" in compiled.numeric_limitations[0]

    # Outside the narrow exception (negative denominator) still blocks even after scale recovery.
    neg_ctx = context(pd.DataFrame({"team": ["A", "B"], "cost": [3, 1], "base": [6, -1]}))
    await measure(neg_ctx, "ratio_of_sums", numerator_column="cost", denominator_column="base",
                  missing_policy="complete_pairs", grouping={"columns": ["team"], "missing": "exclude"})
    await measure(neg_ctx, "ratio_of_sums", numerator_column="cost", denominator_column="base",
                  missing_policy="complete_pairs", ratio_scale="percent",
                  grouping={"columns": ["team"], "missing": "exclude"})
    neg_ref, = (await measure(neg_ctx, "row_count"))["report_refs"]
    neg_compiled = compile_report(draft_for(neg_ref), neg_ctx.deps.evidence)
    assert any(
        issue.startswith("Required measurement is undefined")
        for issue in check_claims(neg_compiled, neg_ctx.deps.evidence, neg_ctx.frames, set())
    )


# ---------------------------------------------------------------------------
# 5. Concise, actionable, value-free diagnostics & reused Phase 5 schema context
# ---------------------------------------------------------------------------

async def test_diagnostics_are_actionable_and_never_leak_source_values():
    secret = "PRIVATE_CELL_TOKEN_987"
    frame = pd.DataFrame({"code": [secret], "amount": [10], "flag": [True]})
    ctx = context(frame, "Accounts")
    ctx.deps.executor = LocalExecBackend()

    # 1. ValidationError summary names the specific contract issue without generic opacity.
    inv = json.loads(await agents.measure_table(ctx, "Accounts", measurement={
        "method": "mean", "column": "amount", "grouping": {"columns": ["code"], "missing": "exclude", "view": "pareto"},
    }))
    assert inv["status"] == "invalid" and "nonnegative additive" in inv["reason"]
    assert secret not in inv["reason"]

    # 2. Predicate type mismatch identifies column, expected kind, and supplied kind, not source values.
    pred_fail = json.loads(await agents.measure_table(ctx, "Accounts", measurement={
        "method": "filtered_count", "filters": [pred("code", "eq", "integer", "1")],
    }))
    assert pred_fail["status"] == "failed"
    assert "code" in pred_fail["reason"] and "text" in pred_fail["reason"] and "integer" in pred_fail["reason"]
    assert secret not in pred_fail["reason"]

    # 3. Absent column identifies column and table.
    col_fail = json.loads(await agents.measure_table(ctx, "Accounts", measurement={"method": "sum", "column": "missing_col"}))
    assert col_fail["status"] == "failed" and "missing_col" in col_fail["reason"] and "Accounts" in col_fail["reason"]

    # 4. Non-numeric column identifies column and observed family, not source value.
    num_fail = json.loads(await agents.measure_table(ctx, "Accounts", measurement={"method": "sum", "column": "code"}))
    assert num_fail["status"] == "failed" and "code" in num_fail["reason"] and "text" in num_fail["reason"]
    assert secret not in num_fail["reason"]

    # 5. Legacy measure_table failure includes reason.
    legacy_fail = json.loads(await agents.measure_table(ctx, "Accounts", "missing_col"))
    assert legacy_fail["status"] == "failed" and "missing_col" in legacy_fail["reason"]

    # 6. execute_python_analysis unusable/failed include safe reason without leaking stdout or exception message.
    py_unusable = json.loads(await agents.execute_python_analysis(ctx, f"print({secret!r})"))
    assert py_unusable["status"] == "unusable" and "structured=true" in py_unusable["reason"]
    assert secret not in json.dumps(py_unusable)

    py_failed = json.loads(await agents.execute_python_analysis(ctx, f"dfs['Accounts'][{secret!r}]", structured=True))
    assert py_failed["status"] == "failed" and "KeyError" in py_failed["reason"]
    assert secret not in json.dumps(py_failed)


async def test_phase5_schema_context_reuses_discovery_and_join_lineage_without_source_values(tmp_path, sources, runtime):
    # Direct helper check with discovery + join lineage + Decimal + repeated columns + secret text value.
    secret = "SECRET_TEXT_42"
    wb = tmp_path / "typed.xlsx"
    with pd.ExcelWriter(wb) as writer:
        pd.DataFrame({"id": [1, 2], "fee": [30, 60], "label": [secret, "ok"]}).to_excel(writer, sheet_name="Invoices", index=False)
        pd.DataFrame({"id": [1, 1, 2], "paid": [10, 20, 60], "flag": [True, False, True]}).to_excel(writer, sheet_name="Payments", index=False)
    discovery, frames = load_file_discovery(wb)
    join = JoinInstruction(
        left_sheet="Invoices", right_sheet="Payments", on_column="id", join_type="inner",
        expected_cardinality="one_to_many", result_name="Lines",
        purpose="Join payments.", output_grain="right_row", preserve="all_right",
    )
    batch = run_join_plan(frames, [join])
    context_text = missions._schema_context(frames, batch.audits, discovery)
    assert "'Invoices' [population=analytical_rows]:" in context_text
    assert "'Lines' [population=joined_rows]:" in context_text
    assert "label (text)" in context_text
    assert "flag (boolean)" in context_text
    assert "fee (integer, repeated from 'Invoices')" in context_text
    assert secret not in context_text

    # Also verify end-to-end multi-sheet mission injects population & operand types into the Analyst prompt.
    captured_prompts = []
    original_side_effect = runtime.analyst.side_effect

    async def capture(prompt, *, deps):
        captured_prompts.append(prompt)
        return await original_side_effect(prompt, deps=deps)

    runtime.analyst.side_effect = capture
    result = await run_route("multi", sources)
    assert result["presentation_status"] == "generated"
    assert "'Sales' [population=analytical_rows]:" in captured_prompts[0]
    assert "'Joined sales' [population=joined_rows]:" in captured_prompts[0]
    assert "region (text)" in captured_prompts[0]
