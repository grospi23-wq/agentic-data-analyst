"""Offline regressions for value-free measurement diagnostics, join safeguards, and Phase 5 schema context."""

import json
from types import SimpleNamespace

import pandas as pd

import agents
import missions
from execution_backend import LocalExecBackend
from lib.data_discovery_lib import load_file_discovery
from lib.frame_integrity import frame_digest
from lib.joins import JoinInstruction, run_join_plan
from lib.population import Population
from lib.validation import check_claims
from test_mission_reliability import run_route, runtime, sources  # noqa: F401
from test_scalar_measurements import context, measure, pred, report_for


def joined_context():
    frames = {
        "Invoices": pd.DataFrame({"id": [1, 2], "fee": [30, 60]}),
        "Payments": pd.DataFrame({"id": [1, 1, 2], "paid": [10, 20, 60], "flag": [True, False, True], "team": ["A", "A", "B"]}),
    }
    join = JoinInstruction(
        left_sheet="Invoices", right_sheet="Payments", on_column="id", join_type="inner",
        expected_cardinality="one_to_many", result_name="Lines",
        purpose="Inspect payment lines.", output_grain="right_row", preserve="all_right",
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


async def test_join_repeated_source_safeguard_and_missing_population_diagnostics():
    ctx = joined_context()
    # Omitted population on joined table returns clear diagnostic without blocking later valid measurements.
    bad = json.loads(await agents.measure_table(ctx, "Lines", measurement={"method": "sum", "column": "fee"}))
    assert bad["status"] == "invalid" and "joined_rows" in bad["reason"]
    # Joined repeated-source safeguard rejects summing repeated parent column 'fee'.
    repeated = json.loads(await agents.measure_table(ctx, "Lines", measurement={
        "method": "sum", "column": "fee", "population": "joined_rows",
    }))
    assert repeated["status"] == "failed" and "original table" in repeated["reason"]
    # Original source table sum succeeds and verifies cleanly despite the earlier failed/invalid probes.
    source_sum = await measure(ctx, "sum", table="Invoices", column="fee")
    assert source_sum["status"] == "computed" and source_sum["result"]["value"] == "90"
    assert not check_claims(report_for(source_sum["claim"]), ctx.deps.evidence, ctx.frames)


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
        assert resp["status"] == "invalid"
        assert "allowed_corrections" not in resp
        assert token not in resp["reason"] and token not in json.dumps(resp)
        assert resp["reason"]
        if token == secret_pop:
            assert "expected population=analytical_rows" in resp["reason"]


async def test_unknown_table_returns_clear_invalid_diagnostic():
    ctx = joined_context()
    resp = json.loads(await agents.measure_table(ctx, "NoSuchTable", measurement={
        "method": "event_rate",
        "event": pred("flag", "eq", "boolean", "true"),
    }))
    assert resp["status"] == "invalid"
    assert "unavailable in reconciled measurement frames" in resp["reason"]
    assert "NoSuchTable" not in resp["reason"]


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
