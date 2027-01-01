"""Phase 4 regression tests: deterministic measurement replay, safe retry compaction,
observability, stale-citation rejection, premature-synthesis diagnostics, and realistic
offline recovery without repeating previously satisfied mandatory measurements."""

from dataclasses import replace
from datetime import date, datetime, timezone
from decimal import Decimal
import json
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

import agents
import lib.validation as validation
import missions
from execution_backend import LocalExecBackend
from generated_modules.data_profiler import get_full_profile
from lib.frame_integrity import frame_digest
from lib.joins import JoinInstruction, run_join_plan
from lib.measurements import MeasurementSpec
from lib.population import Population
from lib.report_compiler import CompilationError, compile_report, draft_catalog, evidence_ref
from lib.validation import (
    Attempt, Evidence, InvalidRequest, ReplayTarget, check_claims, immutable_blocker, retry_review_context,
)
from schema import (
    AnalystDraft, BlockingFindingResolution, CriticalFinding, CriticReport, DraftObligation,
    MultiSheetStrategy, SheetAnalysisPlan, SpecialistType,
)
from test_mission_reliability import (  # noqa: F401
    draft_for, evidence_check_responses_for, obligations_for_prompt, run_route, runtime, sources,
)
from test_scalar_measurements import context, measure, pred, report_for
from test_validation_integrity import row_key


def _parse_retry_sections(prompt: str) -> tuple[dict, dict, list, dict]:
    """Extract (diagnostics, retry_context, repeat_specs, current_evidence) from a retry prompt."""
    diag_str = prompt.split("Previous decision and diagnostics:\n", 1)[1].split("\n\nPrevious attempt:\n", 1)[0]
    rctx_str = prompt.split("\n\nPrevious attempt:\n", 1)[1].split("\nMeasurements to repeat in this attempt: ", 1)[0]
    repeat_str = prompt.split("\nMeasurements to repeat in this attempt: ", 1)[1].split("\nCurrent evidence:\n", 1)[0]
    curr_str = prompt.split("\nCurrent evidence:\n", 1)[1]
    return json.loads(diag_str), json.loads(rctx_str), json.loads(repeat_str), json.loads(curr_str)


def _spy_measure_table(monkeypatch) -> list[dict]:
    """Observe actual agents.measure_table executions across direct calls and PydanticAI tool dispatches."""
    observed: list[dict] = []
    real_measure = agents.measure_table

    async def wrapped(ctx, table, missing_column=None, measurement=None, required=True):
        observed.append({
            "attempt_id": ctx.deps.evidence.attempt_id,
            "table": table,
            "missing_column": missing_column,
            "measurement": measurement,
            "required": required,
        })
        return await real_measure(ctx, table, missing_column=missing_column, measurement=measurement, required=required)

    monkeypatch.setattr(agents, "measure_table", wrapped)
    tool = agents.analyst_agent._function_toolset.tools["measure_table"]
    monkeypatch.setattr(tool.function_schema, "function", wrapped)
    return observed


# ---------------------------------------------------------------------------
# 1. Realistic FunctionModel offline integration: structural & Critic recovery
#    with ZERO repeated tool calls and NO fabricated tool messages
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("failure_mode", ["structural_unresolved", "critic_rejection"])
async def test_realistic_function_model_recovers_incrementally_without_repeating_measurements(
    failure_mode, tmp_path, runtime, monkeypatch,
):
    """End-to-end PydanticAI FunctionModel test (real tool execution, compilation, validation,
    Critic, and PPTX rendering): Attempt 2 reuses deterministically replayed measurements
    with zero repeated measure_table calls and issues only the newly required measurement."""
    df = pd.DataFrame({
        "order_id": [1, 2, 3, 4, 5, 6],
        "region": ["North", "North", "South", "South", "West", "West"],
        "sales": [100, 150, 200, 50, 300, 100],
        "profit": [25, 35, 60, 10, 90, 20],
        "returned": [False, True, False, False, True, False],
        "order_date": pd.to_datetime([
            "2024-01-15", "2024-03-20", "2024-06-10", "2024-08-05", "2024-10-12", "2024-11-30",
        ]),
    })
    xlsx_path = tmp_path / "Orders.xlsx"
    df.to_excel(xlsx_path, sheet_name="Orders", index=False)

    runtime.auto_obligations = False
    runtime.single.return_value.output = runtime.single.return_value.output.model_copy(update={
        "business_hypothesis": "Sales and margin differ across regions.",
        "primary_questions": [
            "What is total sales and profit margin?",
            "What is the return rate across orders?",
        ],
        "id_like_columns": ["order_id"],
        "excluded_from_profiling": ["order_id"],
        "correlation_columns": ["sales", "profit"],
    })

    # Track real PydanticAI tool calls, actual measure_table executions, and prompts per attempt.
    observed_measure_calls = _spy_measure_table(monkeypatch)
    attempt_prompts: list[str] = []
    attempt_ids: list[str] = []
    attempt_messages: list[list] = []
    state = {"attempt": 0, "step": 0, "refs": []}

    def model_respond(messages, info):
        if len(messages) == 1:
            state["attempt"] += 1
            state["step"] = 0
            state["refs"] = []
            prompt_text = messages[0].parts[-1].content
            attempt_prompts.append(prompt_text)
        attempt_idx = state["attempt"]
        step = state["step"]
        state["step"] += 1
        out_tool, = info.output_tools

        if attempt_idx == 1:
            # Attempt 1 executes 4 mandatory measurements (scalar, grouped, ratio, legacy),
            # but omits Q2's return-rate measurement (either marking Q2 unresolved or giving
            # inadequate evidence so Critic rejects).
            specs_a1 = [
                {"table": "Orders", "measurement": {"method": "sum", "column": "sales"}},
                {"table": "Orders", "measurement": {
                    "method": "ratio_of_sums", "numerator_column": "profit",
                    "denominator_column": "sales", "missing_policy": "complete_pairs",
                    "ratio_scale": "percent",
                    "grouping": {"columns": ["region"], "missing": "exclude"},
                }},
                {"table": "Orders", "measurement": {
                    "method": "sum", "column": "sales",
                    "filters": [{"column": "order_date", "op": "ge", "operands": [{"kind": "datetime", "value": "2024-06-01T00:00:00"}]}],
                }},
                {"table": "Orders", "missing_column": "returned"},
            ]
            if step > 0:
                last_ret = json.loads(messages[-1].parts[-1].content)
                if last_ret["report_refs"]:
                    state["refs"].append(last_ret["report_refs"][0])
            if step < len(specs_a1):
                return ModelResponse(parts=[ToolCallPart("measure_table", specs_a1[step])])
            refs = state["refs"]
            q2_status = "unresolved" if failure_mode == "structural_unresolved" else "answered"
            q2_refs = [] if failure_mode == "structural_unresolved" else [refs[3]]
            q2_summary = (
                "Return rate has not been measured yet."
                if failure_mode == "structural_unresolved"
                else f"Missingness check only [[{refs[3]}]]."
            )
            draft = AnalystDraft(
                selected_evidence=refs,
                obligations=[
                    DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[refs[0], refs[1]],
                                    summary=f"Total sales [[{refs[0]}]] and regional margins [[{refs[1]}]] show variation."),
                    DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[refs[0], refs[1], refs[2]],
                                    summary=f"Sales [[{refs[0]}]], second-half sales [[{refs[2]}]], and margins [[{refs[1]}]]."),
                    DraftObligation(obligation_id="Q2", status=q2_status, evidence_refs=q2_refs, summary=q2_summary),
                ],
                unsupported_claims=["Return rate pending."] if failure_mode == "structural_unresolved" else [],
                material_limitations=[],
                validation_notes=["Measured sales, margins, and missingness."],
                hypothesis_validation=f"Regional margins differ [[{refs[1]}]].",
                final_report_markdown=(
                    f"Total sales [[{refs[0]}]].\n"
                    f"Regional profit margin [[{refs[1]}]].\n"
                    f"Second-half sales [[{refs[2]}]].\n"
                    f"Returned column missing count [[{refs[3]}]]."
                ),
                charts=[],
            )
            return ModelResponse(parts=[ToolCallPart(out_tool.name, draft.model_dump())])

        # Attempt 2: DO NOT repeat any of Attempt 1's 4 measurements!
        # Read current refs from the retry context mapping and issue ONLY the 1 new measurement for Q2.
        if step == 0:
            new_args = {
                "table": "Orders",
                "measurement": {
                    "method": "event_rate",
                    "event": {"column": "returned", "op": "eq", "operands": [{"kind": "boolean", "value": "true"}]},
                    "denominator_policy": "known",
                },
            }
            return ModelResponse(parts=[ToolCallPart("measure_table", new_args)])

        q2_ret = json.loads(messages[-1].parts[-1].content)
        q2_ref = q2_ret["report_refs"][0]
        _, rctx, repeat, _ = _parse_retry_sections(attempt_prompts[-1])
        assert repeat == []
        rmap = rctx["historical_measurement_report_ref_to_current_ref"]
        replayed_refs = [rmap[old_ref] for old_ref in rctx["selected_evidence"]]
        all_refs = [*replayed_refs, q2_ref]
        draft = AnalystDraft(
            selected_evidence=all_refs,
            obligations=[
                DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[replayed_refs[0], replayed_refs[1]],
                                summary=f"Total sales [[{replayed_refs[0]}]] and regional margins [[{replayed_refs[1]}]] vary."),
                DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[replayed_refs[0], replayed_refs[1], replayed_refs[2]],
                                summary=f"Sales [[{replayed_refs[0]}]], second-half sales [[{replayed_refs[2]}]], and margins [[{replayed_refs[1]}]]."),
                DraftObligation(obligation_id="Q2", status="answered", evidence_refs=[q2_ref, replayed_refs[3]],
                                summary=f"Order return rate is verified by [[{q2_ref}]] with missingness [[{replayed_refs[3]}]]."),
            ],
            unsupported_claims=[],
            material_limitations=[],
            validation_notes=["Reused replayed measurements and measured return rate."],
            hypothesis_validation=f"Regional margins vary [[{replayed_refs[1]}]] alongside returns [[{q2_ref}]].",
            final_report_markdown=(
                f"Total sales [[{replayed_refs[0]}]].\n"
                f"Regional profit margin [[{replayed_refs[1]}]].\n"
                f"Second-half sales [[{replayed_refs[2]}]].\n"
                f"Returned column missing count [[{replayed_refs[3]}]].\n"
                f"Verified order return rate [[{q2_ref}]]."
            ),
            charts=[],
        )
        return ModelResponse(parts=[ToolCallPart(out_tool.name, draft.model_dump())])

    # Wire real PydanticAI Agent.run with FunctionModel (bypassing runtime's mocked analyst.run).
    real_run = type(agents.analyst_agent).run

    async def spying_run(prompt, *, deps):
        attempt_ids.append(deps.evidence.attempt_id)
        res = await real_run(agents.analyst_agent, prompt, deps=deps)
        attempt_messages.append(res.all_messages())
        return res

    monkeypatch.setattr(missions.analyst_agent, "run", spying_run)

    critic_calls = 0

    async def critic_run(prompt):
        nonlocal critic_calls
        critic_calls += 1
        if failure_mode == "critic_rejection" and critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.25,
                findings=[CriticalFinding(
                    finding_type="inadequate_obligation_evidence",
                    affected_insight="Q2",
                    reason="Missingness count does not measure return rate.",
                    severity="block",
                )],
                structural_failures=["Q2 lacks a verified return rate measurement."],
                revision_instructions="Measure the return event rate on Orders.",
            ))
        payload = json.loads(prompt)
        if failure_mode == "critic_rejection":
            res_req = payload["revision_resolution_request"]
            assert res_req["mode"] == "full_recovery"
            assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
            assert any(
                c.get("method") == "event_rate"
                for c in payload["cited_claims"]
            )
            return SimpleNamespace(output=CriticReport(
                approved=True, presentation_approved=True,
                score=0.88,
                findings=[],
                blocking_resolutions=[
                    BlockingFindingResolution(
                        finding_id="BF1",
                        resolved=True,
                        rationale="Attempt 2 measured the verified return event_rate on Orders for Q2.",
                    ),
                ],
            ))
        assert "revision_resolution_request" not in payload
        return SimpleNamespace(output=CriticReport(approved=True, presentation_approved=True, score=0.88, findings=[]))

    runtime.critic.side_effect = critic_run

    with agents.analyst_agent.override(model=FunctionModel(model_respond)):
        result = await missions.execute_analysis_mission(str(xlsx_path), "Orders")

    assert result["analysis_status"] == "completed", result["reason"]
    assert result["validation_status"] == "scoped_checks_passed"
    assert result["critic_decision"] == "approved"
    assert result["presentation_status"] == "generated"
    assert len(attempt_prompts) == 2 and len(attempt_ids) == 2

    # Actual observed measure_table executions: 4 in Attempt 1, ONLY 1 (Q2 event_rate) in Attempt 2!
    a1_calls = [c for c in observed_measure_calls if c["attempt_id"] == attempt_ids[0]]
    a2_calls = [c for c in observed_measure_calls if c["attempt_id"] == attempt_ids[1]]
    assert len(a1_calls) == 4 and len(a2_calls) == 1
    assert getattr(a2_calls[0]["measurement"], "method", None) == "event_rate" or (
        isinstance(a2_calls[0]["measurement"], dict) and a2_calls[0]["measurement"]["method"] == "event_rate"
    )

    # Verify NO fabricated tool calls exist in Attempt 2's PydanticAI message history.
    a2_tool_calls = [
        part for msg in attempt_messages[1] for part in msg.parts
        if isinstance(part, ToolCallPart) and part.tool_name == "measure_table"
    ]
    a2_tool_returns = [
        part for msg in attempt_messages[1] for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == "measure_table"
    ]
    assert len(a2_tool_calls) == 1 and len(a2_tool_returns) == 1

    # Verify observability in MissionResult and Critic review payload.
    assert len(result["measurement_replay"]) == 1
    replay_diag = result["measurement_replay"][0]
    assert replay_diag["attempt"] == 2
    assert replay_diag["replayed"] == 4
    assert replay_diag["computed"] == 4
    assert replay_diag["failed"] == 0 and replay_diag["undefined"] == 0
    assert replay_diag["source_incompatible"] == 0
    assert sorted(e["presentation"] for e in replay_diag["entries"]) == ["legacy", "typed", "typed", "typed"]
    assert all(e["origin"] == "replay" for e in replay_diag["entries"])

    critic_payload = json.loads(runtime.critic.await_args.args[0])
    all_projected_meas = [
        r for r in (*critic_payload["cited_claims"], *critic_payload.get("uncited_evidence", ()))
        if r.get("source") == "measurement"
    ]
    replayed_records = [r for r in all_projected_meas if r.get("origin") == "replay"]
    tool_records = [r for r in all_projected_meas if r.get("origin") == "tool"]
    assert len(replayed_records) == 4 and len(tool_records) == 1
    assert critic_payload["measurement_replay"] == replay_diag

    # Verify retry diagnostics surfaced Q2 in outstanding_obligations.
    diag2, rctx2, repeat2, _ = _parse_retry_sections(attempt_prompts[1])
    assert "Q2" in diag2["outstanding_obligations"]
    assert repeat2 == []
    assert rctx2["historical_evidence"] == {}
    assert "historical_measurement_evidence_to_current_id" not in rctx2
    assert "historical_profiler_evidence_to_current_id" not in rctx2
    assert len(rctx2["historical_measurement_report_ref_to_current_ref"]) == 5  # 3 typed + 1 legacy (:count, :percent)


# ---------------------------------------------------------------------------
# 2. All measurement types, temporal predicates, precision, legacy vs typed
#    coexistence, and multi-table joined-grain replay
# ---------------------------------------------------------------------------

async def test_replay_preserves_scalar_grouped_temporal_ratio_precision_and_legacy_semantics():
    """Recompute scalar, grouped, temporal (date + tz-aware datetime + nanosecond),
    ratio_of_sums, exact Decimal, and legacy count/percent measurements locally on trusted frames."""
    orders = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "cat": ["A", "A", "B", "B"],
        "revenue": pd.Series([Decimal("10000000000000000.01"), Decimal("20.00"), Decimal("50.00"), Decimal("30.00")], dtype=object),
        "cost": pd.Series([Decimal("10.00"), Decimal("5.00"), Decimal("25.00"), Decimal("15.00")], dtype=object),
        "flag": pd.array([True, None, False, True], dtype="boolean"),
        "order_date": pd.Series([date(2024, 1, 10), date(2024, 5, 15), date(2024, 8, 20), date(2024, 11, 5)], dtype=object),
        "event_ts": pd.to_datetime([
            "2024-01-10T10:00:00.123456789Z",
            "2024-05-15T10:00:00.000000000Z",
            "2024-08-20T10:00:00.000000000Z",
            "2024-11-05T10:00:00.000000000Z",
        ]),
    })
    details = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "region": ["East", "East", "West", "West"],
        "units": [10, 20, 5, 15],
    })
    frames = {"Orders": orders, "Details": details}
    join = JoinInstruction(
        left_sheet="Orders", right_sheet="Details", on_column="id", join_type="inner",
        expected_cardinality="one_to_one", result_name="Joined",
        purpose="Combine orders and details.", output_grain="left_row", preserve="all_left",
    )
    batch = run_join_plan(frames, [join])

    def build_attempt():
        deps = missions._execution_context({k: v.copy() for k, v in frames.items()}, LocalExecBackend())
        for name in ("Orders", "Details"):
            deps.evidence.source_fingerprints[name] = frame_digest(frames[name])
            deps.evidence.populations[name] = Population.loaded("sql", len(frames[name]))
        deps.evidence.join_audits.update(batch.audits)
        deps.evidence.source_fingerprints.update(batch.fingerprints)
        deps.bind_measurements(frames, deps.evidence)
        return Attempt(evidence=deps.evidence), deps

    att1, deps1 = build_attempt()
    ctx1 = SimpleNamespace(deps=deps1)

    # Execute diverse measurements in Attempt 1:
    m_dec = await measure(ctx1, "sum", table="Orders", column="revenue")
    m_date = await measure(ctx1, "filtered_count", table="Orders",
                           filters=[pred("order_date", "ge", "date", "2024-05-01")])
    m_ts = await measure(ctx1, "filtered_count", table="Orders",
                         filters=[pred("event_ts", "eq", "datetime", "2024-01-10T12:00:00.123456789+02:00")])
    m_rate = await measure(ctx1, "event_rate", table="Orders",
                           event=pred("flag", "eq", "boolean", "true"), denominator_policy="known")
    m_ratio = await measure(ctx1, "ratio_of_sums", table="Joined", population="joined_rows",
                            numerator_column="cost", denominator_column="revenue",
                            missing_policy="complete_pairs", ratio_scale="percent",
                            grouping={"columns": ["region"], "missing": "exclude",
                                      "comparison": {"operation": "percentage_points",
                                                     "baseline": [{"kind": "text", "value": "East"}],
                                                     "target": [{"kind": "text", "value": "West"}]}})
    # Coexisting legacy AND typed missing_count on the exact same column!
    m_legacy = json.loads(await agents.measure_table(ctx1, "Orders", "flag"))
    m_typed_missing = await measure(ctx1, "missing_count", table="Orders", column="flag")

    assert m_dec["result"]["value"] == "10000000000000100.01" and m_dec["result"]["precision"] == "exact"
    assert m_date["result"]["value"] == "3" and m_ts["result"]["value"] == "1"
    assert len(m_legacy["report_refs"]) == 2 and m_legacy["report_refs"][0].endswith(":count")
    assert len(m_typed_missing["report_refs"]) == 1 and not m_typed_missing["report_refs"][0].endswith(":count")

    # Mutate Attempt 1's exploration copy to prove replay reads trusted frames only.
    deps1.dfs["Orders"]["revenue"] = Decimal("0")

    att2, deps2 = build_attempt()
    targets, dups = att1.evidence.required_replay_targets()
    assert len(targets) == 7 and dups == 0
    summary = agents.replay_required_measurements(deps2, att2.evidence, targets, attempt_number=2)
    assert summary["replayed"] == 7 and summary["computed"] == 7 and summary["failed"] == 0

    rctx = retry_review_context(att1, att2)
    assert rctx["historical_evidence"] == {}
    id_map = rctx["historical_measurement_evidence_to_current_id"]
    ref_map = rctx["historical_measurement_report_ref_to_current_ref"]
    assert len(id_map) == 7

    # Fresh attempt-bound IDs and exact preservation of every measurement result and ref style.
    for old_resp in (m_dec, m_date, m_ts, m_rate, m_ratio, m_legacy, m_typed_missing):
        old_id = old_resp["evidence_id"]
        new_id = id_map[old_id]
        assert new_id != old_id
        old_rec, new_rec = att1.evidence.records[old_id], att2.evidence.records[new_id]
        assert new_rec.attempt_id == att2.evidence.attempt_id != old_rec.attempt_id
        assert new_rec.origin == "replay" and old_rec.origin == "tool"
        assert new_rec.spec == old_rec.spec and new_rec.result == old_rec.result
        assert new_rec.fingerprint == old_rec.fingerprint
        for old_ref in old_resp["report_refs"]:
            new_ref = ref_map[old_ref]
            assert new_ref != old_ref
            assert new_ref.split(":")[2:] == old_ref.split(":")[2:]

    # Legacy count/percent refs and typed bare ref remain completely disambiguated.
    assert ref_map[m_legacy["report_refs"][0]].endswith(":count")
    assert ref_map[m_legacy["report_refs"][1]].endswith(":percent")
    assert not ref_map[m_typed_missing["report_refs"][0]].endswith((":count", ":percent"))

    # Compile and independently verify a draft citing ALL 8 current refs (including both :count and :percent).
    all_current_refs = [ref_map[r] for resp in (m_dec, m_date, m_ts, m_rate, m_ratio, m_legacy, m_typed_missing) for r in resp["report_refs"]]
    draft = AnalystDraft(
        selected_evidence=all_current_refs,
        validation_notes=["All replayed measurements verified."],
        hypothesis_validation=f"Verified [[{all_current_refs[0]}]].",
        final_report_markdown=" ".join(f"[[{r}]]" for r in all_current_refs),
    )
    compiled = compile_report(draft, att2.evidence)
    assert not check_claims(compiled, att2.evidence, frames, att1.evidence.requested_measurements())


# ---------------------------------------------------------------------------
# 3. Previously corrected invalid requests vs outstanding ambiguous policies
# ---------------------------------------------------------------------------

async def test_replay_preserves_validated_corrections_and_never_auto_resolves_outstanding_policy(
    sources, runtime, monkeypatch,
):
    """Attempt 1 has:
      (a) one invalid request repaired with denominator_policy='known' (validated choice -> replayed),
      (b) one earlier measurement matching a repair_option of a SECOND invalid request left unrepaired
          (outstanding policy -> NEVER auto-resolved by replay!).
    Attempt 2 repairs the second invalid request; Attempt 3 replays BOTH validated choices with 0 tool calls."""
    observed = _spy_measure_table(monkeypatch)
    event1 = pred("amount", "gt", "integer", "2")
    event2 = pred("cost", "gt", "integer", "1")
    prompts: list[str] = []
    attempt_ids: list[str] = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        attempt_ids.append(deps.evidence.attempt_id)
        ctx = SimpleNamespace(deps=deps)
        n = len(prompts)
        if n == 1:
            # 1) Validated repair of event1 -> 'known'.
            bad1 = await measure(ctx, "event_rate", table="Sales", event=event1)
            assert bad1["status"] == "invalid"
            fix1 = await measure(ctx, "event_rate", table="Sales", event=event1, denominator_policy="known")
            assert fix1["status"] == "computed"
            # 2) Earlier measurement of event2 with 'all_eligible' BEFORE an uncorrected invalid event2 call.
            prior2 = await measure(ctx, "event_rate", table="Sales", event=event2, denominator_policy="all_eligible")
            assert prior2["status"] == "computed"
            bad2 = await measure(ctx, "event_rate", table="Sales", event=event2)
            assert bad2["status"] == "invalid" and len(bad2["allowed_corrections"]) == 2
            return SimpleNamespace(output=draft_for(fix1["report_refs"][0], "Attempt 1"))
        if n == 2:
            # Verify bad2 was NOT auto-resolved by replay of prior2!
            diag2, rctx2, _, curr2 = _parse_retry_sections(prompt)
            assert diag2["measurement_replay"]["unrepaired_invalid_skipped"] == 1
            assert len(diag2["unrepaired_invalid_requests"]) == 1
            assert "A required measurement request is invalid and has no matching correction." in diag2["check_failures"]
            unrepaired_entries = [v for v in rctx2["invalid_measurement_requests"].values() if v["corrected_by"] is None]
            assert len(unrepaired_entries) == 1
            # Repair bad2 now by explicitly choosing 'known' from allowed_corrections.
            chosen = next(opt for opt in unrepaired_entries[0]["allowed_corrections"] if opt["denominator_policy"] == "known")
            fix2 = json.loads(await agents.measure_table(ctx, "Sales", measurement=chosen))
            assert fix2["status"] == "computed"
            replayed_fix1 = rctx2["historical_measurement_report_ref_to_current_ref"][rctx2["selected_evidence"][0]]
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[replayed_fix1, fix2["report_refs"][0]],
                validation_notes=["Repaired second policy."],
                hypothesis_validation=f"Scoped [[{replayed_fix1}]].",
                final_report_markdown=f"First [[{replayed_fix1}]] and second [[{fix2['report_refs'][0]}]].",
            ))
        # Attempt 3 (after Critic rejection on Attempt 2): ZERO tool calls needed; both repairs replayed!
        diag3, rctx3, repeat3, _ = _parse_retry_sections(prompt)
        assert repeat3 == []
        assert diag3["measurement_replay"]["unrepaired_invalid_skipped"] == 0
        assert diag3["measurement_replay"]["computed"] == 3  # event1(known), event2(all_eligible), event2(known)
        rmap3 = rctx3["historical_measurement_report_ref_to_current_ref"]
        refs3 = [rmap3[r] for r in rctx3["selected_evidence"]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs3,
            validation_notes=["Revised narrative with replayed evidence."],
            hypothesis_validation=f"Scoped [[{refs3[0]}]].",
            final_report_markdown=f"Clarified first [[{refs3[0]}]] and second [[{refs3[1]}]].",
        ))

    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        return SimpleNamespace(output=CriticReport(
            approved=critic_calls > 1, presentation_approved=critic_calls > 1, score=0.85 if critic_calls > 1 else 0.3,
            findings=[], revision_instructions=None if critic_calls > 1 else "Clarify prose.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    counts_by_attempt = [sum(1 for c in observed if c["attempt_id"] == aid) for aid in attempt_ids]
    assert counts_by_attempt == [4, 1, 0]
    assert len(result["measurement_replay"]) == 2
    assert result["measurement_replay"][0]["unrepaired_invalid_skipped"] == 1
    assert result["measurement_replay"][1]["unrepaired_invalid_skipped"] == 0
    # Correction provenance explicitly links BOTH historical invalid requests to Attempt 3's replayed IDs.
    prov3 = result["measurement_replay"][1]["correction_provenance"]
    assert len(prov3) == 2
    for entry in prov3.values():
        assert entry["status"] == "computed"
        assert entry["original_corrected_by"] in entry["historical_evidence_ids"]
        assert entry["current_evidence_id"] != entry["original_corrected_by"]
        assert len(entry["current_report_refs"]) == 1


# ---------------------------------------------------------------------------
# 4. Required vs optional evidence
# ---------------------------------------------------------------------------

async def test_required_replayed_while_optional_not_replayed_and_preserved_in_history(sources, runtime):
    """Required measurements replay into Attempt 2; optional (required=False) measurements
    are NOT replayed (even when sharing the same spec as a required measurement!) and stay
    in historical_evidence so the Analyst can legitimately withdraw them."""
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        if len(prompts) == 1:
            req_sum = await measure(ctx, "sum", table="Sales", column="amount", required=True)
            opt_same = await measure(ctx, "sum", table="Sales", column="amount", required=False)
            opt_other = await measure(ctx, "mean", table="Sales", column="cost", required=False)
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[req_sum["report_refs"][0], opt_other["report_refs"][0]],
                obligations=obligations_for_prompt(prompt, [req_sum["report_refs"][0]]),
                validation_notes=["Measured required sum and optional checks."],
                hypothesis_validation=f"Sales total [[{req_sum['report_refs'][0]}]].",
                final_report_markdown=f"Total [[{req_sum['report_refs'][0]}]]. Optional [[{opt_other['report_refs'][0]}]].",
            ))
        _, rctx, repeat, curr = _parse_retry_sections(prompt)
        assert repeat == []
        # Only the 1 required measurement was replayed.
        replayed = [r for r in curr.get("measurements", []) if r["source"] == "measurement" and r["origin"] == "replay"]
        assert len(replayed) == 1 and replayed[0]["required"] is True
        # Both optional measurements remain in historical_evidence, unmatched and uncompacted.
        hist_opt = [r for r in rctx["historical_evidence"].values() if r["source"] == "measurement"]
        assert len(hist_opt) == 2 and all(r["required"] is False for r in hist_opt)
        # Compacted claim 1 (required sum) vs uncompacted claim 2 (optional mean cost).
        claims = rctx["report"]["claims"]
        assert "current_report_ref" in claims[0] and "result" not in claims[0]
        assert "result" in claims[1] and claims[1]["spec"]["method"] == "mean"
        # Recover with 0 tool calls by citing only the replayed required ref and withdrawing the optional finding.
        replayed_ref = claims[0]["current_report_ref"]
        return SimpleNamespace(output=draft_for(
            replayed_ref, "Verified sales total",
            obligations=obligations_for_prompt(prompt, [replayed_ref]),
        ))

    runtime.auto_obligations = False
    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        return SimpleNamespace(output=CriticReport(
            approved=critic_calls > 1, presentation_approved=critic_calls > 1, score=0.86 if critic_calls > 1 else 0.35,
            findings=[], revision_instructions=None if critic_calls > 1 else "Drop off-topic optional cost note.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 2 and critic_calls == 2


# ---------------------------------------------------------------------------
# 5. Duplicates & ambiguous reference mappings
# ---------------------------------------------------------------------------

async def test_duplicate_historical_requests_deduplicated_and_ambiguous_current_retained():
    frame = pd.DataFrame({"tag": ["01", "02"], "amount": [10, 20]})
    p1 = pred("tag", "in", "text", "02", "01", "01")
    p2 = pred("tag", "in", "text", "01", "02")
    q = pred("amount", "not_missing")

    ctx1 = context(frame, "Sales")
    # Two calls with different JSON spellings of the exact same canonical spec -> duplicates!
    r1 = await measure(ctx1, "sum", table="Sales", column="amount", filters=[p1, q])
    r2 = await measure(ctx1, "sum", table="Sales", column="amount", filters=[q, p2])
    assert r1["evidence_id"] != r2["evidence_id"]
    att1 = Attempt(evidence=ctx1.deps.evidence)

    targets, dups = att1.evidence.required_replay_targets()
    assert len(targets) == 1 and dups == 1

    # Replay once into Attempt 2 -> unambiguous replacement for BOTH duplicate historical records.
    ctx2 = context(frame, "Sales")
    att2 = Attempt(evidence=ctx2.deps.evidence)
    summary = agents.replay_required_measurements(
        ctx2.deps, att2.evidence, [*targets, *targets], attempt_number=2, duplicates_deduplicated=dups,
    )
    assert summary["replayed"] == 1 and summary["computed"] == 1
    assert summary["duplicates_deduplicated"] == 2  # 1 from Attempt 1 + 1 extra duplicate target

    rctx = retry_review_context(att1, att2)
    assert rctx["historical_evidence"] == {}
    id_map = rctx["historical_measurement_evidence_to_current_id"]
    ref_map = rctx["historical_measurement_report_ref_to_current_ref"]
    assert id_map[r1["evidence_id"]] == id_map[r2["evidence_id"]]
    assert ref_map[r1["report_refs"][0]] == ref_map[r2["report_refs"][0]]

    # Now introduce a SECOND identical record into Attempt 2 -> current match becomes ambiguous!
    await measure(ctx2, "sum", table="Sales", column="amount", filters=[q, p2])
    rctx_ambig = retry_review_context(att1, att2)
    assert rctx_ambig["historical_measurement_evidence_to_current_id"] == {}
    assert "historical_measurement_report_ref_to_current_ref" not in rctx_ambig
    assert r1["evidence_id"] in rctx_ambig["historical_evidence"]
    assert r2["evidence_id"] in rctx_ambig["historical_evidence"]


# ---------------------------------------------------------------------------
# 6. Changed source fingerprints, failed recomputation, and undefined replay
# ---------------------------------------------------------------------------

async def test_changed_source_fingerprint_fails_replay_terminates_and_blocks_compaction(sources, runtime, monkeypatch):
    """Mutating the trusted source frame between Attempt 1 and Attempt 2 fails replay with
    source_incompatible=1, stops via immutable_blocker without calling Analyst on Attempt 2,
    and never compacts historical records across mismatched fingerprints even if values match."""
    # Part A: retry_review_context with different source fingerprints but identical sum (2+5 == 3+4 == 7).
    ctx_a = context(pd.DataFrame({"amount": [2, 5]}), "Sales")
    ctx_b = context(pd.DataFrame({"amount": [3, 4]}), "Sales")
    ra = await measure(ctx_a, "sum", table="Sales", column="amount")
    rb = await measure(ctx_b, "sum", table="Sales", column="amount")
    assert ra["result"] == rb["result"]
    att_a = Attempt(evidence=ctx_a.deps.evidence, report=compile_report(draft_for(ra["report_refs"][0]), ctx_a.deps.evidence),
                    selected_evidence=(ra["report_refs"][0],))
    att_b = Attempt(evidence=ctx_b.deps.evidence)
    rctx = retry_review_context(att_a, att_b)
    assert rctx["historical_measurement_evidence_to_current_id"] == {}
    assert ra["evidence_id"] in rctx["historical_evidence"]
    assert "result" in rctx["report"]["claims"][0]  # claim NOT compacted across mismatched fingerprints!

    # Part B: live synthesis loop mutating trusted source frame strictly between Attempt 1 and Attempt 2 replay.
    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        return SimpleNamespace(output=draft_for(row["report_refs"][0], "Total"))

    async def critic(prompt):
        return SimpleNamespace(output=CriticReport(approved=False, score=0.3, findings=[], revision_instructions="Retry."))

    real_replay = missions.replay_required_measurements

    def mutate_before_replay(deps, ledger, targets, **kwargs):
        frame = deps.measurement_sources["Sales"].frame
        frame.loc[0, "amount"] = 3
        frame.loc[1, "amount"] = 4  # Same sum (7), different source rows & fingerprint!
        return real_replay(deps, ledger, targets, **kwargs)

    monkeypatch.setattr(missions, "replay_required_measurements", mutate_before_replay)
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    # Attempt 2 replay detects source incompatibility and terminates before calling Analyst a second time!
    assert runtime.analyst.await_count == 1
    assert runtime.critic.await_count == 1
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    assert "reconciled source population" in result["reason"]
    assert len(result["measurement_replay"]) == 1
    assert result["measurement_replay"][0]["failed"] == 1
    assert result["measurement_replay"][0]["source_incompatible"] == 1


async def test_attempt1_exception_preserves_completed_measurements_for_attempt2_replay(sources, runtime):
    """If Attempt 1 fails with an exception after executing valid mandatory measurements,
    Attempt 2 deterministically replays them and recovers incrementally."""
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        if len(prompts) == 1:
            await measure(ctx, "sum", table="Sales", column="amount")
            await measure(ctx, "mean", table="Sales", column="cost")
            raise RuntimeError("Simulated mid-attempt model transport error.")
        diag2, rctx2, repeat2, curr2 = _parse_retry_sections(prompt)
        assert diag2["failure"] == "Analyst failed on attempt 1."
        assert diag2["measurement_replay"]["replayed"] == 2
        assert diag2["measurement_replay"]["computed"] == 2
        assert repeat2 == []
        assert rctx2["historical_evidence"] == {}
        replayed_refs = [
            ref for rec in curr2.get("measurements", [])
            if rec["source"] == "measurement" and rec["origin"] == "replay"
            for ref in rec["report_refs"]
        ]
        assert len(replayed_refs) == 2
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=replayed_refs,
            validation_notes=["Recovered from Attempt 1 error using replayed measurements."],
            hypothesis_validation=f"Assessed [[{replayed_refs[0]}]].",
            final_report_markdown=f"Sum [[{replayed_refs[0]}]] and mean [[{replayed_refs[1]}]].",
        ))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 2
    assert result["presentation_status"] == "generated", result["reason"]
    assert result["measurement_replay"][0]["computed"] == 2


async def test_failed_replay_is_observable_uncompacted_and_transient_failure_can_recover(sources, runtime, monkeypatch):
    """If a measurement fails on Attempt 1 and fails replay on Attempt 2 (transient error),
    it is reported in diagnostics and Measurements to repeat, NOT compacted out of historical_evidence,
    and a subsequent tool call in Attempt 2 can still recover."""
    real_calculate = agents.calculate
    calls = {"sum": 0}

    def flaky(spec, frame, audit=None):
        if spec.method == "sum":
            calls["sum"] += 1
            if calls["sum"] <= 2:  # Fail on Attempt 1 tool call AND Attempt 2 replay; succeed on Attempt 2 tool call!
                raise ValueError("Transient compute failure.")
        return real_calculate(spec, frame, audit)

    monkeypatch.setattr(agents, "calculate", flaky)
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        if len(prompts) == 2:
            diag2, rctx2, repeat2, curr2 = _parse_retry_sections(prompt)
            assert diag2["measurement_replay"]["failed"] == 1
            assert len(diag2["measurement_replay"]["non_computed_entries"]) == 1
            assert any(spec["method"] == "sum" for spec in repeat2)
            assert any(r["status"] == "failed" for r in rctx2["historical_evidence"].values())
            assert any(r["origin"] == "replay" and r["status"] == "failed" for r in curr2.get("measurements", []))
        row = await measure(ctx, "sum", table="Sales", column="amount")
        ref = row["report_refs"][0] if row["status"] == "computed" else evidence_ref(row_key(deps))
        return SimpleNamespace(output=draft_for(ref, "Total"))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert calls["sum"] == 3
    assert result["presentation_status"] == "generated", result["reason"]
    assert result["measurement_replay"][0]["failed"] == 1


async def test_replay_distinguishes_malformed_spec_source_incompatibility_calculation_failure_and_undefined(monkeypatch):
    """Explicitly distinguish malformed specs, incompatible/missing source provenance,
    calculation failures, and undefined results on deterministic replay."""
    frame = pd.DataFrame({"team": ["A", "B"], "cost": [3, 1], "base": [6, 0]})
    fp_actual = frame_digest(frame)
    ctx = context(frame, "Sales")
    ratio_spec = MeasurementSpec.model_validate({
        "table": "Sales", "method": "ratio_of_sums",
        "numerator_column": "cost", "denominator_column": "base",
        "missing_policy": "complete_pairs", "ratio_scale": "percent",
        "grouping": {"columns": ["team"], "missing": "exclude"},
    })
    sum_cost = MeasurementSpec.model_validate({"table": "Sales", "method": "sum", "column": "cost"})
    sum_absent = MeasurementSpec.model_validate({"table": "Sales", "method": "sum", "column": "absent"})

    # 1a) Malformed JSON spec -> malformed_specs=1, exact immutable blocker message.
    bad_json_ctx = context(frame, "Sales")
    bad_json_summary = agents.replay_required_measurements(
        bad_json_ctx.deps, bad_json_ctx.deps.evidence,
        (ReplayTarget("{not-valid-json", False, source_fingerprint=fp_actual),),
        attempt_number=2,
    )
    assert bad_json_summary["failed"] == 1
    assert bad_json_summary["malformed_specs"] == 1
    assert bad_json_summary["source_incompatible"] == 0
    assert bad_json_summary["calculation_failed"] == 0
    assert bad_json_summary["entries"][0]["failure_kind"] == "malformed_spec"
    assert bad_json_summary["entries"][0]["source_compatible"] is True
    assert immutable_blocker(bad_json_ctx.deps.evidence, bad_json_ctx.frames, set()) == (
        "Invalid measurement specification for replay."
    )

    # 1b) Malformed legacy spec (non-missing_count marked legacy=True) -> malformed_specs=1, exact blocker.
    bad_leg_ctx = context(frame, "Sales")
    bad_leg_summary = agents.replay_required_measurements(
        bad_leg_ctx.deps, bad_leg_ctx.deps.evidence,
        (ReplayTarget(ratio_spec.model_dump_json(), True, source_fingerprint=fp_actual),),
        attempt_number=2,
    )
    assert bad_leg_summary["failed"] == 1
    assert bad_leg_summary["malformed_specs"] == 1
    assert bad_leg_summary["source_incompatible"] == 0
    assert bad_leg_summary["calculation_failed"] == 0
    assert bad_leg_summary["entries"][0]["failure_kind"] == "malformed_spec"
    assert bad_leg_summary["entries"][0]["source_compatible"] is True
    assert immutable_blocker(bad_leg_ctx.deps.evidence, bad_leg_ctx.frames, set()) == (
        "Invalid legacy count specification for replay."
    )

    # 2a) Mismatched historical source fingerprint against an internally consistent replacement frame
    # producing the identical sum (2+2 == 3+1 == 4) -> source_incompatible=1, exact blocker.
    replacement = pd.DataFrame({"team": ["A", "B"], "cost": [2, 2], "base": [6, 0]})
    fp_replacement = frame_digest(replacement)
    assert fp_replacement != fp_actual
    mismatch_ctx = context(replacement, "Sales")
    mismatch_summary = agents.replay_required_measurements(
        mismatch_ctx.deps, mismatch_ctx.deps.evidence,
        (ReplayTarget(sum_cost.model_dump_json(), False, source_fingerprint=fp_actual),),
        attempt_number=2,
    )
    assert mismatch_summary["failed"] == 1
    assert mismatch_summary["source_incompatible"] == 1
    assert mismatch_summary["malformed_specs"] == 0
    assert mismatch_summary["calculation_failed"] == 0
    assert mismatch_summary["entries"][0]["failure_kind"] == "source_incompatible"
    assert mismatch_summary["entries"][0]["source_compatible"] is False
    assert mismatch_summary["entries"][0]["reason"] == (
        "Source fingerprint differs from the historical measurement provenance."
    )
    assert immutable_blocker(mismatch_ctx.deps.evidence, mismatch_ctx.frames, set()) == (
        "Source fingerprint differs from the historical measurement provenance."
    )

    # 2b) Missing historical source provenance -> source_incompatible=1, exact blocker.
    missing_fp_ctx = context(replacement, "Sales")
    missing_fp_summary = agents.replay_required_measurements(
        missing_fp_ctx.deps, missing_fp_ctx.deps.evidence,
        (ReplayTarget(sum_cost.model_dump_json(), False, source_fingerprint=None),),
        attempt_number=2,
    )
    assert missing_fp_summary["failed"] == 1
    assert missing_fp_summary["source_incompatible"] == 1
    assert missing_fp_summary["malformed_specs"] == 0
    assert missing_fp_summary["calculation_failed"] == 0
    assert missing_fp_summary["entries"][0]["failure_kind"] == "source_incompatible"
    assert missing_fp_summary["entries"][0]["source_compatible"] is False
    assert missing_fp_summary["entries"][0]["reason"] == (
        "Historical source provenance is missing for replay."
    )
    assert immutable_blocker(missing_fp_ctx.deps.evidence, missing_fp_ctx.frames, set()) == (
        "Historical source provenance is missing for replay."
    )

    # 3a) Transient calculation failure on compatible source -> calculation_failed=1, NOT source_incompatible, NOT immutable!
    real_calculate = agents.calculate
    monkeypatch.setattr(
        agents, "calculate",
        lambda spec, frm, audit=None: (_ for _ in ()).throw(ValueError("Transient compute error."))
        if spec == sum_cost else real_calculate(spec, frm, audit),
    )
    calc_ctx = context(frame, "Sales")
    calc_summary = agents.replay_required_measurements(
        calc_ctx.deps, calc_ctx.deps.evidence,
        (ReplayTarget(sum_cost.model_dump_json(), False, source_fingerprint=fp_actual),),
        attempt_number=2,
    )
    monkeypatch.setattr(agents, "calculate", real_calculate)
    assert calc_summary["failed"] == 1
    assert calc_summary["calculation_failed"] == 1
    assert calc_summary["source_incompatible"] == 0
    assert calc_summary["malformed_specs"] == 0
    assert calc_summary["entries"][0]["failure_kind"] == "calculation_failed"
    assert calc_summary["entries"][0]["source_compatible"] is True
    assert immutable_blocker(calc_ctx.deps.evidence, calc_ctx.frames, set()) is None

    # 3b) Absent column on intact compatible source -> calculation_failed=1 AND deterministically immutable!
    absent_ctx = context(frame, "Sales")
    absent_summary = agents.replay_required_measurements(
        absent_ctx.deps, absent_ctx.deps.evidence,
        (ReplayTarget(sum_absent.model_dump_json(), False, source_fingerprint=fp_actual),),
        attempt_number=2,
    )
    assert absent_summary["failed"] == 1 and absent_summary["calculation_failed"] == 1
    assert immutable_blocker(absent_ctx.deps.evidence, absent_ctx.frames, set()).startswith(
        "Required measurement failed (Sales [analytical rows]: sum(absent))"
    )

    # 4) Narrow zero-denominator undefined ratio -> undefined=1, never compacted into a citable ref.
    undef_target = ReplayTarget(ratio_spec.model_dump_json(), False, source_fingerprint=fp_actual)
    undef_summary = agents.replay_required_measurements(ctx.deps, ctx.deps.evidence, (undef_target,), attempt_number=2)
    assert undef_summary["replayed"] == 1 and undef_summary["undefined"] == 1 and undef_summary["failed"] == 0
    att1 = Attempt(evidence=ctx.deps.evidence)
    ctx2 = context(frame, "Sales")
    agents.replay_required_measurements(ctx2.deps, ctx2.deps.evidence, (undef_target,), attempt_number=3)
    rctx = retry_review_context(att1, Attempt(evidence=ctx2.deps.evidence))
    assert rctx["historical_measurement_evidence_to_current_id"] == {}
    assert any(r["status"] == "undefined" for r in rctx["historical_evidence"].values())


async def test_internally_consistent_replacement_source_with_identical_numeric_result_fails_closed(
    sources, runtime, monkeypatch,
):
    """Swapping BOTH the trusted frame and its reconciled source_fingerprints between Attempt 1 and
    Attempt 2 with a different dataset yielding the exact same sum (2+5 == 3+4 == 7) MUST fail
    closed on replay with source_incompatible=1 before calling Analyst or Critic on Attempt 2."""
    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        return SimpleNamespace(output=draft_for(row["report_refs"][0], "Total"))

    async def critic(prompt):
        return SimpleNamespace(output=CriticReport(approved=False, score=0.3, findings=[], revision_instructions="Retry."))

    real_replay = missions.replay_required_measurements

    def swap_to_consistent_replacement(deps, ledger, targets, **kwargs):
        replacement = pd.DataFrame({"id": [1, 2], "amount": [3, 4], "cost": [1, 4]})
        new_fp = frame_digest(replacement)
        # Rebind BOTH the trusted frame and the current attempt's fingerprints so the new source is
        # internally consistent, yet disagrees with the historical ReplayTarget.source_fingerprint!
        orig_frame = deps.measurement_sources["Sales"].frame
        orig_frame.loc[:, :] = replacement
        ledger.source_fingerprints["Sales"] = new_fp
        deps.bind_measurements({"Sales": orig_frame}, ledger)
        return real_replay(deps, ledger, targets, **kwargs)

    monkeypatch.setattr(missions, "replay_required_measurements", swap_to_consistent_replacement)
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 1
    assert runtime.critic.await_count == 1
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    assert result["reason"] == "Source fingerprint differs from the historical measurement provenance."
    assert len(result["measurement_replay"]) == 1
    replay_diag = result["measurement_replay"][0]
    assert replay_diag["source_incompatible"] == 1
    assert replay_diag["malformed_specs"] == 0
    assert replay_diag["calculation_failed"] == 0
    assert replay_diag["entries"][0]["failure_kind"] == "source_incompatible"


# ---------------------------------------------------------------------------
# 7. Multi-table & SQL incremental recovery + stale citation rejection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("route", ["csv", "multi", "sql"])
async def test_single_multi_and_sql_routes_recover_and_reject_stale_measurement_citations(
    route, sources, runtime, monkeypatch,
):
    """Attempt 1 computes source (and joined for multi/sql) measurements and fails Critic.
    Attempt 2 attempts to cite Attempt 1's stale measurement ref -> rejected by compiler!
    Attempt 3 cites Attempt 3's fresh replayed ref(s) with 0 observed measure_table calls -> approved & published!"""
    observed = _spy_measure_table(monkeypatch)
    stale_ref = None
    attempt_ids: list[str] = []

    async def analyst(prompt, *, deps):
        nonlocal stale_ref
        attempt_ids.append(deps.evidence.attempt_id)
        ctx = SimpleNamespace(deps=deps)
        if runtime.analyst.await_count == 1:
            m1 = await measure(ctx, "sum", table="Sales", column="amount")
            refs = [m1["report_refs"][0]]
            stale_ref = refs[0]
            if route in {"multi", "sql"}:
                m2 = await measure(ctx, "sum", table="Joined sales", population="joined_rows", column="amount")
                refs.append(m2["report_refs"][0])
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=refs,
                validation_notes=["Initial measurements."],
                hypothesis_validation=f"Scoped [[{refs[0]}]].",
                final_report_markdown=" ".join(f"Measured [[{r}]]" for r in refs),
            ))
        if runtime.analyst.await_count == 2:
            # Attempt 2 illegally cites Attempt 1's stale historical measurement ref!
            return SimpleNamespace(output=draft_for(stale_ref, "Stale citation"))
        # Attempt 3 maps from Attempt 3's Current evidence directly with ZERO tool calls.
        diag3, _, repeat3, curr3 = _parse_retry_sections(prompt)
        assert repeat3 == []
        assert "Selection lacks matching current aggregate evidence." in diag3["check_failures"]
        replayed_refs = [
            ref for rec in curr3.get("measurements", [])
            if rec["source"] == "measurement" and rec["origin"] == "replay"
            for ref in rec["report_refs"]
        ]
        assert len(replayed_refs) == (2 if route in {"multi", "sql"} else 1)
        assert stale_ref not in replayed_refs
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=replayed_refs,
            validation_notes=["Used freshly replayed evidence."],
            hypothesis_validation=f"Scoped [[{replayed_refs[0]}]].",
            final_report_markdown=" ".join(f"Verified [[{r}]]" for r in replayed_refs),
        ))

    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        return SimpleNamespace(output=CriticReport(
            approved=critic_calls > 1, presentation_approved=critic_calls > 1, score=0.84 if critic_calls > 1 else 0.3,
            findings=[], revision_instructions=None if critic_calls > 1 else "Refine conclusion.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route(route, sources)
    assert runtime.analyst.await_count == 3 and len(attempt_ids) == 3
    assert critic_calls == 2  # Attempt 2 (stale citation) NEVER reached Critic!
    expected_a1 = 2 if route in {"multi", "sql"} else 1
    assert [sum(1 for c in observed if c["attempt_id"] == aid) for aid in attempt_ids] == [expected_a1, 0, 0]
    assert result["presentation_status"] == "generated", result["reason"]
    assert len(result["measurement_replay"]) == 2


# ---------------------------------------------------------------------------
# 8. Continued enforcement of independent verification, digest binding,
#    and premature-synthesis / tool-discoverability contracts
# ---------------------------------------------------------------------------

async def test_replayed_evidence_remains_subject_to_independent_recomputation_and_digest_binding(sources, runtime, monkeypatch):
    """Tampering with a replayed record's value is caught by check_claims independent recomputation,
    and mutating replay_summary invalidates Attempt.digest() / paired_decision()."""
    calculate_spy = Mock(wraps=validation.calculate)
    monkeypatch.setattr(validation, "calculate", calculate_spy)

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        if runtime.analyst.await_count == 1:
            row = await measure(ctx, "sum", table="Sales", column="amount")
            return SimpleNamespace(output=draft_for(row["report_refs"][0], "Total"))
        _, rctx, _, _ = _parse_retry_sections(prompt)
        ref = rctx["historical_measurement_report_ref_to_current_ref"][rctx["selected_evidence"][0]]
        return SimpleNamespace(output=draft_for(ref, "Revised total"))

    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        return SimpleNamespace(output=CriticReport(approved=critic_calls > 1, presentation_approved=critic_calls > 1, score=0.85 if critic_calls > 1 else 0.3, findings=[]))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated"
    # validation.calculate independently recomputed sum(amount) on BOTH Attempt 1 and Attempt 2!
    assert [c.args[0].method for c in calculate_spy.call_args_list].count("sum") == 2

    attempt = runtime.validate.call_args.args[0]
    assert attempt.paired_decision() is not None
    # Mutating replay_summary invalidates the Critic digest binding.
    original_summary = attempt.replay_summary
    attempt.replay_summary = {**original_summary, "replayed": 99}
    assert attempt.paired_decision() is None
    assert attempt.publication_blocker() == "No Critic decision is bound to the current report and evidence."
    attempt.replay_summary = original_summary
    assert attempt.publication_blocker() is None

    # Tampering with a replayed record's stored result fails check_claims independent verification.
    replayed_key = next(k for k, r in attempt.evidence.records.items() if r.origin == "replay")
    rec = attempt.evidence.records[replayed_key]
    bad_res = rec.result.model_copy(update={"value": "999"})
    attempt.evidence.records[replayed_key] = replace(rec, result=bad_res)
    tampered_issues = check_claims(attempt.report, attempt.evidence, runtime.validate.call_args.args[2],
                                   attempt.evidence.requested_measurements(), obligations=attempt.obligations)
    assert "A required scalar measurement differs from its specification or source." in tampered_issues
    assert "Claim 1 differs from the current verified scalar measurement." in tampered_issues


async def test_non_dict_measurement_gives_clear_diagnostic_and_prompts_document_replay_and_stats_rules():
    ctx = context(pd.DataFrame({"amount": [1, 2]}), "Sales")
    bad = json.loads(await agents.measure_table(ctx, "Sales", measurement='{"method":"sum","column":"amount"}'))
    assert bad["status"] == "invalid" and "JSON object" in bad["reason"]

    tool_doc = agents.analyst_agent._function_toolset.tools["measure_table"].description
    assert "deterministically replayed" in tool_doc and "profiler" in tool_doc
    assert "single population" in tool_doc
    retry_prompt = agents.load_prompt("analyst_retry")
    assert 'origin="replay"' in retry_prompt and "profiler evidence" in retry_prompt
    assert "Do NOT repeat satisfied measurements" in retry_prompt
    synth_prompt = agents.load_prompt("analyst_synthesis")
    assert "verified measure_table calls in this attempt" not in synth_prompt
    assert "deterministically replayed" in synth_prompt and "profiler evidence" in synth_prompt
    assert "optional (required=false) measurements cannot back mandatory obligations" in synth_prompt
    assert "do not support" in synth_prompt and "grouping" in synth_prompt
    critic_prompt = agents.load_prompt("critic_auditor")
    assert 'origin="profiler"' in critic_prompt and 'origin="replay"' in critic_prompt and 'origin="tool"' in critic_prompt


# ---------------------------------------------------------------------------
# 9. Measured retry-context size comparison (Run-11-style 13-measurement mission)
# ---------------------------------------------------------------------------

async def test_measured_retry_context_size_before_and_after_phase4(tmp_path, runtime, monkeypatch, capsys):
    """Compare Attempt 2 retry prompt size BEFORE Phase 4 (no replay, uncompacted measurement
    history + uncompacted report.claims + 13 Measurements to repeat) vs AFTER Phase 4
    (deterministic replay + compacted retry context + empty Measurements to repeat + 0 repeated calls)."""
    rows = [
        {
            "order_id": i + 1,
            "category": f"Category_{i % 10}",
            "region": ["North", "South", "East", "West"][i % 4],
            "sales": 100 + (i * 17) % 500,
            "profit": 20 + (i * 13) % 150,
            "qty": 1 + (i % 8),
            "returned": (i % 7 == 0),
            "order_date": f"2024-{(i % 12) + 1:02d}-15",
        }
        for i in range(120)
    ]
    df = pd.DataFrame(rows)
    df["order_date"] = pd.to_datetime(df["order_date"])
    deps = missions._execution_context({"Orders": df.copy()}, LocalExecBackend())
    deps.evidence.source_fingerprints["Orders"] = frame_digest(df)
    deps.evidence.populations["Orders"] = Population.loaded("csv", len(df))
    plan = SheetAnalysisPlan(
        sheet_name="Orders", should_profile=True, primary_focus="Orders",
        id_like_columns=["order_id"], excluded_from_profiling=[],
        correlation_columns=["sales", "profit", "qty"],
    )
    strategy = MultiSheetStrategy(
        business_hypothesis="Profitability varies across categories and regions.",
        primary_questions=[
            "Which categories drive sales and profit?",
            "How do return rates differ by region?",
            "What is the overall margin ratio?",
        ],
        reasoning="Analyze sales, margins, and returns.",
        analysis_mode="separate",
        per_sheet_plans=[plan],
        joins_to_execute=[],
        cross_sheet_hypothesis="",
        specialist_type=SpecialistType.RETAIL,
    )
    profiles = {"Orders": get_full_profile(df)}
    specs = [
        ("typed", {"method": "sum", "column": "sales"}),
        ("typed", {"method": "sum", "column": "profit"}),
        ("typed", {"method": "mean", "column": "sales"}),
        ("typed", {"method": "median", "column": "profit"}),
        ("typed", {"method": "std_sample", "column": "sales"}),
        ("typed", {"method": "pearson", "column": "sales", "second_column": "profit"}),
        ("typed", {"method": "ratio_of_sums", "numerator_column": "profit", "denominator_column": "sales",
                   "missing_policy": "complete_pairs", "ratio_scale": "percent"}),
        ("typed", {"method": "sum", "column": "sales",
                   "grouping": {"columns": ["category"], "missing": "exclude", "view": "pareto", "limit": 10}}),
        ("typed", {"method": "ratio_of_sums", "numerator_column": "profit", "denominator_column": "sales",
                   "missing_policy": "complete_pairs", "ratio_scale": "percent",
                   "grouping": {"columns": ["category"], "missing": "exclude", "limit": 10}}),
        ("typed", {"method": "event_rate",
                   "event": pred("returned", "eq", "boolean", "true"),
                   "denominator_policy": "known",
                   "grouping": {"columns": ["region"], "missing": "exclude",
                                "comparison": {"operation": "percentage_points",
                                               "baseline": [{"kind": "text", "value": "East"}],
                                               "target": [{"kind": "text", "value": "West"}]}}}),
        ("typed", {"method": "sum", "column": "sales",
                   "filters": [pred("order_date", "ge", "datetime", "2024-07-01T00:00:00")]}),
        ("typed", {"method": "sum", "column": "qty",
                   "grouping": {"columns": ["region"], "missing": "exclude", "view": "contribution", "limit": 7}}),
        ("legacy", "returned"),
    ]

    observed = _spy_measure_table(monkeypatch)
    captured_prompts: list[str] = []
    captured_attempt_ids: list[str] = []
    captured_attempts: list[Attempt] = []

    async def analyst(prompt, *, deps):
        captured_prompts.append(prompt)
        captured_attempt_ids.append(deps.evidence.attempt_id)
        ctx = SimpleNamespace(deps=deps)
        if len(captured_prompts) == 1:
            refs = []
            for kind, arg in specs:
                res = json.loads(
                    await agents.measure_table(ctx, "Orders", arg)
                    if kind == "legacy"
                    else await agents.measure_table(ctx, "Orders", measurement=arg)
                )
                refs.append(res["report_refs"][0])
        else:
            _, rctx, repeat, _ = _parse_retry_sections(prompt)
            assert repeat == []
            rmap = rctx["historical_measurement_report_ref_to_current_ref"]
            refs = [rmap[r] for r in rctx["selected_evidence"]]
        obs = [
            DraftObligation(obligation_id=o, status="answered", evidence_refs=refs[:2],
                            summary=f"Verified [[{refs[0]}]] and [[{refs[1]}]].")
            for o in ("H_business", "Q1", "Q2", "Q3")
        ]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs, obligations=obs,
            validation_notes=["Verified all thirteen measurements."],
            hypothesis_validation=f"Assessed [[{refs[0]}]].",
            final_report_markdown="\n".join(f"- Finding [[{r}]]" for r in refs),
        ))

    orig_validate = missions._validate_candidate

    def spy_validate(attempt, *args, **kwargs):
        orig_validate(attempt, *args, **kwargs)
        captured_attempts.append(attempt)

    monkeypatch.setattr(missions, "_validate_candidate", spy_validate)
    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        return SimpleNamespace(output=CriticReport(
            approved=critic_calls > 1, score=0.88 if critic_calls > 1 else 0.35,
            findings=[], revision_instructions=None if critic_calls > 1 else "Sharpen business implications.",
            evidence_check_responses=evidence_check_responses_for(payload),
        ))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    final_attempt = await missions._shared_phase5_synthesis(deps, profiles, strategy)
    assert final_attempt.publication_blocker() is None
    # Verify actual observed measure_table calls: 13 in Attempt 1, 0 in Attempt 2!
    a1_actual = sum(1 for c in observed if c["attempt_id"] == captured_attempt_ids[0])
    a2_actual = sum(1 for c in observed if c["attempt_id"] == captured_attempt_ids[1])
    assert a1_actual == 13 and a2_actual == 0

    # Compare complete initial retry prompt sizes (characters and UTF-8 bytes, distinct from model tokens)
    # against an equivalent profiler-only non-replay retry context on the same Attempt 1 state.
    att1, att2 = captured_attempts[0], captured_attempts[1]
    att2_profiler_only = Attempt(
        primary_questions=att2.primary_questions,
        business_hypothesis=att2.business_hypothesis,
        cross_sheet_hypothesis=att2.cross_sheet_hypothesis,
        analysis_mode=att2.analysis_mode,
    )
    att2_profiler_only.evidence.populations = att2.evidence.populations.copy()
    att2_profiler_only.evidence.source_fingerprints = att2.evidence.source_fingerprints.copy()
    att2_profiler_only.evidence.add_profiles(profiles, {"Orders": df})

    before_rctx = retry_review_context(att1, att2_profiler_only)
    before_repeat = [json.loads(k) for k in sorted(att1.evidence.requested_measurements())]
    before_curr = draft_catalog(att2_profiler_only.evidence)

    _, after_rctx, after_repeat, after_curr = _parse_retry_sections(captured_prompts[1])

    before_rctx_chars = len(json.dumps(before_rctx))
    after_rctx_chars = len(json.dumps(after_rctx))
    before_sections_chars = before_rctx_chars + len(json.dumps(before_repeat)) + len(json.dumps(before_curr))
    after_sections_chars = after_rctx_chars + len(json.dumps(after_repeat)) + len(json.dumps(after_curr))
    full_a1_chars, full_a1_bytes = len(captured_prompts[0]), len(captured_prompts[0].encode("utf-8"))
    full_a2_chars, full_a2_bytes = len(captured_prompts[1]), len(captured_prompts[1].encode("utf-8"))

    with capsys.disabled():
        print(
            f"\nPHASE4-13MEAS full_prompts (chars/bytes): attempt1={full_a1_chars}/{full_a1_bytes} "
            f"attempt2={full_a2_chars}/{full_a2_bytes} actual_tool_calls=({a1_actual}, {a2_actual})"
        )
        print(
            f"PHASE4-13MEAS retry_context (chars): before={before_rctx_chars} after={after_rctx_chars} "
            f"saved={before_rctx_chars - after_rctx_chars} ({100 * (before_rctx_chars - after_rctx_chars) / before_rctx_chars:.1f}%)"
        )
        print(
            f"PHASE4-13MEAS retry+repeat+current (chars): before={before_sections_chars} after={after_sections_chars} "
            f"saved={before_sections_chars - after_sections_chars} "
            f"({100 * (before_sections_chars - after_sections_chars) / before_sections_chars:.1f}%)"
        )

    assert after_rctx_chars < before_rctx_chars
    assert after_sections_chars < before_sections_chars
    assert len(after_repeat) == 0 and len(before_repeat) == 13
    assert len(after_rctx["historical_evidence"]) == 0
    assert len(before_rctx["historical_evidence"]) == 13


# ---------------------------------------------------------------------------
# 10. Additional adversarial & multi-table FunctionModel integration checks
# ---------------------------------------------------------------------------

async def test_multi_table_function_model_recovers_after_compilation_error_and_critic_gate(
    tmp_path, runtime, monkeypatch,
):
    """Multi-table Excel mission (analysis_mode='both') with real FunctionModel:
    - Attempt 1 runs 2 source-grain + 1 joined-grain measurements, then triggers a CompilationError
      while leaving H_cross_sheet unresolved.
    - Attempt 2 reuses all 3 replayed measurements (0 repeated calls), adds 1 new joined-grain
      grouped measurement for H_cross_sheet, passes Critic, and publishes PPTX."""
    wb = tmp_path / "RetailMulti.xlsx"
    with pd.ExcelWriter(wb) as writer:
        pd.DataFrame({"id": [1, 2, 3, 4], "sales": [100, 200, 150, 50], "cost": [60, 110, 90, 20]}).to_excel(
            writer, sheet_name="Sales", index=False,
        )
        pd.DataFrame({"id": [1, 2, 3, 4], "region": ["North", "North", "South", "South"]}).to_excel(
            writer, sheet_name="Regions", index=False,
        )

    runtime.auto_obligations = False
    runtime.multi.return_value.output = MultiSheetStrategy(
        business_hypothesis="Sales exceed cost across orders.",
        primary_questions=["What are total sales and total cost?"],
        reasoning="Join Sales and Regions on id.",
        analysis_mode="both",
        per_sheet_plans=[
            SheetAnalysisPlan(sheet_name="Sales", should_profile=True, primary_focus="Sales",
                              id_like_columns=["id"], excluded_from_profiling=["id"], correlation_columns=["sales", "cost"]),
            SheetAnalysisPlan(sheet_name="Regions", should_profile=True, primary_focus="Regions",
                              id_like_columns=["id"], excluded_from_profiling=["id"], correlation_columns=[]),
            SheetAnalysisPlan(sheet_name="SalesByRegion", should_profile=True, primary_focus="Joined",
                              id_like_columns=["id"], excluded_from_profiling=["id"], correlation_columns=[]),
        ],
        joins_to_execute=[JoinInstruction(
            left_sheet="Sales", right_sheet="Regions", on_column="id", join_type="inner",
            expected_cardinality="one_to_one", result_name="SalesByRegion",
            purpose="Attach regions to sales.", output_grain="left_row", preserve="all_left",
        )],
        cross_sheet_hypothesis="North region generates higher sales than South region.",
        specialist_type=SpecialistType.RETAIL,
    )

    observed = _spy_measure_table(monkeypatch)
    prompts: list[str] = []
    attempt_ids: list[str] = []
    attempt_messages: list[list] = []
    state = {"attempt": 0, "step": 0, "refs": []}

    def respond(messages, info):
        if len(messages) == 1:
            state["attempt"] += 1
            state["step"] = 0
            state["refs"] = []
            prompts.append(messages[0].parts[-1].content)
        attempt_idx = state["attempt"]
        step = state["step"]
        state["step"] += 1
        out_tool, = info.output_tools

        if attempt_idx == 1:
            specs = [
                {"table": "Sales", "measurement": {"method": "sum", "column": "sales"}},
                {"table": "Sales", "measurement": {"method": "sum", "column": "cost"}},
                {"table": "SalesByRegion", "measurement": {"method": "row_count", "population": "joined_rows"}},
            ]
            if step > 0:
                state["refs"].append(json.loads(messages[-1].parts[-1].content)["report_refs"][0])
            if step < len(specs):
                return ModelResponse(parts=[ToolCallPart("measure_table", specs[step])])
            refs = state["refs"]
            draft = AnalystDraft(
                selected_evidence=refs,
                obligations=[
                    DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[refs[0], refs[1]],
                                    summary=f"Sales [[{refs[0]}]] exceed cost [[{refs[1]}]]."),
                    DraftObligation(obligation_id="H_cross_sheet", status="unresolved", evidence_refs=[],
                                    summary="Regional breakdown pending."),
                    DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[refs[0], refs[1]],
                                    summary=f"Totals are [[{refs[0]}]] and [[{refs[1]}]]."),
                ],
                validation_notes=["Initial totals."],
                hypothesis_validation=f"Sales [[{refs[0]}]] vs cost [[{refs[1]}]].",
                # Deliberate CompilationError (unselected typo) on Attempt 1.
                final_report_markdown=f"Sales [[{refs[0]}]], cost [[{refs[1]}]], rows [[{refs[2]}]], typo [[ev:TYPO]].",
            )
            return ModelResponse(parts=[ToolCallPart(out_tool.name, draft.model_dump())])

        # Attempt 2: 0 repeated calls! Issue ONLY 1 new joined-grain grouped sales comparison.
        if step == 0:
            new_call = {
                "table": "SalesByRegion",
                "measurement": {
                    "method": "sum", "column": "sales", "population": "joined_rows",
                    "grouping": {
                        "columns": ["region"], "missing": "exclude",
                        "comparison": {
                            "operation": "difference",
                            "baseline": [{"kind": "text", "value": "South"}],
                            "target": [{"kind": "text", "value": "North"}],
                        },
                    },
                },
            }
            return ModelResponse(parts=[ToolCallPart("measure_table", new_call)])

        grouped_ref = json.loads(messages[-1].parts[-1].content)["report_refs"][0]
        diag2, rctx2, repeat2, _ = _parse_retry_sections(prompts[-1])
        assert repeat2 == []
        assert "H_cross_sheet" in diag2["outstanding_obligations"]
        # Prior uncompiled draft obligations are preserved after CompilationError.
        assert [o["obligation_id"] for o in rctx2["historical_draft_obligations"]] == ["H_business", "H_cross_sheet", "Q1"]
        rmap = rctx2["historical_measurement_report_ref_to_current_ref"]
        replayed = [rmap[r] for r in rctx2["selected_evidence"]]
        all_refs = [*replayed, grouped_ref]
        draft = AnalystDraft(
            selected_evidence=all_refs,
            obligations=[
                DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[replayed[0], replayed[1]],
                                summary=f"Sales [[{replayed[0]}]] exceed cost [[{replayed[1]}]]."),
                DraftObligation(obligation_id="H_cross_sheet", status="answered", evidence_refs=[grouped_ref, replayed[2]],
                                summary=f"Regional sales comparison [[{grouped_ref}]] over joined rows [[{replayed[2]}]]."),
                DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[replayed[0], replayed[1]],
                                summary=f"Verified totals [[{replayed[0]}]] and [[{replayed[1]}]]."),
            ],
            validation_notes=["Reused replayed totals and measured regional sales."],
            hypothesis_validation=f"Sales [[{replayed[0]}]] exceed cost [[{replayed[1]}]]; North leads [[{grouped_ref}]].",
            final_report_markdown=(
                f"Sales [[{replayed[0]}]], cost [[{replayed[1]}]], joined rows [[{replayed[2]}]], "
                f"regional sales [[{grouped_ref}]]."
            ),
        )
        return ModelResponse(parts=[ToolCallPart(out_tool.name, draft.model_dump())])

    real_run = type(agents.analyst_agent).run

    async def spying_run(prompt, *, deps):
        attempt_ids.append(deps.evidence.attempt_id)
        res = await real_run(agents.analyst_agent, prompt, deps=deps)
        attempt_messages.append(res.all_messages())
        return res

    monkeypatch.setattr(missions.analyst_agent, "run", spying_run)
    runtime.critic.side_effect = lambda prompt: SimpleNamespace(output=CriticReport(
        approved=True, presentation_approved=True, score=0.82, findings=[],
        evidence_check_responses=evidence_check_responses_for(json.loads(prompt)),
    ))

    with agents.analyst_agent.override(model=FunctionModel(respond)):
        result = await missions.execute_multi_sheet_mission(str(wb))

    assert result["presentation_status"] == "generated", result["reason"]
    assert [sum(1 for c in observed if c["attempt_id"] == aid) for aid in attempt_ids] == [3, 1]
    a2_tool_calls = [
        p for msg in attempt_messages[1] for p in msg.parts
        if isinstance(p, ToolCallPart) and p.tool_name == "measure_table"
    ]
    assert len(a2_tool_calls) == 1
    assert result["measurement_replay"][0]["replayed"] == 3
    assert result["measurement_replay"][0]["computed"] == 3


async def test_transient_failed_legacy_count_recovers_with_count_and_percent_refs(sources, runtime, monkeypatch):
    """A legacy measure_table(table, missing_column) call that fails transiently on Attempt 1
    retains its legacy presentation mode and replays with both :count and :percent report_refs."""
    real_calculate = agents.calculate
    calls = {"missing_count": 0}

    def flaky(spec, frame, audit=None):
        if spec.method == "missing_count":
            calls["missing_count"] += 1
            if calls["missing_count"] == 1:
                raise ValueError("Transient failure on legacy count.")
        return real_calculate(spec, frame, audit)

    monkeypatch.setattr(agents, "calculate", flaky)
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        if len(prompts) == 1:
            failed = json.loads(await agents.measure_table(ctx, "Sales", "cost"))
            assert failed["status"] == "failed"
            return SimpleNamespace(output=report_for(row_key(deps)))
        _, _, repeat2, curr2 = _parse_retry_sections(prompt)
        assert repeat2 == []
        replayed = [r for r in curr2.get("measurements", []) if r["source"] == "measurement" and r["origin"] == "replay"]
        assert len(replayed) == 1 and replayed[0]["status"] == "computed"
        refs = replayed[0]["report_refs"]
        assert len(refs) == 2 and refs[0].endswith(":count") and refs[1].endswith(":percent")
        return SimpleNamespace(output=draft_for(refs[1], "Missing percentage"))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    assert calls["missing_count"] == 2
    assert result["measurement_replay"][0]["entries"][0]["presentation"] == "legacy"


async def test_tampered_historical_aggregate_claim_is_not_compacted_and_critic_rejection_still_blocks(sources, runtime):
    """Tampered historical AggregateClaim values prevent silent claim compaction, and a Critic
    rejection on a replay-powered Attempt 2 still blocks publication."""
    ctx1 = context(pd.DataFrame({"cost": [1, None]}), "Sales")
    leg1 = json.loads(await agents.measure_table(ctx1, "Sales", "cost"))
    att1 = Attempt(
        evidence=ctx1.deps.evidence,
        report=compile_report(draft_for(leg1["report_refs"][1]), ctx1.deps.evidence),
        selected_evidence=(leg1["report_refs"][1],),
    )
    att1.report.claims[0].value = 99.0  # Tampered percentage (real is 50.0).
    ctx2 = context(pd.DataFrame({"cost": [1, None]}), "Sales")
    targets, _ = att1.evidence.required_replay_targets()
    agents.replay_required_measurements(ctx2.deps, ctx2.deps.evidence, targets, attempt_number=2)
    rctx = retry_review_context(att1, Attempt(evidence=ctx2.deps.evidence))
    # Because historical claim.value was tampered, it is NOT compacted to a pointer stub!
    assert rctx["report"]["claims"][0]["value"] == 99.0

    # Also verify Critic rejection on Attempt 2 with replayed evidence still blocks publication.
    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        if runtime.analyst.await_count == 1:
            row = await measure(ctx, "sum", table="Sales", column="amount")
            return SimpleNamespace(output=draft_for(row["report_refs"][0], "Total"))
        _, rctx_live, _, _ = _parse_retry_sections(prompt)
        ref = rctx_live["historical_measurement_report_ref_to_current_ref"][rctx_live["selected_evidence"][0]]
        return SimpleNamespace(output=draft_for(ref, "Still rejected"))

    runtime.analyst.side_effect = analyst
    runtime.critic.return_value.output = CriticReport(approved=False, score=0.2, findings=[], revision_instructions="Insufficient.")
    result = await run_route("csv", sources)
    assert result["analysis_status"] == "rejected"
    assert result["critic_decision"] == "rejected"
    assert result["pptx_path"] is None
    runtime.presentation.assert_not_called()


# ---------------------------------------------------------------------------
# 11. Cross-attempt evidence continuity (3+ attempts), prompt isolation,
#     correction provenance chain, and profiler/replayed obligation eligibility
# ---------------------------------------------------------------------------

async def test_three_attempt_evidence_continuity_linkage_privacy_and_non_citability(
    sources, runtime, monkeypatch,
):
    """Across Attempt 1 -> Attempt 2 -> Attempt 3:
    - Attempt 1 records required computed, optional computed, optional failed, optional undefined,
      exploratory python, and a repaired invalid request (with secret filter operand).
    - Attempt 2 replays Attempt 1's required measurements, adds a new required measurement and a
      new optional measurement, and fails Critic.
    - Attempt 3 replays all required measurements and recovers with 0 observed measure_table calls.
    Verify complete underlying history is preserved across all 3 attempts without injecting Attempt 1's
    full evidence history into Attempt 3's prompt, without leaking secrets, and without authorizing
    any historical ref for citation."""
    observed = _spy_measure_table(monkeypatch)
    secret_opt = "SECRET_OPT_FILTER_991"
    pd.DataFrame({"id": [1, 2], "amount": [2, 5], "cost": [1, 4], "tag": ["A", "B"], "empty": [None, None]}).to_csv(
        sources["csv"], index=False,
    )
    prompts: list[str] = []
    attempt_ids: list[str] = []
    recorded_ids: dict[str, str] = {}
    recorded_refs: dict[str, str] = {}

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        attempt_ids.append(deps.evidence.attempt_id)
        ctx = SimpleNamespace(deps=deps)
        n = len(prompts)
        if n == 1:
            m1 = await measure(ctx, "sum", table="Sales", column="amount", required=True)
            o1 = await measure(ctx, "filtered_count", table="Sales",
                               filters=[pred("tag", "ne", "text", secret_opt)], required=False)
            f1 = await measure(ctx, "sum", table="Sales", column="absent", required=False)
            u1 = await measure(ctx, "mean", table="Sales", column="empty", required=False)
            p1 = json.loads(await agents.execute_python_analysis(ctx, "print(7)"))
            bad1 = await measure(ctx, "event_rate", table="Sales", event=pred("amount", "gt", "integer", "2"))
            fix1 = await measure(ctx, "event_rate", table="Sales", event=pred("amount", "gt", "integer", "2"),
                                 denominator_policy="known")
            assert f1["status"] == "failed" and u1["status"] == "undefined" and p1["status"] == "computed"
            assert bad1["status"] == "invalid" and fix1["status"] == "computed"
            recorded_ids.update(m1=m1["evidence_id"], o1=o1["evidence_id"], f1=f1["evidence_id"],
                                u1=u1["evidence_id"], p1=p1["evidence_id"], bad1=bad1["evidence_id"],
                                fix1=fix1["evidence_id"])
            recorded_refs.update(m1=m1["report_refs"][0], o1=o1["report_refs"][0], fix1=fix1["report_refs"][0])
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[m1["report_refs"][0], fix1["report_refs"][0]],
                validation_notes=["Attempt 1 checks."],
                hypothesis_validation=f"Scoped [[{m1['report_refs'][0]}]].",
                final_report_markdown=f"Sum [[{m1['report_refs'][0]}]] and rate [[{fix1['report_refs'][0]}]].",
            ))
        if n == 2:
            _, rctx2, repeat2, _ = _parse_retry_sections(prompt)
            assert repeat2 == []
            m2 = await measure(ctx, "mean", table="Sales", column="cost", required=True)
            o2 = await measure(ctx, "min", table="Sales", column="cost", required=False)
            recorded_ids.update(m2=m2["evidence_id"], o2=o2["evidence_id"])
            recorded_refs.update(m2=m2["report_refs"][0], o2=o2["report_refs"][0])
            rmap2 = rctx2["historical_measurement_report_ref_to_current_ref"]
            r_m1, r_fix1 = rmap2[recorded_refs["m1"]], rmap2[recorded_refs["fix1"]]
            recorded_refs.update(a2_m1=r_m1, a2_fix1=r_fix1)
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[r_m1, r_fix1, m2["report_refs"][0]],
                validation_notes=["Attempt 2 checks."],
                hypothesis_validation=f"Scoped [[{r_m1}]].",
                final_report_markdown=f"Sum [[{r_m1}]], rate [[{r_fix1}]], mean [[{m2['report_refs'][0]}]].",
            ))
        # Attempt 3: 0 tool calls — cite freshly replayed refs for m1, fix1, m2!
        _, rctx3, repeat3, _ = _parse_retry_sections(prompt)
        assert repeat3 == []
        rmap3 = rctx3["historical_measurement_report_ref_to_current_ref"]
        refs3 = [rmap3[recorded_refs["a2_m1"]], rmap3[recorded_refs["a2_fix1"]], rmap3[recorded_refs["m2"]]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs3,
            validation_notes=["Attempt 3 final revision."],
            hypothesis_validation=f"Scoped [[{refs3[0]}]].",
            final_report_markdown=f"Final sum [[{refs3[0]}]], rate [[{refs3[1]}]], mean [[{refs3[2]}]].",
        ))

    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        return SimpleNamespace(output=CriticReport(
            approved=critic_calls >= 3, presentation_approved=critic_calls >= 3, score=0.87 if critic_calls >= 3 else 0.3,
            findings=[], revision_instructions=None if critic_calls >= 3 else f"Refine round {critic_calls}.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    assert [sum(1 for c in observed if c["attempt_id"] == aid) for aid in attempt_ids] == [6, 2, 0]

    final_attempt = runtime.validate.call_args.args[0]
    # Complete underlying evidence history preserved across Attempt 1 AND Attempt 2!
    assert len(final_attempt.evidence_history) == 2
    snap1, snap2 = final_attempt.evidence_history
    assert (snap1.attempt_number, snap1.attempt_id) == (1, attempt_ids[0])
    assert (snap2.attempt_number, snap2.attempt_id) == (2, attempt_ids[1])
    for key_name in ("m1", "o1", "f1", "u1", "p1", "bad1", "fix1"):
        rec = final_attempt.historical_record(recorded_ids[key_name])
        assert rec is not None and rec.attempt_id == attempt_ids[0]
    for key_name in ("m2", "o2"):
        rec = final_attempt.historical_record(recorded_ids[key_name])
        assert rec is not None and rec.attempt_id == attempt_ids[1]

    # Explicit multi-attempt replay linkage & correction provenance preserved through Attempt 3!
    replay3 = final_attempt.replay_summary
    linkage3 = replay3["replay_linkage"]
    assert recorded_ids["m1"] in linkage3 and recorded_ids["fix1"] in linkage3 and recorded_ids["m2"] in linkage3
    # Attempt 2's replayed IDs ALSO link to Attempt 3's fresh IDs.
    a2_m1_id = snap2.replay_linkage[recorded_ids["m1"]]
    a2_fix1_id = snap2.replay_linkage[recorded_ids["fix1"]]
    assert linkage3[recorded_ids["m1"]] == linkage3[a2_m1_id]
    assert linkage3[recorded_ids["fix1"]] == linkage3[a2_fix1_id]
    prov3 = replay3["correction_provenance"][recorded_ids["bad1"]]
    assert prov3["original_corrected_by"] == recorded_ids["fix1"]
    assert prov3["historical_evidence_ids"] == [recorded_ids["fix1"], a2_fix1_id]
    assert prov3["current_evidence_id"] == linkage3[recorded_ids["fix1"]]
    assert prov3["status"] == "computed"

    # Attempt 3 prompt does NOT inject Attempt 1's unmatched/optional/failed/undefined/python history or secrets!
    assert recorded_ids["o1"] not in prompts[2]
    assert recorded_ids["f1"] not in prompts[2]
    assert recorded_ids["u1"] not in prompts[2]
    assert recorded_ids["p1"] not in prompts[2]
    assert secret_opt not in prompts[2]
    assert secret_opt not in json.dumps(result["measurement_replay"])
    # Attempt 3's prompt also stays free of raw source fingerprints.
    for fp in final_attempt.evidence.source_fingerprints.values():
        assert fp not in prompts[2]
        assert fp not in json.dumps(result["measurement_replay"])

    # Historical references from Attempt 1 and Attempt 2 are NEVER directly citable in Attempt 3!
    for stale in (recorded_refs["m1"], recorded_refs["o1"], recorded_refs["a2_m1"], recorded_refs["m2"], recorded_refs["o2"]):
        with pytest.raises(CompilationError, match="Selection lacks matching current aggregate evidence."):
            compile_report(draft_for(stale, "Stale ref"), final_attempt.evidence, final_attempt.obligations)

    # Tampering with evidence_history invalidates Critic digest binding.
    orig_history = final_attempt.evidence_history
    final_attempt.evidence_history = orig_history[:1]
    assert final_attempt.paired_decision() is None
    assert final_attempt.publication_blocker() == "No Critic decision is bound to the current report and evidence."
    final_attempt.evidence_history = orig_history
    assert final_attempt.publication_blocker() is None


async def test_retry_satisfies_obligations_with_replayed_and_profiler_evidence_without_new_tool_calls(
    sources, runtime, monkeypatch,
):
    """Attempt 2 satisfies Q1 via deterministically replayed evidence and Q2 via profiler evidence
    with 0 observed measure_table calls, while optional evidence remains ineligible for obligations."""
    observed = _spy_measure_table(monkeypatch)
    runtime.auto_obligations = False
    runtime.single.return_value.output.primary_questions = [
        "What is total sales amount?",
        "How many rows are in Sales?",
    ]
    attempt_ids: list[str] = []

    async def analyst(prompt, *, deps):
        attempt_ids.append(deps.evidence.attempt_id)
        ctx = SimpleNamespace(deps=deps)
        if len(attempt_ids) == 1:
            req_sum = await measure(ctx, "sum", table="Sales", column="amount", required=True)
            opt_mean = await measure(ctx, "mean", table="Sales", column="cost", required=False)
            # Mistakenly cite optional measurement for Q2 -> structural failure on Attempt 1.
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[req_sum["report_refs"][0], opt_mean["report_refs"][0]],
                obligations=[
                    DraftObligation(obligation_id="H_business", status="answered",
                                    evidence_refs=[req_sum["report_refs"][0]], summary=f"Total [[{req_sum['report_refs'][0]}]]."),
                    DraftObligation(obligation_id="Q1", status="answered",
                                    evidence_refs=[req_sum["report_refs"][0]], summary=f"Sales sum [[{req_sum['report_refs'][0]}]]."),
                    DraftObligation(obligation_id="Q2", status="answered",
                                    evidence_refs=[opt_mean["report_refs"][0]], summary=f"Optional [[{opt_mean['report_refs'][0]}]]."),
                ],
                validation_notes=["Attempt 1."],
                hypothesis_validation=f"Scoped [[{req_sum['report_refs'][0]}]].",
                final_report_markdown=f"Sum [[{req_sum['report_refs'][0]}]], optional [[{opt_mean['report_refs'][0]}]].",
            ))
        # Attempt 2: 0 new measure_table calls — use replayed sum for H_business/Q1 and profiler count for Q2!
        diag2, rctx2, repeat2, _ = _parse_retry_sections(prompt)
        assert repeat2 == []
        assert any("optional measurement (required=false)" in issue for issue in diag2["check_failures"])
        replayed_sum_ref = rctx2["historical_measurement_report_ref_to_current_ref"][rctx2["selected_evidence"][0]]
        profiler_count_ref = evidence_ref(row_key(deps))
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[replayed_sum_ref, profiler_count_ref],
            obligations=[
                DraftObligation(obligation_id="H_business", status="answered",
                                evidence_refs=[replayed_sum_ref], summary=f"Total [[{replayed_sum_ref}]]."),
                DraftObligation(obligation_id="Q1", status="answered",
                                evidence_refs=[replayed_sum_ref], summary=f"Sales sum [[{replayed_sum_ref}]]."),
                DraftObligation(obligation_id="Q2", status="answered",
                                evidence_refs=[profiler_count_ref], summary=f"Row count [[{profiler_count_ref}]]."),
            ],
            validation_notes=["Reused replayed sum and current profiler count."],
            hypothesis_validation=f"Scoped [[{replayed_sum_ref}]].",
            final_report_markdown=f"Sum [[{replayed_sum_ref}]] across [[{profiler_count_ref}]].",
        ))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    assert [sum(1 for c in observed if c["attempt_id"] == aid) for aid in attempt_ids] == [2, 0]


# ---------------------------------------------------------------------------
# 12. Explicit replay failure kind enforcement & complete historical digest binding
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case,expected_kind,expected_reason", [
    ("missing_provenance_both_none", "source_incompatible", "Historical source provenance is missing for replay."),
    ("malformed_legacy_both_none", "malformed_spec", "Invalid legacy count specification for replay."),
    ("malformed_json", "malformed_spec", "Invalid measurement specification for replay."),
    ("missing_measurement_source_matching_fp", "source_incompatible", "A reconciled measurement frame is unavailable or changed."),
])
async def test_replay_failure_kind_terminates_at_pre_retry_gate_including_when_both_fingerprints_are_none(
    case, expected_kind, expected_reason, sources, runtime, monkeypatch,
):
    """Explicit replay_failure_kind is persisted on the Evidence record and enforced deterministically
    at the pre-retry immutable_blocker gate before invoking Analyst or Critic on Attempt 2 — including
    when BOTH the historical target fingerprint and ledger.source_fingerprints[table] are None."""
    ghost_sum = MeasurementSpec.model_validate({"table": "Ghost", "method": "sum", "column": "amount"})
    ghost_ratio = MeasurementSpec.model_validate({
        "table": "Ghost", "method": "ratio_of_sums",
        "numerator_column": "amount", "denominator_column": "cost",
        "missing_policy": "complete_pairs", "ratio_scale": "percent",
    })
    sales_sum = MeasurementSpec.model_validate({"table": "Sales", "method": "sum", "column": "amount"})

    # Part A: direct ledger + immutable_blocker verification.
    ctx = context(pd.DataFrame({"amount": [2, 5], "cost": [1, 4]}), "Sales")
    fp_sales = ctx.deps.evidence.source_fingerprints["Sales"]
    if case == "missing_provenance_both_none":
        assert ctx.deps.evidence.source_fingerprints.get("Ghost") is None
        target = ReplayTarget(ghost_sum.model_dump_json(), False, source_fingerprint=None)
    elif case == "malformed_legacy_both_none":
        assert ctx.deps.evidence.source_fingerprints.get("Ghost") is None
        target = ReplayTarget(ghost_ratio.model_dump_json(), True, source_fingerprint=None)
    elif case == "malformed_json":
        target = ReplayTarget("{bad-json", False, source_fingerprint=None)
    else:
        ctx.deps.measurement_sources = MappingProxyType({})
        target = ReplayTarget(sales_sum.model_dump_json(), False, source_fingerprint=fp_sales)

    summary = agents.replay_required_measurements(ctx.deps, ctx.deps.evidence, (target,), attempt_number=2)
    replayed_rec = next(r for r in ctx.deps.evidence.records.values() if r.origin == "replay")
    assert replayed_rec.replay_failure_kind == expected_kind
    assert "replay_failure_kind" not in ctx.deps.evidence.catalog()[next(
        k for k, r in ctx.deps.evidence.records.items() if r.origin == "replay"
    )]
    assert summary["entries"][0]["failure_kind"] == expected_kind
    assert immutable_blocker(ctx.deps.evidence, ctx.frames, set()) == expected_reason

    # Part B: live synthesis loop pre-retry gate terminates BEFORE Attempt 2 Analyst or Critic runs!
    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        return SimpleNamespace(output=draft_for(row["report_refs"][0], "Total"))

    async def critic(prompt):
        return SimpleNamespace(output=CriticReport(approved=False, score=0.3, findings=[], revision_instructions="Retry."))

    real_replay = missions.replay_required_measurements

    def inject_adversarial_target(deps, ledger, targets, **kwargs):
        if case == "missing_provenance_both_none":
            extra = (ReplayTarget(ghost_sum.model_dump_json(), False, source_fingerprint=None),)
        elif case == "malformed_legacy_both_none":
            extra = (ReplayTarget(ghost_ratio.model_dump_json(), True, source_fingerprint=None),)
        elif case == "malformed_json":
            extra = (ReplayTarget("{bad-json", False, source_fingerprint=None),)
        else:
            deps.measurement_sources = MappingProxyType({})
            extra = ()
        return real_replay(deps, ledger, (*targets, *extra), **kwargs)

    monkeypatch.setattr(missions, "replay_required_measurements", inject_adversarial_target)
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 1
    assert runtime.critic.await_count == 1
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    assert result["reason"] == expected_reason
    assert len(result["measurement_replay"]) == 1
    assert any(e["failure_kind"] == expected_kind for e in result["measurement_replay"][0]["entries"])


async def test_replay_calculation_failure_on_compatible_source_recovers_while_unclassified_fails_closed(monkeypatch):
    """Transient calculation failures on compatible sources remain recoverable (immutable_blocker is None),
    while absent-column failures and manually constructed unclassified or missing-fingerprint failed replay
    records fail closed."""
    frame = pd.DataFrame({"amount": [2, 5]})
    fp = frame_digest(frame)
    sum_amount = MeasurementSpec.model_validate({"table": "Sales", "method": "sum", "column": "amount"})
    sum_absent = MeasurementSpec.model_validate({"table": "Sales", "method": "sum", "column": "absent"})

    # Compatible source transient calculation_failed -> recoverable.
    real_calculate = agents.calculate
    monkeypatch.setattr(
        agents, "calculate",
        lambda spec, frm, audit=None: (_ for _ in ()).throw(ValueError("Transient compute error."))
        if spec == sum_amount else real_calculate(spec, frm, audit),
    )
    ctx_ok = context(frame, "Sales")
    summary = agents.replay_required_measurements(
        ctx_ok.deps, ctx_ok.deps.evidence,
        (ReplayTarget(sum_amount.model_dump_json(), False, source_fingerprint=fp),),
        attempt_number=2,
    )
    monkeypatch.setattr(agents, "calculate", real_calculate)
    rec_ok = next(r for r in ctx_ok.deps.evidence.records.values() if r.origin == "replay")
    assert rec_ok.replay_failure_kind == "calculation_failed"
    assert summary["calculation_failed"] == 1
    assert immutable_blocker(ctx_ok.deps.evidence, ctx_ok.frames, set()) is None

    # Absent column on intact compatible source -> fails closed immediately.
    ctx_absent = context(frame, "Sales")
    agents.replay_required_measurements(
        ctx_absent.deps, ctx_absent.deps.evidence,
        (ReplayTarget(sum_absent.model_dump_json(), False, source_fingerprint=fp),),
        attempt_number=2,
    )
    assert immutable_blocker(ctx_absent.deps.evidence, ctx_absent.frames, set()).startswith(
        "Required measurement failed (Sales [analytical rows]: sum(absent))"
    )

    # Unclassified failed replay (replay_failure_kind=None) on compatible source -> fails closed.
    ctx_unclassified = context(frame, "Sales")
    ctx_unclassified.deps.evidence.add(Evidence(
        "measurement", "failed", "Sales", spec=sum_absent, fingerprint=fp,
        required=True, reason="Unclassified replay failure.", origin="replay", replay_failure_kind=None,
    ))
    assert immutable_blocker(ctx_unclassified.deps.evidence, ctx_unclassified.frames, set()) == (
        "Unclassified replay failure."
    )

    # calculation_failed record whose fingerprint is None (incompatible provenance) -> fails closed.
    ctx_missing_fp = context(frame, "Sales")
    ctx_missing_fp.deps.evidence.add(Evidence(
        "measurement", "failed", "Sales", spec=sum_absent, fingerprint=None,
        required=True, reason="Missing fingerprint on failed replay.", origin="replay",
        replay_failure_kind="calculation_failed",
    ))
    assert immutable_blocker(ctx_missing_fp.deps.evidence, ctx_missing_fp.frames, set()) == (
        "Missing fingerprint on failed replay."
    )


async def test_attempt_digest_binds_complete_historical_evidence_deterministically_without_prompt_exposure(
    sources, runtime,
):
    """Attempt.digest() deterministically binds complete historical evidence content (all Evidence fields,
    source_fingerprints, invalid_requests and corrections, and replay_linkage) across 3 attempts,
    invalidating paired_decision() on any same-key content tamper while never exposing historical
    payloads to prompts or authorizing historical citations."""
    secret_opt = "SECRET_DIGEST_OPT_774"
    pd.DataFrame({"id": [1, 2], "amount": [2, 5], "cost": [1, 4], "tag": ["A", "B"]}).to_csv(
        sources["csv"], index=False,
    )
    prompts: list[str] = []
    critic_prompts: list[str] = []
    recorded_ids: dict[str, str] = {}
    recorded_refs: dict[str, str] = {}

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        n = len(prompts)
        if n == 1:
            m1 = await measure(ctx, "sum", table="Sales", column="amount", required=True)
            o1 = await measure(ctx, "filtered_count", table="Sales",
                               filters=[pred("tag", "ne", "text", secret_opt)], required=False)
            bad1 = await measure(ctx, "event_rate", table="Sales", event=pred("amount", "gt", "integer", "2"))
            fix1 = await measure(ctx, "event_rate", table="Sales", event=pred("amount", "gt", "integer", "2"),
                                 denominator_policy="known")
            recorded_ids.update(m1=m1["evidence_id"], o1=o1["evidence_id"],
                                bad1=bad1["evidence_id"], fix1=fix1["evidence_id"])
            recorded_refs.update(m1=m1["report_refs"][0], o1=o1["report_refs"][0], fix1=fix1["report_refs"][0])
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[m1["report_refs"][0], fix1["report_refs"][0]],
                validation_notes=["Attempt 1."],
                hypothesis_validation=f"Scoped [[{m1['report_refs'][0]}]].",
                final_report_markdown=f"Sum [[{m1['report_refs'][0]}]] and rate [[{fix1['report_refs'][0]}]].",
            ))
        _, rctx, _, _ = _parse_retry_sections(prompt)
        rmap = rctx["historical_measurement_report_ref_to_current_ref"]
        refs = [rmap[r] for r in rctx["selected_evidence"]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=refs,
            validation_notes=[f"Attempt {n}."],
            hypothesis_validation=f"Scoped [[{refs[0]}]].",
            final_report_markdown=f"Attempt revision [[{refs[0]}]] and [[{refs[1]}]].",
        ))

    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        critic_prompts.append(prompt)
        return SimpleNamespace(output=CriticReport(
            approved=critic_calls >= 3, presentation_approved=critic_calls >= 3, score=0.9 if critic_calls >= 3 else 0.3,
            findings=[], revision_instructions=None if critic_calls >= 3 else f"Revise {critic_calls}.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]

    final_attempt = runtime.validate.call_args.args[0]
    assert len(final_attempt.evidence_history) == 2
    snap1, snap2 = final_attempt.evidence_history
    orig_history = final_attempt.evidence_history
    orig_digest = final_attempt.digest()
    assert final_attempt.paired_decision() is not None

    # Complete field coverage check on digest_payload helpers.
    sample_rec = snap1.records[recorded_ids["m1"]]
    sample_inv = snap1.invalid_requests[recorded_ids["bad1"]]
    assert set(sample_rec.digest_payload()) == set(vars(sample_rec))
    assert set(sample_inv.digest_payload()) == set(vars(sample_inv))
    assert set(snap1.digest_payload()) == set(vars(snap1))

    # Determinism check: reversed dict insertion order produces identical digest!
    reordered_snap1 = replace(
        snap1,
        records=MappingProxyType(dict(reversed(list(snap1.records.items())))),
        invalid_requests=MappingProxyType(dict(reversed(list(snap1.invalid_requests.items())))),
        source_fingerprints=MappingProxyType(dict(reversed(list(snap1.source_fingerprints.items())))),
        replay_linkage=MappingProxyType(dict(reversed(list(snap1.replay_linkage.items())))),
    )
    reordered_snap2 = replace(
        snap2,
        records=MappingProxyType(dict(reversed(list(snap2.records.items())))),
        replay_linkage=MappingProxyType(dict(reversed(list(snap2.replay_linkage.items())))),
    )
    final_attempt.evidence_history = (reordered_snap1, reordered_snap2)
    assert final_attempt.digest() == orig_digest
    assert final_attempt.paired_decision() is not None
    final_attempt.evidence_history = orig_history

    def assert_tamper_breaks_binding(mutated_history):
        final_attempt.evidence_history = mutated_history
        assert final_attempt.digest() != orig_digest
        assert final_attempt.paired_decision() is None
        assert final_attempt.publication_blocker() == "No Critic decision is bound to the current report and evidence."
        final_attempt.evidence_history = orig_history
        assert final_attempt.publication_blocker() is None

    # 1) Same-key tamper on historical computed Evidence result value.
    t_recs = dict(snap1.records)
    orig_m1 = t_recs[recorded_ids["m1"]]
    t_recs[recorded_ids["m1"]] = replace(orig_m1, result=orig_m1.result.model_copy(update={"value": "999"}))
    assert_tamper_breaks_binding((replace(snap1, records=MappingProxyType(t_recs)), snap2))

    # 2) Same-key tamper on historical optional Evidence metadata (reason / fingerprint / required).
    t_opt = dict(snap1.records)
    t_opt[recorded_ids["o1"]] = replace(t_opt[recorded_ids["o1"]], reason="tampered", required=True)
    assert_tamper_breaks_binding((replace(snap1, records=MappingProxyType(t_opt)), snap2))

    # 3) Same-key tamper on historical Evidence replay_failure_kind / legacy_count.
    t_meta = dict(snap2.records)
    a2_m1_id = snap2.replay_linkage[recorded_ids["m1"]]
    t_meta[a2_m1_id] = replace(t_meta[a2_m1_id], legacy_count=True, replay_failure_kind="calculation_failed")
    assert_tamper_breaks_binding((snap1, replace(snap2, records=MappingProxyType(t_meta))))

    # 4) Same-key tamper on historical source_fingerprints.
    t_fps = {k: "0" * 64 for k in snap1.source_fingerprints}
    assert_tamper_breaks_binding((replace(snap1, source_fingerprints=MappingProxyType(t_fps)), snap2))

    # 5a) Same-key tamper on historical invalid_requests correction (corrected_by / corrected_spec).
    t_inv_corr = dict(snap1.invalid_requests)
    orig_inv = t_inv_corr[recorded_ids["bad1"]]
    alt_spec = MeasurementSpec.model_validate({
        "table": "Sales", "method": "event_rate",
        "event": pred("amount", "gt", "integer", "2"), "denominator_policy": "all_eligible",
    })
    t_inv_corr[recorded_ids["bad1"]] = InvalidRequest(
        original=orig_inv.original, corrected_by="tampered/id/9", corrected_spec=alt_spec,
    )
    assert_tamper_breaks_binding((replace(snap1, invalid_requests=MappingProxyType(t_inv_corr)), snap2))

    # 5b) Same-key tamper on historical invalid_requests original record reason.
    t_inv_orig = dict(snap1.invalid_requests)
    t_inv_orig[recorded_ids["bad1"]] = replace(
        orig_inv, original=replace(orig_inv.original, reason="Tampered original invalid reason."),
    )
    assert_tamper_breaks_binding((replace(snap1, invalid_requests=MappingProxyType(t_inv_orig)), snap2))

    # 6) Same-key tamper on historical replay_linkage value.
    t_link = dict(snap2.replay_linkage)
    t_link[recorded_ids["m1"]] = "tampered/current/99"
    assert_tamper_breaks_binding((snap1, replace(snap2, replay_linkage=MappingProxyType(t_link))))

    # Historical payloads are NEVER exposed to prompts or review_payload and NEVER citable.
    assert "evidence_history" not in final_attempt.review_payload()
    assert secret_opt not in prompts[2]
    assert secret_opt not in critic_prompts[2]
    assert recorded_ids["o1"] not in prompts[2]
    assert recorded_ids["o1"] not in critic_prompts[2]
    for fp in snap1.source_fingerprints.values():
        assert fp not in prompts[2]
        assert fp not in critic_prompts[2]
    for stale in (recorded_refs["m1"], recorded_refs["o1"], recorded_refs["fix1"]):
        with pytest.raises(CompilationError, match="Selection lacks matching current aggregate evidence."):
            compile_report(draft_for(stale, "Stale ref"), final_attempt.evidence, final_attempt.obligations)
