"""Offline regressions for multi-route stale citation rejection, tool contract hygiene,
and deterministic historical evidence digest binding."""

from dataclasses import replace
import json
from types import MappingProxyType, SimpleNamespace

import pandas as pd
import pytest

import agents
from lib.report_compiler import CompilationError, compile_report
from lib.validation import Attempt, retry_review_context
from schema import AnalystDraft, CriticReport
from test_mission_reliability import draft_for, run_route, runtime, sources  # noqa: F401
from test_scalar_measurements import context, measure, pred


@pytest.mark.parametrize("route", ["csv", "multi", "sql"])
async def test_single_multi_and_sql_routes_recover_and_reject_stale_measurement_citations(
    route, sources, runtime,
):
    """Attempt 1 computes source (and joined for multi/sql) measurements and fails Critic.
    Attempt 2 attempts to cite Attempt 1's stale measurement ref -> rejected by compiler!
    Attempt 3 re-measures fresh current refs -> approved & published!"""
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
            return SimpleNamespace(output=draft_for(stale_ref, "Stale citation"))
        diag3 = json.loads(prompt.split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
        assert "Selection lacks matching current aggregate evidence." in diag3["check_failures"]
        m1 = await measure(ctx, "sum", table="Sales", column="amount")
        fresh_refs = [m1["report_refs"][0]]
        if route in {"multi", "sql"}:
            m2 = await measure(ctx, "sum", table="Joined sales", population="joined_rows", column="amount")
            fresh_refs.append(m2["report_refs"][0])
        assert stale_ref not in fresh_refs
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=fresh_refs,
            validation_notes=["Used fresh verified evidence."],
            hypothesis_validation=f"Scoped [[{fresh_refs[0]}]].",
            final_report_markdown=" ".join(f"Verified [[{r}]]" for r in fresh_refs),
        ))

    critic_calls = 0

    async def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        return SimpleNamespace(output=CriticReport(
            approved=critic_calls > 1, presentation_approved=critic_calls > 1,
            score=0.84 if critic_calls > 1 else 0.3,
            findings=[], revision_instructions=None if critic_calls > 1 else "Refine conclusion.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route(route, sources)
    assert runtime.analyst.await_count == 3 and len(attempt_ids) == 3
    assert critic_calls == 2  # Attempt 2 (stale citation) NEVER reached Critic!
    assert result["presentation_status"] == "generated", result["reason"]
    assert result["measurement_replay"] == []


async def test_non_dict_measurement_gives_clear_diagnostic_and_tool_schema_omits_required():
    ctx = context(pd.DataFrame({"amount": [1, 2]}), "Sales")
    bad = json.loads(await agents.measure_table(ctx, "Sales", measurement='{"method":"sum","column":"amount"}'))
    assert bad["status"] == "invalid" and "JSON object" in bad["reason"]

    tool = agents.analyst_agent._function_toolset.tools["measure_table"]
    assert "required" not in tool.function_schema.json_schema["properties"]
    tool_doc = tool.description
    assert "non-blocking" in tool_doc and "profiler" in tool_doc and "single population" in tool_doc
    assert "required=false" not in tool_doc and "deterministically replayed" not in tool_doc

    retry_prompt = agents.load_prompt("analyst_retry")
    assert "profiler evidence" in retry_prompt and "origin=\"replay\"" not in retry_prompt
    assert "unrepaired_invalid_requests" not in retry_prompt and "allowed_corrections" not in retry_prompt
    synth_prompt = agents.load_prompt("analyst_synthesis")
    assert "required=true" not in synth_prompt and "required=false" not in synth_prompt
    assert "allowed_corrections" not in synth_prompt and "do not support" in synth_prompt
    critic_prompt = agents.load_prompt("critic_auditor")
    assert "measurement_audit" in critic_prompt and 'origin="profiler"' in critic_prompt and 'origin="tool"' in critic_prompt
    assert 'origin="replay"' not in critic_prompt


async def test_attempt_digest_binds_complete_historical_evidence_deterministically_without_prompt_exposure(
    sources, runtime,
):
    """Attempt.digest() deterministically binds complete historical evidence content (all Evidence fields
    and source_fingerprints) across 3 attempts, invalidating paired_decision() on any same-key content
    tamper while never exposing raw historical payloads/IDs to prompts or authorizing historical citations."""
    pd.DataFrame({"id": [1, 2], "amount": [2, 5], "cost": [1, 4], "tag": ["A", "B"], "empty": [None, None]}).to_csv(
        sources["csv"], index=False,
    )
    secret_opt = "SECRET_OPT_FILTER_991"
    prompts: list[str] = []
    critic_prompts: list[str] = []
    recorded_ids: dict[str, str] = {}
    recorded_refs: dict[str, str] = {}

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        n = len(prompts)
        m1 = await measure(ctx, "sum", table="Sales", column="amount")
        fix1 = await measure(ctx, "event_rate", table="Sales", event=pred("amount", "gt", "integer", "2"),
                             denominator_policy="known")
        if n == 1:
            o1 = await measure(ctx, "filtered_count", table="Sales",
                               filters=[pred("tag", "ne", "text", secret_opt)])
            f1 = await measure(ctx, "sum", table="Sales", column="absent")
            u1 = await measure(ctx, "mean", table="Sales", column="empty")
            p1 = json.loads(await agents.execute_python_analysis(ctx, "print(7)"))
            bad1 = await measure(ctx, "event_rate", table="Sales", event=pred("amount", "gt", "integer", "2"))
            recorded_ids.update(m1=m1["evidence_id"], o1=o1["evidence_id"], f1=f1["evidence_id"],
                                u1=u1["evidence_id"], p1=p1["evidence_id"],
                                bad1=bad1["evidence_id"], fix1=fix1["evidence_id"])
            recorded_refs.update(m1=m1["report_refs"][0], o1=o1["report_refs"][0], fix1=fix1["report_refs"][0])
        elif n == 2:
            m2 = await measure(ctx, "mean", table="Sales", column="cost")
            recorded_ids["m2"] = m2["evidence_id"]
            recorded_refs["m2"] = m2["report_refs"][0]
        refs = [m1["report_refs"][0], fix1["report_refs"][0]]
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
            approved=critic_calls >= 3, presentation_approved=critic_calls >= 3,
            score=0.9 if critic_calls >= 3 else 0.3,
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
    assert set(sample_rec.digest_payload()) == set(vars(sample_rec))
    assert set(snap1.digest_payload()) == set(vars(snap1))

    # Determinism check: reversed dict insertion order produces identical digest!
    reordered_snap1 = replace(
        snap1,
        records=MappingProxyType(dict(reversed(list(snap1.records.items())))),
        source_fingerprints=MappingProxyType(dict(reversed(list(snap1.source_fingerprints.items())))),
    )
    reordered_snap2 = replace(
        snap2,
        records=MappingProxyType(dict(reversed(list(snap2.records.items())))),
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

    # 2) Same-key tamper on historical uncited Evidence metadata.
    t_opt = dict(snap1.records)
    t_opt[recorded_ids["o1"]] = replace(t_opt[recorded_ids["o1"]], reason="tampered")
    assert_tamper_breaks_binding((replace(snap1, records=MappingProxyType(t_opt)), snap2))

    # 3) Same-key tamper on historical invalid Evidence reason.
    t_inv = dict(snap1.records)
    t_inv[recorded_ids["bad1"]] = replace(t_inv[recorded_ids["bad1"]], reason="Tampered invalid reason.")
    assert_tamper_breaks_binding((replace(snap1, records=MappingProxyType(t_inv)), snap2))

    # 4) Same-key tamper on historical source_fingerprints.
    t_fps = {k: "0" * 64 for k in snap1.source_fingerprints}
    assert_tamper_breaks_binding((replace(snap1, source_fingerprints=MappingProxyType(t_fps)), snap2))

    # 5) Truncating evidence_history breaks Critic digest binding.
    assert_tamper_breaks_binding(orig_history[:1])

    # Complete historical_record lookup preserved across Attempt 1 (all record kinds) and Attempt 2.
    for key_name in ("m1", "o1", "f1", "u1", "p1", "bad1", "fix1"):
        rec = final_attempt.historical_record(recorded_ids[key_name])
        assert rec is not None and rec.attempt_id == snap1.attempt_id
    rec_m2 = final_attempt.historical_record(recorded_ids["m2"])
    assert rec_m2 is not None and rec_m2.attempt_id == snap2.attempt_id

    # Historical raw IDs, Attempt-1 unmatched records, secret filter operand, and fingerprints are
    # NEVER exposed to Attempt 3's prompt or Critic payload and NEVER citable.
    assert "evidence_history" not in final_attempt.review_payload()
    for hidden in (recorded_ids["o1"], recorded_ids["f1"], recorded_ids["u1"], recorded_ids["p1"], secret_opt):
        assert hidden not in prompts[2]
    assert recorded_ids["o1"] not in critic_prompts[2]
    for fp in snap1.source_fingerprints.values():
        assert fp not in prompts[2]
        assert fp not in critic_prompts[2]
    for stale in (recorded_refs["m1"], recorded_refs["o1"], recorded_refs["fix1"], recorded_refs["m2"]):
        with pytest.raises(CompilationError, match="Selection lacks matching current aggregate evidence."):
            compile_report(draft_for(stale, "Stale ref"), final_attempt.evidence, final_attempt.obligations)

    # Prior-attempt uncited computed measurement and invalid attempt remain visible to Critic in Attempt 3's audit!
    final_critic_payload = json.loads(critic_prompts[2])
    audit = final_critic_payload["measurement_audit"]
    assert any(item.get("prior_only") is True and item["method"] == "filtered_count" for item in audit["uncited_computed"])
    assert any(item.get("prior_only") is True and item["attempts"] == [1] for item in audit["invalid_attempts"])


async def test_replacement_source_with_identical_numeric_result_fails_closed_before_retry(sources, runtime):
    """Replacing the trusted source frame between Attempt 1 and Attempt 2 with a different dataset
    yielding the exact same sum (3 + 4 == 2 + 5 == 7) MUST fail closed at the pre-retry source
    integrity gate before calling Analyst or Critic on Attempt 2."""
    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        return SimpleNamespace(output=draft_for(row["report_refs"][0], "Total"))

    async def critic(prompt):
        # Mutate the mission's reconciled frame to a distinct dataset with the identical sum (7).
        frame = runtime.validate.call_args.args[2]["Sales"]
        frame.loc[:, "amount"] = [3, 4]
        return SimpleNamespace(output=CriticReport(
            approved=False, score=0.3, findings=[], revision_instructions="Retry.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 1
    assert runtime.critic.await_count == 1
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    assert "reconciled source population" in result["reason"]


async def test_tampered_historical_aggregate_claim_and_changed_fingerprint_block_retry_compaction():
    """Tampered historical AggregateClaim values and changed source fingerprints must NEVER be
    silently compacted to pointer stubs in retry_review_context."""
    ctx1 = context(pd.DataFrame({"cost": [1, None]}), "Sales")
    leg1 = json.loads(await agents.measure_table(ctx1, "Sales", "cost"))
    att1 = Attempt(
        evidence=ctx1.deps.evidence,
        report=compile_report(draft_for(leg1["report_refs"][1]), ctx1.deps.evidence),
        selected_evidence=(leg1["report_refs"][1],),
    )
    att1.report.claims[0].value = 99.0  # Tampered percentage (real is 50.0).

    # Matching source & fresh legacy count on Attempt 2: tampered claim MUST NOT be compacted.
    ctx2 = context(pd.DataFrame({"cost": [1, None]}), "Sales")
    await agents.measure_table(ctx2, "Sales", "cost")
    rctx = retry_review_context(att1, Attempt(evidence=ctx2.deps.evidence))
    assert rctx["report"]["claims"][0]["value"] == 99.0

    # Different source with identical row count/missing count (changed fingerprint): profiler MUST NOT compact.
    ctx3 = context(pd.DataFrame({"cost": [9, None]}), "Sales")
    await agents.measure_table(ctx3, "Sales", "cost")
    rctx_fp = retry_review_context(att1, Attempt(evidence=ctx3.deps.evidence))
    assert rctx_fp["historical_measurement_evidence_to_current_id"] == {}
    assert leg1["evidence_id"] in rctx_fp["historical_evidence"]
