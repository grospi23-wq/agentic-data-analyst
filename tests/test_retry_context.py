"""Retry-context projection: identical history is compacted, nothing else is dropped."""

import json
from types import SimpleNamespace

import pytest

import agents
import missions
from lib.validation import retry_review_context
from schema import CriticReport
from test_mission_reliability import run_route, runtime, sources  # noqa: F401
from test_validation_integrity import report_for, row_key


def fake(populations, audits, evidence):
    return SimpleNamespace(review_payload=lambda: {
        "attempt": "x", "report": {"claims": []}, "evidence": evidence, "invalid_measurement_requests": {"k": 1},
        "join_audits": audits, "populations": populations, "validation_scope": "s",
        "publication_charts": [], "check_failures": ["bad"]})


def prof(attempt, n=2):
    return {"source": "profiler", "status": "computed", "table": "T", "missing_column": None, "numerator": 0,
            "denominator": n, "scalar": None, "spec": {"m": 1}, "result": {"v": n}, "required": True,
            "invalid_key": None, "reason": None, "attempt_id": attempt}


def meas(attempt):
    return {**prof(attempt), "source": "measurement", "spec": {"m": 2}}


def test_identical_history_is_compacted_and_measurements_kept():
    old = fake({"T": 1}, {"J": 1}, {"a/1": prof("a"), "a/2": meas("a")})
    new = fake({"T": 1}, {"J": 1}, {"b/1": prof("b")})
    ctx = retry_review_context(old, new)
    assert "populations" not in ctx and "join_audits" not in ctx
    assert ctx["omitted_identical_to_current"] == ["populations", "join_audits"]
    assert ctx["historical_profiler_evidence_to_current_id"] == {"a/1": "b/1"}
    assert list(ctx["historical_evidence"]) == ["a/2"]  # measurement history is never compacted
    assert ctx["check_failures"] == ["bad"] and ctx["invalid_measurement_requests"] == {"k": 1}
    assert "not valid for citation" in ctx["historical_context_notice"]


def test_differing_history_is_retained():
    old = fake({"T": 1}, {"J": 1}, {"a/1": prof("a", 2)})
    new = fake({"T": 2}, {"J": 2}, {"b/1": prof("b", 3)})
    ctx = retry_review_context(old, new)
    assert ctx["populations"] == {"T": 1} and ctx["join_audits"] == {"J": 1}
    assert ctx["omitted_identical_to_current"] == []
    assert ctx["historical_profiler_evidence_to_current_id"] == {}
    assert list(ctx["historical_evidence"]) == ["a/1"]


def test_ambiguous_current_match_is_retained():
    old = fake({}, {}, {"a/1": prof("a")})
    new = fake({}, {}, {"b/1": prof("b"), "b/2": prof("b")})
    ctx = retry_review_context(old, new)
    assert ctx["historical_profiler_evidence_to_current_id"] == {} and "a/1" in ctx["historical_evidence"]


async def run_retry(kind, sources, runtime, *, cite_stale=False):
    prompts, first = [], {}

    async def analyst(prompt, *, deps):
        drafting = deps.evidence.attempt_id not in first
        if drafting:
            first[deps.evidence.attempt_id] = row_key(deps)
            prompts.append(prompt)
            json.loads(await agents.measure_table(SimpleNamespace(deps=deps), "Sales", "cost"))
        key = row_key(deps)
        if cite_stale and len(first) == 2:
            key = next(iter(first.values()))
        return SimpleNamespace(output=report_for(key))

    calls = []

    async def critic(prompt):
        calls.append(prompt)
        ok = len(calls) > 1
        return SimpleNamespace(output=CriticReport(approved=ok, score=.82 if ok else .2, findings=[],
                                                   revision_instructions="Recheck the scope."))

    runtime.analyst.side_effect, runtime.critic.side_effect = analyst, critic
    result = await run_route(kind, sources)
    run_retry.critic_payloads = [json.loads(c) for c in calls]
    return result, prompts, list(first.values())


@pytest.mark.parametrize("kind", ["csv", "multi"])
async def test_retry_prompt_compacts_and_recovers(kind, sources, runtime):
    result, prompts, (old_row, _) = await run_retry(kind, sources, runtime)
    assert result["validation_status"] == "scoped_checks_passed" and result["critic_decision"] == "approved"
    first, retry = prompts[0], prompts[1]
    assert "historical_profiler_evidence_to_current_id" not in first and "Previous attempt" not in first
    assert "Measurements to repeat in this attempt: []" in first
    context = json.loads(retry.split("Previous attempt:\n")[1].split("\nMeasurements to repeat")[0])
    current_evidence = json.loads(retry.split("Current evidence:\n")[1])
    assert "historical_profiler_evidence_to_current_id" not in context
    assert "historical_measurement_evidence_to_current_id" not in context
    ref_mapping = context["historical_profiler_report_ref_to_current_ref"]
    from lib.report_compiler import evidence_ref
    assert evidence_ref(old_row) in ref_mapping
    assert current_evidence["profiler"]["Sales"]["row_count"]["report_ref"] in ref_mapping.values()
    assert old_row not in context["historical_evidence"]
    # Previously required legacy measurement was deterministically replayed, mapped, and compacted.
    meas_ref_mapping = context["historical_measurement_report_ref_to_current_ref"]
    assert len(meas_ref_mapping) == 2
    replayed_items = [r for r in current_evidence["measurements"] if r["origin"] == "replay"]
    assert len(replayed_items) == 1
    assert replayed_items[0]["spec"]["method"] == "missing_count"
    assert not any(r["source"] == "measurement" for r in context["historical_evidence"].values())
    assert "populations" not in context and "Recheck the scope." in retry  # full decision still present
    assert '"missing_count"' in retry and "Measurements to repeat in this attempt: []" in retry


async def test_historical_ids_cannot_be_cited(sources, runtime):
    result, prompts, keys = await run_retry("csv", sources, runtime, cite_stale=True)
    assert len(run_retry.critic_payloads) == 2
    stale_review = json.loads(prompts[2].split("Previous attempt:\n")[1].split("\nMeasurements to repeat")[0])
    assert any("lacks matching current aggregate evidence" in issue for issue in stale_review["check_failures"])
    # The stale attempt cannot publish; only a later attempt citing current IDs can recover.
    from lib.report_compiler import evidence_ref
    assert len(keys) == 3 and result["validation_status"] == "scoped_checks_passed"
    assert keys[0] not in prompts[1] and evidence_ref(keys[0]) in prompts[1]
    assert keys[0] not in json.dumps(run_retry.critic_payloads[1])
    assert keys[0] not in runtime.validate.call_args.args[0].review_payload()["evidence"]


@pytest.mark.parametrize("kind", ["csv", "multi"])
async def test_measured_retry_payload_reduction(kind, sources, runtime, monkeypatch, capsys):
    _, optimized, _ = await run_retry(kind, sources, runtime)
    monkeypatch.setattr(missions, "analyst_retry_context", lambda previous, current: previous.review_payload())
    _, original, _ = await run_retry(kind, sources, runtime)
    before, after = len(original[1]), len(optimized[1])
    with capsys.disabled():
        print(f"\nRETRY-SIZE {kind}: original={before} optimized={after} saved={before - after} chars")
    assert after < before
