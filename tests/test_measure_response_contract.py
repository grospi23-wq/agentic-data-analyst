"""measure_table response contract: computed claims are the single container of spec and result."""

import json

import pandas as pd
import pytest

from lib.validation import check_claims
from schema import AnalystOutput, ScalarClaim
from test_scalar_measurements import context, measure, pred

FRAME = pd.DataFrame({
    "g": [f"G{i:02d}" for i in range(25)] * 2, "v": list(range(50)),
    "w": [None] * 50, "team": ["A", "B"] * 25, "won": [True, False, True, True] * 12 + [False, True],
})
COMPARISON = {"operation": "percentage_points", "baseline": [{"kind": "text", "value": "A"}],
              "target": [{"kind": "text", "value": "B"}]}
CASES = {
    "scalar": {"method": "sum", "column": "v"},
    "grouped20": {"method": "sum", "column": "v", "grouping": {"columns": ["g"], "missing": "exclude", "limit": 20}},
    "comparison": {"method": "event_rate", "denominator_policy": "known",
                   "event": pred("won", "eq", "boolean", "true"),
                   "grouping": {"columns": ["team"], "missing": "exclude", "comparison": COMPARISON}},
}


def original_response(raw, record_key, ctx):
    """The pre-change serialization: spec and result at the top level and again inside claim."""
    record = ctx.deps.evidence.records[record_key]
    spec, result = record.spec.model_dump(mode="json"), record.result.model_dump(mode="json")
    return json.dumps({"evidence_id": record_key, "status": record.status, "reason": record.reason,
                       "allowed_corrections": [], "spec": spec, "result": result, "label": record.spec.label(),
                       "claim": {"spec": spec, "result": result, "evidence_id": record_key}})


async def raw_response(ctx, fields):
    from agents import measure_table
    return await measure_table(ctx, "Records", measurement=dict(fields))


@pytest.mark.parametrize("name", CASES)
async def test_computed_claim_is_equivalent_and_sizes_shrink(name, capsys):
    ctx = context(FRAME)
    text = await raw_response(ctx, CASES[name])
    row = json.loads(text)
    assert row["status"] == "computed" and "spec" not in row and "result" not in row
    record = ctx.deps.evidence.records[row["evidence_id"]]
    assert row["claim"] == {"spec": record.spec.model_dump(mode="json"),
                            "result": record.result.model_dump(mode="json"), "evidence_id": row["evidence_id"]}
    assert row["label"] == record.spec.label()
    before = original_response(None, row["evidence_id"], ctx)
    assert json.loads(before)["claim"] == row["claim"]
    if name == "grouped20":
        assert len(row["claim"]["result"]["groups"]) == 20
    with capsys.disabled():
        print(f"\nRESPONSE-SIZE {name}: chars {len(before)} -> {len(text)} (saved {len(before) - len(text)}); "
              f"bytes {len(before.encode())} -> {len(text.encode())} (saved {len(before.encode()) - len(text.encode())})")
    assert len(text) < len(before)
    # The claim round-trips into a valid claim and passes the independent recomputation.
    claim = ScalarClaim.model_validate(row["claim"])
    report = AnalystOutput(final_report_markdown="Result [[1]]", hypothesis_validation="Descriptive only.",
                           validation_notes=["Review."], claims=[claim])
    assert check_claims(report, ctx.deps.evidence, ctx.frames, set()) == []


async def test_failed_undefined_and_invalid_keep_full_diagnostics():
    ctx = context(FRAME)
    failed = json.loads(await raw_response(ctx, {"method": "sum", "column": "absent"}))
    assert failed["status"] == "failed" and failed["claim"] is None
    assert failed["spec"]["column"] == "absent" and failed["result"] is None and failed["reason"]
    undefined = json.loads(await raw_response(ctx, {"method": "mean", "column": "w"}))
    assert undefined["status"] == "undefined" and undefined["claim"] is None
    assert undefined["spec"]["method"] == "mean" and undefined["result"]["value"] is None and undefined["reason"]
    invalid = json.loads(await raw_response(ctx, {"method": "event_rate", "event": pred("won", "eq", "boolean", "true")}))
    assert invalid["status"] == "invalid" and invalid["claim"] is None and invalid["spec"] is None
    assert invalid["allowed_corrections"] and invalid["reason"]


@pytest.mark.parametrize("tamper", ["value", "group", "spec", "id"])
async def test_tampered_or_stale_claims_remain_rejected(tamper):
    ctx = context(FRAME)
    row = await measure(ctx, "sum", column="v", grouping={"columns": ["g"], "missing": "exclude", "limit": 3})
    claim = json.loads(json.dumps(row["claim"]))
    if tamper == "value":
        claim["result"]["groups"][0]["measure"]["value"] = "1"
    elif tamper == "group":
        claim["result"]["groups"][0]["key"][0]["value"] = "ZZ"
    elif tamper == "spec":
        claim["spec"]["grouping"]["missing"] = "include"
    else:
        claim["evidence_id"] = "stale/" + claim["evidence_id"]
    report = AnalystOutput(final_report_markdown="Result [[1]]", hypothesis_validation="Descriptive only.",
                           validation_notes=["Review."], claims=[ScalarClaim.model_validate(claim)])
    assert any("Claim 1" in issue for issue in check_claims(report, ctx.deps.evidence, ctx.frames, set()))
