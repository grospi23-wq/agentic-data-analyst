"""Focused offline verification for Profiler Report References V2.

Covers:
- Typed profiler issuance (row_count, missing_count, nonempty missing_percent)
- Mixed typed and legacy references (count vs percent)
- Empty and joined populations
- Stale, malformed, and ambiguous bare profiler/legacy references (never infer units)
- Tampering and cross-presentation forgery
- Unreferenced profiler pruning without suffix parsing
- Replay and revision identity across attempts
- Readable rendering without rounding stored values
- Compact Analyst-facing catalog preserving zero, false, missingness, and unit metadata
  while leaving canonical audit records and Critic evidence intact
- End-to-end Critic gating and transactional publication
"""

from dataclasses import replace
from decimal import Context, Decimal, Inexact, Rounded, localcontext
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import agents
import missions
from generated_modules.data_profiler import get_full_profile
from lib.evidence_charts import publication_chart
from lib.frame_integrity import frame_digest
from lib.joins import JoinInstruction, run_join_plan
from lib.measurements import MeasurementSpec, ScalarClaim, calculate, count_and_population
from lib.population import Population
from lib.report_compiler import (
    CompilationError, compile_report, draft_catalog, evidence_ref, report_ref_entries, report_refs,
)
from lib.revision import revision_diff
from lib.selection import reconcile_selection
from lib.validation import (
    Attempt, Evidence, EvidenceLedger, check_claims, describe_claim, render_claims, retry_review_context,
)
from schema import AggregateClaim, AnalystDraft, CriticReport, DraftChart, DraftObligation
from test_mission_reliability import draft_for, obligations_for_prompt, run_route, runtime, sources  # noqa: F401
from test_scalar_measurements import context, measure


def _profiler_key(ledger: EvidenceLedger, table: str, method: str, column: str | None = None) -> str:
    return next(
        key for key, rec in ledger.records.items()
        if rec.source == "profiler" and rec.table == table and rec.spec is not None
        and rec.spec.method == method and rec.spec.column == column
    )


def _setup_ledger(frames: dict[str, pd.DataFrame], *, join_audits: dict | None = None) -> EvidenceLedger:
    ledger = EvidenceLedger()
    audits = join_audits or {}
    ledger.join_audits.update(audits)
    for name, df in frames.items():
        ledger.source_fingerprints[name] = frame_digest(df)
        if name not in audits:
            ledger.populations[name] = Population.loaded("csv", len(df))
    profiles = {name: get_full_profile(df) for name, df in frames.items()}
    ledger.add_profiles(profiles, frames)
    return ledger


# ---------------------------------------------------------------------------
# 1. Typed profiler issuance, populations (empty & joined), and exact precision
# ---------------------------------------------------------------------------

def test_typed_profiler_issuance_exact_values_and_unique_single_refs():
    frame = pd.DataFrame({
        "a": [1, None, 3],           # 1/3 missing -> 33.3333... (34 sig digits)
        "b": [1, 2, 3],              # 0/3 missing -> 0 (exact)
        "c": [None, None, None],     # 3/3 missing -> 100 (exact)
    })
    ledger = _setup_ledger({"Sales": frame})

    # 1 row_count + 3 missing_count + 3 missing_percent = 7 typed records
    assert len(ledger.records) == 7
    seen_refs: set[str] = set()
    for key, rec in ledger.records.items():
        assert rec.source == "profiler" and rec.origin == "profiler" and rec.status == "computed"
        assert rec.missing_column is None and rec.numerator is None and rec.denominator is None
        assert rec.legacy_count is False
        entries = report_ref_entries(key, rec)
        assert len(entries) == 1 and entries[0][1] == "typed"
        ref = entries[0][0]
        assert ref == evidence_ref(key) and not ref.endswith((":count", ":percent"))
        assert ref not in seen_refs
        seen_refs.add(ref)
        # Exact bit-for-bit match against independent recomputation from trusted frame.
        assert rec.result == calculate(rec.spec, frame, None)

    mc_a = ledger.records[_profiler_key(ledger, "Sales", "missing_count", "a")]
    mp_a = ledger.records[_profiler_key(ledger, "Sales", "missing_percent", "a")]
    mp_b = ledger.records[_profiler_key(ledger, "Sales", "missing_percent", "b")]
    mp_c = ledger.records[_profiler_key(ledger, "Sales", "missing_percent", "c")]
    assert mc_a.result.value == "1" and mc_a.result.unit == "rows" and mc_a.result.precision == "exact"
    assert mp_a.result.value == "33.33333333333333333333333333333333"
    assert mp_a.result.unit == "percent" and mp_a.result.precision == "rounded (34 significant digits)"
    assert mp_a.result.numerator == 1 and mp_a.result.denominator == 3
    assert mp_b.result.value == "0" and mp_b.result.precision == "exact"
    assert mp_c.result.value == "100" and mp_c.result.precision == "exact"


def test_empty_population_issues_row_and_missing_counts_without_missing_percent():
    empty = pd.DataFrame({"a": pd.Series(dtype="float64"), "b": pd.Series(dtype="object")})
    ledger = _setup_ledger({"Empty": empty})

    methods = [(rec.spec.method, rec.spec.column) for rec in ledger.records.values()]
    assert methods == [("row_count", None), ("missing_count", "a"), ("missing_count", "b")]

    refs = [evidence_ref(k) for k in ledger.records]
    draft = AnalystDraft(
        selected_evidence=refs,
        validation_notes=["Checked empty frame."],
        hypothesis_validation=f"Empty population [[{refs[0]}]].",
        final_report_markdown=f"Rows [[{refs[0]}]], missing a [[{refs[1]}]], missing b [[{refs[2]}]].",
    )
    compiled = compile_report(draft, ledger)
    assert not check_claims(compiled, ledger, {"Empty": empty}, set())
    assert all(isinstance(c, ScalarClaim) and c.result.value == "0" for c in compiled.claims)

    # Compact catalog preserves meaningful zero metadata and omits missing_percent.
    cat = draft_catalog(ledger)
    t = cat["profiler"]["Empty"]
    assert t["source_rows"] == 0 and t["eligible"] == 0
    assert t["row_count"]["value"] == "0" and t["row_count"]["valid"] == 0 and t["row_count"]["unknown"] == 0
    assert t["columns"]["a"]["valid"] == 0 and t["columns"]["a"]["unknown"] == 0
    assert "missing_count" in t["columns"]["a"] and "missing_percent" not in t["columns"]["a"]


def test_joined_population_issues_joined_rows_typed_profiler_evidence():
    sales = pd.DataFrame({"id": [1, 2, 3], "amount": [10, 20, 30]})
    regions = pd.DataFrame({"id": [1, 2], "region": ["West", "East"]})
    join = JoinInstruction(
        left_sheet="Sales", right_sheet="Regions", on_column="id",
        join_type="left", result_name="Joined", expected_cardinality="one_to_one",
        purpose="Attach region.", output_grain="left_row", preserve="all_left",
    )
    frames = {"Sales": sales, "Regions": regions}
    batch = run_join_plan(frames, [join])
    ledger = _setup_ledger(frames, join_audits=batch.audits)

    mp_key = _profiler_key(ledger, "Joined", "missing_percent", "region")
    mc_key = _profiler_key(ledger, "Joined", "missing_count", "region")
    rc_key = _profiler_key(ledger, "Joined", "row_count")
    for key in (rc_key, mc_key, mp_key):
        assert ledger.records[key].spec.population == "joined_rows"

    refs = [evidence_ref(rc_key), evidence_ref(mc_key), evidence_ref(mp_key)]
    draft = AnalystDraft(
        selected_evidence=refs,
        validation_notes=["Joined profile check."],
        hypothesis_validation=f"Unmatched rate [[{refs[2]}]].",
        final_report_markdown=f"Joined rows [[{refs[0]}]], missing region [[{refs[1]}]] or [[{refs[2]}]].",
    )
    compiled = compile_report(draft, ledger)
    assert not check_claims(compiled, ledger, frames, set())
    assert compiled.claims[2].result.value == "33.33333333333333333333333333333333"
    assert draft_catalog(ledger)["profiler"]["Joined"]["population"] == "joined_rows"


def test_empty_joined_population_omits_missing_percent():
    sales = pd.DataFrame({"id": [1], "amount": [10]})
    regions = pd.DataFrame({"id": [2], "region": ["East"]})
    join = JoinInstruction(
        left_sheet="Sales", right_sheet="Regions", on_column="id",
        join_type="inner", result_name="JoinedEmpty", expected_cardinality="one_to_one",
        purpose="Inner match.", output_grain="row_pair", preserve="join_semantics",
    )
    frames = {"Sales": sales, "Regions": regions}
    batch = run_join_plan(frames, [join])
    ledger = _setup_ledger(frames, join_audits=batch.audits)
    joined_methods = [
        rec.spec.method for rec in ledger.records.values()
        if rec.source == "profiler" and rec.table == "JoinedEmpty"
    ]
    assert "row_count" in joined_methods and "missing_count" in joined_methods
    assert "missing_percent" not in joined_methods


# ---------------------------------------------------------------------------
# 2. Mixed typed and legacy references (count vs percent)
# ---------------------------------------------------------------------------

async def test_mixed_typed_profiler_typed_measurement_and_legacy_count_coexist():
    frame = pd.DataFrame({"amount": [10, 20, 30], "cost": [None, 4, 8]})
    ctx = context(frame, "Sales")
    ledger = ctx.deps.evidence
    ledger.add_profiles({"Sales": get_full_profile(frame)}, ctx.frames)

    prof_mc = evidence_ref(_profiler_key(ledger, "Sales", "missing_count", "cost"))
    prof_mp = evidence_ref(_profiler_key(ledger, "Sales", "missing_percent", "cost"))
    typed_sum = (await measure(ctx, "sum", table="Sales", column="amount"))["report_refs"][0]
    legacy = json.loads(await agents.measure_table(ctx, "Sales", "cost"))
    leg_cnt, leg_pct = legacy["report_refs"]
    assert leg_cnt.endswith(":count") and leg_pct.endswith(":percent")
    assert len({prof_mc, prof_mp, typed_sum, leg_cnt, leg_pct}) == 5

    draft = AnalystDraft(
        selected_evidence=[prof_mc, prof_mp, typed_sum, leg_cnt, leg_pct],
        validation_notes=["Mixed refs."],
        hypothesis_validation=f"Profiler pct [[{prof_mp}]] and sum [[{typed_sum}]].",
        material_limitations=[f"Missing count [[{prof_mc}]] and legacy [[{leg_cnt}]]."],
        final_report_markdown=(
            f"Profiler count [[{prof_mc}]], profiler pct [[{prof_mp}]], sum [[{typed_sum}]], "
            f"legacy count [[{leg_cnt}]], legacy pct [[{leg_pct}]]."
        ),
        charts=[DraftChart(chart_type="bar", evidence_refs=[prof_mp])],
    )
    compiled = compile_report(draft, ledger)
    assert not check_claims(compiled, ledger, ctx.frames, set(ledger.requested_measurements()))
    assert isinstance(compiled.claims[0], ScalarClaim) and compiled.claims[0].spec.method == "missing_count"
    assert isinstance(compiled.claims[1], ScalarClaim) and compiled.claims[1].spec.method == "missing_percent"
    assert isinstance(compiled.claims[2], ScalarClaim) and compiled.claims[2].spec.method == "sum"
    assert isinstance(compiled.claims[3], AggregateClaim) and compiled.claims[3].unit == "count"
    assert isinstance(compiled.claims[4], AggregateClaim) and compiled.claims[4].unit == "percent"

    rendered = render_claims(compiled.final_report_markdown, compiled)
    assert "missing count(cost): 1 rows" in rendered
    assert "missing percent(cost): 33.33%" in rendered
    assert "Sales: missing cost (count): 1 (1/3)" in rendered
    assert "Sales: missing cost (percent): 33.33% (1/3)" in rendered
    # Stored value remains exact 34-digit precision; chart preserves 15-sig-digit graphical value.
    assert compiled.claims[1].result.value == "33.33333333333333333333333333333333"
    assert publication_chart(compiled.charts[0], compiled.claims).data_points[0].value == 33.3333333333333


# ---------------------------------------------------------------------------
# 3. Stale, malformed, and ambiguous bare profiler/legacy references
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_kind", [
    "typed_profiler_count_suffix",
    "typed_profiler_percent_suffix",
    "typed_profiler_pct_suffix",
    "typed_profiler_stale",
    "typed_profiler_raw_id",
    "typed_profiler_uppercase",
    "typed_profiler_whitespace",
    "ambiguous_bare_legacy_measurement",
    "ambiguous_bare_legacy_profiler_run14",
])
async def test_rejects_stale_malformed_and_ambiguous_bare_references_without_inferring_units(bad_kind):
    frame = pd.DataFrame({"amount": [1, 2, 3], "cost": [None, 4, 8]})
    ctx = context(frame, "Sales")
    ledger = ctx.deps.evidence
    ledger.add_profiles({"Sales": get_full_profile(frame)}, ctx.frames)
    mc_key = _profiler_key(ledger, "Sales", "missing_count", "cost")
    mp_key = _profiler_key(ledger, "Sales", "missing_percent", "cost")
    mc_ref, mp_ref = evidence_ref(mc_key), evidence_ref(mp_key)

    legacy_meas = json.loads(await agents.measure_table(ctx, "Sales", "cost"))
    bare_legacy_meas = evidence_ref(legacy_meas["evidence_id"])

    # Simulate an injected Run-14-style legacy dual-unit profiler record: both units are possible.
    leg_spec = MeasurementSpec(table="Sales", method="missing_count", column="cost", population="analytical_rows")
    leg_res = calculate(leg_spec, frame, None)
    cnt, rows = count_and_population(leg_res)
    leg_prof_key = ledger.add(
        Evidence("profiler", "computed", "Sales", "cost", cnt, rows, spec=leg_spec, result=leg_res, legacy_count=True)
    )
    bare_legacy_prof = evidence_ref(leg_prof_key)

    stale_ledger = _setup_ledger({"Sales": frame})
    stale_ref = evidence_ref(_profiler_key(stale_ledger, "Sales", "missing_count", "cost"))

    bad_ref = {
        "typed_profiler_count_suffix": f"{mc_ref}:count",
        "typed_profiler_percent_suffix": f"{mp_ref}:percent",
        "typed_profiler_pct_suffix": f"{mp_ref}:pct",
        "typed_profiler_stale": stale_ref,
        "typed_profiler_raw_id": mc_key,
        "typed_profiler_uppercase": mc_ref.upper(),
        "typed_profiler_whitespace": f" {mc_ref}",
        "ambiguous_bare_legacy_measurement": bare_legacy_meas,
        "ambiguous_bare_legacy_profiler_run14": bare_legacy_prof,
    }[bad_kind]

    draft = AnalystDraft(
        selected_evidence=[bad_ref],
        validation_notes=["Checked."],
        hypothesis_validation="Descriptive.",
        material_limitations=[f"Limitation [[{bad_ref}]]."],
        final_report_markdown=f"Finding [[{bad_ref}]].",
    )
    # Selection reconciliation MUST abstain and never infer a unit suffix.
    assert reconcile_selection(draft, ledger, ctx.frames) == (draft, None)
    with pytest.raises(CompilationError) as exc_info:
        compile_report(draft, ledger)
    if bad_kind.startswith("ambiguous_bare_legacy"):
        assert "explicit :count or :percent" in str(exc_info.value)
    elif bad_kind in {"typed_profiler_count_suffix", "typed_profiler_percent_suffix"}:
        assert "without adding :count or :percent" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 3b. Versioned typed profiler identity prevents legacy bare alias reinterpretation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method,column", [("row_count", None), ("missing_count", "cost")])
async def test_typed_profiler_identity_versioning_prevents_legacy_alias_reinterpretation(method, column):
    frame = pd.DataFrame({"amount": [1, 2, 3], "cost": [None, 4, 8]})
    fp = frame_digest(frame)
    spec = MeasurementSpec(table="Sales", method=method, column=column, population="analytical_rows")
    result = calculate(spec, frame, None)
    count, rows = count_and_population(result)
    shared_attempt_id = "attempt-fixed-identity-0001"

    # Build two ledgers with genuinely identical attempt_id, fingerprint, spec, required flag, and position=1.
    legacy_ledger = EvidenceLedger(attempt_id=shared_attempt_id)
    typed_ledger = EvidenceLedger(attempt_id=shared_attempt_id)
    for ledger in (legacy_ledger, typed_ledger):
        ledger.source_fingerprints["Sales"] = fp
        ledger.populations["Sales"] = Population.loaded("csv", len(frame))

    legacy_key = legacy_ledger.add(
        Evidence("profiler", "computed", "Sales", column, count, rows, spec=spec, result=result, required=True)
    )
    typed_key = typed_ledger.add(
        Evidence("profiler", "computed", "Sales", spec=spec, result=result, required=True)
    )

    assert legacy_key.endswith("/1") and typed_key.endswith("/1")
    assert legacy_key != typed_key
    legacy_bare = evidence_ref(legacy_key)
    typed_ref = evidence_ref(typed_key)
    assert legacy_bare != typed_ref

    # Old bare profiler alias (and its legacy suffixes) must NEVER resolve on the typed ledger.
    for stale_or_legacy_ref in (legacy_bare, f"{legacy_bare}:count", f"{legacy_bare}:percent"):
        bad_draft = draft_for(stale_or_legacy_ref)
        assert reconcile_selection(bad_draft, typed_ledger, {"Sales": frame}) == (bad_draft, None)
        with pytest.raises(CompilationError):
            compile_report(bad_draft, typed_ledger)

    # The versioned typed profiler ref compiles and verifies cleanly.
    compiled = compile_report(draft_for(typed_ref), typed_ledger)
    assert not check_claims(compiled, typed_ledger, {"Sales": frame}, set())

    # Existing measurement and legacy measure_table tool identities remain unversioned and unchanged.
    ctx = context(frame, "Sales")
    typed_meas = await measure(ctx, "sum", table="Sales", column="amount")
    legacy_meas = json.loads(await agents.measure_table(ctx, "Sales", "cost"))
    for key in (typed_meas["evidence_id"], legacy_meas["evidence_id"]):
        rec = ctx.deps.evidence.records[key]
        expected_identity = json.dumps([
            rec.attempt_id, rec.source, rec.spec.model_dump_json(), rec.fingerprint, rec.required,
        ])
        expected_prefix = f"{rec.attempt_id}/{hashlib.sha256(expected_identity.encode()).hexdigest()}/"
        assert rec.key_prefix() == expected_prefix
        assert key.startswith(expected_prefix)


# ---------------------------------------------------------------------------
# 4. Tampering and cross-presentation forgery
# ---------------------------------------------------------------------------

def test_tampered_profile_and_cross_presentation_claims_are_rejected():
    frame = pd.DataFrame({"amount": [1, 2, 3], "cost": [None, 4, 8]})
    profile = get_full_profile(frame)
    profile.missing_data.column_stats["cost"]["count"] = 2  # Tampered: true missing count is 1.

    ledger = EvidenceLedger()
    ledger.source_fingerprints["Sales"] = frame_digest(frame)
    ledger.populations["Sales"] = Population.loaded("csv", len(frame))
    ledger.add_profiles({"Sales": profile}, {"Sales": frame})

    for method in ("missing_count", "missing_percent"):
        key = _profiler_key(ledger, "Sales", method, "cost")
        compiled = compile_report(draft_for(evidence_ref(key)), ledger)
        issues = check_claims(compiled, ledger, {"Sales": frame}, set())
        assert any("differs from the current verified scalar measurement" in i for i in issues)

    # Clean ledger: forging an AggregateClaim against a typed profiler record must fail check_claims.
    clean = _setup_ledger({"Sales": frame})
    mc_key = _profiler_key(clean, "Sales", "missing_count", "cost")
    compiled = compile_report(draft_for(evidence_ref(mc_key)), clean)
    forged_agg = AggregateClaim(
        table="Sales", population="analytical_rows", missing_column="cost",
        unit="count", numerator=1, denominator=3, value=1, evidence_id=mc_key,
    )
    forged_report = compiled.model_copy(update={"claims": [forged_agg]})
    issues = check_claims(forged_report, clean, {"Sales": frame}, set())
    assert any("lacks matching current aggregate evidence" in i for i in issues)


# ---------------------------------------------------------------------------
# 5. Unreferenced pruning without suffix parsing
# ---------------------------------------------------------------------------

async def test_unreferenced_typed_profiler_pruning_without_suffix_parsing():
    frame = pd.DataFrame({"amount": [2, 5, None], "cost": [1, 4, 2]})
    ctx = context(frame, "Sales")
    ledger = ctx.deps.evidence
    ledger.add_profiles({"Sales": get_full_profile(frame)}, ctx.frames)

    rc_ref = evidence_ref(_profiler_key(ledger, "Sales", "row_count"))
    mc_ref = evidence_ref(_profiler_key(ledger, "Sales", "missing_count", "amount"))
    mp_ref = evidence_ref(_profiler_key(ledger, "Sales", "missing_percent", "amount"))
    sum_ref = (await measure(ctx, "sum", table="Sales", column="amount"))["report_refs"][0]

    # Draft cites missing_percent and sum, omits sum from selected_evidence, and over-selects
    # unreferenced row_count and missing_count (for the same column!).
    draft = AnalystDraft(
        selected_evidence=[rc_ref, mc_ref, mp_ref],
        validation_notes=["Checked amount."],
        hypothesis_validation="Descriptive.",
        final_report_markdown=f"Missing share [[{mp_ref}]] and total [[{sum_ref}]].",
    )
    reconciled, audit = reconcile_selection(draft, ledger, ctx.frames)
    assert audit is not None
    assert reconciled.selected_evidence == [mp_ref, sum_ref]
    assert [p["ref"] for p in audit["pruned"]] == [rc_ref, mc_ref]
    assert [a["ref"] for a in audit["added"]] == [sum_ref]
    assert not check_claims(compile_report(reconciled, ledger), ledger, ctx.frames, set(ledger.requested_measurements()))

    # Tampered unreferenced missing_percent must NOT be pruned.
    mp_key = _profiler_key(ledger, "Sales", "missing_percent", "amount")
    ledger.records[mp_key] = replace(
        ledger.records[mp_key],
        result=ledger.records[mp_key].result.model_copy(update={"value": "99"}),
    )
    draft2 = AnalystDraft(
        selected_evidence=[mp_ref, sum_ref],
        validation_notes=["Checked."],
        hypothesis_validation="Descriptive.",
        final_report_markdown=f"Total [[{sum_ref}]].",
    )
    out2, audit2 = reconcile_selection(draft2, ledger, ctx.frames)
    assert out2 is draft2 and audit2 is None


# ---------------------------------------------------------------------------
# 6. Replay and revision identity across attempts (count vs percent distinct)
# ---------------------------------------------------------------------------

async def test_retry_mapping_and_revision_diff_keep_count_and_percent_distinct():
    frame = pd.DataFrame({"amount": [1, 2, 3], "cost": [None, 4, 8]})
    ctx1 = context(frame, "Sales")
    ctx2 = context(frame, "Sales")
    for c in (ctx1, ctx2):
        c.deps.evidence.add_profiles({"Sales": get_full_profile(frame)}, c.frames)

    mc1 = evidence_ref(_profiler_key(ctx1.deps.evidence, "Sales", "missing_count", "cost"))
    mp1 = evidence_ref(_profiler_key(ctx1.deps.evidence, "Sales", "missing_percent", "cost"))
    mc2 = evidence_ref(_profiler_key(ctx2.deps.evidence, "Sales", "missing_count", "cost"))
    mp2 = evidence_ref(_profiler_key(ctx2.deps.evidence, "Sales", "missing_percent", "cost"))
    leg1 = json.loads(await agents.measure_table(ctx1, "Sales", "cost"))
    leg2 = json.loads(await agents.measure_table(ctx2, "Sales", "cost"))

    draft1 = AnalystDraft(
        selected_evidence=[mc1, mp1, leg1["report_refs"][0]],
        validation_notes=["Attempt 1."],
        hypothesis_validation=f"Pct [[{mp1}]].",
        final_report_markdown=f"Count [[{mc1}]], pct [[{mp1}]], legacy [[{leg1['report_refs'][0]}]].",
    )
    att1 = Attempt(evidence=ctx1.deps.evidence, report=compile_report(draft1, ctx1.deps.evidence))
    att2 = Attempt(evidence=ctx2.deps.evidence)

    rctx = retry_review_context(att1, att2)
    prof_ref_map = rctx["historical_profiler_report_ref_to_current_ref"]
    assert prof_ref_map[mc1] == mc2 and prof_ref_map[mp1] == mp2 and mc2 != mp2
    meas_ref_map = rctx["historical_measurement_report_ref_to_current_ref"]
    assert meas_ref_map[leg1["report_refs"][0]] == leg2["report_refs"][0]
    assert meas_ref_map[leg1["report_refs"][1]] == leg2["report_refs"][1]
    # Compiled claims compact to their exact respective current_report_ref.
    assert [c["current_report_ref"] for c in rctx["report"]["claims"]] == [mc2, mp2, leg2["report_refs"][0]]

    # revision_diff: identical semantics across attempts produce zero evidence/citation delta.
    draft2_same = AnalystDraft(
        selected_evidence=[mc2, mp2, leg2["report_refs"][0]],
        validation_notes=["Attempt 2."],
        hypothesis_validation=f"Pct [[{mp2}]].",
        final_report_markdown=f"Count [[{mc2}]], pct [[{mp2}]], legacy [[{leg2['report_refs'][0]}]].",
    )
    diff_same = revision_diff(draft1, draft2_same, ctx1.deps.evidence, ctx2.deps.evidence)
    assert "added_evidence" not in diff_same and "removed_evidence" not in diff_same
    assert "added_citations" not in diff_same and "removed_citations" not in diff_same

    # Switching missing_count -> missing_percent (or typed missing_count -> legacy :count) MUST register a diff.
    draft2_swapped = draft_for(mp2, "Count")
    diff_swap = revision_diff(draft_for(mc1, "Count"), draft2_swapped, ctx1.deps.evidence, ctx2.deps.evidence)
    assert diff_swap["removed_evidence"] == [mc1] and diff_swap["added_evidence"] == [mp2]

    draft2_legacy = draft_for(leg2["report_refs"][0], "Count")
    diff_leg = revision_diff(draft_for(mc1, "Count"), draft2_legacy, ctx1.deps.evidence, ctx2.deps.evidence)
    assert diff_leg["removed_evidence"] == [mc1] and diff_leg["added_evidence"] == [leg2["report_refs"][0]]


# ---------------------------------------------------------------------------
# 7. Readable rendering without rounding stored values & isolated Decimal context
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("missing,total,expected_stored,expected_stored_prec,expected_rendered,expected_display_prec", [
    (0, 3, "0", "exact", "0%", "exact"),
    (1, 4, "25", "exact", "25%", "exact"),
    (1, 8, "12.5", "exact", "12.5%", "exact"),
    (1, 32, "3.125", "exact", "3.12%", "display rounded; stored exact"),
    (31, 32, "96.875", "exact", "96.88%", "display rounded; stored exact"),
    (1, 16384, "0.006103515625", "exact", "0.0061%", "display rounded; stored exact"),
    (16383, 16384, "99.993896484375", "exact", "99.9939%", "display rounded; stored exact"),
    (1, 20000, "0.005", "exact", "0.005%", "exact"),
    (19999, 20000, "99.995", "exact", "99.995%", "exact"),
    (1, 100000, "0.001", "exact", "0.001%", "exact"),
    (1, 3, "33.33333333333333333333333333333333", "rounded (34 significant digits)",
     "33.33%", "display rounded; stored rounded (34 significant digits)"),
    (2, 3, "66.66666666666666666666666666666667", "rounded (34 significant digits)",
     "66.67%", "display rounded; stored rounded (34 significant digits)"),
    (1, 30000, "0.003333333333333333333333333333333333", "rounded (34 significant digits)",
     "0.0033%", "display rounded; stored rounded (34 significant digits)"),
    (29999, 30000, "99.99666666666666666666666666666667", "rounded (34 significant digits)",
     "99.9967%", "display rounded; stored rounded (34 significant digits)"),
    (3, 3, "100", "exact", "100%", "exact"),
])
def test_readable_missing_percent_rendering_preserves_unrounded_stored_value(
    missing, total, expected_stored, expected_stored_prec, expected_rendered, expected_display_prec,
):
    spec = MeasurementSpec(table="Sales", method="missing_percent", column="cost", population="analytical_rows")
    frame = pd.DataFrame({"cost": [None] * missing + [1] * (total - missing)})
    result = calculate(spec, frame, None)
    claim = ScalarClaim(spec=spec, result=result, evidence_id="ev-key")

    assert claim.result.value == expected_stored
    assert claim.result.precision == expected_stored_prec
    rendered = describe_claim(claim)
    assert f": {expected_rendered} (" in rendered
    assert f"{missing}/{total}, {expected_display_prec})" in rendered
    if expected_display_prec.startswith("display rounded"):
        assert not rendered.endswith(", exact)")
    # Stored value and precision are never mutated by rendering.
    assert claim.result.value == expected_stored
    assert claim.result.precision == expected_stored_prec


@pytest.mark.parametrize("ambient_prec,traps", [
    (1, []),
    (2, []),
    (2, [Inexact, Rounded]),
    (4, [Inexact, Rounded]),
])
def test_missing_percent_display_isolated_from_reduced_ambient_decimal_context(ambient_prec, traps):
    cases = [
        (1, 32),
        (1, 16384),
        (16383, 16384),
        (1, 20000),
        (19999, 20000),
        (1, 3),
        (29999, 30000),
    ]
    spec = MeasurementSpec(table="Sales", method="missing_percent", column="cost", population="analytical_rows")
    claims = []
    baselines = []
    for missing, total in cases:
        frame = pd.DataFrame({"cost": [None] * missing + [1] * (total - missing)})
        claim = ScalarClaim(spec=spec, result=calculate(spec, frame, None), evidence_id="ev-key")
        claims.append(claim)
        baselines.append(describe_claim(claim))

    with localcontext(Context(prec=ambient_prec, traps=traps)):
        for claim, expected in zip(claims, baselines, strict=True):
            assert describe_claim(claim) == expected


def test_analyst_prompt_distinguishes_exact_and_rounded_profiler_stored_precision():
    prompt = Path("prompts/analyst_synthesis.txt").read_text("utf-8")
    assert "single-presentation report_ref and exact precision" not in prompt
    assert "canonical stored" in prompt and "34 significant digits" in prompt


# ---------------------------------------------------------------------------
# 8. Compact Analyst-facing catalog vs canonical Critic/audit evidence
# ---------------------------------------------------------------------------

async def test_compact_analyst_catalog_preserves_zero_false_missingness_and_unit_while_critic_stays_canonical():
    frame = pd.DataFrame({
        "group": ["A", None, "A"],
        "amount": [0, 5, None],
    })
    ctx = context(frame, "Sales")
    ledger = ctx.deps.evidence
    ledger.add_profiles({"Sales": get_full_profile(frame)}, ctx.frames)
    opt_meas = await measure(
        ctx, "sum", table="Sales", column="amount", required=False,
        grouping={"columns": ["group"], "missing": "include"},
    )
    py_key = ledger.add(Evidence("python", "computed", scalar=0.0))

    analyst_cat = draft_catalog(ledger)
    canonical_cat = ledger.catalog()

    # Canonical audit catalog stays full and keyed by evidence_id.
    assert len(canonical_cat) == len(ledger.records)
    for key in ledger.records:
        assert key in canonical_cat and canonical_cat[key]["attempt_id"] == ledger.attempt_id

    # Compact Analyst catalog drops raw evidence_id keys and attempt_id noise.
    serialized = json.dumps(analyst_cat, separators=(",", ":"))
    assert ledger.attempt_id not in serialized
    assert "profiler" in analyst_cat and "measurements" in analyst_cat and "other" in analyst_cat

    # Profiler metadata preserved (zeros, missingness, unit, precision, exact unrounded value).
    sales_prof = analyst_cat["profiler"]["Sales"]
    assert sales_prof["population"] == "analytical_rows"
    assert sales_prof["source_rows"] == 3 and sales_prof["eligible"] == 3
    assert sales_prof["row_count"]["unknown"] == 0 and sales_prof["row_count"]["unit"] == "rows"
    amt_col = sales_prof["columns"]["amount"]
    assert amt_col["valid"] == 2 and amt_col["unknown"] == 1
    assert amt_col["missing_count"]["unit"] == "rows" and amt_col["missing_count"]["value"] == "1"
    assert amt_col["missing_percent"]["unit"] == "percent"
    assert amt_col["missing_percent"]["numerator"] == 1 and amt_col["missing_percent"]["denominator"] == 3
    assert amt_col["missing_percent"]["value"] == "33.33333333333333333333333333333333"

    # Measurement preserves required=False, zero counts, unit, and None inside GroupRow.key!
    meas_entry, = analyst_cat["measurements"]
    assert meas_entry["required"] is False
    assert meas_entry["report_refs"] == opt_meas["report_refs"]
    assert meas_entry["result"]["filter_unknown"] == 0 and meas_entry["result"]["omitted_groups"] == 0
    assert any(row["key"] == [None] for row in meas_entry["result"]["groups"])
    assert all(row["measure"]["unit"] == "source column units" for row in meas_entry["result"]["groups"])

    # Python exploratory scalar=0.0 is preserved (not stripped as falsy!).
    py_entry, = analyst_cat["other"]
    assert py_entry["source"] == "python" and py_entry["scalar"] == 0.0 and py_entry["report_refs"] == []
    assert py_key in canonical_cat


# ---------------------------------------------------------------------------
# 9. End-to-end Critic gating and retry recovery with typed profiler refs
# ---------------------------------------------------------------------------

async def test_end_to_end_typed_profiler_critic_gating_and_retry_recovery(tmp_path, runtime):
    path = tmp_path / "Sales.csv"
    pd.DataFrame({"amount": [10, 20, 30], "cost": [None, 4, 8]}).to_csv(path, index=False)
    prompts: list[str] = []
    critic_payloads: list[dict] = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        if len(prompts) == 1:
            catalog = json.loads(prompt.split("Current evidence:\n")[1])
            mp_ref = catalog["profiler"]["Sales"]["columns"]["cost"]["missing_percent"]["report_ref"]
            mc_ref = catalog["profiler"]["Sales"]["columns"]["cost"]["missing_count"]["report_ref"]
            sum_ref = (await measure(ctx, "sum", table="Sales", column="amount"))["report_refs"][0]
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[sum_ref, mp_ref, mc_ref],
                obligations=obligations_for_prompt(prompt, [sum_ref, mp_ref]),
                validation_notes=["Used typed profiler and sum."],
                hypothesis_validation=f"Sales [[{sum_ref}]] with missing cost [[{mp_ref}]].",
                material_limitations=[f"Missing count [[{mc_ref}]]."],
                final_report_markdown=f"Total [[{sum_ref}]]; cost missing [[{mc_ref}]] or [[{mp_ref}]].",
                charts=[DraftChart(chart_type="bar", evidence_refs=[mp_ref])],
            ))
        # Attempt 2: zero tool calls, map via retry_review_context.
        rctx = json.loads(prompt.split("Previous attempt:\n")[1].split("\nMeasurements to repeat")[0])
        old_sel = rctx["selected_evidence"]
        pmap = rctx["historical_profiler_report_ref_to_current_ref"]
        mmap = rctx["historical_measurement_report_ref_to_current_ref"]
        new_sum = mmap[old_sel[0]]
        new_mp = pmap[old_sel[1]]
        new_mc = pmap[old_sel[2]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[new_sum, new_mp, new_mc],
            obligations=obligations_for_prompt(prompt, [new_sum, new_mp]),
            validation_notes=["Revised with mapped current refs."],
            hypothesis_validation=f"Confirmed sales [[{new_sum}]] with missing cost [[{new_mp}]].",
            material_limitations=[f"Missing cost rows [[{new_mc}]]."],
            final_report_markdown=f"Revised total [[{new_sum}]]; cost missing [[{new_mc}]] or [[{new_mp}]].",
            charts=[DraftChart(chart_type="bar", evidence_refs=[new_mp])],
        ))

    async def critic(prompt):
        payload = json.loads(prompt)
        critic_payloads.append(payload)
        approved = len(critic_payloads) > 1
        return SimpleNamespace(output=CriticReport(
            approved=approved, presentation_approved=approved,
            score=0.88 if approved else 0.25,
            findings=[],
            revision_instructions=None if approved else "Clarify cost missingness framing.",
        ))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await missions.execute_analysis_mission(str(path))

    assert result["analysis_status"] == "completed" and result["critic_decision"] == "approved"
    assert result["presentation_status"] == "generated" and result["pptx_path"] is not None
    assert "33.33%" in result["narrative"] and "1/3" in result["narrative"]
    assert len(critic_payloads) == 2
    # Canonical review_payload retains full evidence keyed by evidence_id, and the compact Critic
    # projection preserves evidence_id provenance and the unrounded stored value.
    canonical_review = runtime.validate.call_args.args[0].review_payload()
    assert all("/" in key for key in canonical_review["evidence"])
    final_critic = critic_payloads[1]
    assert all("/" in item["evidence_id"] for item in final_critic["cited_claims"])
    mp_claim = final_critic["cited_claims"][1]
    assert mp_claim["method"] == "missing_percent"
    assert mp_claim["value"] == "33.33333333333333333333333333333333"
