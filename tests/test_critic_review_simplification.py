"""Phase 1A regressions: compact Critic review projection and ranking comparison cues."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

import missions
from agents import measure_table
from lib.critic_review import build_ranking_comparison_cues, critic_review_payload
from lib.measurements import GroupedResult, MeasurementSpec, ScalarClaim, calculate
from lib.profile_payload import model_profile
from lib.validation import Attempt, Evidence, EvidenceLedger
from generated_modules.data_profiler import get_full_profile
from schema import (
    AnalystDraft,
    AnalystOutput,
    BlockingFindingResolution,
    CorrectedLine,
    CriticalFinding,
    CriticReport,
    DraftCorrection,
    ObligationResponse,
    RevisionRewrite,
)
from test_mission_reliability import (
    evidence_check_responses_for,
    obligations_for_prompt,
    runtime,  # noqa: F401
)


def _sanitized_k6_frame() -> pd.DataFrame:
    """Synthetic 9-cell (channel x region) table where sales and cost have different leaders and laggards.

    Sales totals: mkt/Central=935 (Rank 1) > partner/Central=920 (Rank 2) > ... > partner/West=780 (Rank 9).
    Cost totals:  partner/Central=790 (Rank 1) > ... > direct/West=600 (Rank 9).
    """
    rows = [
        ("mkt", "Central", 935, 755, 25),
        ("partner", "Central", 920, 790, 26),
        ("partner", "East", 910, 780, 24),
        ("mkt", "East", 880, 710, 23),
        ("direct", "Central", 870, 650, 22),
        ("direct", "East", 830, 610, 24),
        ("direct", "West", 815, 600, 22),
        ("mkt", "West", 790, 645, 21),
        ("partner", "West", 780, 648, 20),
    ]
    return pd.DataFrame(rows, columns=["channel", "region", "sales", "cost", "units"])


def _grouped_claim(
    df: pd.DataFrame,
    *,
    table: str = "T",
    method: str = "sum",
    column: str | None = "sales",
    grouping_cols: tuple[str, ...] = ("channel", "region"),
    missing: str = "exclude",
    limit: int = 10,
    filters: tuple[dict, ...] = (),
    population: str = "analytical_rows",
    evidence_id: str = "att/hash/1",
) -> ScalarClaim:
    payload: dict = {
        "table": table,
        "method": method,
        "population": population,
        "grouping": {"columns": list(grouping_cols), "missing": missing, "view": "rank", "limit": limit},
    }
    if column is not None:
        payload["column"] = column
    if filters:
        payload["filters"] = list(filters)
    spec = MeasurementSpec.model_validate(payload)
    res = calculate(spec, df)
    assert isinstance(res, GroupedResult) and res.defined
    return ScalarClaim(spec=spec, result=res, evidence_id=evidence_id)


def _output(
    claims: list[ScalarClaim],
    markdown: str,
    *,
    hypothesis: str = "Descriptive summary.",
    limitations: list[str] | None = None,
    obligations: list[ObligationResponse] | None = None,
) -> AnalystOutput:
    return AnalystOutput(
        claims=claims,
        obligations=obligations or [],
        material_limitations=limitations or [],
        validation_notes=["Checked."],
        hypothesis_validation=hypothesis,
        final_report_markdown=markdown,
    )


# ---------------------------------------------------------------------------
# 1. Ranking comparison cues: core K6 conflict, agreeing, ties, truncation, scope
# ---------------------------------------------------------------------------


def test_k6_shape_surfaces_conflicting_leaders_and_laggards_across_prose_and_obligation():
    df = _sanitized_k6_frame()
    sales_claim = _grouped_claim(df, column="sales", evidence_id="a/s/1")
    cost_claim = _grouped_claim(df, column="cost", evidence_id="a/c/2")
    report = _output(
        [sales_claim, cost_claim],
        (
            "## Findings\n"
            "- Partner/Central leads both sales and cost, while direct/West is lowest on both [[1]] [[2]].\n"
        ),
        obligations=[
            ObligationResponse(
                obligation_id="Q1",
                kind="primary_question",
                prompt="Which cell has the highest and lowest sales and cost?",
                status="answered",
                claim_refs=[1, 2],
                summary="Partner/Central leads both totals and direct/West trails both.",
            )
        ],
    )

    cues = build_ranking_comparison_cues(report)
    assert len(cues) == 1
    cue = cues[0]
    assert cue["cue_id"] == "RC1"
    assert cue["claim_refs"] == [1, 2]
    assert cue["leaders_differ"] is True
    assert cue["laggards_differ"] is True
    assert cue["text_locations"] == ["final_report_markdown:line 2", "obligation:Q1"]
    assert "has_truncated_rankings" not in cue

    c1, c2 = cue["claims"]
    assert c1["leaders"]["groups"] == ['channel="mkt", region="Central"']
    assert c1["leaders"]["value"] == "935"
    assert c1["laggards"]["groups"] == ['channel="partner", region="West"']
    assert c1["laggards"]["value"] == "780"
    assert c2["leaders"]["groups"] == ['channel="partner", region="Central"']
    assert c2["leaders"]["value"] == "790"
    assert c2["laggards"]["groups"] == ['channel="direct", region="West"']
    assert c2["laggards"]["value"] == "600"


def test_agreeing_rankings_emit_no_cue():
    df = pd.DataFrame({
        "g": ["A", "B", "C"],
        "x": [30, 20, 10],
        "y": [300, 200, 100],
    })
    c1 = _grouped_claim(df, column="x", grouping_cols=("g",), evidence_id="a/1/1")
    c2 = _grouped_claim(df, column="y", grouping_cols=("g",), evidence_id="a/2/2")
    report = _output([c1, c2], "A leads and C trails on both measures [[1]] [[2]].")
    assert build_ranking_comparison_cues(report) == []


def test_ties_handled_accurately_for_identical_ties_partial_ties_and_all_tied():
    # Identical ties at both leader and laggard -> no conflict.
    df_same = pd.DataFrame({
        "g": ["A", "B", "C", "D"],
        "x": [100, 100, 50, 50],
        "y": [10, 10, 5, 5],
    })
    rep_same = _output(
        [
            _grouped_claim(df_same, column="x", grouping_cols=("g",), evidence_id="a/1/1"),
            _grouped_claim(df_same, column="y", grouping_cols=("g",), evidence_id="a/2/2"),
        ],
        "Tied top and bottom [[1]] [[2]].",
    )
    assert build_ranking_comparison_cues(rep_same) == []

    # Tied leader {A, B} vs unique leader {A}; tied laggard {C, D} vs unique laggard {D}.
    df_diff = pd.DataFrame({
        "g": ["A", "B", "C", "D"],
        "x": [100, 100, 50, 50],
        "y": [120, 90, 60, 40],
    })
    rep_diff = _output(
        [
            _grouped_claim(df_diff, column="x", grouping_cols=("g",), evidence_id="a/1/1"),
            _grouped_claim(df_diff, column="y", grouping_cols=("g",), evidence_id="a/2/2"),
        ],
        "Compare leaders and laggards [[1]] [[2]].",
    )
    cues = build_ranking_comparison_cues(rep_diff)
    assert len(cues) == 1
    assert cues[0]["leaders_differ"] is True and cues[0]["laggards_differ"] is True
    assert cues[0]["claims"][0]["leaders"]["tied"] is True
    assert set(cues[0]["claims"][0]["leaders"]["groups"]) == {'g="A"', 'g="B"'}
    assert cues[0]["claims"][1]["leaders"]["tied"] is False
    assert cues[0]["claims"][0]["laggards"]["tied"] is True
    assert cues[0]["claims"][1]["laggards"]["tied"] is False

    # All groups tied on claim 1 vs differentiated ranking on claim 2.
    df_flat = pd.DataFrame({"g": ["A", "B", "C"], "x": [10, 10, 10], "y": [30, 20, 10]})
    rep_flat = _output(
        [
            _grouped_claim(df_flat, column="x", grouping_cols=("g",), evidence_id="a/1/1"),
            _grouped_claim(df_flat, column="y", grouping_cols=("g",), evidence_id="a/2/2"),
        ],
        "Flat vs ranked [[1]] [[2]].",
    )
    flat_cues = build_ranking_comparison_cues(rep_flat)
    assert len(flat_cues) == 1
    assert flat_cues[0]["claims"][0]["all_groups_tied"] is True
    assert flat_cues[0]["leaders_differ"] is True and flat_cues[0]["laggards_differ"] is True


def test_truncated_rankings_never_infer_global_minimum():
    # Both truncated (limit=2 out of 4 groups), same leader A, different lowest_shown (B vs C).
    # Because global minimum is unobserved, NO cue should be emitted.
    df_agree_top = pd.DataFrame({
        "g": ["A", "B", "C", "D"],
        "x": [100, 80, 20, 10],
        "y": [100, 20, 80, 10],
    })
    rep_agree_top = _output(
        [
            _grouped_claim(df_agree_top, column="x", grouping_cols=("g",), limit=2, evidence_id="a/1/1"),
            _grouped_claim(df_agree_top, column="y", grouping_cols=("g",), limit=2, evidence_id="a/2/2"),
        ],
        "Top two shown [[1]] [[2]].",
    )
    assert build_ranking_comparison_cues(rep_agree_top) == []

    # Both truncated with DIFFERING leaders -> cue emitted for leaders only; laggards_differ=None.
    df_diff_top = pd.DataFrame({
        "g": ["A", "B", "C", "D"],
        "x": [100, 80, 20, 10],
        "y": [80, 100, 20, 10],
    })
    rep_diff_top = _output(
        [
            _grouped_claim(df_diff_top, column="x", grouping_cols=("g",), limit=2, evidence_id="a/1/1"),
            _grouped_claim(df_diff_top, column="y", grouping_cols=("g",), limit=2, evidence_id="a/2/2"),
        ],
        "Top two shown [[1]] [[2]].",
    )
    cues = build_ranking_comparison_cues(rep_diff_top)
    assert len(cues) == 1
    assert cues[0]["leaders_differ"] is True
    assert cues[0]["laggards_differ"] is None
    assert cues[0]["has_truncated_rankings"] is True
    for item in cues[0]["claims"]:
        assert item["all_groups_shown"] is False
        assert item["global_minimum_known"] is False
        assert "laggards" not in item
        assert "lowest_shown" in item

    # Top-rank tie overflowing limit (3 groups tied at rank 1, limit=2 -> leaders may be truncated).
    df_top_tie = pd.DataFrame({
        "g": ["A", "B", "C", "D"],
        "x": [100, 100, 100, 50],  # limit=2 shows {A, B} with omitted=2 -> may include C!
        "y": [100, 100, 100, 50],  # complete shows {A, B, C} -> {A, B} is a subset, so cannot prove conflict!
        "z": [10, 20, 30, 200],    # complete shows {D} -> {A, B} is NOT a subset of {D} -> definite conflict!
    })
    c_trunc = _grouped_claim(df_top_tie, column="x", grouping_cols=("g",), limit=2, evidence_id="a/1/1")
    c_superset = _grouped_claim(df_top_tie, column="y", grouping_cols=("g",), limit=4, evidence_id="a/2/2")
    c_disjoint = _grouped_claim(df_top_tie, column="z", grouping_cols=("g",), limit=4, evidence_id="a/3/3")
    assert build_ranking_comparison_cues(_output([c_trunc, c_superset], "Compare [[1]] [[2]].")) == []
    disjoint_cues = build_ranking_comparison_cues(_output([c_trunc, c_disjoint], "Compare [[1]] [[2]]."))
    assert len(disjoint_cues) == 1
    assert disjoint_cues[0]["leaders_differ"] is True
    assert disjoint_cues[0]["claims"][0]["leaders"]["may_be_truncated"] is True


def test_incompatible_scopes_never_compared_while_reordered_grouping_and_missing_keys_work():
    df = pd.DataFrame({
        "channel": ["a", "a", "b", None],
        "region": ["E", "W", "E", "W"],
        "tier": ["p", "p", "s", "s"],
        "x": [100, 20, 10, 5],
        "y": [5, 10, 20, 100],
    })
    # Different tables
    c_t1 = _grouped_claim(df, table="T1", column="x", grouping_cols=("channel",), evidence_id="a/1/1")
    c_t2 = _grouped_claim(df, table="T2", column="y", grouping_cols=("channel",), evidence_id="a/2/2")
    assert build_ranking_comparison_cues(_output([c_t1, c_t2], "Compare [[1]] [[2]].")) == []

    # Different populations (analytical_rows vs joined_rows)
    c_joined = ScalarClaim(
        spec=c_t1.spec.model_copy(update={"population": "joined_rows"}),
        result=c_t1.result,
        evidence_id="a/j/2",
    )
    assert build_ranking_comparison_cues(_output([c_t1, c_joined], "Compare [[1]] [[2]].")) == []

    # Different filters
    c_f1 = _grouped_claim(
        df, column="x", grouping_cols=("channel",),
        filters=({"column": "tier", "op": "eq", "operands": [{"kind": "text", "value": "p"}]},),
        evidence_id="a/1/1",
    )
    c_f2 = _grouped_claim(df, column="y", grouping_cols=("channel",), evidence_id="a/2/2")
    assert build_ranking_comparison_cues(_output([c_f1, c_f2], "Compare [[1]] [[2]].")) == []

    # Different grouping columns
    c_g1 = _grouped_claim(df, column="x", grouping_cols=("channel",), evidence_id="a/1/1")
    c_g2 = _grouped_claim(df, column="y", grouping_cols=("channel", "region"), evidence_id="a/2/2")
    assert build_ranking_comparison_cues(_output([c_g1, c_g2], "Compare [[1]] [[2]].")) == []

    # Different missing-key policy (include vs exclude)
    c_inc = _grouped_claim(df, column="x", grouping_cols=("channel",), missing="include", evidence_id="a/1/1")
    c_exc = _grouped_claim(df, column="y", grouping_cols=("channel",), missing="exclude", evidence_id="a/2/2")
    assert build_ranking_comparison_cues(_output([c_inc, c_exc], "Compare [[1]] [[2]].")) == []

    # Both include missing keys -> missing key group (None) cleanly distinguished and compared!
    c_inc_y = _grouped_claim(df, column="y", grouping_cols=("channel",), missing="include", evidence_id="a/3/3")
    inc_cues = build_ranking_comparison_cues(_output([c_inc, c_inc_y], "Compare [[1]] [[2]]."))
    assert len(inc_cues) == 1
    assert inc_cues[0]["claims"][0]["laggards"]["groups"] == ["channel=missing"]
    assert inc_cues[0]["claims"][1]["leaders"]["groups"] == ["channel=missing"]

    # Reordered grouping columns on identical scope: agreeing rankings produce NO cue; differing produce accurate cue.
    df_reord = pd.DataFrame({"c1": ["A", "B"], "c2": ["X", "Y"], "x": [50, 10], "y": [500, 100]})
    c_ab = _grouped_claim(df_reord, column="x", grouping_cols=("c1", "c2"), evidence_id="a/1/1")
    c_ba = _grouped_claim(df_reord, column="y", grouping_cols=("c2", "c1"), evidence_id="a/2/2")
    assert build_ranking_comparison_cues(_output([c_ab, c_ba], "Agreeing reordered [[1]] [[2]].")) == []


def test_single_ranking_and_repeated_citations_never_duplicate_or_emit_spurious_cues():
    df = _sanitized_k6_frame()
    c1 = _grouped_claim(df, column="sales", evidence_id="a/1/1")
    c2 = _grouped_claim(df, column="cost", evidence_id="a/2/2")

    # Single claim repeated 4 times -> no cue, and projected once in cited_claims.
    ledger = EvidenceLedger(attempt_id="att1")
    ledger.records[c1.evidence_id] = Evidence("measurement", "computed", "T", spec=c1.spec, result=c1.result, origin="tool")
    rep_single = _output([c1], "Repeated [[1]] and [[1]] again.\nAnd [[1]] plus [[1]].")
    assert build_ranking_comparison_cues(rep_single) == []
    proj = critic_review_payload(Attempt(evidence=ledger, report=rep_single, render_presentation=False), {})
    assert len(proj["cited_claims"]) == 1
    assert proj["cited_claims"][0]["claim_ref"] == 1
    assert "ranking_comparison_cues" not in proj

    # Two conflicting claims cited on SEPARATE lines (never co-cited) -> no cue.
    rep_sep = _output([c1, c2], "Sales ranking [[1]].\nCost ranking [[2]].")
    assert build_ranking_comparison_cues(rep_sep) == []

    # Same co-cited pair across 3 lines -> deduplicated into 1 cue with all 3 locations.
    rep_multi = _output(
        [c1, c2],
        "First [[1]] [[2]].\nSecond [[2]] [[1]].",
        hypothesis="Overview [[1]] [[2]].",
    )
    cues = build_ranking_comparison_cues(rep_multi)
    assert len(cues) == 1
    assert cues[0]["text_locations"] == [
        "final_report_markdown:line 1",
        "final_report_markdown:line 2",
        "hypothesis_validation",
    ]


# ---------------------------------------------------------------------------
# 2. Compact Critic projection: digest binding, uncited/failed evidence, reduction
# ---------------------------------------------------------------------------


def test_critic_projection_verifies_digest_and_preserves_uncited_and_failed_evidence():
    df = _sanitized_k6_frame()
    profile = model_profile(get_full_profile(df))
    c1 = _grouped_claim(df, column="sales", evidence_id="att/c1/1")
    c2 = _grouped_claim(df, column="cost", evidence_id="att/c2/2")
    uncited_spec = MeasurementSpec.model_validate({
        "table": "T", "method": "row_count",
        "grouping": {"columns": ["channel"], "missing": "exclude"},
    })
    uncited_res = calculate(uncited_spec, df)
    failed_spec = MeasurementSpec.model_validate({"table": "T", "method": "min", "column": "channel"})

    ledger = EvidenceLedger(attempt_id="att")
    ledger.add_profiles({"T": get_full_profile(df)}, {"T": df})
    ledger.records[c1.evidence_id] = Evidence("measurement", "computed", "T", spec=c1.spec, result=c1.result, origin="tool", attempt_id="att")
    ledger.records[c2.evidence_id] = Evidence("measurement", "computed", "T", spec=c2.spec, result=c2.result, origin="tool", attempt_id="att")
    ledger.records["att/u/3"] = Evidence("measurement", "computed", "T", spec=uncited_spec, result=uncited_res, origin="tool", attempt_id="att")
    ledger.records["att/f/4"] = Evidence(
        "measurement", "failed", "T", spec=failed_spec,
        reason="Column 'channel' requires numeric observations.", origin="tool", attempt_id="att",
    )
    ledger.records["att/i/5"] = Evidence(
        "measurement", "invalid", "T", invalid_key="invalid/abc",
        reason="Invalid measurement contract.", origin="tool", attempt_id="att",
    )
    ledger.records["att/p/6"] = Evidence("python", "computed", origin="tool", attempt_id="att")

    report = _output([c1, c2], "Compare [[1]] and [[2]].")
    attempt = Attempt(evidence=ledger, report=report, render_presentation=False, issues=())
    canonical_before = json.dumps({"profiler": {"T": profile}, **attempt.review_payload()})
    digest = attempt.digest()

    # Wrong digest fails closed.
    with pytest.raises(ValueError, match="digest disagrees"):
        critic_review_payload(attempt, {"T": profile}, review_digest="0" * 64)

    projected = critic_review_payload(attempt, {"T": profile}, review_digest=digest)
    assert projected["review_digest"] == digest
    assert attempt.digest() == digest  # Canonical state untouched.
    assert "evidence" not in projected
    assert "claims" not in projected["report"]
    assert len(projected["cited_claims"]) == 2
    assert projected["exploratory_python_calls"] == {"computed": 1}

    # Uncited computed, failed, and invalid measurements are partitioned cleanly in measurement_audit;
    # redundant standard profiler records (already in profiler) are omitted.
    audit = projected["measurement_audit"]
    assert [item["evidence_id"] for item in audit["uncited_computed"]] == ["att/u/3"]
    assert audit["uncited_computed"][0]["ranking_summary"]["group_count"] == 3
    assert [item["evidence_id"] for item in audit["failed_or_undefined"]] == ["att/f/4"]
    assert audit["failed_or_undefined"][0]["status"] == "failed" and "numeric" in audit["failed_or_undefined"][0]["reason"]
    assert audit["invalid_attempts"] == [
        {"table": "T", "reason": "Invalid measurement contract.", "count": 1, "attempts": [1]}
    ]

    compact_after = json.dumps(projected, separators=(",", ":"), ensure_ascii=False)
    assert len(compact_after) < len(canonical_before) * 0.55


# ---------------------------------------------------------------------------
# 3. End-to-end orchestration in BOTH planning modes (cdo & autonomous)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("planning_mode", ["cdo", "autonomous"])
@pytest.mark.parametrize("critic_rejects_contradiction", [True, False])
async def test_k6_regression_end_to_end_both_planning_modes(
    planning_mode, critic_rejects_contradiction, tmp_path, runtime
):
    if planning_mode == "cdo":
        source_path = tmp_path / "InvoicesSanitized.xlsx"
        with pd.ExcelWriter(source_path) as writer:
            _sanitized_k6_frame().to_excel(writer, sheet_name="InvoicesSanitized", index=False)
            pd.DataFrame({"note_id": [1, 2]}).to_excel(writer, sheet_name="Notes", index=False)
        multi = runtime.multi.return_value.output
        multi.analysis_mode = "separate"
        multi.joins_to_execute = []
        multi.business_hypothesis = "Channel and region cells differ on total sales and total cost."
        multi.primary_questions = ["Which channel and region cells have the highest and lowest sales and cost?"]
        multi.per_sheet_plans = [
            multi.per_sheet_plans[0].model_copy(update={
                "sheet_name": "InvoicesSanitized",
                "id_like_columns": [],
                "excluded_from_profiling": [],
                "correlation_columns": ["sales", "cost", "units"],
            })
        ]
    else:
        source_path = tmp_path / "InvoicesSanitized.csv"
        _sanitized_k6_frame().to_csv(source_path, index=False)

    captured_critic_payloads: list[dict] = []
    captured_raw_lengths: list[tuple[int, int]] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        s_res = json.loads(await measure_table(
            ctx, "InvoicesSanitized",
            measurement={
                "method": "sum", "column": "sales",
                "grouping": {"columns": ["channel", "region"], "missing": "exclude", "limit": 9},
            },
        ))
        c_res = json.loads(await measure_table(
            ctx, "InvoicesSanitized",
            measurement={
                "method": "sum", "column": "cost",
                "grouping": {"columns": ["channel", "region"], "missing": "exclude", "limit": 9},
            },
        ))
        # Also issue an uncited grouped count to verify material uncited evidence visibility.
        await measure_table(
            ctx, "InvoicesSanitized",
            measurement={
                "method": "row_count",
                "grouping": {"columns": ["channel"], "missing": "exclude", "limit": 5},
            },
        )
        s_ref, c_ref = s_res["report_refs"][0], c_res["report_refs"][0]
        if critic_rejects_contradiction:
            # Reproduce K6 false joint-extrema opening.
            line = (
                f"- The strongest cell is partner/Central for both total sales and total cost, "
                f"while the weakest cell is direct/West for both totals [[{s_ref}]] [[{c_ref}]]."
            )
            hyp = f"Partner/Central leads both totals and direct/West trails both [[{s_ref}]] [[{c_ref}]]."
        else:
            # Truthful prose with differing extrema (valid and publishable).
            line = (
                f"- Total sales peak in mkt/Central and bottom in partner/West, whereas total cost peaks in "
                f"partner/Central and bottoms in direct/West [[{s_ref}]] [[{c_ref}]]."
            )
            hyp = f"Sales and cost rankings have different leaders and laggards [[{s_ref}]] [[{c_ref}]]."
        obs = obligations_for_prompt(prompt, [s_ref, c_ref]) if planning_mode == "cdo" else []
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[s_ref, c_ref],
            obligations=obs,
            material_limitations=["Descriptive single-table sums only; non-causal."],
            validation_notes=["Verified grouped sums."],
            hypothesis_validation=hyp,
            final_report_markdown=f"## Findings\n{line}",
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        captured_critic_payloads.append(payload)
        attempt = runtime.validate.call_args.args[0]
        canonical_len = len(json.dumps({"profiler": payload["profiler"], **attempt.review_payload()}))
        captured_raw_lengths.append((canonical_len, len(prompt)))

        # Deterministic assertions on the Critic-facing payload:
        assert payload["review_digest"] == attempt.digest()
        assert "evidence" not in payload and "claims" not in payload["report"]
        assert len(payload["cited_claims"]) == 2
        assert payload["cited_claims"][0]["ranking_summary"]["leaders"]["groups"] == ['channel="mkt", region="Central"']
        assert payload["cited_claims"][1]["ranking_summary"]["leaders"]["groups"] == ['channel="partner", region="Central"']
        assert any(u["method"] == "row_count" for u in payload["measurement_audit"]["uncited_computed"])

        # Deterministic ranking comparison cue surfaces exact K6 extrema conflict in both planning modes.
        cues = payload["ranking_comparison_cues"]
        assert len(cues) == 1
        assert cues[0]["claim_refs"] == [1, 2]
        assert cues[0]["leaders_differ"] is True and cues[0]["laggards_differ"] is True
        assert "final_report_markdown:line 2" in cues[0]["text_locations"]
        assert "hypothesis_validation" in cues[0]["text_locations"]

        # Existing comparable_sums evidence check (EC1) remains active and enforced.
        ev_responses = evidence_check_responses_for(payload)
        assert len(ev_responses) == 1 and ev_responses[0].kind == "comparable_sums"

        if critic_rejects_contradiction:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                score=0.2,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="The strongest cell is partner/Central for both total sales and total cost",
                    reason="Claim 1 shows mkt/Central leads sales and partner/West is lowest; prose assigns cost extrema to sales.",
                    severity="block",
                )],
                structural_failures=["Opening bullet contradicts Claim 1 ranking for sales."],
                revision_instructions="Attribute sales extrema to mkt/Central and partner/West and cost extrema to partner/Central and direct/West.",
                evidence_check_responses=ev_responses,
            ))
        return SimpleNamespace(output=CriticReport(
            approved=True,
            presentation_approved=None,
            score=0.92,
            findings=[],
            evidence_check_responses=ev_responses,
        ))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    if planning_mode == "cdo":
        result = await missions.execute_multi_sheet_mission(str(source_path), render_presentation=False)
    else:
        result = await missions.execute_analysis_mission(
            str(source_path),
            render_presentation=False,
            planning_mode="autonomous",
        )

    assert captured_critic_payloads
    # Compact payload is strictly smaller than canonical {"profiler": ..., **review_payload()}.
    for canon_len, compact_len in captured_raw_lengths:
        assert compact_len < canon_len

    if critic_rejects_contradiction:
        assert result["analysis_status"] == "rejected"
        assert result["analytical_result"] is None
        assert result["pptx_path"] is None
    else:
        assert result["analysis_status"] == "completed", result["reason"]
        assert result["critic_decision"] == "approved"
        assert result["analytical_result"] is not None
        assert result["analytical_result"].review_digest == captured_critic_payloads[-1]["review_digest"]
        assert result["validation_status"] == "scoped_checks_passed"


async def test_k6_targeted_post_critic_revision_updates_digest_and_publishes_deck(tmp_path, runtime):
    """Exercise both Critic call sites in missions.py (initial + post-Critic targeted revision) with presentation."""
    csv_path = tmp_path / "InvoicesDeck.csv"
    _sanitized_k6_frame().to_csv(csv_path, index=False)

    captured: list[dict] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        s_res = json.loads(await measure_table(
            ctx, "InvoicesDeck",
            measurement={
                "method": "sum", "column": "sales",
                "grouping": {"columns": ["channel", "region"], "missing": "exclude", "limit": 9},
            },
        ))
        c_res = json.loads(await measure_table(
            ctx, "InvoicesDeck",
            measurement={
                "method": "sum", "column": "cost",
                "grouping": {"columns": ["channel", "region"], "missing": "exclude", "limit": 9},
            },
        ))
        s_ref, c_ref = s_res["report_refs"][0], c_res["report_refs"][0]
        bad_line = (
            f"- Partner/Central is the strongest cell for both sales and cost, while direct/West is weakest for both "
            f"[[{s_ref}]] [[{c_ref}]]."
        )
        obs = obligations_for_prompt(prompt, [s_ref, c_ref])
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[s_ref, c_ref],
            obligations=obs,
            material_limitations=["Descriptive totals only; non-causal."],
            validation_notes=["Verified grouped sums."],
            hypothesis_validation=f"Segment totals vary across channel and region [[{s_ref}]] [[{c_ref}]].",
            final_report_markdown=f"## Findings\n{bad_line}",
            charts=[],
        ))

    def correction(prompt, *, usage_limits):
        req = json.loads(prompt)
        (target, task), = req["targets"].items()
        s_ref, c_ref = task["refs"]
        fixed = (
            f"- Sales peak in mkt/Central and bottom in partner/West, while cost peaks in partner/Central "
            f"and bottoms in direct/West [[{s_ref}]] [[{c_ref}]]."
        )
        return SimpleNamespace(output=DraftCorrection(
            base_digest=req["base_digest"],
            edits=[CorrectedLine(target=target, text=fixed)],
            reason="Rephrase opening bullet to attribute sales and cost extrema accurately.",
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        captured.append(payload)
        ev = evidence_check_responses_for(payload)
        assert "proposed_presentation" in payload
        assert payload["ranking_comparison_cues"][0]["leaders_differ"] is True
        if len(captured) == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                presentation_approved=False,
                score=0.25,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="Partner/Central is the strongest cell for both sales and cost, while direct/West is weakest for both",
                    reason="Rephrase the wording to state only the verified sales extrema (mkt/Central and partner/West) and cost extrema (partner/Central and direct/West).",
                    severity="block",
                )],
                structural_failures=["Rephrase the overstated shared-extrema wording to match the two verified rankings."],
                required_rewrites=[RevisionRewrite(
                    insight_id="insight_1",
                    issue_type="wording",
                    fix_instruction="Rephrase the bullet to state only the verified sales extrema and cost extrema separately.",
                )],
                revision_instructions="Rephrase the opening bullet to narrow the wording to each claim's verified extrema.",
                evidence_check_responses=ev,
            ))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "targeted_revision"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        return SimpleNamespace(output=CriticReport(
            approved=True,
            presentation_approved=True,
            score=0.93,
            findings=[],
            blocking_resolutions=[BlockingFindingResolution(
                finding_id="BF1",
                resolved=True,
                rationale="Revised bullet accurately attributes sales and cost leaders and laggards.",
            )],
            evidence_check_responses=ev,
        ))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correction
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(csv_path), render_presentation=True)
    assert result["analysis_status"] == "completed", result["reason"]
    assert result["presentation_status"] == "generated" and result["pptx_path"] is not None
    assert len(captured) == 2
    # Targeted revision updated the candidate and produced a distinct bound review_digest.
    assert captured[0]["review_digest"] != captured[1]["review_digest"]
    assert result["analytical_result"].review_digest == captured[1]["review_digest"]
    assert any(r["stage"] == "post_critic_revision" for r in result["revision_history"])


# ---------------------------------------------------------------------------
# 4. Unavailable rankings, cutoff ties, and undefined/failed comparisons
# ---------------------------------------------------------------------------


async def test_unavailable_ratio_ranking_preserves_diagnostics_without_implying_rank():
    """Reuse the Filled/Cancelled zero-denominator retail ratio case plus a no-complete-pairs group."""
    from lib.report_compiler import compile_report
    from test_report_compiler import context, draft_for, measure

    df = pd.DataFrame({
        "channel": ["Direct", "Reseller", "Direct", "Reseller", "Direct"],
        "status": ["Filled", "Filled", "Cancelled", "Filled", "Pending"],
        "profit": pd.array([2, 3, 0, None, None], dtype="Int64"),
        "sales": [10, 10, 0, 50, 40],
    })
    ctx = context(df)
    ledger = ctx.deps.evidence

    async def margin(group):
        return await measure(
            ctx,
            "ratio_of_sums",
            numerator_column="profit",
            denominator_column="sales",
            missing_policy="complete_pairs",
            ratio_scale="percent",
            grouping={"columns": [group], "missing": "exclude"},
        )

    channel = await margin("channel")
    status = await margin("status")
    assert status["status"] == "undefined" and status["report_refs"] == []

    report = compile_report(draft_for(channel["report_refs"][0], chart="bar"), ledger)
    attempt = Attempt(evidence=ledger, report=report, render_presentation=False, issues=())
    projected = critic_review_payload(attempt, {}, review_digest=attempt.digest())

    # Cited defined channel ranking distinguishes availability from coverage.
    cited = projected["cited_claims"][0]
    assert cited["ranking_summary"]["ranking_available"] is True
    assert cited["ranking_summary"]["all_groups_shown"] is True
    assert "complete" not in cited["ranking_summary"]
    assert "rows" in cited and cited["rows"][0].startswith("Rank 1 | ")

    # Uncited undefined status ranking preserves diagnostics without implying leaders, laggards, ties, or ranks.
    uncited = next(
        item for item in projected["measurement_audit"]["failed_or_undefined"]
        if item["evidence_id"] == status["evidence_id"]
    )
    assert uncited["status"] == "undefined"
    assert "ranking the full population is unavailable" in uncited["limitation"]
    summary = uncited["ranking_summary"]
    assert summary == {
        "ranking_available": False,
        "all_groups_shown": True,
        "group_count": 3,
        "shown_groups": 3,
        "omitted_groups": 0,
    }
    for forbidden in ("leaders", "laggards", "lowest_shown", "tied", "all_groups_tied", "global_minimum_known"):
        assert forbidden not in summary
    assert "rows" not in uncited
    groups = uncited["groups"]
    assert len(groups) == 3
    assert all("Rank " not in line for line in groups)

    by_status = {line.split(" | ")[0]: line for line in groups}
    assert set(by_status) == {'status="Filled"', 'status="Cancelled"', 'status="Pending"'}
    # Filled: diagnostic value, counts, and paired sums + missingness preserved.
    assert "25" in by_status['status="Filled"']
    assert "n=2/3" in by_status['status="Filled"']
    assert "unknown=1" in by_status['status="Filled"']
    assert "sums=5/20" in by_status['status="Filled"']
    assert "incomplete=1 (num_miss=1, den_miss=0, both=0)" in by_status['status="Filled"']
    # Cancelled: zero denominator count and limitation preserved.
    assert "undefined" in by_status['status="Cancelled"']
    assert "sums=0/0" in by_status['status="Cancelled"']
    assert "zero_den=1" in by_status['status="Cancelled"']
    assert "denominator sum is zero" in by_status['status="Cancelled"']
    # Pending: no complete pairs STILL preserves ratio missingness counts!
    assert "undefined" in by_status['status="Pending"']
    assert "n=0/1" in by_status['status="Pending"']
    assert "paired sums unavailable, incomplete=1 (num_miss=1, den_miss=0, both=0)" in by_status['status="Pending"']
    assert "A ratio requires at least one complete pair." in by_status['status="Pending"']

    # An unavailable ranking must never emit comparison cues even if co-cited on a synthetic report.
    undef_rec = ledger.records[status["evidence_id"]]
    assert undef_rec.spec is not None and isinstance(undef_rec.result, GroupedResult)
    valid_status_spec = MeasurementSpec.model_validate({
        "table": "Orders",
        "method": "sum",
        "column": "sales",
        "grouping": {"columns": ["status"], "missing": "exclude"},
    })
    valid_status_res = calculate(valid_status_spec, df)
    synthetic = _output(
        [
            ScalarClaim(spec=undef_rec.spec, result=undef_rec.result, evidence_id=status["evidence_id"]),
            ScalarClaim(spec=valid_status_spec, result=valid_status_res, evidence_id="att/sales/2"),
        ],
        "Compare [[1]] and [[2]].",
    )
    assert build_ranking_comparison_cues(synthetic) == []


def test_defined_truncated_ranking_with_cutoff_tie_does_not_claim_omitted_rank_lower():
    df = pd.DataFrame({"g": ["A", "B", "C", "D"], "x": [100, 50, 50, 10]})
    claim = _grouped_claim(df, column="x", grouping_cols=("g",), limit=2, evidence_id="att/trunc/1")
    ledger = EvidenceLedger(attempt_id="att")
    ledger.records[claim.evidence_id] = Evidence(
        "measurement", "computed", "T", spec=claim.spec, result=claim.result, origin="tool", attempt_id="att"
    )
    report = _output([claim], "Top groups [[1]].")
    projected = critic_review_payload(Attempt(evidence=ledger, report=report, render_presentation=False), {})

    summary = projected["cited_claims"][0]["ranking_summary"]
    assert summary["ranking_available"] is True
    assert summary["all_groups_shown"] is False
    assert summary["global_minimum_known"] is False
    assert summary["omitted_groups"] == 2
    assert "laggards" not in summary
    assert summary["lowest_shown"]["rank"] == 2
    assert summary["lowest_shown"]["groups"] == ['g="B"']
    note = summary["truncation_note"]
    assert "lower-ranked" not in note
    assert "tie the cutoff rank" in note
    assert "global minimum is not observed" in note


def test_undefined_and_failed_comparisons_preserve_request_typed_keys_operands_and_reason():
    # 1. Relative change from zero with both operands off-screen (limit=1).
    df_zero = pd.DataFrame({"region": ["Top", "ZeroBase", "Target"], "rev": [100, 0, 25]})
    zero_spec = MeasurementSpec.model_validate({
        "table": "T",
        "method": "sum",
        "column": "rev",
        "grouping": {
            "columns": ["region"],
            "missing": "exclude",
            "limit": 1,
            "comparison": {
                "operation": "relative_change",
                "baseline": [{"kind": "text", "value": "ZeroBase"}],
                "target": [{"kind": "text", "value": "Target"}],
            },
        },
    })
    zero_res = calculate(zero_spec, df_zero)
    assert isinstance(zero_res, GroupedResult) and not zero_res.defined and zero_res.comparison is None

    # 2. Absent comparison group with typed integer keys (one operand observed, one absent).
    df_absent = pd.DataFrame({"code": [1, 2], "rev": [10, 20]})
    absent_spec = MeasurementSpec.model_validate({
        "table": "T",
        "method": "sum",
        "column": "rev",
        "grouping": {
            "columns": ["code"],
            "missing": "exclude",
            "comparison": {
                "operation": "difference",
                "baseline": [{"kind": "integer", "value": "1"}],
                "target": [{"kind": "integer", "value": "99"}],
            },
        },
    })
    absent_res = calculate(absent_spec, df_absent)
    assert isinstance(absent_res, GroupedResult) and not absent_res.defined and absent_res.comparison is None

    # 3. Failed measurement (result=None) with a requested grouped comparison.
    failed_spec = MeasurementSpec.model_validate({
        "table": "T",
        "method": "sum",
        "column": "region",
        "grouping": {
            "columns": ["region"],
            "missing": "include",
            "comparison": {
                "operation": "difference",
                "baseline": [None],
                "target": [{"kind": "text", "value": "Top"}],
            },
        },
    })

    ledger = EvidenceLedger(attempt_id="att")
    ledger.records["att/zero/1"] = Evidence(
        "measurement", "undefined", "T", spec=zero_spec, result=zero_res,
        reason=zero_res.limitation, origin="tool", attempt_id="att",
    )
    ledger.records["att/absent/2"] = Evidence(
        "measurement", "undefined", "T", spec=absent_spec, result=absent_res,
        reason=absent_res.limitation, origin="tool", attempt_id="att",
    )
    ledger.records["att/failed/3"] = Evidence(
        "measurement", "failed", "T", spec=failed_spec, result=None,
        reason="Column 'region' requires numeric observations.", origin="tool", attempt_id="att",
    )

    attempt = Attempt(evidence=ledger, report=None, render_presentation=False, issues=())
    projected = critic_review_payload(attempt, {}, review_digest=attempt.digest())
    by_id = {item["evidence_id"]: item for item in projected["measurement_audit"]["failed_or_undefined"]}

    # Verify relative change from zero (off-screen operands preserved, no fabricated result, no ranks).
    z = by_id["att/zero/1"]
    assert z["status"] == "undefined"
    assert z["ranking_summary"] == {
        "ranking_available": False,
        "all_groups_shown": False,
        "group_count": 3,
        "shown_groups": 1,
        "omitted_groups": 2,
    }
    assert "rows" not in z and all("Rank " not in line for line in z["groups"])
    z_comp = z["comparison"]
    assert z_comp["operation"] == "relative_change"
    assert z_comp["status"] == "undefined"
    assert z_comp["baseline_key"] == 'region="ZeroBase"'
    assert z_comp["target_key"] == 'region="Target"'
    assert z_comp["baseline_value"] == "0"
    assert z_comp["target_value"] == "25"
    assert z_comp["reason"] == "Relative change requires a strictly positive baseline."
    assert len(z_comp["off_screen_groups"]) == 2
    assert all("Rank " not in line for line in z_comp["off_screen_groups"])
    assert any('region="ZeroBase" | 0' in line for line in z_comp["off_screen_groups"])
    assert any('region="Target" | 25' in line for line in z_comp["off_screen_groups"])
    for fabricated in ("value", "unit", "precision"):
        assert fabricated not in z_comp

    # Verify absent comparison group (typed integer keys preserved, observed baseline retained, absent target not fabricated).
    a = by_id["att/absent/2"]
    assert a["status"] == "undefined"
    assert a["ranking_summary"] == {
        "ranking_available": False,
        "all_groups_shown": True,
        "group_count": 2,
        "shown_groups": 2,
        "omitted_groups": 0,
    }
    assert "rows" not in a and all("Rank " not in line for line in a["groups"])
    a_comp = a["comparison"]
    assert a_comp["operation"] == "difference"
    assert a_comp["status"] == "undefined"
    assert a_comp["baseline_key"] == "code=integer(1)"
    assert a_comp["target_key"] == "code=integer(99)"
    assert a_comp["baseline_value"] == "10"
    assert "target_value" not in a_comp
    assert a_comp["reason"] == "A comparison group is absent from the stated population."
    for fabricated in ("value", "unit", "precision"):
        assert fabricated not in a_comp

    # Verify failed comparison (result=None) preserves operation, typed keys (including missing key), and reason.
    f = by_id["att/failed/3"]
    assert f["status"] == "failed"
    assert f["grouping"] == {"columns": ["region"], "missing": "include", "view": "rank"}
    f_comp = f["comparison"]
    assert f_comp == {
        "operation": "difference",
        "status": "failed",
        "baseline_key": "region=missing",
        "target_key": 'region="Top"',
        "reason": "Column 'region' requires numeric observations.",
    }
    for fabricated in ("value", "unit", "precision", "baseline_value", "target_value"):
        assert fabricated not in f_comp

