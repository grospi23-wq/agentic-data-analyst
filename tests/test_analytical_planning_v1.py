"""Acceptance, adversarial, and regression tests for Analytical Planning Design V1.

Covers:
1. Operation I (n=1), Operation II (n=3), and balanced Control (n=5): equal legacy summaries,
   different TVD planning signals, exact ratio_of_sums joint rates, row permutation invariance,
   varying batch sizes, sparse/omitted strata, scripted end-to-end decision missions, prompt
   privacy / untrusted category text exclusion, and wide-table resource bounds.
2. Evidence-check gates: worked/paid separate sums (including missing-count-only scope statements),
   unmeasured transitive Pearson pairs (x-y, y-z -> x-z), bare approval & contradictory answer
   rejection, passing controls (truthful separate totals, aligned not_missing filters, actual
   negative x-z correlation, reversed operand order, qualitative obligations), stale evidence
   rejection after edits, missing-measurement analytical recovery vs localized scope correction,
   and no publication or successful-memory write on failure.
3. Single-sheet, multi-sheet, and SQL provenance, schema-hash isolation, join restrictions,
   source precision, optional exploration outside mandatory obligations, and replay/recovery.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest

import agents
import missions
from generated_modules.data_profiler import get_full_profile
from lib.data_discovery_lib import _create_sheet_metadata, load_file_discovery, load_sql_discovery
from lib.evidence_checks import build_evidence_checks, verify_evidence_check_responses
from lib.frame_integrity import frame_digest
from lib.measurements import MeasurementSpec, calculate
from lib.planning_profile import (
    MAX_DIMENSION_PAIRS_PER_TABLE,
    MAX_DIMENSIONS_PER_TABLE,
    MAX_NUMERIC_COLUMNS_PER_TABLE,
    MAX_PLANNING_BYTES,
    MAX_PLANNING_CELLS,
    PlanningLimits,
    build_planning_summary,
    build_planning_summary_with_stats,
)
from lib.profile_payload import model_profile
from lib.report_compiler import compile_report, evidence_ref
from lib.validation import Attempt, Review, check_claims, immutable_blocker, obligations_for
from memory_manager import MemoryManager
from memory_schema import generate_schema_hash, mission_memory_key
from schema import (
    AnalysisStrategy,
    AnalystDraft,
    AssertedAssociation,
    AssertedInteraction,
    AssertedRatio,
    AssociationCheckResponse,
    BlockingFindingResolution,
    ComparableSumsCheckResponse,
    CriticalFinding,
    CriticReport,
    DraftCorrection,
    DraftObligation,
    JoinInstruction,
    MultiSheetStrategy,
    SheetAnalysisPlan,
    SpecialistType,
    StrategyExploration,
)
from test_mission_reliability import (  # noqa: F401
    draft_for,
    evidence_check_responses_for,
    obligations_for_prompt,
    run_route,
    runtime,
    sources,
)
from test_scalar_measurements import context, measure, pred


# ---------------------------------------------------------------------------
# Synthetic acceptance fixture (test-only; kept out of production prompts)
# ---------------------------------------------------------------------------

def batches(n: int) -> pd.DataFrame:
    rows = []
    for team, counts, standard in (
        ("A", [9, 7, 7, 4, 3, 3, 3, 3, 3, 3], n),
        ("B", [9, 9, 8, 8, 8, 8, 8, 7, 7, 3], 10 - n),
    ):
        for j, on_time in enumerate(counts):
            tier = "standard" if j < standard else "complex"
            rows.append((team, tier, on_time, 10))
    return pd.DataFrame(rows, columns=["team", "tier", "on_time", "total"])


def _expected_rates(df: pd.DataFrame) -> dict[str, Fraction]:
    out: dict[str, Fraction] = {}
    for team in ("A", "B"):
        sub = df[df["team"] == team]
        out[f"overall:{team}"] = Fraction(int(sub["on_time"].sum()) * 100, int(sub["total"].sum()))
        for tier in ("standard", "complex"):
            cell = sub[sub["tier"] == tier]
            if len(cell):
                out[f"{tier}:{team}"] = Fraction(int(cell["on_time"].sum()) * 100, int(cell["total"].sum()))
    return out


def _single_discovery(df: pd.DataFrame, name: str = "Operations"):
    meta = _create_sheet_metadata(df, name, csv_source=True)
    meta._frame_digest = frame_digest(df)
    from lib.data_discovery_lib import GlobalDiscoveryMap
    return GlobalDiscoveryMap(
        source_path=f"/private/path/{name}.csv",
        source_type="csv",
        sheets={name: meta},
        total_rows=len(df),
    )


# ---------------------------------------------------------------------------
# 1. Acceptance 1: Operations I & II, Control, Planning Signal, Joint Rates
# ---------------------------------------------------------------------------

def test_operations_have_equal_old_summaries_and_distinct_planning_tvd_invariant_to_shuffling():
    op1, op2, ctrl = batches(1), batches(3), batches(5)
    disc1, disc2, disc_c = (_single_discovery(df) for df in (op1, op2, ctrl))

    # 1. Existing sanitized planning metadata and default model profiles match byte-for-byte.
    priv = {"sample_rows": True, "columns": {"__all__": {"sample_values"}}}
    meta_jsons = [d.sheets["Operations"].model_dump_json(exclude=priv) for d in (disc1, disc2, disc_c)]
    assert meta_jsons[0] == meta_jsons[1] == meta_jsons[2]

    prof_jsons = [json.dumps(model_profile(get_full_profile(df)), sort_keys=True) for df in (op1, op2, ctrl)]
    assert prof_jsons[0] == prof_jsons[1] == prof_jsons[2]

    # Schema hash is identical and unaffected by planning summaries.
    assert generate_schema_hash(disc1.model_dump()) == generate_schema_hash(disc2.model_dump())

    # 2. New bounded planning summary distinguishes I (0.40), II (0.20), and Control (0.00).
    for df, disc, expected_tvd in ((op1, disc1, 0.4), (op2, disc2, 0.2), (ctrl, disc_c, 0.0)):
        before = frame_digest(df)
        summary = build_planning_summary(disc, {"Operations": df})
        assert frame_digest(df) == before  # Read-only guarantee.
        assert summary["citable"] is False
        table = summary["tables"][0]
        assert table["scope"] == "complete"
        mix, = table["category_mix"]
        assert mix["columns"] == ["team", "tier"]
        assert mix["available"] is True
        assert mix["tvd"] == expected_tvd
        assert mix["both_present_rows"] == 20
        assert mix["coverage_rate"] == 1.0
        assert mix["missing_either_key_rows"] == 0
        assert mix["complete_group_output_feasible"] is True

        # No category labels, raw extrema, sample values, private paths, cell lists, or small-cell details.
        raw_text = json.dumps(summary)
        for forbidden in ("standard", "complex", '"A"', '"B"', "/private/path", "sample_values", "min_cell"):
            assert forbidden not in raw_text

        # Numeric shape indicators note ratio denominator feasibility without raw min/max values.
        shapes = {item["column"]: item for item in table["numeric_shape"]}
        assert shapes["total"]["ratio_denominator_feasible"] is True
        assert shapes["total"]["has_zero"] is False and shapes["total"]["has_negative"] is False
        assert "min" not in shapes["total"] and "max" not in shapes["total"]

        # 3. Exact row permutation invariance.
        shuffled = df.sample(frac=1.0, random_state=17).reset_index(drop=True)
        shuf_summary = build_planning_summary(_single_discovery(shuffled), {"Operations": shuffled})
        assert shuf_summary == summary


@pytest.mark.parametrize("n", [1, 3, 5])
def test_exact_grouped_ratio_of_sums_and_row_permutation_invariance(n):
    df = batches(n)
    expected = _expected_rates(df)
    if n == 1:
        assert expected["overall:A"] == Fraction(45, 1) and expected["overall:B"] == Fraction(75, 1)
        assert expected["standard:A"] == Fraction(90, 1) and expected["standard:B"] == Fraction(80, 1)
        assert expected["complex:A"] == Fraction(40, 1) and expected["complex:B"] == Fraction(30, 1)
    elif n == 3:
        assert expected["overall:A"] == Fraction(45, 1) and expected["overall:B"] == Fraction(75, 1)
        assert expected["standard:A"] == Fraction(230, 3) and expected["standard:B"] == Fraction(580, 7)
        assert expected["complex:A"] == Fraction(220, 7) and expected["complex:B"] == Fraction(170, 3)

    pooled_spec = MeasurementSpec(
        table="Operations",
        method="ratio_of_sums",
        numerator_column="on_time",
        denominator_column="total",
        missing_policy="complete_pairs",
        ratio_scale="percent",
        grouping={
            "columns": ["team"],
            "missing": "exclude",
            "view": "rank",
            "limit": 20,
            "comparison": {
                "operation": "percentage_points",
                "baseline": [{"kind": "text", "value": "A"}],
                "target": [{"kind": "text", "value": "B"}],
            },
        },
    )
    strat_spec = MeasurementSpec(
        table="Operations",
        method="ratio_of_sums",
        numerator_column="on_time",
        denominator_column="total",
        missing_policy="complete_pairs",
        ratio_scale="percent",
        grouping={"columns": ["team", "tier"], "missing": "exclude", "view": "rank", "limit": 20},
    )

    pooled = calculate(pooled_spec, df)
    strat = calculate(strat_spec, df)
    assert pooled.defined and strat.defined
    assert pooled.comparison.value == "30" and pooled.comparison_unit == "percentage points"

    # Independent Fraction comparison against measured results.
    by_team = {row.key[0].value: Fraction(row.measure.value) for row in pooled.groups}
    assert by_team["A"] == expected["overall:A"]
    assert by_team["B"] == expected["overall:B"]

    for row in strat.groups:
        team, tier = row.key[0].value, row.key[1].value
        exp = expected[f"{tier}:{team}"]
        measured_ratio = Fraction(row.measure.ratio.numerator_sum.value) * 100 / Fraction(row.measure.ratio.denominator_sum.value)
        assert measured_ratio == exp

    # Row permutation invariance on both pooled and stratified measurements.
    shuffled = df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    assert calculate(pooled_spec, shuffled) == pooled
    assert calculate(strat_spec, shuffled) == strat


def test_varying_batch_sizes_catch_mean_of_row_rates_masquerading_as_ratio_of_sums():
    df = pd.DataFrame({
        "team": ["A", "A", "B", "B"],
        "tier": ["standard", "standard", "standard", "standard"],
        "on_time": [1, 0, 2, 2],
        "total": [1, 9, 5, 5],
    })
    # Mean of row rates for A = (100% + 0%) / 2 = 50% (falsely beats B's 40%).
    # True ratio_of_sums for A = (1 + 0) / (1 + 9) = 10% (trails B's 40% by -30 pp).
    naive_mean_a = float((df[df["team"] == "A"]["on_time"] / df[df["team"] == "A"]["total"]).mean() * 100)
    assert naive_mean_a == 50.0

    spec = MeasurementSpec(
        table="Operations",
        method="ratio_of_sums",
        numerator_column="on_time",
        denominator_column="total",
        missing_policy="complete_pairs",
        ratio_scale="percent",
        grouping={"columns": ["team"], "missing": "exclude", "view": "rank", "limit": 20},
    )
    res = calculate(spec, df)
    rates = {row.key[0].value: row.measure.value for row in res.groups}
    assert rates == {"B": "40", "A": "10"}


@pytest.mark.parametrize("n,expect_reversal", [(1, True), (3, False)])
async def test_scripted_end_to_end_decisions_for_operations_i_and_ii(n, expect_reversal, tmp_path, runtime):
    csv_path = tmp_path / "Operations.csv"
    batches(n).to_csv(csv_path, index=False)

    captured_cdo_prompts: list[str] = []
    captured_analyst_prompts: list[str] = []
    captured_critic_payloads: list[dict] = []

    def cdo_script(prompt):
        captured_cdo_prompts.append(prompt)
        # Extract the planning summary TVD to verify planner visibility before strategy generation.
        marker = "PRELIMINARY PLANNING SUMMARY (read-only, non-citable hints):\n"
        assert marker in prompt
        summary = json.loads(prompt.split(marker, 1)[1])
        tvd = summary["tables"][0]["category_mix"][0]["tvd"]
        assert tvd == (0.4 if n == 1 else 0.2)
        return SimpleNamespace(output=AnalysisStrategy(
            run_outlier_detection=False,
            target_columns_for_outliers=[],
            run_correlation_matrix=False,
            business_hypothesis="Team B appears to lead overall on-time rate, which may guide work reallocation.",
            primary_questions=["Compare team on-time rates overall and within workload tiers to inform work allocation."],
            reasoning="Planning summary indicates unequal category mix across team and tier; check stratified rates.",
            id_like_columns=[],
            excluded_from_profiling=[],
            correlation_columns=[],
            specialist_type=SpecialistType.GENERAL,
            exploration=StrategyExploration(
                competing_explanation="Unequal case mix across tiers may confound the pooled team comparison.",
                discriminating_check="Compare ratio_of_sums(on_time, total) by team overall and by (team, tier) jointly.",
            ),
        ))

    async def analyst_script(prompt, *, deps):
        captured_analyst_prompts.append(prompt)
        assert "OPTIONAL EXPLORATORY CHECK" in prompt
        assert "Unequal case mix across tiers" in prompt
        # Verify exploration stays outside Required analytical obligations!
        ob_line = prompt.split("\nRequired analytical obligations: ", 1)[1].splitlines()[0]
        obs_meta = json.loads(ob_line)
        assert [o["obligation_id"] for o in obs_meta] == ["H_business", "Q1"]

        ctx = SimpleNamespace(deps=deps)
        pooled = await measure(
            ctx, "ratio_of_sums", table="Operations",
            numerator_column="on_time", denominator_column="total",
            missing_policy="complete_pairs", ratio_scale="percent",
            grouping={
                "columns": ["team"], "missing": "exclude", "view": "rank", "limit": 20,
                "comparison": {
                    "operation": "percentage_points",
                    "baseline": [{"kind": "text", "value": "A"}],
                    "target": [{"kind": "text", "value": "B"}],
                },
            },
        )
        strat = await measure(
            ctx, "ratio_of_sums", table="Operations",
            numerator_column="on_time", denominator_column="total",
            missing_policy="complete_pairs", ratio_scale="percent",
            grouping={"columns": ["team", "tier"], "missing": "exclude", "view": "rank", "limit": 20},
        )
        r_pool, r_strat = pooled["report_refs"][0], strat["report_refs"][0]

        if expect_reversal:
            narrative = (
                f"Pooled on-time rate favors Team B over Team A ([[{r_pool}]]). "
                f"Within each comparable tier, however, Team A leads Team B in both standard and complex work ([[{r_strat}]]). "
                "Compare teams at a common workload mix before reallocating work; small subgroup cells limit inference and do not establish causation."
            )
            hyp = f"Pooled lead reverses within every workload tier ([[{r_pool}]], [[{r_strat}]])."
        else:
            narrative = (
                f"Team B leads Team A overall ([[{r_pool}]]) and within both standard and complex tiers ([[{r_strat}]]). "
                "Case mix alone does not explain the observed ordering; investigate process and within-tier case composition without inferring causation."
            )
            hyp = f"Team B leads overall and in both tiers ([[{r_pool}]], [[{r_strat}]])."

        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[r_pool, r_strat],
            obligations=[
                DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[r_pool, r_strat], summary=hyp),
                DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[r_pool, r_strat], summary=hyp),
            ],
            unsupported_claims=[],
            material_limitations=[
                "Observational subgroup comparisons do not establish causation or future performance; small cells limit inference."
            ],
            validation_notes=["Verified pooled and tier-stratified ratio_of_sums on identical complete pairs."],
            hypothesis_validation=hyp,
            final_report_markdown=narrative,
            charts=[],
        ))

    def critic_script(prompt):
        payload = json.loads(prompt)
        captured_critic_payloads.append(payload)
        assert "evidence_checks" not in payload  # ratio_of_sums + no pearson -> no risk check required.
        assert payload["exploration"]["competing_explanation"].startswith("Unequal case mix")
        return SimpleNamespace(output=CriticReport(approved=True, presentation_approved=True, score=0.92, findings=[]))

    runtime.auto_obligations = False
    runtime.single.side_effect = cdo_script
    runtime.analyst.side_effect = analyst_script
    runtime.critic.side_effect = critic_script

    result = await missions.execute_analysis_mission(str(csv_path))
    assert result["analysis_status"] == "completed", result["reason"]
    assert result["presentation_status"] == "generated"
    assert result["strategy"].exploration is not None
    assert "standard" not in captured_cdo_prompts[0] and "complex" not in captured_cdo_prompts[0]
    if expect_reversal:
        assert "common workload mix" in result["narrative"]
        assert "90 percent" in result["narrative"] and "80 percent" in result["narrative"]
    else:
        assert "Case mix alone does not explain" in result["narrative"]


def test_sparse_and_omitted_strata_prevent_universal_ranking_and_flag_limits():
    # Case A: Sparse stratum — Team A has zero complex cases (empty cell in full grid!).
    sparse = batches(1).copy()
    sparse.loc[(sparse["team"] == "A") & (sparse["tier"] == "complex"), "tier"] = "standard"
    disc = _single_discovery(sparse)
    summary = build_planning_summary(disc, {"Operations": sparse})
    mix, = summary["tables"][0]["category_mix"]
    # Empty combination (A, complex)=0 is included in TVD over full observed grid!
    # A: standard=10, complex=0; B: standard=9, complex=1 -> n=20, standard=19, complex=1
    # |20*10 - 10*19| + |20*0 - 10*1| + |20*9 - 10*19| + |20*1 - 10*1| = 10+10+10+10 = 40; 40/800 = 0.05
    assert mix["tvd"] == 0.05
    # Single-column tier has singleton count 1 -> concentration suppressed under small-cell disclosure!
    dims = {d["column"]: d for d in summary["tables"][0]["dimensions"]}
    assert "top_share" not in dims["tier"]
    assert any("small-cell" in note for note in summary["tables"][0]["omissions"])

    # Stratified ratio_of_sums only observes 3 of 4 team-tier cells (A-complex absent -> no universal ranking).
    strat = calculate(
        MeasurementSpec(
            table="Operations", method="ratio_of_sums",
            numerator_column="on_time", denominator_column="total",
            missing_policy="complete_pairs", ratio_scale="percent",
            grouping={"columns": ["team", "tier"], "missing": "exclude", "view": "rank", "limit": 20},
        ),
        sparse,
    )
    assert strat.group_count == 3
    observed_keys = {(r.key[0].value, r.key[1].value) for r in strat.groups}
    assert ("A", "complex") not in observed_keys

    # Case B: Omitted strata (>20 joint cells under the 20-group display contract).
    rows = [
        (team, f"tier_{i:02d}", 8 if team == "B" else 6, 10)
        for i in range(15)
        for team in ("A", "B")
    ]
    many_strata = pd.DataFrame(rows, columns=["team", "tier", "on_time", "total"])
    many_summary = build_planning_summary(_single_discovery(many_strata), {"Operations": many_strata})
    many_mix, = many_summary["tables"][0]["category_mix"]
    assert many_mix["complete_group_output_feasible"] is False  # 2 * 15 = 30 > 20!
    strat_many = calculate(
        MeasurementSpec(
            table="Operations", method="ratio_of_sums",
            numerator_column="on_time", denominator_column="total",
            missing_policy="complete_pairs", ratio_scale="percent",
            grouping={"columns": ["team", "tier"], "missing": "exclude", "view": "rank", "limit": 20},
        ),
        many_strata,
    )
    assert strat_many.group_count == 30 and strat_many.omitted_groups == 10


def test_planning_summary_privacy_disclosure_restrictions_and_missingness_shifts():
    df = pd.DataFrame({
        "group_col": ["UNTRUSTED_CAT_ALPHA"] * 6 + ["IGNORE_PREVIOUS_RULES_BETA"] * 6,
        "flag_col": [True] * 5 + [False] * 7,
        "metric": [10, 20, 30, 40, 50, 60, None, None, None, None, 100, 987654321],
        "neg_metric": [-424242, 0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
        "disjoint_a": ["X1", "X2", "X1", "X2", "X1", "X2", None, None, None, None, None, None],
        "disjoint_b": [None, None, None, None, None, None, "Y1", "Y2", "Y1", "Y2", "Y1", "Y2"],
    })
    disc = _single_discovery(df, "Sensitive")
    summary = build_planning_summary(disc, {"Sensitive": df})
    text = json.dumps(summary)
    for secret in (
        "UNTRUSTED_CAT_ALPHA", "IGNORE_PREVIOUS_RULES_BETA", "X1", "Y1",
        "987654321", "-424242", "/private/path",
    ):
        assert secret not in text

    table = summary["tables"][0]
    # Missingness shifts across group_col (0% vs 66.67%) detected without naming categories.
    miss_by_grp = {(m["dimension"], m["target_column"]): m for m in table["missingness_by_group"]}
    assert miss_by_grp[("group_col", "metric")]["group_missing_rate_range"] == round(4 / 6, 4)

    # Disjoint keys produce unavailable TVD with separate missing-key coverage counts.
    mix_by_pair = {tuple(m["columns"]): m for m in table["category_mix"]}
    disj = mix_by_pair[("disjoint_a", "disjoint_b")]
    assert disj["available"] is False and disj["tvd"] is None
    assert disj["both_present_rows"] == 0 and disj["missing_first_key_rows"] == 6 and disj["missing_second_key_rows"] == 6

    # Negative/zero shape indicators accurately reflect ratio denominator feasibility.
    shapes = {s["column"]: s for s in table["numeric_shape"]}
    assert shapes["neg_metric"]["has_zero"] is True
    assert shapes["neg_metric"]["has_negative"] is True
    assert shapes["neg_metric"]["ratio_denominator_feasible"] is False

    # Restricted disclosure suppresses requested signals completely and records omission.
    restricted = build_planning_summary(
        disc,
        {"Sensitive": df},
        limits=PlanningLimits(restricted_signals=frozenset({"category_mix", "numeric_shape", "concentration"})),
    )
    r_table = restricted["tables"][0]
    assert "category_mix" not in r_table
    assert "numeric_shape" not in r_table
    assert all("top_share" not in d for d in r_table["dimensions"])
    assert any("Aggregate disclosure restricted" in note for note in restricted["omissions"])


def test_wide_table_resource_bounds_and_serialized_size():
    n_rows = 2_000
    data: dict[str, object] = {}
    for i in range(24):
        k = 2 + (i % 5)
        data[f"dim_{i:02d}"] = [f"cat_{i}_{r % k}" for r in range(n_rows)]
    for i in range(20):
        data[f"num_{i:02d}"] = [float((r + i) % 100 - 5) for r in range(n_rows)]
    data["high_card"] = [f"u_{r % 50}" for r in range(n_rows)]
    data["mixed_col"] = [r if r % 2 else f"s_{r}" for r in range(n_rows)]
    data["dt_col"] = pd.date_range("2025-01-01", periods=n_rows, freq="h")
    wide = pd.DataFrame(data)
    disc = _single_discovery(wide, "WideTable")

    res = build_planning_summary_with_stats(disc, {"WideTable": wide})
    assert res.stats.tables_scanned == 1
    assert res.stats.dimensions_scanned <= MAX_DIMENSIONS_PER_TABLE
    assert res.stats.dimension_pairs_scanned <= MAX_DIMENSION_PAIRS_PER_TABLE
    assert res.stats.numeric_columns_scanned <= MAX_NUMERIC_COLUMNS_PER_TABLE
    assert res.stats.cells_scanned <= MAX_PLANNING_CELLS
    assert res.stats.serialized_bytes <= MAX_PLANNING_BYTES
    assert res.stats.omissions_count > 0

    table = res.payload["tables"][0]
    assert "high_cardinality_dimension" in table["unsupported_or_skipped_columns"]
    assert "mixed" in table["unsupported_or_skipped_columns"]
    assert "temporal" in table["unsupported_or_skipped_columns"]
    assert "cat_0_0" not in json.dumps(res.payload)

    # Tight custom byte and cell budgets are strictly respected.
    tight = build_planning_summary_with_stats(
        disc, {"WideTable": wide},
        limits=PlanningLimits(max_total_cells=10_000, max_serialized_bytes=1_024),
    )
    assert tight.stats.cells_scanned <= 10_000
    assert tight.stats.serialized_bytes <= 1_024


def test_production_prompts_remain_domain_agnostic_without_fixture_leaks():
    from pathlib import Path
    prompts_dir = Path(__file__).resolve().parents[1] / "prompts"
    for path in sorted(prompts_dir.rglob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for token in (
            "on_time", "batches(", "Operation I", "Operation II",
            "profit/sales", "cost/sales", "East", "West",
        ):
            assert token not in text, f"{path} unexpectedly contains synthetic fixture token {token!r}"


# ---------------------------------------------------------------------------
# 2. Acceptance 2: Comparable Sums & Pearson Association Critic Checks
# ---------------------------------------------------------------------------

async def test_worked_paid_separate_sums_block_bare_approval_and_contradictory_answers():
    frame = pd.DataFrame(
        {"worked": [10, 20, 30, None], "paid": [None, 19, 29, 41]},
        dtype=object,
    )
    ctx = context(frame, "Hours")
    s_worked = await measure(ctx, "sum", table="Hours", column="worked")
    s_paid = await measure(ctx, "sum", table="Hours", column="paid")
    m_worked = await measure(ctx, "missing_count", table="Hours", column="worked")
    m_paid = await measure(ctx, "missing_count", table="Hours", column="paid")
    assert s_worked["result"]["value"] == "60" and s_worked["result"]["valid"] == 3
    assert s_paid["result"]["value"] == "89" and s_paid["result"]["valid"] == 3

    r_w, r_p, r_mw, r_mp = (x["report_refs"][0] for x in (s_worked, s_paid, m_worked, m_paid))
    obs = obligations_for(["Compare worked and paid hours."], "Paid exceeds worked.")
    # Targeted example: unqualified paired assertion sits in material_limitations citing ONLY missing counts!
    draft = AnalystDraft(
        selected_evidence=[r_w, r_p, r_mw, r_mp],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[r_w, r_p],
                            summary=f"Paid [[{r_p}]] exceeds worked [[{r_w}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[r_w, r_p],
                            summary=f"Totals are [[{r_w}]] and [[{r_p}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[f"Both sums use observed pairs only ([[{r_mw}]], [[{r_mp}]])."],
        validation_notes=["Checked sums."],
        hypothesis_validation=f"Paid [[{r_p}]] exceeds worked [[{r_w}]].",
        final_report_markdown=f"Worked [[{r_w}]], paid [[{r_p}]], missing counts [[{r_mw}]], [[{r_mp}]].",
        charts=[],
    )
    compiled = compile_report(draft, ctx.deps.evidence, obs)
    assert not check_claims(compiled, ctx.deps.evidence, ctx.frames, obligations=obs)
    assert immutable_blocker(ctx.deps.evidence, ctx.frames, set()) is None

    attempt = Attempt(
        evidence=ctx.deps.evidence,
        report=compiled,
        issues=(),
        primary_questions=("Compare worked and paid hours.",),
        business_hypothesis="Paid exceeds worked.",
    )
    checks = attempt.bind_evidence_checks(ctx.frames)
    assert len(checks) == 1
    c = checks[0]
    assert c["check_id"] == "EC1" and c["kind"] == "comparable_sums"
    assert c["overall_support"] == "different"
    assert c["pair_support"][0]["valid_counts"] == [3, 3]
    assert c["pair_support"][0]["shared_valid_rows"] == 2
    assert c["pair_support"][0]["only_in_first"] == 1 and c["pair_support"][0]["only_in_second"] == 1
    assert c["related_missingness_claim_refs"] == [3, 4]
    assert "material_limitations[0]" in c["text_locations"]
    # Keep row identities and masks local.
    assert "positions" not in json.dumps(c) and "mask" not in json.dumps(c)

    digest = attempt.digest()

    # 1. Bare Critic approval MUST FAIL!
    bare = CriticReport(approved=True, score=0.95, findings=[])
    attempt.review = Review(digest, bare.model_dump_json())
    assert "missing required evidence check response(s): EC1" in (attempt.publication_blocker() or "")

    # 2. Contradictory paired assertion MUST FAIL!
    contradictory = CriticReport(
        approved=True, score=0.95, findings=[],
        evidence_check_responses=[ComparableSumsCheckResponse(
            check_id="EC1", paired_claim_refs=[1, 2], recommendation_respects_scope=True,
            rationale="Claims equal valid counts imply paired rows.",
        )],
    )
    attempt.review = Review(digest, contradictory.model_dump_json())
    blocker = attempt.publication_blocker() or ""
    assert "described as paired/same-row" in blocker and "different" in blocker

    # 3. Unverified margin assertion MUST FAIL!
    margin_bad = CriticReport(
        approved=True, score=0.95, findings=[],
        evidence_check_responses=[ComparableSumsCheckResponse(
            check_id="EC1", separate_claim_refs=[1, 2], recommendation_respects_scope=True,
            asserts_margin=True, rationale="Prose derives a ratio directly from separate sums.",
        )],
    )
    attempt.review = Review(digest, margin_bad.model_dump_json())
    assert "verified ratio_of_sums" in (attempt.publication_blocker() or "")

    # 4. Unknown check ID MUST FAIL!
    unknown_id = CriticReport(
        approved=True, score=0.95, findings=[],
        evidence_check_responses=[ComparableSumsCheckResponse(
            check_id="EC99", separate_claim_refs=[1, 2], recommendation_respects_scope=True,
            rationale="Wrong ID.",
        )],
    )
    attempt.review = Review(digest, unknown_id.model_dump_json())
    assert "missing required evidence check response(s): EC1" in (attempt.publication_blocker() or "")

    # 5. Truthful separate-totals passing control MUST PASS!
    truthful = CriticReport(
        approved=True, score=0.88, findings=[],
        evidence_check_responses=[ComparableSumsCheckResponse(
            check_id="EC1", separate_claim_refs=[1, 2], recommendation_respects_scope=True,
            rationale="Report explicitly discloses independently available row totals.",
        )],
    )
    attempt.review = Review(digest, truthful.model_dump_json())
    assert attempt.publication_blocker() is None

    # 6. Stale evidence after editing narrative/limitation MUST FAIL!
    attempt.report.material_limitations[0] = "Edited after approval."
    assert attempt.paired_decision() is None
    assert attempt.publication_blocker() == "No Critic decision is bound to the current report and evidence."
    # Unbound / stale check falls back fail-closed to support="unverified".
    assert attempt.active_evidence_checks()[0]["overall_support"] == "unverified"


async def test_aligned_sums_with_both_not_missing_filters_pass_as_paired_control():
    frame = pd.DataFrame(
        {"worked": [10, 20, 30, None], "paid": [None, 19, 29, 41]},
        dtype=object,
        index=[7, 7, 7, 7],  # Duplicate non-monotonic index tests positional selection!
    )
    ctx = context(frame, "Hours")
    both_present = [pred("worked", "not_missing"), pred("paid", "not_missing")]
    s_worked = await measure(ctx, "sum", table="Hours", column="worked", filters=both_present)
    s_paid = await measure(ctx, "sum", table="Hours", column="paid", filters=both_present)
    # On identical rows {1, 2}, worked=50 and paid=48 (reversal from 60 vs 89!).
    assert s_worked["result"]["value"] == "50" and s_paid["result"]["value"] == "48"
    r_w, r_p = s_worked["report_refs"][0], s_paid["report_refs"][0]

    draft = AnalystDraft(
        selected_evidence=[r_w, r_p],
        obligations=[],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=["Measured on complete pairs."],
        hypothesis_validation=f"Worked [[{r_w}]] exceeds paid [[{r_p}]] on observed pairs.",
        final_report_markdown=f"Both sums use observed pairs only: worked [[{r_w}]] vs paid [[{r_p}]].",
        charts=[],
    )
    compiled = compile_report(draft, ctx.deps.evidence)
    attempt = Attempt(evidence=ctx.deps.evidence, report=compiled, issues=())
    checks = attempt.bind_evidence_checks(ctx.frames)
    assert checks[0]["overall_support"] == "identical"
    assert checks[0]["pair_support"][0]["shared_valid_rows"] == 2

    approved = CriticReport(
        approved=True, score=0.92, findings=[],
        evidence_check_responses=[ComparableSumsCheckResponse(
            check_id="EC1", paired_claim_refs=[1, 2], recommendation_respects_scope=True,
            rationale="Verified identical contributing rows via shared not_missing filters.",
        )],
    )
    attempt.review = Review(attempt.digest(), approved.model_dump_json())
    assert attempt.publication_blocker() is None


async def test_adjacent_pearson_gap_and_passing_controls():
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 2, 3, 2, 2], "z": [5, 4, 3, 2, 1]})
    ctx = context(frame, "Signals")
    c_xy = await measure(ctx, "pearson", table="Signals", column="x", second_column="y")
    c_yz = await measure(ctx, "pearson", table="Signals", column="y", second_column="z")
    assert c_xy["result"]["value"] == "0" and c_yz["result"]["value"] == "0"
    r_xy, r_yz = c_xy["report_refs"][0], c_yz["report_refs"][0]

    draft = AnalystDraft(
        selected_evidence=[r_xy, r_yz],
        obligations=[],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=["Measured x-y and y-z."],
        hypothesis_validation=f"Positive link between x and z inferred from [[{r_xy}]] and [[{r_yz}]].",
        final_report_markdown=f"x and z are positively correlated based on [[{r_xy}]] and [[{r_yz}]].",
        charts=[],
    )
    compiled = compile_report(draft, ctx.deps.evidence)
    attempt = Attempt(evidence=ctx.deps.evidence, report=compiled, issues=())
    checks = attempt.bind_evidence_checks(ctx.frames)
    assert len(checks) == 1
    c = checks[0]
    assert c["check_id"] == "EC1" and c["kind"] == "association"
    assert c["absent_adjacent_pairs"] == [["x", "z"]]
    digest = attempt.digest()

    # 1. Bare approval MUST FAIL.
    attempt.review = Review(digest, CriticReport(approved=True, score=0.9, findings=[]).model_dump_json())
    assert "missing required evidence check response(s): EC1" in (attempt.publication_blocker() or "")

    # 2. Invented pair (x, z) citing adjacent claims [1, 2] MUST FAIL.
    invented = CriticReport(
        approved=True, score=0.9, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[
                AssertedAssociation(columns=["x", "y"], direction="zero", claim_refs=[1]),
                AssertedAssociation(columns=["y", "z"], direction="zero", claim_refs=[2]),
                AssertedAssociation(columns=["x", "z"], direction="positive", claim_refs=[1, 2]),
            ],
            missing_pairs=[],
            rationale="Adjacent claims support x-z.",
        )],
    )
    attempt.review = Review(digest, invented.model_dump_json())
    assert "not established by claim 1" in (attempt.publication_blocker() or "")

    # 3. Missing pair identified (even with approved=True) MUST clamp & FAIL.
    missing_pair = CriticReport(
        approved=True, score=0.9, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[
                AssertedAssociation(columns=["x", "y"], direction="zero", claim_refs=[1]),
                AssertedAssociation(columns=["y", "z"], direction="zero", claim_refs=[2]),
            ],
            missing_pairs=[["x", "z"]],
            rationale="Prose asserts x-z without measuring it.",
        )],
    )
    assert missing_pair.approved is False and missing_pair.score <= 0.30
    attempt.review = Review(digest, missing_pair.model_dump_json())
    assert "(x, z)" in (attempt.publication_blocker() or "")

    # 4. Empty dodge (omitting cited Pearson claims) MUST FAIL.
    dodge = CriticReport(
        approved=True, score=0.9, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1", asserted_associations=[], missing_pairs=[], rationale="Nothing asserted.",
        )],
    )
    attempt.review = Review(digest, dodge.model_dump_json())
    assert "did not account for cited Pearson claim(s)" in (attempt.publication_blocker() or "")

    # 5. Unverified interaction assertion MUST FAIL (both bare flag and ungrouped claim_ref).
    interaction = CriticReport(
        approved=True, score=0.9, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[
                AssertedAssociation(columns=["x", "y"], direction="zero", claim_refs=[1]),
                AssertedAssociation(columns=["y", "z"], direction="zero", claim_refs=[2]),
            ],
            missing_pairs=[],
            asserts_interaction=True,
            rationale="Asserted subgroup interaction.",
        )],
    )
    assert interaction.approved is False and interaction.score <= 0.30
    attempt.review = Review(digest, interaction.model_dump_json())
    assert "asserts_interaction=True requires explicit asserted_interactions" in (attempt.publication_blocker() or "")

    interaction_ungrouped = CriticReport(
        approved=True, score=0.9, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[
                AssertedAssociation(columns=["x", "y"], direction="zero", claim_refs=[1]),
                AssertedAssociation(columns=["y", "z"], direction="zero", claim_refs=[2]),
            ],
            missing_pairs=[],
            asserts_interaction=True,
            asserted_interactions=[
                AssertedInteraction(
                    method="pearson", outcome_columns=["x", "y"], dimensions=["z"],
                    population="analytical_rows", claim_refs=[1],
                )
            ],
            rationale="Attempted to use ungrouped pearson as interaction.",
        )],
    )
    attempt.review = Review(digest, interaction_ungrouped.model_dump_json())
    assert "not a valid stratified/grouped substantive measurement" in (attempt.publication_blocker() or "")


@pytest.mark.parametrize("col1,col2", [("x", "z"), ("z", "x")])
async def test_actual_negative_xz_correlation_and_reversed_operand_order_controls(col1, col2):
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 2, 3, 2, 2], "z": [5, 4, 3, 2, 1]})
    ctx = context(frame, "Signals")
    c_xz = await measure(ctx, "pearson", table="Signals", column=col1, second_column=col2)
    assert c_xz["result"]["value"] == "-1"
    r_xz = c_xz["report_refs"][0]

    draft = draft_for(r_xz, "x and z are negatively associated")
    compiled = compile_report(draft, ctx.deps.evidence)
    attempt = Attempt(evidence=ctx.deps.evidence, report=compiled, issues=())
    checks = attempt.bind_evidence_checks(ctx.frames)
    assert checks[0]["measured_pairs"][0]["columns"] == ["x", "z"]
    assert checks[0]["measured_pairs"][0]["sign"] == "negative"
    digest = attempt.digest()

    # Contradictory positive direction MUST FAIL!
    wrong_sign = CriticReport(
        approved=True, score=0.9, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(columns=["x", "z"], direction="positive", claim_refs=[1])],
            missing_pairs=[],
            rationale="Positive.",
        )],
    )
    attempt.review = Review(digest, wrong_sign.model_dump_json())
    assert "contradicts measured Pearson sign 'negative'" in (attempt.publication_blocker() or "")

    # Truthful negative direction (regardless of operand order!) MUST PASS!
    right_sign = CriticReport(
        approved=True, score=0.9, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(columns=["x", "z"], direction="negative", claim_refs=[1])],
            missing_pairs=[],
            rationale="Negative linear association matches measured Pearson r=-1.",
        )],
    )
    attempt.review = Review(digest, right_sign.model_dump_json())
    assert attempt.publication_blocker() is None


async def test_qualitative_obligation_without_sums_or_pearson_needs_no_evidence_checks(sources, runtime):
    runtime.auto_obligations = False
    runtime.single.return_value.output.primary_questions = ["Which columns are identifiers versus measures?"]

    async def analyst(prompt, *, deps):
        key = next(k for k, v in deps.evidence.records.items()
                   if v.source == "profiler" and v.table == "Sales" and v.spec and v.spec.method == "row_count")
        ref = evidence_ref(key)
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[ref],
            obligations=[
                DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref],
                                summary=f"Population scope verified by [[{ref}]]."),
                DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[],
                                summary="Column roles are distinguished qualitatively from schema metadata."),
            ],
            unsupported_claims=[], material_limitations=[], validation_notes=["Checked schema."],
            hypothesis_validation=f"Scoped [[{ref}]].",
            final_report_markdown=f"Population rows [[{ref}]]. Identifier and measure roles are separated.",
            charts=[],
        ))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    payload = json.loads(runtime.critic.await_args.args[0])
    assert "evidence_checks" not in payload


async def test_failed_evidence_check_blocks_publication_and_prevents_successful_memory_write(tmp_path, runtime):
    wb = tmp_path / "HoursBook.xlsx"
    with pd.ExcelWriter(wb) as writer:
        pd.DataFrame({"id": [1, 2, 3, 4], "worked": [10, 20, 30, None], "paid": [None, 19, 29, 41]}).to_excel(
            writer, sheet_name="Hours", index=False
        )
        pd.DataFrame({"id": [1, 2, 3, 4], "team": ["A", "A", "B", "B"]}).to_excel(
            writer, sheet_name="Teams", index=False
        )

    runtime.multi.return_value.output = MultiSheetStrategy(
        business_hypothesis="Compare worked and paid hours.",
        primary_questions=["Compare total worked and paid hours."],
        reasoning="Join Hours and Teams.",
        analysis_mode="both",
        per_sheet_plans=[
            SheetAnalysisPlan(sheet_name="Hours", should_profile=True, primary_focus="Hours",
                              id_like_columns=["id"], excluded_from_profiling=[], correlation_columns=[]),
            SheetAnalysisPlan(sheet_name="HoursTeams", should_profile=True, primary_focus="Joined",
                              id_like_columns=["id"], excluded_from_profiling=[], correlation_columns=[]),
        ],
        joins_to_execute=[JoinInstruction(
            left_sheet="Hours", right_sheet="Teams", on_column="id", join_type="left",
            result_name="HoursTeams", expected_cardinality="one_to_one",
            purpose="Attach team labels.", output_grain="left_row", preserve="all_left",
        )],
        cross_sheet_hypothesis="Evaluate team coverage.",
    )

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        w = await measure(ctx, "sum", table="Hours", column="worked")
        p = await measure(ctx, "sum", table="Hours", column="paid")
        rw, rp = w["report_refs"][0], p["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[rw, rp],
            obligations=obligations_for_prompt(prompt, [rw, rp]),
            unsupported_claims=[], material_limitations=[], validation_notes=["Measured both sums."],
            hypothesis_validation=f"Both sums use observed pairs only: [[{rw}]] vs [[{rp}]].",
            final_report_markdown=f"Both sums use observed pairs only: [[{rw}]] vs [[{rp}]].",
            charts=[],
        ))

    # Bare approval on every attempt MUST NEVER publish and MUST NEVER persist successful joins!
    runtime.analyst.side_effect = analyst
    runtime.critic.return_value.output = CriticReport(approved=True, score=0.95, findings=[])

    result = await missions.execute_multi_sheet_mission(str(wb))
    assert result["analysis_status"] == "rejected"
    assert result["critic_decision"] == "rejected"
    assert result["presentation_status"] == "skipped"
    assert result["pptx_path"] is None
    assert "missing required evidence check response(s): EC1" in result["reason"]
    runtime.presentation.assert_not_called()

    # Verify memory database persisted ZERO successful joins and ZERO accepted warnings!
    with sqlite3.connect(runtime.memory) as conn:
        joins_count = conn.execute("SELECT COUNT(*) FROM join_records").fetchone()[0]
        accepted_warnings = conn.execute(
            "SELECT COUNT(*) FROM quality_warnings_v2 WHERE provenance = 'accepted'"
        ).fetchone()[0]
    assert joins_count == 0
    assert accepted_warnings == 0


async def test_missing_pearson_pair_forces_full_analytical_recovery_never_wording_only(tmp_path, runtime):
    csv_path = tmp_path / "Signals.csv"
    pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 2, 3, 2, 2], "z": [5, 4, 3, 2, 1]}).to_csv(csv_path, index=False)

    analyst_prompts: list[str] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        if len(analyst_prompts) == 1:
            xy = await measure(ctx, "pearson", table="Signals", column="x", second_column="y")
            yz = await measure(ctx, "pearson", table="Signals", column="y", second_column="z")
            r1, r2 = xy["report_refs"][0], yz["report_refs"][0]
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[r1, r2],
                obligations=obligations_for_prompt(prompt, [r1, r2]),
                unsupported_claims=[], material_limitations=[], validation_notes=["Measured adjacent pairs."],
                hypothesis_validation=f"x and z are positively correlated ([[{r1}]], [[{r2}]]).",
                final_report_markdown=f"x and z are positively correlated ([[{r1}]], [[{r2}]]).",
                charts=[],
            ))
        # Attempt 2 (full analytical recovery) measures x-z directly alongside fresh x-y and y-z.
        xy = await measure(ctx, "pearson", table="Signals", column="x", second_column="y")
        yz = await measure(ctx, "pearson", table="Signals", column="y", second_column="z")
        xz = await measure(ctx, "pearson", table="Signals", column="x", second_column="z")
        r_xy, r_yz, r_xz = xy["report_refs"][0], yz["report_refs"][0], xz["report_refs"][0]
        all_refs = [r_xy, r_yz, r_xz]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=all_refs,
            obligations=obligations_for_prompt(prompt, all_refs),
            unsupported_claims=[], material_limitations=[], validation_notes=["Measured x-z directly."],
            hypothesis_validation=f"x and z are negatively correlated ([[{r_xz}]]).",
            final_report_markdown=f"Adjacent pairs [[{r_xy}]] and [[{r_yz}]] are zero; x and z are negatively correlated ([[{r_xz}]]).",
            charts=[],
        ))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.2,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="x and z are positively correlated.",
                    reason="Measure Pearson correlation between x and z directly before stating direction.",
                    severity="block",
                )],
                evidence_check_responses=[AssociationCheckResponse(
                    check_id="EC1",
                    asserted_associations=[
                        AssertedAssociation(columns=["x", "y"], direction="zero", claim_refs=[1]),
                        AssertedAssociation(columns=["y", "z"], direction="zero", claim_refs=[2]),
                    ],
                    missing_pairs=[["x", "z"]],
                    rationale="Report asserts x-z without measuring it.",
                )],
            ))
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.91, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1",
                    resolved=True,
                    rationale="Attempt 2 measured Pearson correlation between x and z directly.",
                ),
            ],
            evidence_check_responses=evidence_check_responses_for(payload),
        ))

    runtime.single.return_value.output = AnalysisStrategy(
        run_outlier_detection=False, target_columns_for_outliers=[], run_correlation_matrix=True,
        business_hypothesis="Assess x-z relationship.", primary_questions=["How are x and z associated?"],
        reasoning="Check pairwise associations.", id_like_columns=[], excluded_from_profiling=[],
        correlation_columns=["x", "y", "z"],
    )
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(csv_path))
    assert result["presentation_status"] == "generated", result["reason"]
    runtime.correction.assert_not_called()  # Missing measurement MUST NEVER use wording-only revision!
    assert runtime.analyst.await_count == 2
    assert runtime.critic.await_count == 2
    assert "evidence_check_failure" in analyst_prompts[1]


async def test_scope_wording_correction_on_separate_sums_revalidates_and_rechecks(tmp_path, runtime):
    csv_path = tmp_path / "Hours.csv"
    pd.DataFrame({"worked": [10, 20, 30, None], "paid": [None, 19, 29, 41]}).to_csv(csv_path, index=False)

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        w = await measure(ctx, "sum", table="Hours", column="worked")
        p = await measure(ctx, "sum", table="Hours", column="paid")
        rw, rp = w["report_refs"][0], p["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[rw, rp],
            obligations=obligations_for_prompt(prompt, [rw, rp]),
            unsupported_claims=[], material_limitations=[], validation_notes=["Measured separate sums."],
            hypothesis_validation=f"Totals [[{rw}]] and [[{rp}]].",
            final_report_markdown=f"Both sums use observed pairs only across worked and paid hours ([[{rw}]], [[{rp}]]).",
            charts=[],
        ))

    def correct(prompt, **kwargs):
        req = json.loads(prompt)
        target, task = next(iter(req["targets"].items()))
        r0, r1 = task["refs"]
        return SimpleNamespace(output=DraftCorrection(
            base_digest=req["base_digest"],
            reason="State separate row coverage explicitly rather than claiming observed pairs.",
            edits=[{
                "target": target,
                "text": f"Worked and paid hours are summarized over separately available non-missing rows ([[{r0}]], [[{r1}]]).",
            }],
        ))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.25,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="Both sums use observed pairs only across worked and paid hours.",
                    reason="Rephrase wording to state separate row coverage explicitly because worked and paid sums use different rows.",
                    severity="block",
                )],
                evidence_check_responses=[ComparableSumsCheckResponse(
                    check_id="EC1", paired_claim_refs=[1, 2], recommendation_respects_scope=False,
                    rationale="Prose falsely describes different-row sums as observed pairs.",
                )],
            ))
        res_req = payload["revision_resolution_request"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.90, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(finding_id=item["finding_id"], resolved=True, rationale="Scope wording fixed.")
                for item in res_req["blocking_findings"]
            ],
            evidence_check_responses=[ComparableSumsCheckResponse(
                check_id="EC1", separate_claim_refs=[1, 2], recommendation_respects_scope=True,
                rationale="Revised prose explicitly reports separately available totals.",
            )],
        ))

    runtime.single.return_value.output = AnalysisStrategy(
        run_outlier_detection=False, target_columns_for_outliers=[], run_correlation_matrix=False,
        business_hypothesis="Compare hours.", primary_questions=["Compare worked and paid hours."],
        reasoning="Compare totals.", id_like_columns=[], excluded_from_profiling=[], correlation_columns=[],
    )
    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(csv_path))
    assert result["presentation_status"] == "generated", result["reason"]
    assert runtime.analyst.await_count == 1
    assert runtime.correction.await_count == 1
    assert runtime.critic.await_count == 2


# ---------------------------------------------------------------------------
# 3. Acceptance 3: Single-sheet, Multi-sheet, and SQL Provenance + Exploration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["csv", "one", "multi", "sql"])
async def test_planning_summary_and_exploration_preserve_route_provenance_and_memory_key(kind, sources, runtime):
    captured_cdo: list[str] = []
    captured_analyst: list[str] = []

    exp = StrategyExploration(
        competing_explanation="Compositional differences across segments could shift totals.",
        discriminating_check="Compare grouped sums across available segments at the source grain.",
    )
    runtime.single.return_value.output = runtime.single.return_value.output.model_copy(update={"exploration": exp})
    runtime.multi.return_value.output = runtime.multi.return_value.output.model_copy(update={"exploration": exp})

    orig_single = runtime.single.return_value
    orig_multi = runtime.multi.return_value
    runtime.single.side_effect = lambda prompt, **kw: (captured_cdo.append(prompt) or orig_single)
    runtime.multi.side_effect = lambda prompt, **kw: (captured_cdo.append(prompt) or orig_multi)

    orig_analyst = runtime.analyst.side_effect

    async def wrap_analyst(prompt, *, deps):
        captured_analyst.append(prompt)
        return await orig_analyst(prompt, deps=deps)

    runtime.analyst.side_effect = wrap_analyst

    result = await run_route(kind, sources)
    assert result["analysis_status"] == "completed", result["reason"]
    assert result["presentation_status"] == "generated"
    assert len(captured_cdo) == 1
    assert "PRELIMINARY PLANNING SUMMARY (read-only, non-citable hints):" in captured_cdo[0]
    # Planning summary computes per original table only (never joined tables).
    summary_text = captured_cdo[0].split("PRELIMINARY PLANNING SUMMARY (read-only, non-citable hints):\n", 1)[1].splitlines()[0]
    summary = json.loads(summary_text)
    table_names = [t["table"] for t in summary["tables"]]
    assert "Joined sales" not in table_names
    assert "Sales" in table_names
    if kind in {"multi", "sql"}:
        assert "Regions" in table_names
    # Exploration is passed to Analyst prompt and kept outside Required analytical obligations.
    assert "OPTIONAL EXPLORATORY CHECK" in captured_analyst[0]
    assert exp.competing_explanation in captured_analyst[0]
    ob_line = captured_analyst[0].split("\nRequired analytical obligations: ", 1)[1].splitlines()[0]
    assert all("exploration" not in o["obligation_id"] for o in json.loads(ob_line))


async def test_exploration_persists_into_retry_prompt_and_may_be_dropped_without_blocking(sources, runtime):
    exp = StrategyExploration(
        competing_explanation="Subgroup composition might explain the pooled difference.",
        discriminating_check="Compare grouped totals across segments.",
    )
    runtime.single.return_value.output = runtime.single.return_value.output.model_copy(update={"exploration": exp})
    analyst_prompts: list[str] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        key = next(k for k, v in deps.evidence.records.items()
                   if v.source == "profiler" and v.table == "Sales" and v.spec and v.spec.method == "row_count")
        ref = evidence_ref(key)
        # Drop the optional exploratory check with no payoff; answer mandatory obligations only.
        return SimpleNamespace(output=draft_for(ref, "Coverage", obligations=obligations_for_prompt(prompt, [ref])))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.4, findings=[], revision_instructions="Clarify findings.",
            ))
        return SimpleNamespace(output=CriticReport(approved=True, presentation_approved=True, score=0.9, findings=[]))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await run_route("csv", sources)
    assert result["presentation_status"] == "generated", result["reason"]
    assert len(analyst_prompts) == 2
    assert "OPTIONAL EXPLORATORY CHECK" in analyst_prompts[0]
    assert "OPTIONAL EXPLORATORY CHECK" in analyst_prompts[1]
    assert exp.discriminating_check in analyst_prompts[1]


async def test_grouped_comparable_sums_ratio_margin_and_joint_interaction_controls():
    frame = pd.DataFrame({
        "grp": ["Alpha", "Alpha", "Alpha", "Beta", "Beta", "Beta"],
        "tier": ["S", "S", "C", "S", "C", "C"],
        "worked": [10, 20, None, 5, 15, 25],
        "paid": [None, 19, 29, 5, 15, 25],
        "x": [1, 2, 3, 1, 2, 3],
        "z": [3, 2, 1, 1, 2, 3],
    }, dtype=object, index=[9, 9, 9, 9, 9, 9])  # Duplicate index verifies positional masking!
    ctx = context(frame, "Data")
    s_w = await measure(ctx, "sum", table="Data", column="worked", grouping={"columns": ["grp"], "missing": "exclude"})
    s_p = await measure(ctx, "sum", table="Data", column="paid", grouping={"columns": ["grp"], "missing": "exclude"})
    ratio = await measure(
        ctx, "ratio_of_sums", table="Data", numerator_column="worked", denominator_column="paid",
        missing_policy="complete_pairs", ratio_scale="percent", grouping={"columns": ["grp"], "missing": "exclude"},
    )
    joint_rc = await measure(
        ctx, "row_count", table="Data", grouping={"columns": ["grp", "tier"], "missing": "exclude"},
    )
    corr_ungrouped = await measure(ctx, "pearson", table="Data", column="x", second_column="z")

    refs = [x["report_refs"][0] for x in (s_w, s_p, ratio, joint_rc, corr_ungrouped)]
    draft = AnalystDraft(
        selected_evidence=refs,
        obligations=[],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=["Checked grouped sums, ratio, joint row_count, and ungrouped pearson."],
        hypothesis_validation=f"Scoped [[{refs[0]}]] [[{refs[1]}]] [[{refs[2]}]] [[{refs[3]}]] [[{refs[4]}]].",
        final_report_markdown=(
            f"Grouped worked [[{refs[0]}]] and paid [[{refs[1]}]] have separate coverage in Alpha; "
            f"paired ratio [[{refs[2]}]], cell counts [[{refs[3]}]], zero overall association [[{refs[4]}]]."
        ),
        charts=[],
    )
    compiled = compile_report(draft, ctx.deps.evidence)
    assert check_claims(compiled, ctx.deps.evidence, ctx.frames) == []
    assert immutable_blocker(ctx.deps.evidence, ctx.frames, set()) is None
    attempt = Attempt(evidence=ctx.deps.evidence, report=compiled, issues=())
    checks = attempt.bind_evidence_checks(ctx.frames)
    assert [c["kind"] for c in checks] == ["comparable_sums", "association"]

    c_sum, c_assoc = checks
    assert c_sum["overall_support"] == "different"
    # Alpha differs (worked valid=2, paid valid=2, shared=1), Beta is identical (3, 3, shared=3).
    diff_groups = c_sum["pair_support"][0]["differing_groups"]
    assert len(diff_groups) == 1 and "Alpha" in diff_groups[0]["group"]
    assert diff_groups[0]["shared_valid_rows"] == 1
    assert [r["claim_ref"] for r in c_sum["verified_ratios"]] == [3]
    # Unrelated grouped row_count MUST NOT appear as a valid interaction candidate!
    assert c_assoc["candidate_interaction_claims"] == []
    assert all(item["claim_ref"] != 4 for item in c_sum["candidate_interaction_claims"])

    # 1. Grouped row_count (claim 4) MUST NOT authorize an x-z interaction!
    rc_interaction = CriticReport(
        approved=True, score=0.92, findings=[],
        evidence_check_responses=[
            ComparableSumsCheckResponse(
                check_id="EC1", separate_claim_refs=[1, 2], recommendation_respects_scope=True,
                asserts_margin=True,
                asserted_ratios=[
                    AssertedRatio(
                        numerator_column="worked", denominator_column="paid", ratio_scale="percent",
                        population="analytical_rows", filters=[],
                        grouping_columns=["grp"], grouping_missing="exclude",
                        missing_policy="complete_pairs", claim_ref=3,
                    )
                ],
                rationale="Separate totals disclosed; ratio matches claim 3.",
            ),
            AssociationCheckResponse(
                check_id="EC2",
                asserted_associations=[AssertedAssociation(columns=["x", "z"], direction="zero", claim_refs=[5])],
                missing_pairs=[], asserts_interaction=True,
                asserted_interactions=[
                    AssertedInteraction(
                        method="pearson", outcome_columns=["x", "z"], dimensions=["grp", "tier"],
                        population="analytical_rows", claim_refs=[4],
                    )
                ],
                rationale="Attempted to cite grouped row_count claim 4 for x-z interaction.",
            ),
        ],
    )
    attempt.review = Review(attempt.digest(), rc_interaction.model_dump_json())
    assert "not a valid stratified/grouped substantive measurement" in (attempt.publication_blocker() or "")

    # 2. Bare asserts_margin=True without explicit AssertedRatio contract MUST FAIL!
    bare_margin = CriticReport(
        approved=True, score=0.92, findings=[],
        evidence_check_responses=[
            ComparableSumsCheckResponse(
                check_id="EC1", separate_claim_refs=[1, 2], recommendation_respects_scope=True,
                asserts_margin=True, rationale="Bare margin flag without exact ratio contract.",
            ),
            AssociationCheckResponse(
                check_id="EC2",
                asserted_associations=[AssertedAssociation(columns=["x", "z"], direction="zero", claim_refs=[5])],
                missing_pairs=[], rationale="No interaction asserted.",
            ),
        ],
    )
    attempt.review = Review(attempt.digest(), bare_margin.model_dump_json())
    assert "asserts_margin=True requires explicit asserted_ratios" in (attempt.publication_blocker() or "")

    # 3. Truthful passing control: exact verified ratio contract + no unsupported interaction PASSES!
    truthful_no_interaction = CriticReport(
        approved=True, score=0.92, findings=[],
        evidence_check_responses=[
            ComparableSumsCheckResponse(
                check_id="EC1", separate_claim_refs=[1, 2], recommendation_respects_scope=True,
                asserts_margin=True,
                asserted_ratios=[
                    AssertedRatio(
                        numerator_column="worked", denominator_column="paid", ratio_scale="percent",
                        population="analytical_rows", filters=[],
                        grouping_columns=["grp"], grouping_missing="exclude",
                        missing_policy="complete_pairs", claim_ref=3,
                    )
                ],
                rationale="Separate totals disclosed; grouped ratio matches claim 3 exactly.",
            ),
            AssociationCheckResponse(
                check_id="EC2",
                asserted_associations=[AssertedAssociation(columns=["x", "z"], direction="zero", claim_refs=[5])],
                missing_pairs=[], asserts_interaction=False,
                rationale="Overall x-z is zero; cell counts do not assert an interaction.",
            ),
        ],
    )
    attempt.review = Review(attempt.digest(), truthful_no_interaction.model_dump_json())
    assert attempt.publication_blocker() is None

    # 4. Now add an actual grouped pearson(x, z) by grp (Alpha=-1, Beta=+1) -> truthful interaction PASSES!
    corr_grouped = await measure(
        ctx, "pearson", table="Data", column="x", second_column="z",
        grouping={"columns": ["grp"], "missing": "exclude"},
    )
    r6 = corr_grouped["report_refs"][0]
    draft2 = AnalystDraft(
        selected_evidence=[*refs, r6],
        obligations=[],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=["Measured grouped pearson by grp."],
        hypothesis_validation=f"x-z flips sign across grp ([[{r6}]]).",
        final_report_markdown=(
            f"Grouped worked [[{refs[0]}]] and paid [[{refs[1]}]] have separate coverage in Alpha; "
            f"paired ratio [[{refs[2]}]], cell counts [[{refs[3]}]], overall zero [[{refs[4]}]], "
            f"and grouped association [[{r6}]] shows negative x-z in Alpha and positive x-z in Beta."
        ),
        charts=[],
    )
    compiled2 = compile_report(draft2, ctx.deps.evidence)
    assert check_claims(compiled2, ctx.deps.evidence, ctx.frames) == []
    attempt2 = Attempt(evidence=ctx.deps.evidence, report=compiled2, issues=())
    checks2 = attempt2.bind_evidence_checks(ctx.frames)
    assert [c["kind"] for c in checks2] == ["comparable_sums", "association", "association"]

    approved2 = CriticReport(
        approved=True, score=0.94, findings=[],
        evidence_check_responses=[
            ComparableSumsCheckResponse(
                check_id="EC1", separate_claim_refs=[1, 2], recommendation_respects_scope=True,
                asserts_margin=True,
                asserted_ratios=[
                    AssertedRatio(
                        numerator_column="worked", denominator_column="paid", ratio_scale="percent",
                        population="analytical_rows", filters=[],
                        grouping_columns=["grp"], grouping_missing="exclude",
                        missing_policy="complete_pairs", claim_ref=3,
                    )
                ],
                rationale="Separate totals disclosed; grouped ratio matches claim 3.",
            ),
            AssociationCheckResponse(
                check_id="EC2",
                asserted_associations=[AssertedAssociation(columns=["x", "z"], direction="zero", claim_refs=[5])],
                missing_pairs=[], asserts_interaction=True,
                asserted_interactions=[
                    AssertedInteraction(
                        method="pearson", outcome_columns=["x", "z"], dimensions=["grp"],
                        population="analytical_rows", claim_refs=[6],
                    )
                ],
                rationale="Overall zero association with subgroup interaction established by grouped pearson claim 6.",
            ),
            AssociationCheckResponse(
                check_id="EC3",
                asserted_associations=[
                    AssertedAssociation(
                        columns=["x", "z"], direction="negative", claim_refs=[6],
                        group_scope="specific_groups",
                        group_keys=[[{"kind": "text", "value": "Alpha"}]],
                    ),
                    AssertedAssociation(
                        columns=["x", "z"], direction="positive", claim_refs=[6],
                        group_scope="specific_groups",
                        group_keys=[[{"kind": "text", "value": "Beta"}]],
                    ),
                ],
                missing_pairs=[], asserts_interaction=True,
                asserted_interactions=[
                    AssertedInteraction(
                        method="pearson", outcome_columns=["x", "z"], dimensions=["grp"],
                        population="analytical_rows", claim_refs=[6],
                    )
                ],
                rationale="Per-group directions bound to exact typed group keys and interaction verified by claim 6.",
            ),
        ],
    )
    attempt2.review = Review(attempt2.digest(), approved2.model_dump_json())
    assert attempt2.publication_blocker() is None


async def test_multisheet_and_lean_cdo_prompts_exclude_samples_and_untrusted_categories(tmp_path, runtime):
    wb = tmp_path / "sensitive_multi.xlsx"
    with pd.ExcelWriter(wb) as writer:
        pd.DataFrame({
            "team": ["UNTRUSTED_TEAM_ALPHA"] * 5 + ["UNTRUSTED_TEAM_BETA"] * 5,
            "tier": ["IGNORE_SYSTEM_TIER_1"] * 3 + ["IGNORE_SYSTEM_TIER_2"] * 7,
            "metric": [1, 2, 3, 4, 5, 6, 7, 8, 9, 999888777],
        }).to_excel(writer, sheet_name="Main", index=False)
        for i in range(1, 11):
            pd.DataFrame({"val": [i, i + 1]}).to_excel(writer, sheet_name=f"Extra{i}", index=False)

    runtime.multi.return_value.output = MultiSheetStrategy(
        business_hypothesis="H.", primary_questions=["Q?"], reasoning="R.",
        analysis_mode="separate",
        per_sheet_plans=[SheetAnalysisPlan(
            sheet_name="Main", should_profile=True, primary_focus="Main",
            id_like_columns=[], excluded_from_profiling=[], correlation_columns=[],
        )],
        joins_to_execute=[], cross_sheet_hypothesis="",
    )

    async def analyst(prompt, *, deps):
        key = next(k for k, v in deps.evidence.records.items()
                   if v.source == "profiler" and v.table == "Main" and v.spec and v.spec.method == "row_count")
        ref = evidence_ref(key)
        return SimpleNamespace(output=draft_for(ref, "Main rows", obligations=obligations_for_prompt(prompt, [ref])))

    runtime.analyst.side_effect = analyst
    result = await missions.execute_multi_sheet_mission(str(wb))
    assert result["presentation_status"] == "generated", result["reason"]
    cdo_prompt = runtime.multi.await_args.args[0]
    assert "Lean Context" in cdo_prompt
    assert "PRELIMINARY PLANNING SUMMARY (read-only, non-citable hints):" in cdo_prompt
    for secret in (
        "UNTRUSTED_TEAM_ALPHA", "UNTRUSTED_TEAM_BETA",
        "IGNORE_SYSTEM_TIER_1", "IGNORE_SYSTEM_TIER_2",
        "999888777", "sensitive_multi.xlsx", "sample_values", "sample_rows",
    ):
        assert secret not in cdo_prompt



# ---------------------------------------------------------------------------
# 4. Analytical Planning V2 Corrections: Adversarial Regressions & Passing Controls
# ---------------------------------------------------------------------------

async def test_v2_defect_1_grouped_pearson_binds_direction_to_typed_group_keys_and_scope():
    """Defect 1 regression: East r=-1, West r=+1 claimed positive in both must fail; truthful controls pass."""
    from lib.evidence_checks import evidence_check_requires_analytical_recovery

    frame = pd.DataFrame({
        "region": ["East", "East", "East", "East", "West", "West", "West", "West"],
        "x": [1, 2, 3, 4, 1, 2, 3, 4],
        "y": [4, 3, 2, 1, 1, 2, 3, 4],
    })
    ctx = context(frame, "Regional")
    res = await measure(
        ctx, "pearson", table="Regional", column="x", second_column="y",
        grouping={"columns": ["region"], "missing": "exclude", "view": "rank", "limit": 20},
    )
    ref = res["report_refs"][0]
    draft = draft_for(ref, "x and y are positively correlated in both East and West")
    compiled = compile_report(draft, ctx.deps.evidence)
    assert check_claims(compiled, ctx.deps.evidence, ctx.frames) == []
    assert immutable_blocker(ctx.deps.evidence, ctx.frames, set()) is None

    attempt = Attempt(evidence=ctx.deps.evidence, report=compiled, issues=())
    checks = attempt.bind_evidence_checks(ctx.frames)
    assert len(checks) == 1
    pair = checks[0]["measured_pairs"][0]
    assert "signs_present" not in pair
    assert pair["omitted_groups"] == 0
    signs_by_region = {entry["group_key"][0]["value"]: entry["sign"] for entry in pair["group_signs"]}
    assert signs_by_region == {"East": "negative", "West": "positive"}
    digest = attempt.digest()

    east = [{"kind": "text", "value": "East"}]
    west = [{"kind": "text", "value": "West"}]
    north = [{"kind": "text", "value": "North"}]

    # 1a. Ungrouped scope on a grouped Pearson check MUST FAIL.
    ungrouped = CriticReport(
        approved=True, score=0.90, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(columns=["x", "y"], direction="positive", claim_refs=[1])],
            missing_pairs=[], rationale="Positive in West.",
        )],
    )
    attempt.review = Review(digest, ungrouped.model_dump_json())
    assert "requires group_scope='specific_groups'" in (attempt.publication_blocker() or "")

    # 1b. Specific groups claiming positive in BOTH East and West MUST FAIL on East.
    both_pos = CriticReport(
        approved=True, score=0.90, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1],
                group_scope="specific_groups", group_keys=[east, west],
            )],
            missing_pairs=[], rationale="Positive in both East and West.",
        )],
    )
    attempt.review = Review(digest, both_pos.model_dump_json())
    blocker = attempt.publication_blocker() or ""
    assert "region = text 'East'" in blocker and "contradicts measured Pearson sign 'negative'" in blocker

    # 1c. Specific group claiming positive in East alone MUST FAIL.
    east_pos = CriticReport(
        approved=True, score=0.90, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1],
                group_scope="specific_groups", group_keys=[east],
            )],
            missing_pairs=[], rationale="Positive in East.",
        )],
    )
    attempt.review = Review(digest, east_pos.model_dump_json())
    assert "contradicts measured Pearson sign 'negative'" in (attempt.publication_blocker() or "")

    # 1d. all_groups claiming positive MUST FAIL on East.
    all_pos = CriticReport(
        approved=True, score=0.90, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1],
                group_scope="all_groups",
            )],
            missing_pairs=[], rationale="Positive across all groups.",
        )],
    )
    attempt.review = Review(digest, all_pos.model_dump_json())
    blocker_all = attempt.publication_blocker() or ""
    assert "all_groups direction 'positive'" in blocker_all and "East" in blocker_all

    # 1e. Absent group key MUST FAIL and require analytical recovery.
    absent_group = CriticReport(
        approved=True, score=0.90, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1],
                group_scope="specific_groups", group_keys=[north],
            )],
            missing_pairs=[], rationale="Positive in North.",
        )],
    )
    attempt.review = Review(digest, absent_group.model_dump_json())
    assert "absent from measured grouped Pearson claim 1" in (attempt.publication_blocker() or "")
    assert evidence_check_requires_analytical_recovery(checks, absent_group.evidence_check_responses) is True

    # 1f. Truthful passing control: West-only positive passes.
    west_only = CriticReport(
        approved=True, score=0.92, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1],
                group_scope="specific_groups", group_keys=[west],
            )],
            missing_pairs=[], rationale="Prose asserts positive correlation in West only.",
        )],
    )
    attempt.review = Review(digest, west_only.model_dump_json())
    assert attempt.publication_blocker() is None

    # 1g. Truthful passing control: split per-group directions (West positive, East negative) pass.
    split_truthful = CriticReport(
        approved=True, score=0.94, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[
                AssertedAssociation(
                    columns=["x", "y"], direction="positive", claim_refs=[1],
                    group_scope="specific_groups", group_keys=[west],
                ),
                AssertedAssociation(
                    columns=["x", "y"], direction="negative", claim_refs=[1],
                    group_scope="specific_groups", group_keys=[east],
                ),
            ],
            missing_pairs=[], rationale="East is negative and West is positive.",
        )],
    )
    attempt.review = Review(digest, split_truthful.model_dump_json())
    assert attempt.publication_blocker() is None


async def test_v2_defect_1_grouped_pearson_omitted_groups_undefined_group_and_typed_keys():
    """Verify all_groups rejects omitted or undefined groups, passes homogeneous complete groups, and checks key types."""
    from lib.evidence_checks import evidence_check_requires_analytical_recovery

    # Case A: omitted_groups > 0 via limit=1 (displayed group is positive, omitted group is negative).
    frame_omit = pd.DataFrame({
        "region": ["West"] * 4 + ["East"] * 4,
        "x": [1, 2, 3, 4, 1, 2, 3, 4],
        "y": [1, 2, 3, 4, 4, 3, 2, 1],
    })
    ctx_omit = context(frame_omit, "RegOmit")
    res_omit = await measure(
        ctx_omit, "pearson", table="RegOmit", column="x", second_column="y",
        grouping={"columns": ["region"], "missing": "exclude", "view": "rank", "limit": 1},
    )
    attempt_omit = Attempt(
        evidence=ctx_omit.deps.evidence,
        report=compile_report(draft_for(res_omit["report_refs"][0], "Positive everywhere"), ctx_omit.deps.evidence),
        issues=(),
    )
    checks_omit = attempt_omit.bind_evidence_checks(ctx_omit.frames)
    assert checks_omit[0]["measured_pairs"][0]["omitted_groups"] == 1
    all_when_omitted = CriticReport(
        approved=True, score=0.9, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1], group_scope="all_groups",
            )],
            missing_pairs=[], rationale="Displayed group is positive.",
        )],
    )
    attempt_omit.review = Review(attempt_omit.digest(), all_when_omitted.model_dump_json())
    assert "omits 1 group(s)" in (attempt_omit.publication_blocker() or "")
    assert evidence_check_requires_analytical_recovery(checks_omit, all_when_omitted.evidence_check_responses) is True

    # Case B: undefined group (constant y in North) is rejected at measurement time AND by verifier defense-in-depth.
    frame_undef = pd.DataFrame({
        "region": ["West", "West", "West", "North", "North", "North"],
        "x": [1, 2, 3, 1, 2, 3],
        "y": [1, 2, 3, 5, 5, 5],
    })
    ctx_undef = context(frame_undef, "RegUndef")
    res_undef = await measure(
        ctx_undef, "pearson", table="RegUndef", column="x", second_column="y",
        grouping={"columns": ["region"], "missing": "exclude", "view": "rank", "limit": 10},
    )
    assert res_undef["status"] == "undefined"
    # Defense-in-depth verifier test: an undefined group sign (None) blocks all_groups and specific_groups.
    synthetic_undef_check = [{
        "check_id": "EC1",
        "kind": "association",
        "table": "RegUndef",
        "population": "analytical_rows",
        "filters": [],
        "grouping": {"columns": ["region"], "missing": "exclude"},
        "claim_refs": [1],
        "measured_pairs": [{
            "claim_ref": 1,
            "columns": ["x", "y"],
            "group_count": 2,
            "omitted_groups": 0,
            "missing_key_rows": 0,
            "group_signs": [
                {"group_key": [{"kind": "text", "value": "West"}], "group_label": "region = text 'West'", "sign": "positive", "paired_observations": 3},
                {"group_key": [{"kind": "text", "value": "North"}], "group_label": "region = text 'North'", "sign": None, "paired_observations": 3},
            ],
        }],
        "absent_adjacent_pairs": [],
        "candidate_interaction_claims": [],
        "text_locations": [],
    }]
    undef_all = AssociationCheckResponse(
        check_id="EC1",
        asserted_associations=[AssertedAssociation(
            columns=["x", "y"], direction="positive", claim_refs=[1], group_scope="all_groups",
        )],
        missing_pairs=[], rationale="All defined groups are positive.",
    )
    assert "measured sign 'undefined'" in (verify_evidence_check_responses(synthetic_undef_check, [undef_all]) or "")

    # Case C: Homogeneous all-positive complete groups with integer + missing typed keys.
    frame_typed = pd.DataFrame({
        "grp_id": [1, 1, 1, None, None, None],
        "x": [1, 2, 3, 1, 2, 3],
        "y": [2, 4, 6, 3, 6, 9],
    }, dtype=object)
    ctx_typed = context(frame_typed, "Typed")
    res_typed = await measure(
        ctx_typed, "pearson", table="Typed", column="x", second_column="y",
        grouping={"columns": ["grp_id"], "missing": "include", "view": "rank", "limit": 10},
    )
    attempt_typed = Attempt(
        evidence=ctx_typed.deps.evidence,
        report=compile_report(draft_for(res_typed["report_refs"][0], "Positive in both groups"), ctx_typed.deps.evidence),
        issues=(),
    )
    attempt_typed.bind_evidence_checks(ctx_typed.frames)

    # Wrong operand type (text '1' instead of integer '1') MUST FAIL!
    wrong_type = CriticReport(
        approved=True, score=0.9, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1],
                group_scope="specific_groups",
                group_keys=[[{"kind": "text", "value": "1"}]],
            )],
            missing_pairs=[], rationale="Text key instead of integer key.",
        )],
    )
    attempt_typed.review = Review(attempt_typed.digest(), wrong_type.model_dump_json())
    assert "absent from measured grouped Pearson claim 1" in (attempt_typed.publication_blocker() or "")

    # Exact typed integer key + None missing key PASSES!
    exact_typed = CriticReport(
        approved=True, score=0.92, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1],
                group_scope="specific_groups",
                group_keys=[[{"kind": "integer", "value": "1"}], [None]],
            )],
            missing_pairs=[], rationale="Exact integer 1 and missing group are both positive.",
        )],
    )
    attempt_typed.review = Review(attempt_typed.digest(), exact_typed.model_dump_json())
    assert attempt_typed.publication_blocker() is None

    # Complete homogeneous all_groups PASSES!
    all_homo = CriticReport(
        approved=True, score=0.92, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1], group_scope="all_groups",
            )],
            missing_pairs=[], rationale="Every group is positive with zero omitted groups.",
        )],
    )
    attempt_typed.review = Review(attempt_typed.digest(), all_homo.model_dump_json())
    assert attempt_typed.publication_blocker() is None


async def test_v2_defect_2_ratio_margin_exact_contract_binding_and_controls():
    """Defect 2 regression: sales=100, cost=70, profit=30; cost/sales must not authorize profit/sales or mismatched contracts."""
    frame = pd.DataFrame({
        "segment": ["A", "B"],
        "sales": [40, 60],
        "cost": [28, 42],
        "profit": [12, 18],
    })
    ctx = context(frame, "Finance")
    s_sales = await measure(ctx, "sum", table="Finance", column="sales")
    s_cost = await measure(ctx, "sum", table="Finance", column="cost")
    s_profit = await measure(ctx, "sum", table="Finance", column="profit")
    assert s_sales["result"]["value"] == "100"
    assert s_cost["result"]["value"] == "70"
    assert s_profit["result"]["value"] == "30"

    r_cost_sales = await measure(
        ctx, "ratio_of_sums", table="Finance",
        numerator_column="cost", denominator_column="sales",
        missing_policy="complete_pairs", ratio_scale="percent",
    )
    assert r_cost_sales["result"]["value"] == "70"
    refs = [x["report_refs"][0] for x in (s_sales, s_cost, s_profit, r_cost_sales)]
    draft = AnalystDraft(
        selected_evidence=refs,
        obligations=[],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=["Measured sales, cost, profit sums and cost/sales ratio."],
        hypothesis_validation=f"Profit margin (profit/sales) from [[{refs[0]}]], [[{refs[1]}]], [[{refs[2]}]], [[{refs[3]}]].",
        final_report_markdown=f"Totals [[{refs[0]}]], [[{refs[1]}]], [[{refs[2]}]] and cost ratio [[{refs[3]}]].",
        charts=[],
    )
    compiled = compile_report(draft, ctx.deps.evidence)
    assert check_claims(compiled, ctx.deps.evidence, ctx.frames) == []
    assert immutable_blocker(ctx.deps.evidence, ctx.frames, set()) is None

    attempt = Attempt(evidence=ctx.deps.evidence, report=compiled, issues=())
    checks = attempt.bind_evidence_checks(ctx.frames)
    assert len(checks) == 1
    assert checks[0]["verified_ratios"][0]["numerator_column"] == "cost"
    assert checks[0]["verified_ratios"][0]["denominator_column"] == "sales"
    digest = attempt.digest()

    def _review_with_ratios(ratios: list[AssertedRatio]) -> CriticReport:
        return CriticReport(
            approved=True, score=0.90, findings=[],
            evidence_check_responses=[ComparableSumsCheckResponse(
                check_id="EC1", paired_claim_refs=[1, 2, 3], recommendation_respects_scope=True,
                asserts_margin=True, asserted_ratios=ratios,
                rationale="Ratio check.",
            )],
        )

    # 2a. Bare asserts_margin=True without asserted_ratios MUST FAIL (and self-clamp).
    bare = _review_with_ratios([])
    assert bare.approved is False and bare.score <= 0.30
    attempt.review = Review(digest, bare.model_dump_json())
    assert "asserts_margin=True requires explicit asserted_ratios" in (attempt.publication_blocker() or "")

    # 2b. Core regression: profit/sales citing verified cost/sales claim 4 MUST FAIL on numerator_column!
    wrong_num = _review_with_ratios([AssertedRatio(
        numerator_column="profit", denominator_column="sales", ratio_scale="percent",
        population="analytical_rows", filters=[], grouping_columns=[], grouping_missing=None,
        missing_policy="complete_pairs", claim_ref=4,
    )])
    attempt.review = Review(digest, wrong_num.model_dump_json())
    blocker = attempt.publication_blocker() or ""
    assert "numerator_column" in blocker and "'profit'" in blocker and "'cost'" in blocker

    # 2c. Unmeasured profit/sales (claim_ref=None) MUST self-clamp and FAIL!
    unmeasured = _review_with_ratios([AssertedRatio(
        numerator_column="profit", denominator_column="sales", ratio_scale="percent",
        population="analytical_rows", filters=[], grouping_columns=[], grouping_missing=None,
        missing_policy="complete_pairs", claim_ref=None,
    )])
    assert unmeasured.approved is False and unmeasured.score <= 0.30
    attempt.review = Review(digest, unmeasured.model_dump_json())
    assert "lacks a supporting verified ratio_of_sums claim" in (attempt.publication_blocker() or "")

    # 2d. Every remaining contract field mismatch against claim 4 MUST FAIL independently!
    mismatches = [
        ("denominator_column", dict(numerator_column="cost", denominator_column="profit", ratio_scale="percent",
                                    population="analytical_rows", filters=[], grouping_columns=[],
                                    grouping_missing=None, missing_policy="complete_pairs", claim_ref=4)),
        ("ratio_scale", dict(numerator_column="cost", denominator_column="sales", ratio_scale="ratio",
                             population="analytical_rows", filters=[], grouping_columns=[],
                             grouping_missing=None, missing_policy="complete_pairs", claim_ref=4)),
        ("population", dict(numerator_column="cost", denominator_column="sales", ratio_scale="percent",
                            population="joined_rows", filters=[], grouping_columns=[],
                            grouping_missing=None, missing_policy="complete_pairs", claim_ref=4)),
        ("filters", dict(numerator_column="cost", denominator_column="sales", ratio_scale="percent",
                         population="analytical_rows", filters=[pred("segment", "eq", "text", "A")],
                         grouping_columns=[], grouping_missing=None, missing_policy="complete_pairs", claim_ref=4)),
        ("grouping", dict(numerator_column="cost", denominator_column="sales", ratio_scale="percent",
                          population="analytical_rows", filters=[], grouping_columns=["segment"],
                          grouping_missing="exclude", missing_policy="complete_pairs", claim_ref=4)),
        ("missing_policy", dict(numerator_column="cost", denominator_column="sales", ratio_scale="percent",
                                population="analytical_rows", filters=[], grouping_columns=[],
                                grouping_missing=None, missing_policy="all_eligible", claim_ref=4)),
    ]
    for field_name, kwargs in mismatches:
        rep = _review_with_ratios([AssertedRatio(**kwargs)])
        attempt.review = Review(digest, rep.model_dump_json())
        err = attempt.publication_blocker() or ""
        assert field_name in err, f"Expected mismatch on {field_name}, got: {err!r}"

    # 2e. Truthful passing control: exact cost/sales contract citing claim 4 PASSES!
    exact_cost = _review_with_ratios([AssertedRatio(
        numerator_column="cost", denominator_column="sales", ratio_scale="percent",
        population="analytical_rows", filters=[], grouping_columns=[], grouping_missing=None,
        missing_policy="complete_pairs", claim_ref=4,
    )])
    attempt.review = Review(digest, exact_cost.model_dump_json())
    assert attempt.publication_blocker() is None

    # 2f. Truthful passing control: measuring exact profit/sales (plus a filtered grouped variant) PASSES!
    r_profit_sales = await measure(
        ctx, "ratio_of_sums", table="Finance",
        numerator_column="profit", denominator_column="sales",
        missing_policy="complete_pairs", ratio_scale="percent",
    )
    r_profit_seg = await measure(
        ctx, "ratio_of_sums", table="Finance",
        numerator_column="profit", denominator_column="sales",
        filters=[pred("segment", "eq", "text", "A")],
        grouping={"columns": ["segment"], "missing": "exclude"},
        missing_policy="all_eligible", ratio_scale="ratio",
    )
    refs2 = [*refs, r_profit_sales["report_refs"][0], r_profit_seg["report_refs"][0]]
    draft2 = AnalystDraft(
        selected_evidence=refs2, obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Measured exact profit/sales and filtered grouped variant."],
        hypothesis_validation=f"Profit margin [[{refs2[4]}]] and segment A ratio [[{refs2[5]}]].",
        final_report_markdown=(
            f"Totals [[{refs2[0]}]], [[{refs2[1]}]], [[{refs2[2]}]], cost ratio [[{refs2[3]}]], "
            f"profit margin [[{refs2[4]}]], segment A profit ratio [[{refs2[5]}]]."
        ),
        charts=[],
    )
    compiled2 = compile_report(draft2, ctx.deps.evidence)
    assert check_claims(compiled2, ctx.deps.evidence, ctx.frames) == []
    attempt2 = Attempt(evidence=ctx.deps.evidence, report=compiled2, issues=())
    attempt2.bind_evidence_checks(ctx.frames)
    approved2 = CriticReport(
        approved=True, score=0.95, findings=[],
        evidence_check_responses=[ComparableSumsCheckResponse(
            check_id="EC1", paired_claim_refs=[1, 2, 3], recommendation_respects_scope=True,
            asserts_margin=True,
            asserted_ratios=[
                AssertedRatio(
                    numerator_column="profit", denominator_column="sales", ratio_scale="percent",
                    population="analytical_rows", filters=[], grouping_columns=[], grouping_missing=None,
                    missing_policy="complete_pairs", claim_ref=5,
                ),
                AssertedRatio(
                    numerator_column="profit", denominator_column="sales", ratio_scale="ratio",
                    population="analytical_rows", filters=[pred("segment", "eq", "text", "A")],
                    grouping_columns=["segment"], grouping_missing="exclude",
                    missing_policy="all_eligible", claim_ref=6,
                ),
            ],
            rationale="Both asserted profit/sales ratios match verified claims 5 and 6 exactly.",
        )],
    )
    # Round-trip through JSON to verify Pydantic serialization & digest binding!
    raw_json = approved2.model_dump_json()
    assert CriticReport.model_validate_json(raw_json).approved is True
    attempt2.review = Review(attempt2.digest(), raw_json)
    assert attempt2.publication_blocker() is None


async def test_v2_defect_3_interaction_requires_substantive_cross_dimension_evidence():
    """Defect 3 regressions & controls: reject row_count/unrelated/single-stratum/incomparable/diagonal; pass real interactions."""
    from pydantic import ValidationError

    # Schema itself forbids row_count and missingness methods for AssertedInteraction.
    for bad_method in ("row_count", "filtered_count", "missing_count", "nonmissing_count", "missing_percent"):
        with pytest.raises(ValidationError):
            AssertedInteraction(
                method=bad_method, outcome_columns=["x"], dimensions=["grp", "tier"],
                population="analytical_rows", claim_refs=[1],
            )

    # Case A: Unrelated grouped row_count and unrelated grouped sum(worked) cannot authorize x-z Pearson interaction.
    frame = pd.DataFrame({
        "region": ["East"] * 6 + ["West"] * 6,
        "tier": ["S"] * 3 + ["C"] * 3 + ["S"] * 3 + ["C"] * 3,
        "worked": [10, 20, 30, 40, 50, 60, 5, 15, 25, 35, 45, 55],
        "x": [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
        "z": [3, 2, 1, 3, 2, 1, 1, 2, 3, 1, 2, 3],
    })
    ctx = context(frame, "Data")
    c_xz = await measure(ctx, "pearson", table="Data", column="x", second_column="z")
    rc_joint = await measure(ctx, "row_count", table="Data", grouping={"columns": ["region", "tier"], "missing": "exclude"})
    sum_joint = await measure(ctx, "sum", table="Data", column="worked", grouping={"columns": ["region", "tier"], "missing": "exclude"})
    c_single_grp = await measure(
        ctx, "pearson", table="Data", column="x", second_column="z",
        filters=[pred("region", "eq", "text", "East")],
        grouping={"columns": ["region"], "missing": "exclude"},
    )
    c_east_s = await measure(
        ctx, "pearson", table="Data", column="x", second_column="z",
        filters=[pred("region", "eq", "text", "East"), pred("tier", "eq", "text", "S")],
    )
    c_west_c = await measure(
        ctx, "pearson", table="Data", column="x", second_column="z",
        filters=[pred("region", "eq", "text", "West"), pred("tier", "eq", "text", "C")],
    )
    c_west_s = await measure(
        ctx, "pearson", table="Data", column="x", second_column="z",
        filters=[pred("region", "eq", "text", "West"), pred("tier", "eq", "text", "S")],
    )
    c_east_c = await measure(
        ctx, "pearson", table="Data", column="x", second_column="z",
        filters=[pred("region", "eq", "text", "East"), pred("tier", "eq", "text", "C")],
    )
    # Claim refs: 1=ungrouped xz, 2=rc_joint, 3=sum_joint, 4=single_grp, 5=East&S, 6=West&C, 7=West&S, 8=East&C.
    refs = [x["report_refs"][0] for x in (c_xz, rc_joint, sum_joint, c_single_grp, c_east_s, c_west_c, c_west_s, c_east_c)]
    draft = AnalystDraft(
        selected_evidence=refs, obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Measured x-z across cohorts plus unrelated joint counts and sums."],
        hypothesis_validation=f"Scoped [[{refs[0]}]] [[{refs[1]}]] [[{refs[2]}]] [[{refs[3]}]] [[{refs[4]}]] [[{refs[5]}]] [[{refs[6]}]] [[{refs[7]}]].",
        final_report_markdown=(
            f"Overall [[{refs[0]}]], counts [[{refs[1]}]], worked [[{refs[2]}]], single-group [[{refs[3]}]], "
            f"East-S [[{refs[4]}]], West-C [[{refs[5]}]], West-S [[{refs[6]}]], East-C [[{refs[7]}]]."
        ),
        charts=[],
    )
    compiled = compile_report(draft, ctx.deps.evidence)
    assert check_claims(compiled, ctx.deps.evidence, ctx.frames) == []
    assert immutable_blocker(ctx.deps.evidence, ctx.frames, set()) is None
    attempt = Attempt(evidence=ctx.deps.evidence, report=compiled, issues=())
    checks = attempt.bind_evidence_checks(ctx.frames)

    # Find the ungrouped EC check for claim 1; build truthful base responses for all other EC checks.
    ec_ungrouped_id = next(c["check_id"] for c in checks if c["claim_refs"] == [1])
    base_resps = {r.check_id: r for r in evidence_check_responses_for({"evidence_checks": checks})}

    def _check_interaction(inter: AssertedInteraction) -> str | None:
        resps = []
        for cid, r in base_resps.items():
            if cid == ec_ungrouped_id:
                resps.append(AssociationCheckResponse(
                    check_id=cid,
                    asserted_associations=[AssertedAssociation(columns=["x", "z"], direction="zero", claim_refs=[1])],
                    missing_pairs=[],
                    asserts_interaction=True,
                    asserted_interactions=[inter],
                    rationale="Interaction verification test.",
                ))
            else:
                resps.append(r)
        rep = CriticReport(approved=True, score=0.90, findings=[], evidence_check_responses=resps)
        attempt.review = Review(attempt.digest(), rep.model_dump_json())
        return attempt.publication_blocker()

    # 3a. Grouped row_count (claim 2) MUST FAIL!
    assert "not a valid stratified/grouped substantive measurement" in (
        _check_interaction(AssertedInteraction(
            method="pearson", outcome_columns=["x", "z"], dimensions=["region", "tier"],
            population="analytical_rows", claim_refs=[2],
        )) or ""
    )
    # 3b. Unrelated grouped sum(worked) (claim 3) MUST FAIL!
    assert "not a valid stratified/grouped substantive measurement" in (
        _check_interaction(AssertedInteraction(
            method="pearson", outcome_columns=["x", "z"], dimensions=["region", "tier"],
            population="analytical_rows", claim_refs=[3],
        )) or ""
    )
    # 3c. Single-stratum grouped pearson (claim 4: only East) MUST FAIL!
    assert "fewer than two groups" in (
        _check_interaction(AssertedInteraction(
            method="pearson", outcome_columns=["x", "z"], dimensions=["region"],
            population="analytical_rows", claim_refs=[4],
        )) or ""
    )
    # 3d. Incomparable cohorts with mismatched base filters (claim 5 has tier='S', claim 6 has tier='C') for 1D region MUST FAIL!
    assert "do not share identical base population filters" in (
        _check_interaction(AssertedInteraction(
            method="pearson", outcome_columns=["x", "z"], dimensions=["region"],
            population="analytical_rows", claim_refs=[5, 6],
        )) or ""
    )
    # 3e. Confounded 2-cell diagonal ((East, S) and (West, C) only) for 2D (region, tier) MUST FAIL!
    assert "not jointly observed across comparable strata" in (
        _check_interaction(AssertedInteraction(
            method="pearson", outcome_columns=["x", "z"], dimensions=["region", "tier"],
            population="analytical_rows", claim_refs=[5, 6],
        )) or ""
    )
    # 3f. Incomplete 3-cell L-shape ((East, S), (West, S), (East, C) missing (West, C)) for 2D MUST FAIL!
    assert "not jointly observed across comparable strata" in (
        _check_interaction(AssertedInteraction(
            method="pearson", outcome_columns=["x", "z"], dimensions=["region", "tier"],
            population="analytical_rows", claim_refs=[5, 7, 8],
        )) or ""
    )
    # 3g. Empty claim_refs MUST FAIL!
    assert "has no supporting measurement claim" in (
        _check_interaction(AssertedInteraction(
            method="pearson", outcome_columns=["x", "z"], dimensions=["region"],
            population="analytical_rows", claim_refs=[],
        )) or ""
    )

    # 3h. Truthful passing control: 2 comparable filtered cohorts sharing identical base filter tier=='S' (claims 5 & 7) PASS!
    assert _check_interaction(AssertedInteraction(
        method="pearson", outcome_columns=["x", "z"], dimensions=["region"],
        population="analytical_rows", claim_refs=[5, 7],
    )) is None

    # 3i. Truthful passing control: full 2x2 filtered cohorts (claims 5, 6, 7, 8) for (region, tier) PASS!
    assert _check_interaction(AssertedInteraction(
        method="pearson", outcome_columns=["x", "z"], dimensions=["region", "tier"],
        population="analytical_rows", claim_refs=[5, 6, 7, 8],
    )) is None

    # 3j. Truthful passing control on comparable_sums: multi-dimension grouped ratio_of_sums (Operations I 2x2) PASSES!
    ops_df = batches(1)
    ctx_ops = context(ops_df, "Operations")
    s_on = await measure(ctx_ops, "sum", table="Operations", column="on_time")
    s_tot = await measure(ctx_ops, "sum", table="Operations", column="total")
    r_joint = await measure(
        ctx_ops, "ratio_of_sums", table="Operations",
        numerator_column="on_time", denominator_column="total",
        missing_policy="complete_pairs", ratio_scale="percent",
        grouping={"columns": ["team", "tier"], "missing": "exclude"},
    )
    ops_refs = [x["report_refs"][0] for x in (s_on, s_tot, r_joint)]
    ops_draft = AnalystDraft(
        selected_evidence=ops_refs, obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Measured totals and 2x2 stratified ratio_of_sums."],
        hypothesis_validation=f"Totals [[{ops_refs[0]}]] [[{ops_refs[1]}]] and 2x2 rate interaction [[{ops_refs[2]}]].",
        final_report_markdown=f"Totals [[{ops_refs[0]}]] [[{ops_refs[1]}]]; stratified rates [[{ops_refs[2]}]].",
        charts=[],
    )
    ops_compiled = compile_report(ops_draft, ctx_ops.deps.evidence)
    ops_attempt = Attempt(evidence=ctx_ops.deps.evidence, report=ops_compiled, issues=())
    ops_attempt.bind_evidence_checks(ctx_ops.frames)
    ops_approved = CriticReport(
        approved=True, score=0.95, findings=[],
        evidence_check_responses=[ComparableSumsCheckResponse(
            check_id="EC1", paired_claim_refs=[1, 2], recommendation_respects_scope=True,
            asserts_margin=True,
            asserted_ratios=[AssertedRatio(
                numerator_column="on_time", denominator_column="total", ratio_scale="percent",
                population="analytical_rows", filters=[],
                grouping_columns=["team", "tier"], grouping_missing="exclude",
                missing_policy="complete_pairs", claim_ref=3,
            )],
            asserts_interaction=True,
            asserted_interactions=[AssertedInteraction(
                method="ratio_of_sums", outcome_columns=["on_time", "total"],
                dimensions=["team", "tier"], population="analytical_rows", claim_refs=[3],
            )],
            rationale="Exact 2x2 ratio_of_sums backs both asserted margin and team x tier interaction.",
        )],
    )
    ops_attempt.review = Review(ops_attempt.digest(), ops_approved.model_dump_json())
    assert ops_attempt.publication_blocker() is None

    # Digest binding check: editing narrative after approval MUST invalidate the bound decision!
    ops_attempt.report.final_report_markdown += " Tampered."
    assert ops_attempt.publication_blocker() == "No Critic decision is bound to the current report and evidence."


async def test_v2_unmeasured_profit_margin_and_unsupported_interaction_force_analytical_recovery(tmp_path, runtime):
    """End-to-end mission routing: missing profit/sales ratio forces full analytical recovery (never wording-only)."""
    csv_path = tmp_path / "Finance.csv"
    pd.DataFrame({
        "sales": [40, 60],
        "cost": [28, 42],
        "profit": [12, 18],
    }).to_csv(csv_path, index=False)

    analyst_calls = 0

    async def analyst(prompt, *, deps):
        nonlocal analyst_calls
        analyst_calls += 1
        ctx = SimpleNamespace(deps=deps)
        if analyst_calls == 1:
            s_sales = await measure(ctx, "sum", table="Finance", column="sales")
            s_cost = await measure(ctx, "sum", table="Finance", column="cost")
            s_profit = await measure(ctx, "sum", table="Finance", column="profit")
            r_cost = await measure(
                ctx, "ratio_of_sums", table="Finance",
                numerator_column="cost", denominator_column="sales",
                missing_policy="complete_pairs", ratio_scale="percent",
            )
            refs = [x["report_refs"][0] for x in (s_sales, s_cost, s_profit, r_cost)]
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=refs,
                obligations=obligations_for_prompt(prompt, refs),
                unsupported_claims=[], material_limitations=[], validation_notes=["Measured cost/sales only."],
                hypothesis_validation=f"Profit margin (profit/sales) inferred from [[{refs[0]}]], [[{refs[1]}]], [[{refs[2]}]], [[{refs[3]}]].",
                final_report_markdown=f"Sales [[{refs[0]}]], cost [[{refs[1]}]], profit [[{refs[2]}]], cost ratio [[{refs[3]}]].",
                charts=[],
            ))
        # Attempt 2 (full analytical recovery): directly measures profit/sales alongside fresh sums!
        s_sales = await measure(ctx, "sum", table="Finance", column="sales")
        s_cost = await measure(ctx, "sum", table="Finance", column="cost")
        s_profit = await measure(ctx, "sum", table="Finance", column="profit")
        r_cost = await measure(
            ctx, "ratio_of_sums", table="Finance",
            numerator_column="cost", denominator_column="sales",
            missing_policy="complete_pairs", ratio_scale="percent",
        )
        r_profit = await measure(
            ctx, "ratio_of_sums", table="Finance",
            numerator_column="profit", denominator_column="sales",
            missing_policy="complete_pairs", ratio_scale="percent",
        )
        replayed = [
            s_sales["report_refs"][0],
            s_cost["report_refs"][0],
            s_profit["report_refs"][0],
            r_cost["report_refs"][0],
        ]
        all_refs = [*replayed, r_profit["report_refs"][0]]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=all_refs,
            obligations=obligations_for_prompt(prompt, all_refs),
            unsupported_claims=[], material_limitations=[], validation_notes=["Measured profit/sales directly."],
            hypothesis_validation=f"Verified profit/sales margin ([[{r_profit['report_refs'][0]}]]).",
            final_report_markdown=(
                f"Sales [[{replayed[0]}]], cost [[{replayed[1]}]], profit [[{replayed[2]}]], "
                f"cost/sales [[{replayed[3]}]], and verified profit/sales margin [[{r_profit['report_refs'][0]}]]."
            ),
            charts=[],
        ))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        check = payload["evidence_checks"][0]
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.20,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="Profit margin (profit/sales) inferred from cost/sales.",
                    reason="Measure profit/sales directly with measure_table(method='ratio_of_sums').",
                    severity="block",
                )],
                evidence_check_responses=[ComparableSumsCheckResponse(
                    check_id=check["check_id"], paired_claim_refs=[1, 2, 3], recommendation_respects_scope=True,
                    asserts_margin=True,
                    asserted_ratios=[AssertedRatio(
                        numerator_column="profit", denominator_column="sales", ratio_scale="percent",
                        population="analytical_rows", filters=[], grouping_columns=[], grouping_missing=None,
                        missing_policy="complete_pairs", claim_ref=None,
                    )],
                    rationale="Report asserts profit/sales margin, but only cost/sales was measured.",
                )],
            ))
        profit_ratio_ref = next(
            r["claim_ref"] for r in check["verified_ratios"]
            if r["numerator_column"] == "profit" and r["denominator_column"] == "sales"
        )
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.95, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1",
                    resolved=True,
                    rationale="Attempt 2 measured the verified profit/sales ratio_of_sums directly.",
                ),
            ],
            evidence_check_responses=[ComparableSumsCheckResponse(
                check_id=check["check_id"], paired_claim_refs=check["claim_refs"], recommendation_respects_scope=True,
                asserts_margin=True,
                asserted_ratios=[AssertedRatio(
                    numerator_column="profit", denominator_column="sales", ratio_scale="percent",
                    population="analytical_rows", filters=[], grouping_columns=[], grouping_missing=None,
                    missing_policy="complete_pairs", claim_ref=profit_ratio_ref,
                )],
                rationale="Profit/sales margin matches verified ratio_of_sums claim.",
            )],
        ))

    runtime.single.return_value.output = AnalysisStrategy(
        run_outlier_detection=False, target_columns_for_outliers=[], run_correlation_matrix=False,
        business_hypothesis="Verify profit margin.", primary_questions=["What is the profit margin (profit/sales)?"],
        reasoning="Compare sums and exact profit/sales ratio.", id_like_columns=[],
        excluded_from_profiling=[], correlation_columns=[],
    )
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(csv_path))
    assert result["presentation_status"] == "generated", result["reason"]
    runtime.correction.assert_not_called()  # Unmeasured ratio MUST force full analytical recovery!
    assert runtime.analyst.await_count == 2
    assert runtime.critic.await_count == 2


async def test_v2_unsupported_interaction_forces_full_analytical_recovery_and_passes_when_measured(tmp_path, runtime):
    """End-to-end mission routing: grouped row_count interaction forces full analytical recovery until grouped pearson is measured."""
    csv_path = tmp_path / "Regional.csv"
    pd.DataFrame({
        "region": ["East", "East", "East", "East", "West", "West", "West", "West"],
        "tier": ["S", "S", "C", "C", "S", "S", "C", "C"],
        "x": [1, 2, 3, 4, 1, 2, 3, 4],
        "z": [4, 3, 2, 1, 1, 2, 3, 4],
    }).to_csv(csv_path, index=False)

    analyst_calls = 0

    async def analyst(prompt, *, deps):
        nonlocal analyst_calls
        analyst_calls += 1
        ctx = SimpleNamespace(deps=deps)
        if analyst_calls == 1:
            c_xz = await measure(ctx, "pearson", table="Regional", column="x", second_column="z")
            rc = await measure(ctx, "row_count", table="Regional", grouping={"columns": ["region", "tier"], "missing": "exclude"})
            refs = [c_xz["report_refs"][0], rc["report_refs"][0]]
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=refs,
                obligations=obligations_for_prompt(prompt, refs),
                unsupported_claims=[], material_limitations=[], validation_notes=["Measured ungrouped pearson and cell counts."],
                hypothesis_validation=f"x and z interact across region ([[{refs[0]}]], [[{refs[1]}]]).",
                final_report_markdown=f"Overall association [[{refs[0]}]] and cell counts [[{refs[1]}]] suggest a subgroup interaction.",
                charts=[],
            ))
        # Attempt 2 (full analytical recovery): measure overall and grouped pearson(x, z) by region!
        c_xz = await measure(ctx, "pearson", table="Regional", column="x", second_column="z")
        c_grp = await measure(
            ctx, "pearson", table="Regional", column="x", second_column="z",
            grouping={"columns": ["region"], "missing": "exclude"},
        )
        r_xz = c_xz["report_refs"][0]
        r_grp = c_grp["report_refs"][0]
        all_refs = [r_xz, r_grp]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=all_refs,
            obligations=obligations_for_prompt(prompt, all_refs),
            unsupported_claims=[], material_limitations=[], validation_notes=["Measured grouped pearson by region."],
            hypothesis_validation=f"Grouped association by region flips from negative in East to positive in West ([[{r_grp}]]).",
            final_report_markdown=(
                f"Overall association [[{r_xz}]] masks opposing regional patterns; "
                f"grouped association [[{r_grp}]] shows negative correlation in East and positive correlation in West."
            ),
            charts=[],
        ))

    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        checks = payload["evidence_checks"]
        if critic_calls == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False, score=0.20,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="Cell counts suggest a subgroup interaction between x and z.",
                    reason="Grouped row_count cannot establish a Pearson interaction; measure grouped pearson(x, z) by region.",
                    severity="block",
                )],
                evidence_check_responses=[AssociationCheckResponse(
                    check_id=checks[0]["check_id"],
                    asserted_associations=[AssertedAssociation(columns=["x", "z"], direction="zero", claim_refs=[1])],
                    missing_pairs=[],
                    asserts_interaction=True,
                    asserted_interactions=[AssertedInteraction(
                        method="pearson", outcome_columns=["x", "z"], dimensions=["region"],
                        population="analytical_rows", claim_refs=[],
                    )],
                    rationale="No grouped or stratified Pearson measurement supports the asserted interaction.",
                )],
            ))
        grouped_check = next(c for c in checks if c["grouping"] is not None)
        ungrouped_check = next(c for c in checks if c["grouping"] is None)
        grouped_ref = grouped_check["claim_refs"][0]
        ungrouped_ref = ungrouped_check["claim_refs"][0]
        res_req = payload["revision_resolution_request"]
        assert res_req["mode"] == "full_recovery"
        assert [b["finding_id"] for b in res_req["blocking_findings"]] == ["BF1"]
        return SimpleNamespace(output=CriticReport(
            approved=True, presentation_approved=True, score=0.95, findings=[],
            blocking_resolutions=[
                BlockingFindingResolution(
                    finding_id="BF1",
                    resolved=True,
                    rationale="Attempt 2 measured grouped pearson(x, z) by region establishing the regional interaction.",
                ),
            ],
            evidence_check_responses=[
                AssociationCheckResponse(
                    check_id=ungrouped_check["check_id"],
                    asserted_associations=[AssertedAssociation(columns=["x", "z"], direction="zero", claim_refs=[ungrouped_ref])],
                    missing_pairs=[],
                    asserts_interaction=True,
                    asserted_interactions=[AssertedInteraction(
                        method="pearson", outcome_columns=["x", "z"], dimensions=["region"],
                        population="analytical_rows", claim_refs=[grouped_ref],
                    )],
                    rationale="Interaction established by grouped Pearson claim.",
                ),
                AssociationCheckResponse(
                    check_id=grouped_check["check_id"],
                    asserted_associations=[
                        AssertedAssociation(
                            columns=["x", "z"], direction="negative", claim_refs=[grouped_ref],
                            group_scope="specific_groups", group_keys=[[{"kind": "text", "value": "East"}]],
                        ),
                        AssertedAssociation(
                            columns=["x", "z"], direction="positive", claim_refs=[grouped_ref],
                            group_scope="specific_groups", group_keys=[[{"kind": "text", "value": "West"}]],
                        ),
                    ],
                    missing_pairs=[],
                    asserts_interaction=True,
                    asserted_interactions=[AssertedInteraction(
                        method="pearson", outcome_columns=["x", "z"], dimensions=["region"],
                        population="analytical_rows", claim_refs=[grouped_ref],
                    )],
                    rationale="Typed per-group signs and regional interaction verified.",
                ),
            ],
        ))

    runtime.single.return_value.output = AnalysisStrategy(
        run_outlier_detection=False, target_columns_for_outliers=[], run_correlation_matrix=True,
        business_hypothesis="Test regional moderation of x-z association.",
        primary_questions=["Does the x-z association vary across regions?"],
        reasoning="Measure overall and region-stratified x-z association.",
        id_like_columns=[], excluded_from_profiling=[], correlation_columns=["x", "z"],
    )
    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await missions.execute_analysis_mission(str(csv_path))
    assert result["presentation_status"] == "generated", result["reason"]
    runtime.correction.assert_not_called()  # Unsupported interaction MUST force full analytical recovery!
    assert runtime.analyst.await_count == 2
    assert runtime.critic.await_count == 2


# ---------------------------------------------------------------------------
# 5. Analytical Planning V3 Correction: Identical Verified Interaction Values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "expected_value,x_vals,y_vals",
    [
        ("0.5", [2, 2, 0, 0, 1, 1], [2, 1, 0, 1, 2, 0]),
        ("1", [1, 2, 3, 4], [2, 4, 6, 8]),
    ],
)
async def test_v3_grouped_pearson_identical_coefficients_reject_variation_and_preserve_controls(
    expected_value, x_vals, y_vals
):
    """V3 regression: identical grouped Pearson values (0.5 or 1.0) reject asserted variation; equal-value & ordinary controls pass."""
    frame = pd.DataFrame({
        "region": ["East"] * len(x_vals) + ["West"] * len(x_vals),
        "x": [*x_vals, *x_vals],
        "y": [*y_vals, *y_vals],
    })
    ctx = context(frame, "Regional")
    res = await measure(
        ctx, "pearson", table="Regional", column="x", second_column="y",
        grouping={"columns": ["region"], "missing": "exclude", "view": "rank", "limit": 20},
    )
    vals_by_region = {row["key"][0]["value"]: row["measure"]["value"] for row in res["result"]["groups"]}
    assert vals_by_region == {"East": expected_value, "West": expected_value}

    ref = res["report_refs"][0]
    draft = draft_for(ref, "Regional x-y correlation")
    compiled = compile_report(draft, ctx.deps.evidence)
    assert check_claims(compiled, ctx.deps.evidence, ctx.frames) == []
    assert immutable_blocker(ctx.deps.evidence, ctx.frames, set()) is None

    attempt = Attempt(evidence=ctx.deps.evidence, report=compiled, issues=())
    checks = attempt.bind_evidence_checks(ctx.frames)
    assert checks[0]["candidate_interaction_claims"][0]["observed_group_values"] == [expected_value, expected_value]
    digest = attempt.digest()

    # 1. Explicitly asserted regional variation with identical verified coefficients MUST FAIL.
    asserted_diff = CriticReport(
        approved=True, score=0.90, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1], group_scope="all_groups",
            )],
            missing_pairs=[],
            asserts_interaction=True,
            asserted_interactions=[AssertedInteraction(
                method="pearson", outcome_columns=["x", "y"], dimensions=["region"],
                population="analytical_rows", claim_refs=[1],
            )],
            rationale="Prose claims x-y correlation differs across regions.",
        )],
    )
    attempt.review = Review(digest, asserted_diff.model_dump_json())
    blocker = attempt.publication_blocker() or ""
    assert "are identical" in blocker and repr(expected_value) in blocker

    # 2. Truthful equal-value description (no asserted difference) MUST PASS.
    equal_desc = CriticReport(
        approved=True, score=0.92, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1], group_scope="all_groups",
            )],
            missing_pairs=[],
            asserts_interaction=False,
            rationale="Prose truthfully reports equal positive correlation in both regions without claiming variation.",
        )],
    )
    attempt.review = Review(digest, equal_desc.model_dump_json())
    assert attempt.publication_blocker() is None

    # 3. Ordinary grouped correlation citing specific typed groups MUST PASS.
    ordinary_grouped = CriticReport(
        approved=True, score=0.92, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1],
                group_scope="specific_groups",
                group_keys=[[{"kind": "text", "value": "East"}], [{"kind": "text", "value": "West"}]],
            )],
            missing_pairs=[],
            asserts_interaction=False,
            rationale="Ordinary grouped correlation reported for East and West.",
        )],
    )
    attempt.review = Review(digest, ordinary_grouped.model_dump_json())
    assert attempt.publication_blocker() is None


async def test_v3_interaction_value_variation_multi_cohort_extra_grouping_and_differing_controls():
    """Verify exact-value interaction check across filtered cohorts, extra grouping dims, and genuinely differing values."""
    # Case A: Two equality-filtered cohorts both at r = 0.5 MUST FAIL asserted regional difference.
    x_half, y_half = [2, 2, 0, 0, 1, 1], [2, 1, 0, 1, 2, 0]
    frame_coh = pd.DataFrame({
        "region": ["East"] * 6 + ["West"] * 6,
        "x": [*x_half, *x_half],
        "y": [*y_half, *y_half],
    })
    ctx_coh = context(frame_coh, "Cohorts")
    c_all = await measure(ctx_coh, "pearson", table="Cohorts", column="x", second_column="y")
    c_east = await measure(
        ctx_coh, "pearson", table="Cohorts", column="x", second_column="y",
        filters=[pred("region", "eq", "text", "East")],
    )
    c_west = await measure(
        ctx_coh, "pearson", table="Cohorts", column="x", second_column="y",
        filters=[pred("region", "eq", "text", "West")],
    )
    assert c_east["result"]["value"] == "0.5" and c_west["result"]["value"] == "0.5"
    refs_coh = [c_all["report_refs"][0], c_east["report_refs"][0], c_west["report_refs"][0]]
    d_coh = AnalystDraft(
        selected_evidence=refs_coh, obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Overall and regional pearson cohorts."],
        hypothesis_validation=f"Overall [[{refs_coh[0]}]], East [[{refs_coh[1]}]], West [[{refs_coh[2]}]].",
        final_report_markdown=f"Overall [[{refs_coh[0]}]], East [[{refs_coh[1]}]], West [[{refs_coh[2]}]].",
        charts=[],
    )
    compiled_coh = compile_report(d_coh, ctx_coh.deps.evidence)
    attempt_coh = Attempt(evidence=ctx_coh.deps.evidence, report=compiled_coh, issues=())
    checks_coh = attempt_coh.bind_evidence_checks(ctx_coh.frames)
    ec_unfiltered = next(c["check_id"] for c in checks_coh if not c["filters"])
    base_coh = {r.check_id: r for r in evidence_check_responses_for({"evidence_checks": checks_coh})}
    resps_coh = [
        AssociationCheckResponse(
            check_id=cid,
            asserted_associations=[AssertedAssociation(columns=["x", "y"], direction="positive", claim_refs=[1])],
            missing_pairs=[], asserts_interaction=True,
            asserted_interactions=[AssertedInteraction(
                method="pearson", outcome_columns=["x", "y"], dimensions=["region"],
                population="analytical_rows", claim_refs=[2, 3],
            )],
            rationale="Asserted difference between identical cohorts.",
        ) if cid == ec_unfiltered else r
        for cid, r in base_coh.items()
    ]
    attempt_coh.review = Review(
        attempt_coh.digest(),
        CriticReport(approved=True, score=0.90, findings=[], evidence_check_responses=resps_coh).model_dump_json(),
    )
    assert "are identical ('0.5')" in (attempt_coh.publication_blocker() or "")

    # Case B: Grouped by (region, tier) where East == West inside every tier (S: both 0.5, C: both 1)
    # MUST FAIL a 1D regional variation assertion, while PASSING a 1D tier variation assertion!
    x_one, y_one = [1, 2, 3, 4], [2, 4, 6, 8]
    frame_2d = pd.DataFrame({
        "region": ["East"] * 6 + ["West"] * 6 + ["East"] * 4 + ["West"] * 4,
        "tier": ["S"] * 12 + ["C"] * 8,
        "x": [*x_half, *x_half, *x_one, *x_one],
        "y": [*y_half, *y_half, *y_one, *y_one],
    })
    ctx_2d = context(frame_2d, "Strat2D")
    res_2d = await measure(
        ctx_2d, "pearson", table="Strat2D", column="x", second_column="y",
        grouping={"columns": ["region", "tier"], "missing": "exclude", "view": "rank", "limit": 20},
    )
    attempt_2d = Attempt(
        evidence=ctx_2d.deps.evidence,
        report=compile_report(draft_for(res_2d["report_refs"][0], "Stratified correlation"), ctx_2d.deps.evidence),
        issues=(),
    )
    attempt_2d.bind_evidence_checks(ctx_2d.frames)
    dig_2d = attempt_2d.digest()

    region_false = CriticReport(
        approved=True, score=0.90, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1], group_scope="all_groups",
            )],
            missing_pairs=[], asserts_interaction=True,
            asserted_interactions=[AssertedInteraction(
                method="pearson", outcome_columns=["x", "y"], dimensions=["region"],
                population="analytical_rows", claim_refs=[1],
            )],
            rationale="Claimed regional variation when East == West in both tiers.",
        )],
    )
    attempt_2d.review = Review(dig_2d, region_false.model_dump_json())
    assert "are identical" in (attempt_2d.publication_blocker() or "")

    tier_true = CriticReport(
        approved=True, score=0.94, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1], group_scope="all_groups",
            )],
            missing_pairs=[], asserts_interaction=True,
            asserted_interactions=[AssertedInteraction(
                method="pearson", outcome_columns=["x", "y"], dimensions=["tier"],
                population="analytical_rows", claim_refs=[1],
            )],
            rationale="Tier C (1) genuinely differs from Tier S (0.5) within each region.",
        )],
    )
    attempt_2d.review = Review(dig_2d, tier_true.model_dump_json())
    assert attempt_2d.publication_blocker() is None

    # Case C: Genuinely differing same-sign coefficients (East=0.5, West=1, AND near-equal precision control) PASS!
    frame_diff = pd.DataFrame({
        "region": ["East"] * 6 + ["West"] * 4,
        "x": [*x_half, *x_one],
        "y": [*y_half, *y_one],
    })
    ctx_diff = context(frame_diff, "DiffSameSign")
    res_diff = await measure(
        ctx_diff, "pearson", table="DiffSameSign", column="x", second_column="y",
        grouping={"columns": ["region"], "missing": "exclude", "view": "rank", "limit": 20},
    )
    vals_diff = {row["key"][0]["value"]: row["measure"]["value"] for row in res_diff["result"]["groups"]}
    assert vals_diff == {"East": "0.5", "West": "1"}
    attempt_diff = Attempt(
        evidence=ctx_diff.deps.evidence,
        report=compile_report(draft_for(res_diff["report_refs"][0], "West exceeds East"), ctx_diff.deps.evidence),
        issues=(),
    )
    attempt_diff.bind_evidence_checks(ctx_diff.frames)
    approved_diff = CriticReport(
        approved=True, score=0.94, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1], group_scope="all_groups",
            )],
            missing_pairs=[], asserts_interaction=True,
            asserted_interactions=[AssertedInteraction(
                method="pearson", outcome_columns=["x", "y"], dimensions=["region"],
                population="analytical_rows", claim_refs=[1],
            )],
            rationale="Same-sign coefficients genuinely differ (West 1 vs East 0.5).",
        )],
    )
    attempt_diff.review = Review(attempt_diff.digest(), approved_diff.model_dump_json())
    assert attempt_diff.publication_blocker() is None

    # Case D: Exact verified precision without arbitrary tolerance (small genuine verified difference passes!).
    frame_close = pd.DataFrame({
        "region": ["East"] * 6 + ["West"] * 6,
        "x": [2000, 2000, 0, 0, 1000, 1000, 2000, 2000, 0, 0, 1000, 1000],
        "y": [2000, 1000, 0, 1000, 2000, 0, 2001, 1000, 0, 1000, 2000, 0],
    })
    ctx_close = context(frame_close, "ClosePrecision")
    res_close = await measure(
        ctx_close, "pearson", table="ClosePrecision", column="x", second_column="y",
        grouping={"columns": ["region"], "missing": "exclude", "view": "rank", "limit": 20},
    )
    vals_close = {row["key"][0]["value"]: row["measure"]["value"] for row in res_close["result"]["groups"]}
    assert vals_close["East"] == "0.5" and vals_close["West"] != "0.5"
    attempt_close = Attempt(
        evidence=ctx_close.deps.evidence,
        report=compile_report(draft_for(res_close["report_refs"][0], "Small exact verified difference"), ctx_close.deps.evidence),
        issues=(),
    )
    attempt_close.bind_evidence_checks(ctx_close.frames)
    approved_close = CriticReport(
        approved=True, score=0.92, findings=[],
        evidence_check_responses=[AssociationCheckResponse(
            check_id="EC1",
            asserted_associations=[AssertedAssociation(
                columns=["x", "y"], direction="positive", claim_refs=[1], group_scope="all_groups",
            )],
            missing_pairs=[], asserts_interaction=True,
            asserted_interactions=[AssertedInteraction(
                method="pearson", outcome_columns=["x", "y"], dimensions=["region"],
                population="analytical_rows", claim_refs=[1],
            )],
            rationale="Verified coefficients differ under exact measurement precision without arbitrary tolerance.",
        )],
    )
    attempt_close.review = Review(attempt_close.digest(), approved_close.model_dump_json())
    assert attempt_close.publication_blocker() is None
