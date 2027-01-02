"""Acceptance and regression suite for Executive Reporting Design V1."""

from __future__ import annotations

from decimal import Decimal
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from lxml import etree
import pandas as pd
import pytest
from openpyxl import load_workbook
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Inches

import agents
import missions
import pptx_renderer
from lib.measurements import Grouping, MeasurementSpec, ScalarClaim, calculate
from lib.presentation import (
    SHORT_REF,
    build_presentation_preview,
    default_layout,
    format_decimal_set,
    resolve_layout,
    reviewed_sections,
    verify_presentation_coverage,
)
from lib.report_compiler import compile_report, diagnose_draft, evidence_ref
from lib.selection import reconcile_selection
from lib.validation import VALIDATION_SCOPE, describe_claim
from schema import (
    AnalystDraft,
    AnalystOutput,
    CriticReport,
    DraftChart,
    DraftObligation,
    MultiSheetStrategy,
    PresentationSpec,
    SheetAnalysisPlan,
    SlideContent,
    SpecialistType,
    TableSpec,
)
from test_mission_reliability import evidence_check_responses_for, runtime  # noqa: F401
from test_scalar_measurements import measure
from test_validation_integrity import warning


def _slide_visible_text(slide) -> str:
    parts = [s.text for s in slide.shapes if s.has_text_frame and s.text]
    for s in slide.shapes:
        if s.has_table:
            for row in s.table.rows:
                parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def _deck_notes_list(deck: Presentation) -> list[str]:
    return [s.notes_slide.notes_text_frame.text if s.has_notes_slide else "" for s in deck.slides]


def _assert_clean_geometry(deck: Presentation) -> None:
    """Verify 16:9 dimensions and ensure primary content shapes do not overlap."""
    assert abs(deck.slide_width.inches - 13.333) < 0.05
    assert abs(deck.slide_height.inches - 7.5) < 0.05
    for slide in deck.slides:
        primary = [
            s for s in slide.shapes
            if s.shape_type in {MSO_SHAPE_TYPE.CHART, MSO_SHAPE_TYPE.TABLE}
        ]
        for a_idx, a in enumerate(primary):
            assert a.left >= 0 and a.top >= 0
            assert a.left + a.width <= deck.slide_width + Inches(0.05)
            assert a.top + a.height <= deck.slide_height + Inches(0.05)
            for b in primary[a_idx + 1:]:
                overlap_x = a.left < b.left + b.width and b.left < a.left + a.width
                overlap_y = a.top < b.top + b.height and b.top < a.top + a.height
                assert not (overlap_x and overlap_y)


# ---------------------------------------------------------------------------
# Reusable synthetic dataset & mission runners (also used for review ZIP exports)
# ---------------------------------------------------------------------------

def build_reference_decision_csv(path: Path) -> Path:
    """Synthetic Simpson's paradox dataset using true numerator/denominator sums (not row counts).

    Team A: standard 9/10 (90%), complex 36/90 (40%), overall 45/100 (45%)
    Team B: standard 72/90 (80%), complex 3/10 (30%), overall 75/100 (75%)
    Multi-row aggregated batches ensure row counts (8 rows) != case denominators (200 cases).
    """
    rows = [
        {"team": "Team A", "workload": "Standard", "on_time_cases": 5, "total_cases": 6},
        {"team": "Team A", "workload": "Standard", "on_time_cases": 4, "total_cases": 4},
        {"team": "Team A", "workload": "Complex", "on_time_cases": 20, "total_cases": 50},
        {"team": "Team A", "workload": "Complex", "on_time_cases": 16, "total_cases": 40},
        {"team": "Team B", "workload": "Standard", "on_time_cases": 40, "total_cases": 50},
        {"team": "Team B", "workload": "Standard", "on_time_cases": 32, "total_cases": 40},
        {"team": "Team B", "workload": "Complex", "on_time_cases": 2, "total_cases": 6},
        {"team": "Team B", "workload": "Complex", "on_time_cases": 1, "total_cases": 4},
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


async def run_reference_decision_mission(csv_path: Path, runtime):
    """Run the reference decision example end-to-end through missions.execute_multi_sheet_mission."""
    wb_path = csv_path.with_suffix(".xlsx")
    with pd.ExcelWriter(wb_path) as writer:
        pd.read_csv(csv_path).to_excel(writer, sheet_name="ServiceCases", index=False)
        pd.DataFrame({"note_id": [1, 2]}).to_excel(writer, sheet_name="Notes", index=False)
    runtime.multi.return_value.output = MultiSheetStrategy(
        analysis_mode="separate",
        business_hypothesis="Reassigning cases from Team A to Team B would improve overall on-time performance.",
        primary_questions=[
            "How do overall and workload-stratified on-time rates compare across teams?",
            "How does workload mix differ between Team A and Team B?",
        ],
        reasoning="Compare overall and workload-adjusted ratio-of-sums on-time rates.",
        specialist_type=SpecialistType.GENERAL,
        per_sheet_plans=[SheetAnalysisPlan(
            sheet_name="ServiceCases",
            should_profile=True,
            id_like_columns=[],
            excluded_from_profiling=[],
            correlation_columns=["on_time_cases", "total_cases"],
            primary_focus="On-time rate comparison",
            run_correlation_matrix=False,
            run_outlier_detection=False,
            target_columns_for_outliers=[],
        )],
        joins_to_execute=[],
        cross_sheet_hypothesis="",
    )

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        overall = await measure(
            ctx, "ratio_of_sums", table="ServiceCases",
            numerator_column="on_time_cases", denominator_column="total_cases",
            missing_policy="complete_pairs", ratio_scale="percent",
            grouping={"columns": ["team"], "missing": "exclude", "view": "rank", "limit": 5},
        )
        stratified = await measure(
            ctx, "ratio_of_sums", table="ServiceCases",
            numerator_column="on_time_cases", denominator_column="total_cases",
            missing_policy="complete_pairs", ratio_scale="percent",
            grouping={"columns": ["workload", "team"], "missing": "exclude", "view": "rank", "limit": 10},
        )
        mix = await measure(
            ctx, "sum", column="total_cases", table="ServiceCases",
            grouping={"columns": ["team", "workload"], "missing": "exclude", "view": "rank", "limit": 10},
        )
        ref_ov = overall["report_refs"][0]
        ref_st = stratified["report_refs"][0]
        ref_mx = mix["report_refs"][0]

        report_lines = [
            f"Overall on-time rates by team show Team B ahead of Team A in pooled results [[{ref_ov}]].",
            f"Stratified by workload type, Team A leads within both Standard and Complex segments [[{ref_st}]].",
            f"Workload volume is heavily skewed across teams, explaining the pooled reversal [[{ref_mx}]].",
            "Next step: Compare the teams on a similar mix of work before shifting cases.",
        ]
        draft = AnalystDraft(
            selected_evidence=[ref_ov, ref_st, ref_mx],
            obligations=[
                DraftObligation(
                    obligation_id="H_business",
                    status="answered",
                    evidence_refs=[ref_ov, ref_st],
                    summary=(
                        "Keep assignments in place for now. "
                        f"Team B leads overall [[{ref_ov}]], while Team A leads on both standard and complex work [[{ref_st}]]."
                    ),
                ),
                DraftObligation(
                    obligation_id="Q1",
                    status="answered",
                    evidence_refs=[ref_st, ref_ov],
                    summary=(
                        "Team A leads within each workload type. "
                        f"Rates use verified numerator sums divided by denominator sums across complete pairs [[{ref_st}]] and overall [[{ref_ov}]]."
                    ),
                ),
                DraftObligation(
                    obligation_id="Q2",
                    status="answered",
                    evidence_refs=[ref_mx],
                    summary=(
                        "Workload mix explains why the pooled ranking flips. "
                        f"Team A handled mostly complex cases while Team B handled mostly standard cases [[{ref_mx}]]."
                    ),
                ),
            ],
            material_limitations=[
                f"Two team-by-workload cells contain small denominators in this sample [[{ref_st}]].",
                "These observational results describe this sample only and do not establish causal superiority or future performance.",
            ],
            validation_notes=[
                "Verified ratio_of_sums uses true numerator and denominator sums across all batches rather than row counts."
            ],
            hypothesis_validation=(
                f"The reassignment hypothesis is not supported by stratified results: pooled rates favor Team B [[{ref_ov}]], "
                f"but within-workload rates favor Team A [[{ref_st}]]."
            ),
            final_report_markdown="\n".join(report_lines),
            charts=[DraftChart(chart_type="bar", evidence_refs=[ref_ov], group_series="measure")],
        )
        return SimpleNamespace(output=draft)

    runtime.analyst.side_effect = analyst
    runtime.critic.return_value.output = CriticReport(approved=True, presentation_approved=True, score=0.94, findings=[])
    return await missions.execute_multi_sheet_mission(str(wb_path))


def build_stress_csv(path: Path) -> Path:
    """Synthetic orthogonal 4x4x2 factorial dataset supporting 32 verified claims and 3 charts.

    Region, period, and channel are fully orthogonal (32 rows = 4 regions x 4 periods x 2 channels):
    - metric_a varies widely by region (North 640, South 880, East 1200, West 1760) while period
      totals stay nearly steady (1120, 1136, 1112, 1128).
    - metric_b splits cleanly by channel (~60% Direct vs ~40% Partner).
    """
    rows = []
    regions = ["North", "South", "East", "West"]
    region_base = [80.0, 110.0, 150.0, 220.0]
    period_nudge = [0.0, 2.0, -1.0, 1.0]
    channels = ["Direct", "Partner"]
    channel_b_base = [60.0, 40.0]

    idx = 0
    for p_i in range(4):
        for r_i, reg in enumerate(regions):
            for c_i, ch in enumerate(channels):
                rows.append({
                    "region": reg,
                    "channel": ch,
                    "period": p_i + 1,
                    "metric_a": region_base[r_i] + period_nudge[p_i],
                    "metric_b": channel_b_base[c_i] + float(r_i),
                    "metric_c": float(10 + (idx * 3) % 20),
                    "metric_d": float(5 + (idx * 2) % 15),
                    "metric_e": float(20 + (idx * 7) % 35),
                    "metric_f": float(50 + (idx * 5) % 40),
                    "metric_g": float(15 + (idx * 11) % 25),
                    "metric_h": float(8 + (idx * 13) % 18),
                })
                idx += 1
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


async def run_stress_mission(csv_path: Path, runtime):
    """Run the 32-claim, 103-citation, 3-chart, 5-obligation stress scenario through the product path."""
    wb_path = csv_path.with_suffix(".xlsx")
    with pd.ExcelWriter(wb_path) as writer:
        pd.read_csv(csv_path).to_excel(writer, sheet_name="StressOps", index=False)
        pd.DataFrame({"note_id": [1, 2]}).to_excel(writer, sheet_name="Notes", index=False)
    runtime.multi.return_value.output = MultiSheetStrategy(
        analysis_mode="separate",
        business_hypothesis="Metric_a totals differ more across regions than across periods, while metric_b is concentrated in one channel.",
        primary_questions=[
            "How do metric_a totals compare across regions?",
            "How do metric_a totals behave across the four recorded periods?",
            "How do metric_b shares split across channels?",
            "What summary ranges appear across the secondary metrics?",
        ],
        reasoning="Compare orthogonal regional, temporal, channel, and secondary metric aggregates.",
        specialist_type=SpecialistType.GENERAL,
        per_sheet_plans=[SheetAnalysisPlan(
            sheet_name="StressOps",
            should_profile=True,
            id_like_columns=[],
            excluded_from_profiling=[],
            correlation_columns=["metric_a", "metric_b"],
            primary_focus="Stress metric comparison",
            run_correlation_matrix=False,
            run_outlier_detection=False,
            target_columns_for_outliers=[],
        )],
        joins_to_execute=[],
        cross_sheet_hypothesis="",
    )

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        refs: list[str] = []
        # 3 grouped measurements backing 3 distinct supported charts (bar, line, pie).
        m_region = await measure(
            ctx, "sum", table="StressOps", column="metric_a",
            grouping={"columns": ["region"], "missing": "exclude", "view": "rank", "limit": 4},
        )
        m_period = await measure(
            ctx, "sum", table="StressOps", column="metric_a",
            grouping={"columns": ["period"], "missing": "exclude", "view": "rank", "limit": 4},
        )
        m_channel = await measure(
            ctx, "sum", table="StressOps", column="metric_b",
            grouping={"columns": ["channel"], "missing": "exclude", "view": "contribution", "limit": 4},
        )
        refs.extend([m_region["report_refs"][0], m_period["report_refs"][0], m_channel["report_refs"][0]])

        # 29 scalar measurements across metrics -> 32 verified claims total.
        metric_cols = ["metric_a", "metric_b", "metric_c", "metric_d", "metric_e", "metric_f", "metric_g", "metric_h"]
        methods = ["sum", "mean", "median", "min", "max"]
        for col in metric_cols:
            for meth in methods:
                if len(refs) >= 32:
                    break
                res = await measure(ctx, meth, table="StressOps", column=col)
                refs.append(res["report_refs"][0])
            if len(refs) >= 32:
                break
        assert len(refs) == 32

        # Build a reviewed narrative with EXACTLY 103 citation occurrences across all 32 claims.
        narrative_lines = [
            f"Regional metric_a totals span a wide gap from North to West [[{refs[0]}]], with overall sum [[{refs[3]}]] and mean [[{refs[4]}]].",
            f"Period metric_a totals remain nearly flat across the four recorded periods [[{refs[1]}]], with median [[{refs[5]}]] and range [[{refs[6]}]] to [[{refs[7]}]].",
            f"Channel shares of metric_b show Direct leading Partner [[{refs[2]}]], with combined sum [[{refs[8]}]] and mean [[{refs[9]}]].",
        ]
        occ = 10
        for idx in range(10, 32):
            narrative_lines.append(f"Supporting indicator summary records verified measure [[{refs[idx]}]] alongside regional baseline [[{refs[0]}]].")
            occ += 2
        idx_cursor = 0
        while occ < 103:
            remaining = 103 - occ
            batch = min(4, remaining)
            picked = [refs[(idx_cursor + j) % 32] for j in range(batch)]
            idx_cursor += batch
            tags = ", ".join(f"[[{r}]]" for r in picked)
            narrative_lines.append(f"Cross-metric audit alignment confirms consistency across {tags}.")
            occ += batch
        narrative_lines.append(
            "Next step: Investigate what drives the large regional gap in metric_a before making operational changes."
        )
        assert occ == 103

        draft = AnalystDraft(
            selected_evidence=refs,
            obligations=[
                DraftObligation(
                    obligation_id="H_business",
                    status="answered",
                    evidence_refs=[refs[0], refs[1], refs[2]],
                    summary=(
                        "Regional differences dominate metric_a while period totals stay steady. "
                        f"West far exceeds North in metric_a [[{refs[0]}]], period totals move little [[{refs[1]}]], "
                        f"and Direct accounts for the larger share of metric_b [[{refs[2]}]]."
                    ),
                ),
                DraftObligation(
                    obligation_id="Q1",
                    status="answered",
                    evidence_refs=[refs[0], refs[3], refs[4]],
                    summary=(
                        f"Regional metric_a totals vary widely from North to West [[{refs[0]}]]. "
                        f"Combined sum is [[{refs[3]}]] with mean [[{refs[4]}]]."
                    ),
                ),
                DraftObligation(
                    obligation_id="Q2",
                    status="answered",
                    evidence_refs=[refs[1], refs[5]],
                    summary=(
                        f"Period metric_a totals stay nearly flat across all four periods [[{refs[1]}]]. "
                        f"Median per-row level is [[{refs[5]}]]."
                    ),
                ),
                DraftObligation(
                    obligation_id="Q3",
                    status="answered",
                    evidence_refs=[refs[2], refs[8]],
                    summary=(
                        f"Direct accounts for the larger share of metric_b than Partner [[{refs[2]}]]. "
                        f"Combined metric_b sum is [[{refs[8]}]]."
                    ),
                ),
                DraftObligation(
                    obligation_id="Q4",
                    status="answered",
                    evidence_refs=[refs[10], refs[15], refs[20], refs[25], refs[31]],
                    summary=(
                        f"Secondary indicators remain bounded across monitored columns "
                        f"([[{refs[10]}]], [[{refs[15]}]], [[{refs[20]}]], [[{refs[25]}]], [[{refs[31]}]])."
                    ),
                ),
            ],
            material_limitations=[
                f"Observed regional metric_a differences are descriptive and non-causal [[{refs[0]}]].",
                f"Only four integer periods are recorded, limiting trend or seasonal inference [[{refs[1]}]].",
                "Source column units are unlabelled; do not assume currency or physical units.",
            ],
            validation_notes=["Verified all 32 claims independently via measure_table on orthogonal synthetic data."],
            hypothesis_validation=(
                f"Confirmed descriptively: regional metric_a totals differ substantially [[{refs[0]}]], "
                f"period totals stay nearly flat [[{refs[1]}]], and Direct holds the larger metric_b share [[{refs[2]}]]."
            ),
            final_report_markdown="\n".join(narrative_lines),
            charts=[
                DraftChart(chart_type="bar", evidence_refs=[refs[0]], group_series="measure"),
                DraftChart(chart_type="line", evidence_refs=[refs[1]], group_series="measure"),
                DraftChart(chart_type="pie", evidence_refs=[refs[2]], group_series="share"),
            ],
        )
        return SimpleNamespace(output=draft)

    runtime.analyst.side_effect = analyst

    def critic_side_effect(prompt, *args, **kwargs):
        payload = json.loads(prompt)
        return SimpleNamespace(
            output=CriticReport(
                approved=True,
                presentation_approved=True,
                score=0.91,
                findings=[warning()],
                evidence_check_responses=evidence_check_responses_for(payload),
            )
        )

    runtime.critic.side_effect = critic_side_effect
    return await missions.execute_multi_sheet_mission(str(wb_path))


# ---------------------------------------------------------------------------
# 1. Reference Decision Example (Simpson's Paradox via pinned ratio_of_sums)
# ---------------------------------------------------------------------------

async def test_reference_decision_example_end_to_end(tmp_path, runtime):
    csv_path = build_reference_decision_csv(tmp_path / "ServiceCases.csv")
    result = await run_reference_decision_mission(csv_path, runtime)

    assert result["analysis_status"] == "completed", result["reason"]
    assert result["critic_decision"] == "approved"
    assert result["presentation_status"] == "generated"
    assert result["pptx_path"] is not None

    # Critic saw the exact proposed visible slides in its digest-bound review payload.
    critic_payload = json.loads(runtime.critic.await_args.args[0])
    assert "proposed_presentation" in critic_payload
    preview = critic_payload["proposed_presentation"]
    assert preview["slide_count"] >= 2
    assert "Keep assignments in place for now." in preview["slides"][0]["title"]
    assert preview["slides"][0]["next_step"] == "Compare the teams on a similar mix of work before shifting cases."
    # The pooled series alone cannot illustrate the reversal.
    assert "chart" not in preview["slides"][0]
    assert preview["slides"][3]["chart"]["claim_refs"] == [1]

    deck = Presentation(result["pptx_path"])
    _assert_clean_geometry(deck)
    vis_slides = [_slide_visible_text(s) for s in deck.slides]
    notes_list = _deck_notes_list(deck)
    all_notes = "\n".join(notes_list)

    # Three findings, a separately titled pooled chart and the unscoped caveat.
    assert len(deck.slides) == 5
    assert "Keep assignments in place for now." in vis_slides[0]
    assert "Compare the teams on a similar mix of work before shifting cases." in vis_slides[0]
    assert "H_business" not in vis_slides[0] and "Q1" not in vis_slides[1]
    assert VALIDATION_SCOPE not in "\n".join(vis_slides)
    chart, = [s.chart for s in deck.slides[3].shapes if s.has_chart]
    assert [c.label for c in chart.plots[0].categories] == ["Team B", "Team A"]
    assert list(chart.series[0].values) == [75.0, 45.0]
    assert chart.plots[0].data_labels.number_format == '0"%"'

    # Slide 2: verified 2D cross-tab table with exact numerator/denominator sums (NOT row counts) and reversal.
    tables = [s.table for s in deck.slides[1].shapes if s.has_table]
    assert len(tables) == 1
    tbl_cells = [[cell.text for cell in row.cells] for row in tables[0].rows]
    flat_tbl = " ".join(c for row in tbl_cells for c in row)
    for expected in ("90% (9 / 10)", "80% (72 / 90)", "40% (36 / 90)", "30% (3 / 10)", "45% (45 / 100)", "75% (75 / 100)"):
        assert expected in flat_tbl
    assert "Higher value" in tbl_cells[0]
    # The scoped caveat stays inline and the global caveat belongs in scope.
    assert "small denominators" in vis_slides[1]
    assert "do not establish causal superiority" in vis_slides[-1]

    # Speaker notes store each canonical claim exactly once.
    for c_idx in (1, 2, 3):
        assert all_notes.count(f"[C{c_idx}] ServiceCases") == 1
    assert VALIDATION_SCOPE in all_notes


# ---------------------------------------------------------------------------
# 2. Stress Scenario (32 claims, 103 citation occurrences, 3 charts, 5 obligations)
# ---------------------------------------------------------------------------

async def test_stress_scenario_32_claims_103_citations_bounded_and_complete(tmp_path, runtime):
    csv_path = build_stress_csv(tmp_path / "StressOps.csv")
    result = await run_stress_mission(csv_path, runtime)

    assert result["analysis_status"] == "completed", result["reason"]
    assert result["presentation_status"] == "generated"
    deck = Presentation(result["pptx_path"])
    _assert_clean_geometry(deck)

    # Keep the deck compact. None of these charts cover the mixed findings in full.
    assert len(deck.slides) <= 8
    assert all("Verified visual" in _slide_visible_text(slide)
               for slide in deck.slides if any(s.has_chart for s in slide.shapes))
    all_charts = [s.chart for slide in deck.slides for s in slide.shapes if s.has_chart]
    assert len(all_charts) == 3

    vis_all = "\n".join(_slide_visible_text(s) for s in deck.slides)
    notes_list = _deck_notes_list(deck)
    all_notes = "\n".join(notes_list)

    # Critical caveats and Critic warnings are visible and in notes.
    assert "non-causal" in vis_all
    assert "unlabelled" in vis_all
    assert warning().reason in vis_all

    # Every one of the 32 canonical claims appears EXACTLY ONCE in speaker notes (no 103x duplication).
    critic_payload = json.loads(runtime.critic.await_args.args[0])
    assert len(critic_payload["cited_claims"]) == 32
    attempt = runtime.validate.call_args.args[0]
    compiled_report = AnalystOutput.model_validate(attempt.review_payload()["report"])
    assert len(compiled_report.claims) == 32
    for c_idx, claim in enumerate(compiled_report.claims, 1):
        canonical = f"[C{c_idx}] {describe_claim(claim)}"
        assert all_notes.count(canonical) == 1

    # All 103 citation occurrences are preserved in the short-reference reviewed narrative in speaker notes.
    narrative_marker = "Reviewed narrative (short references):\n"
    assert narrative_marker in notes_list[-1]
    narrative_block = notes_list[-1].split(narrative_marker, 1)[1].split("\nLimitations and cautions:", 1)[0]
    assert len(SHORT_REF.findall(narrative_block)) == 103

    # All 5 obligations preserved in speaker notes; no raw markers, internal IDs in kickers, or boilerplate leaked.
    for ob_id in ("H_business", "Q1", "Q2", "Q3", "Q4"):
        assert f"Obligation {ob_id} (answered):" in all_notes
        assert ob_id not in vis_all
    assert "STRATEGIC ANALYSIS | CONFIDENTIAL" not in vis_all
    assert VALIDATION_SCOPE not in vis_all and VALIDATION_SCOPE in all_notes
    assert "[[ev:" not in vis_all and "[[ev:" not in all_notes
    # Regional and period chart distributions are genuinely distinct (orthogonal synthetic fixture).
    bar_vals = sorted(all_charts[0].series[0].values)
    line_vals = sorted(all_charts[1].series[0].values)
    assert bar_vals != line_vals
    assert all_charts[2].plots[0].data_labels.number_format == '0.0"%"'


# ---------------------------------------------------------------------------
# 3. Edge Cases: no-chart, insufficient evidence, long labels, sparse group, close rounded values
# ---------------------------------------------------------------------------

def test_close_rounded_values_remain_distinguishable_and_ties_stay_equal():
    vals = [Decimal("45.001"), Decimal("45.004"), Decimal("45.004")]
    formatted = format_decimal_set(vals)
    assert formatted[Decimal("45.001")] != formatted[Decimal("45.004")]
    assert formatted[Decimal("45.001")] == "45.001"
    assert formatted[Decimal("45.004")] == "45.004"

    ties = format_decimal_set([Decimal("45.00"), Decimal("45.0")])
    assert ties[Decimal("45.00")] == ties[Decimal("45.0")] == "45"


def test_no_chart_and_insufficient_evidence_render_honestly(tmp_path):
    frame = pd.DataFrame({"outcome": [None, None, 1]})
    spec_m = MeasurementSpec(table="Trial", method="missing_percent", column="outcome")
    claim = ScalarClaim(spec=spec_m, result=calculate(spec_m, frame), evidence_id="ev1")
    report = AnalystOutput(
        claims=[claim],
        obligations=[],
        unsupported_claims=[],
        material_limitations=["Two-thirds of outcome values are missing [[1]], preventing a definitive conclusion."],
        validation_notes=["Checked missingness."],
        hypothesis_validation="Insufficient evidence to confirm or reject the treatment hypothesis [[1]].",
        final_report_markdown="Outcome missingness is high [[1]]. Additional recorded observations are required before deciding.",
        charts=[],
    )
    critic = CriticReport(approved=True, score=0.75, findings=[])
    sections = reviewed_sections(report, critic)
    spec = PresentationSpec(
        deck_title="Trial Review", subtitle="Critic-reviewed report",
        slides=resolve_layout(default_layout(sections), sections),
        critic_score=0.75, analysis_mode="separate",
    )
    verify_presentation_coverage(spec, report, critic)
    out = tmp_path / "insufficient.pptx"
    pptx_renderer.render_pptx(spec, str(out))
    pptx_renderer.validate_rendered_pptx(out, spec)

    deck = Presentation(str(out))
    _assert_clean_geometry(deck)
    assert not any(s.has_chart for slide in deck.slides for s in slide.shapes)
    vis = "\n".join(_slide_visible_text(s) for s in deck.slides)
    assert "Insufficient evidence" in vis
    assert "NEXT STEP" not in vis


def test_long_labels_and_sparse_missing_subgroup_remain_visible_and_valid(tmp_path):
    long_a = "Enterprise Multi-Region Logistics & Cold-Chain Distribution Segment Alpha"
    long_b = "Specialty Regulated Healthcare & Temperature-Controlled Fulfillment Beta"
    frame = pd.DataFrame({
        "segment": [long_a, long_a, long_b, None],
        "on_time": [9, 1, 1, 0],
        "cases": [10, 10, 1, 2],
    })
    spec_m = MeasurementSpec(
        table="Ops", method="ratio_of_sums",
        numerator_column="on_time", denominator_column="cases",
        missing_policy="complete_pairs", ratio_scale="percent",
        grouping=Grouping(columns=("segment",), missing="include", view="rank", limit=5),
    )
    claim = ScalarClaim(spec=spec_m, result=calculate(spec_m, frame), evidence_id="ev1")
    report = AnalystOutput(
        claims=[claim],
        obligations=[],
        unsupported_claims=[],
        material_limitations=["Sparse single-case segment and missing segment key must remain visible [[1]]."],
        validation_notes=["Checked grouped ratio_of_sums with missing keys included."],
        hypothesis_validation=(
            "Performance across long-named operational segments requires careful interpretation due to sparse and missing groups [[1]]."
        ),
        final_report_markdown="Grouped on-time rates across all segments including missing keys [[1]].",
        charts=[],
    )
    critic = CriticReport(approved=True, score=0.85, findings=[])
    # Explicitly attach a verified table on Slide 1 to confirm long labels + missing group round-trip cleanly.
    sections = reviewed_sections(report, critic)
    from lib.presentation import build_table_spec
    sections["opening"][0].table = build_table_spec([1], report)
    spec = PresentationSpec(
        deck_title="Long Label & Sparse Group Check", subtitle="Critic-reviewed report",
        slides=resolve_layout(default_layout(sections), sections),
        critic_score=0.85, analysis_mode="separate",
    )
    verify_presentation_coverage(spec, report, critic)
    out = tmp_path / "long_sparse.pptx"
    pptx_renderer.render_pptx(spec, str(out))
    pptx_renderer.validate_rendered_pptx(out, spec)

    deck = Presentation(str(out))
    _assert_clean_geometry(deck)
    tbl, = [s.table for s in deck.slides[0].shapes if s.has_table]
    flat = " ".join(cell.text for row in tbl.rows for cell in row.cells)
    assert long_a in flat and long_b in flat and "(missing key)" in flat and "1 / 1" in flat and "0 / 2" in flat


# ---------------------------------------------------------------------------
# 4. Critic Digest Binding on Edits, Selector Validation & Tamper Rejection
# ---------------------------------------------------------------------------

async def test_critic_review_payload_rebuilds_after_edit_and_binds_digest(tmp_path, runtime):
    csv_path = build_reference_decision_csv(tmp_path / "ServiceCases.csv")
    await run_reference_decision_mission(csv_path, runtime)
    attempt = runtime.validate.call_args.args[0]
    digest_before = attempt.digest()
    preview_before = attempt.review_payload()["proposed_presentation"]

    # Mutate visible prose after Critic review -> digest changes, preview rebuilds, paired_decision becomes None!
    attempt.report.obligations[0].summary = "Changed executive headline [[1]]."
    digest_after = attempt.digest()
    preview_after = attempt.review_payload()["proposed_presentation"]
    assert digest_after != digest_before
    assert preview_after != preview_before
    assert "Changed executive headline" in preview_after["slides"][0]["title"]
    assert attempt.paired_decision() is None
    assert attempt.publication_blocker() is not None


@pytest.mark.parametrize("tamper", ["table_cell", "chart_dlbl_override", "drop_canonical_note", "dup_canonical_note"])
def test_tampered_table_chart_labels_and_notes_fail_closed(tmp_path, tamper):
    frame = pd.DataFrame({"team": ["A", "B"], "on_time": [9, 7], "total": [10, 10]})
    spec_m = MeasurementSpec(
        table="Ops", method="ratio_of_sums",
        numerator_column="on_time", denominator_column="total",
        missing_policy="complete_pairs", ratio_scale="percent",
        grouping=Grouping(columns=("team",), missing="exclude", view="rank", limit=5),
    )
    claim = ScalarClaim(spec=spec_m, result=calculate(spec_m, frame), evidence_id="ev1")
    report = AnalystOutput(
        claims=[claim], obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Ok."], hypothesis_validation="Team A leads Team B [[1]].",
        final_report_markdown="Verified comparison [[1]].",
        charts=[{"chart_type": "bar", "title": "", "claim_refs": [1], "group_series": "measure"}],
    )
    critic = CriticReport(approved=True, score=0.9, findings=[])
    sections = reviewed_sections(report, critic)
    if tamper == "table_cell":
        sections["opening"][0].chart = None
        sections["opening"][0].table = TableSpec(
            caption="Verified table ([C1])", headers=["Team", "Rate"],
            rows=[["A", "90%"], ["B", "70%"]], claim_refs=[1],
        )
        pspec = PresentationSpec(
            deck_title="Tamper Test", subtitle="Sub", critic_score=0.9, analysis_mode="separate",
            slides=resolve_layout(default_layout(sections), sections),
        )
        out = tmp_path / "tamper_tbl.pptx"
        pptx_renderer.render_pptx(pspec, str(out))
        deck = Presentation(str(out))
        tbl, = [s.table for s in deck.slides[0].shapes if s.has_table]
        tbl.cell(1, 1).text = "99%"
        deck.save(str(out))
        with pytest.raises(ValueError, match="Rendered table data differs"):
            pptx_renderer.validate_rendered_pptx(out, pspec)
    elif tamper == "chart_dlbl_override":
        pspec = PresentationSpec(
            deck_title="Tamper Test", subtitle="Sub", critic_score=0.9, analysis_mode="separate",
            slides=resolve_layout(default_layout(sections), sections),
        )
        out = tmp_path / "tamper_dlbl.pptx"
        pptx_renderer.render_pptx(pspec, str(out))
        deck = Presentation(str(out))
        chart, = [s.chart for s in deck.slides[0].shapes if s.has_chart]
        dlbls = chart._chartSpace.xpath(".//c:dLbls")[0]
        ns = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart", "a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
        tx = etree.SubElement(dlbls, f"{{{ns['c']}}}tx")
        rich = etree.SubElement(tx, f"{{{ns['c']}}}rich")
        etree.SubElement(rich, f"{{{ns['a']}}}bodyPr")
        p = etree.SubElement(rich, f"{{{ns['a']}}}p")
        r = etree.SubElement(p, f"{{{ns['a']}}}r")
        t = etree.SubElement(r, f"{{{ns['a']}}}t")
        t.text = "FAKE 999%"
        deck.save(str(out))
        with pytest.raises(ValueError, match="Rendered chart differs"):
            pptx_renderer.validate_rendered_pptx(out, pspec)
    elif tamper == "drop_canonical_note":
        pspec = PresentationSpec(
            deck_title="Tamper Test", subtitle="Sub", critic_score=0.9, analysis_mode="separate",
            slides=resolve_layout(default_layout(sections), sections),
        )
        pspec.slides[0].speaker_notes = "Notes without canonical entry."
        with pytest.raises(ValueError, match="must appear exactly once"):
            verify_presentation_coverage(pspec, report, critic)
    else:
        pspec = PresentationSpec(
            deck_title="Tamper Test", subtitle="Sub", critic_score=0.9, analysis_mode="separate",
            slides=resolve_layout(default_layout(sections), sections),
        )
        canonical = f"[C1] {describe_claim(claim)}"
        pspec.slides.append(SlideContent(slide_type="evidence", title="Dup", body_bullets=["Extra"], speaker_notes=canonical))
        with pytest.raises(ValueError, match="must appear exactly once"):
            verify_presentation_coverage(pspec, report, critic)


def test_retired_selectors_do_not_affect_compilation_or_selection():
    from lib.population import Population, frame_digest
    from lib.validation import Evidence, EvidenceLedger
    from schema import AnalyticalObligation

    frame = pd.DataFrame({"amount": [10, 20]})
    spec_m = MeasurementSpec(table="Sales", method="sum", column="amount")
    result_m = calculate(spec_m, frame)
    ledger = EvidenceLedger()
    ledger.source_fingerprints["Sales"] = frame_digest(frame)
    ledger.populations["Sales"] = Population.loaded("csv", len(frame))
    ev = Evidence(
        source="measurement",
        status="computed",
        table="Sales",
        spec=spec_m,
        result=result_m,
        fingerprint=ledger.source_fingerprints["Sales"],
        attempt_id=ledger.attempt_id,
    )
    key = f"{ev.key_prefix()}1"
    ledger.records[key] = ev
    ref = evidence_ref(key)
    obligations = (AnalyticalObligation(obligation_id="H_business", kind="business_hypothesis", prompt="Check total"),)

    legacy_draft = AnalystDraft(
        selected_evidence=[ref],
        obligations=[DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref], summary=f"Total [[{ref}]].")],
        validation_notes=["Ok."],
        hypothesis_validation=f"Confirmed [[{ref}]].",
        final_report_markdown=f"Verified total [[{ref}]].",
        presentation_plan={"lead_chart_index": 1, "obligation_chart_indices": {"H_business": 1, "Q1": 1},
                           "lead_table_refs": ["ev:RETIRED"], "next_step_line_index": 99},
    )
    assert "presentation_plan" not in AnalystDraft.model_json_schema()["properties"]
    assert "presentation_plan" not in legacy_draft.model_dump()
    assert compile_report(legacy_draft, ledger, obligations).claims[0].result.value == "30"
    assert diagnose_draft(legacy_draft, ledger, obligations=obligations) == []
    missing_sel = legacy_draft.model_copy(update={"selected_evidence": []})
    reconciled, audit = reconcile_selection(missing_sel, ledger, {"Sales": frame})
    assert audit is not None and ref in reconciled.selected_evidence


async def test_unsafe_compact_presentation_fails_cleanly_preserving_analysis_result(tmp_path, runtime, monkeypatch):
    csv_path = build_reference_decision_csv(tmp_path / "ServiceCases.csv")
    monkeypatch.setattr(missions, "verify_presentation_coverage", lambda *a, **k: (_ for _ in ()).throw(ValueError("Unsafe deck.")))
    result = await run_reference_decision_mission(csv_path, runtime)
    assert result["analysis_status"] == "completed"
    assert result["critic_decision"] == "approved"
    assert result["presentation_status"] == "failed"
    assert result["pptx_path"] is None
    assert result["narrative"].startswith("Critic-reviewed interpretation")
    assert not list(missions.OUTPUT_DIR.glob("*.pptx"))


# ---------------------------------------------------------------------------
# 5. V2 Regressions: typed keys, omissions, zero vs tiny, table verification, chart formatting
# ---------------------------------------------------------------------------

def test_missing_key_and_literal_missing_string_never_collide_in_tables_or_charts():
    from lib.evidence_charts import publication_chart
    from lib.presentation import build_table_spec
    from schema import ChartSpec

    frame = pd.DataFrame({
        "workload": [None, None, "missing", "missing", "Standard", "Standard"],
        "team": ["A", "B", "A", "B", "A", "B"],
        "on_time": [1, 2, 9, 4, 8, 6],
        "total": [10, 10, 10, 10, 10, 10],
    })
    spec_2d = MeasurementSpec(
        table="Ops", method="ratio_of_sums",
        numerator_column="on_time", denominator_column="total",
        missing_policy="complete_pairs", ratio_scale="percent",
        grouping=Grouping(columns=("workload", "team"), missing="include", view="rank", limit=10),
    )
    spec_1d = MeasurementSpec(
        table="Ops", method="sum", column="total",
        grouping=Grouping(columns=("workload",), missing="include", view="rank", limit=5),
    )
    claim_2d = ScalarClaim(spec=spec_2d, result=calculate(spec_2d, frame), evidence_id="ev1")
    claim_1d = ScalarClaim(spec=spec_1d, result=calculate(spec_1d, frame), evidence_id="ev2")
    report = AnalystOutput(
        claims=[claim_2d, claim_1d], obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Ok."], hypothesis_validation="Checked [[1]].",
        final_report_markdown="Checked [[1]] and [[2]].",
    )

    tbl_2d = build_table_spec([1], report, strict=True)
    assert tbl_2d is not None
    row_names = [row[0] for row in tbl_2d.rows]
    assert "(missing key)" in row_names and "missing" in row_names and len(row_names) == 3
    by_name = {row[0]: row for row in tbl_2d.rows}
    assert "10% (1 / 10)" in by_name["(missing key)"][1] and "90% (9 / 10)" in by_name["missing"][1]

    tbl_1d = build_table_spec([2], report, strict=True)
    assert tbl_1d is not None
    assert {"(missing key)", "missing", "Standard"} == {row[0] for row in tbl_1d.rows}

    pub_chart = publication_chart(ChartSpec(chart_type="bar", title="", claim_refs=[2]), report.claims)
    assert {"(missing key)", "missing", "Standard"} == {dp.label for dp in pub_chart.data_points}


def test_typed_key_collisions_are_explicitly_disambiguated():
    from lib.evidence_charts import disambiguate_key_labels

    labels = disambiguate_key_labels([("integer", "1"), ("text", "1"), None, ("text", "(missing key)")])
    assert len(set(labels.values())) == 4
    assert labels[("integer", "1")] == "1 (integer)"
    assert labels[("text", "1")] == "1 (text)"
    assert labels[None] == "(missing key)"


def test_omitted_groups_distinguished_from_genuinely_absent_and_no_silent_truncation():
    from lib.presentation import build_table_spec

    # 1. Genuinely absent combination (omitted_groups == 0) -> "No rows", no omission footnote.
    frame_absent = pd.DataFrame({
        "workload": ["Standard", "Standard", "Complex"],
        "team": ["A", "B", "A"],
        "cases": [10, 20, 30],
    })
    spec_absent = MeasurementSpec(
        table="Ops", method="sum", column="cases",
        grouping=Grouping(columns=("workload", "team"), missing="exclude", view="rank", limit=10),
    )
    c_absent = ScalarClaim(spec=spec_absent, result=calculate(spec_absent, frame_absent), evidence_id="ev1")
    rep_absent = AnalystOutput(
        claims=[c_absent], obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Ok."], hypothesis_validation="Checked [[1]].", final_report_markdown="Checked [[1]].",
    )
    t_absent = build_table_spec([1], rep_absent, strict=True)
    assert t_absent is not None
    complex_row = next(r for r in t_absent.rows if r[0] == "Complex")
    assert "No rows" in complex_row and complex_row[-1] == "N/A" and t_absent.footnote == ""

    # 2. Top-K truncation (omitted_groups > 0) -> "Omitted" cell + explicit footnote + "N/A" comparison.
    frame_omit = pd.DataFrame({
        "workload": ["Standard", "Standard", "Complex", "Complex"],
        "team": ["A", "B", "A", "B"],
        "cases": [100, 90, 80, 1],
    })
    spec_omit = MeasurementSpec(
        table="Ops", method="sum", column="cases",
        grouping=Grouping(columns=("workload", "team"), missing="exclude", view="rank", limit=3),
    )
    c_omit = ScalarClaim(spec=spec_omit, result=calculate(spec_omit, frame_omit), evidence_id="ev1")
    assert c_omit.result.omitted_groups == 1
    rep_omit = AnalystOutput(
        claims=[c_omit], obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Ok."], hypothesis_validation="Checked [[1]].", final_report_markdown="Checked [[1]].",
    )
    t_omit = build_table_spec([1], rep_omit, strict=True)
    assert t_omit is not None
    complex_row_o = next(r for r in t_omit.rows if r[0] == "Complex")
    assert "Omitted" in complex_row_o and "No rows" not in complex_row_o and complex_row_o[-1] == "N/A"
    assert "1 additional group(s) omitted" in t_omit.footnote

    # 3. Never silently truncate tables exceeding compact display capacity (> 12 groups).
    frame_many = pd.DataFrame({"cat": [f"G{i}" for i in range(15)], "val": list(range(1, 16))})
    spec_many = MeasurementSpec(
        table="Ops", method="sum", column="val",
        grouping=Grouping(columns=("cat",), missing="exclude", view="rank", limit=15),
    )
    c_many = ScalarClaim(spec=spec_many, result=calculate(spec_many, frame_many), evidence_id="ev1")
    rep_many = AnalystOutput(
        claims=[c_many], obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Ok."], hypothesis_validation="Checked [[1]].", final_report_markdown="Checked [[1]].",
    )
    assert build_table_spec([1], rep_many, strict=False) is None
    with pytest.raises(ValueError, match="without truncation"):
        build_table_spec([1], rep_many, strict=True)


def test_zero_and_tiny_positive_remain_numerically_distinguishable():
    from lib.evidence_charts import chart_number_format

    vals = [Decimal("0"), Decimal("0.00001")]
    formatted = format_decimal_set(vals)
    assert Decimal(formatted[Decimal("0")]) != Decimal(formatted[Decimal("0.00001")])
    assert formatted[Decimal("0")] == "0"
    assert formatted[Decimal("0.00001")] == "0.00001"

    num_fmt = chart_number_format(vals, is_percent=True)
    assert num_fmt == '0.00000"%"'


def test_modified_table_spec_fails_coverage_and_tampered_chart_format_fails_readback(tmp_path):
    from lib.presentation import build_table_spec

    frame = pd.DataFrame({"team": ["A", "B"], "on_time": [9, 7], "total": [10, 10]})
    spec_m = MeasurementSpec(
        table="Ops", method="ratio_of_sums",
        numerator_column="on_time", denominator_column="total",
        missing_policy="complete_pairs", ratio_scale="percent",
        grouping=Grouping(columns=("team",), missing="exclude", view="rank", limit=5),
    )
    claim = ScalarClaim(spec=spec_m, result=calculate(spec_m, frame), evidence_id="ev1")
    report = AnalystOutput(
        claims=[claim], obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Ok."], hypothesis_validation="Team A leads Team B [[1]].",
        final_report_markdown="Verified comparison [[1]].",
        charts=[{"chart_type": "bar", "title": "", "claim_refs": [1], "group_series": "measure"}],
    )
    critic = CriticReport(approved=True, score=0.9, findings=[])

    # 1. Modified TableSpec cell fails verify_presentation_coverage BEFORE rendering.
    sections = reviewed_sections(report, critic)
    valid_tbl = build_table_spec([1], report, strict=True)
    assert valid_tbl is not None
    forged_tbl = valid_tbl.model_copy(update={"rows": [["A", "9 / 10", "99%"], ["B", "7 / 10", "70%"]]})
    sections["opening"][0].table = forged_tbl
    pspec = PresentationSpec(
        deck_title="Verify Table", subtitle="Sub", critic_score=0.9, analysis_mode="separate",
        slides=resolve_layout(default_layout(sections), sections),
    )
    with pytest.raises(ValueError, match="Rendered table differs from the verified source measurements"):
        verify_presentation_coverage(pspec, report, critic)

    # 2. Tampered chart display number_format fails validate_rendered_pptx read-back.
    clean_sections = reviewed_sections(report, critic)
    clean_spec = PresentationSpec(
        deck_title="Verify Chart Format", subtitle="Sub", critic_score=0.9, analysis_mode="separate",
        slides=resolve_layout(default_layout(clean_sections), clean_sections),
    )
    verify_presentation_coverage(clean_spec, report, critic)
    out = tmp_path / "fmt_tamper.pptx"
    pptx_renderer.render_pptx(clean_spec, str(out))
    deck = Presentation(str(out))
    ch, = [s.chart for s in deck.slides[0].shapes if s.has_chart]
    ch.plots[0].data_labels.number_format = "$#,##0"
    deck.save(str(out))
    with pytest.raises(ValueError, match="Rendered chart differs"):
        pptx_renderer.validate_rendered_pptx(out, clean_spec)
