"""WP05C regression tests: chart axis spacing (canonical float display & calendar month-ends),
multiline PPTX rendering/read-back fidelity, literal embedded chart workbooks, and transparent
rejection of unsupported content."""

from datetime import date
from io import BytesIO
from types import SimpleNamespace

import pandas as pd
import pytest
from openpyxl import load_workbook
from pptx import Presentation

import missions
from lib.evidence_charts import _uniform_axis, publication_chart
from lib.measurements import CalendarKey, Grouping, MeasurementSpec, ScalarClaim, calculate
from lib.presentation import default_layout, resolve_layout, reviewed_sections
from pptx_renderer import render_pptx, validate_rendered_pptx
from schema import AnalystOutput, ChartDataPoint, ChartSpec, CriticReport, PresentationSpec, SlideContent
from test_mission_reliability import draft_for, runtime  # noqa: F401
from test_scalar_measurements import measure


# ---------------------------------------------------------------------------
# 1. Chart axis spacing: canonical float display & consistent calendar month-ends
# ---------------------------------------------------------------------------

def _grouped_line_chart(values):
    frame = pd.DataFrame({"x": values, "y": list(range(1, len(values) + 1))})
    spec = MeasurementSpec(
        table="Series", method="sum", column="y",
        grouping=Grouping(columns=("x",), missing="exclude"),
    )
    claim = ScalarClaim(spec=spec, result=calculate(spec, frame), evidence_id="ev1")
    return publication_chart(ChartSpec(chart_type="line", title="", claim_refs=[1]), [claim])


@pytest.mark.parametrize("values", [
    [0.1, 0.2, 0.3],
    [0.05, 0.10, 0.15, 0.20],
    [1e-5, 2e-5, 3e-5],
    [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31), date(2024, 4, 30)],  # leap month-ends
    [date(2023, 1, 31), date(2023, 2, 28), date(2023, 3, 31), date(2023, 4, 30)],  # non-leap month-ends
    [date(2023, 11, 30), date(2023, 12, 31), date(2024, 1, 31), date(2024, 2, 29)],  # cross-year month-ends
    [date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30), date(2024, 12, 31)],  # quarter-ends
    [date(2022, 6, 30), date(2022, 12, 31), date(2023, 6, 30), date(2023, 12, 31)],  # semi-annual month-ends
    [date(2024, 2, 29), date(2024, 4, 30), date(2024, 6, 30), date(2024, 8, 31)],  # bi-monthly month-ends
    [date(2020, 2, 29), date(2021, 2, 28), date(2022, 2, 28), date(2023, 2, 28), date(2024, 2, 29)],  # annual Feb ends
    pd.to_datetime(["2024-01-31T23:59:59", "2024-02-29T23:59:59", "2024-03-31T23:59:59"]),
    pd.to_datetime(["2024-01-31T00:00:00Z", "2024-02-29T00:00:00Z", "2024-03-31T00:00:00Z"]),
])
def test_uniform_float_and_calendar_month_end_line_charts_publish(values):
    chart = _grouped_line_chart(values)
    assert chart.chart_type == "line" and len(chart.data_points) == len(values)


@pytest.mark.parametrize("values", [
    [0.1, 0.2, 0.4],
    [0.1, 0.2, 0.300001],
    [2021, 2022, 2024],
    [date(2024, 1, 31), date(2024, 2, 29), date(2024, 4, 30)],  # skipped March
    [date(2024, 1, 31), date(2024, 2, 28), date(2024, 3, 31)],  # Feb 28 is NOT month-end in leap year 2024
    [date(2024, 1, 30), date(2024, 2, 29), date(2024, 3, 30), date(2024, 4, 30)],  # 30th clamped, not month-end
    [date(2024, 1, 1), date(2024, 1, 10), date(2024, 3, 1)],  # irregular dates
    [date(2024, 1, 4), date(2024, 1, 5), date(2024, 1, 8)],  # weekend-skipping business days
    pd.to_datetime(["2024-01-31T00:00:00", "2024-02-29T12:00:00", "2024-03-31T00:00:00"]),  # mismatched time of day
    pd.to_datetime(["2024-01-31T08:00:00", "2024-01-31T10:00:00", "2024-01-31T15:00:00"]),  # same month, uneven hours
])
def test_genuinely_irregular_axes_remain_rejected(values):
    with pytest.raises(ValueError, match="evenly spaced"):
        _grouped_line_chart(values)


def test_uniform_axis_direct_dst_shifted_utc_timestamps_remain_rejected():
    # Local midnight in America/New_York shifts UTC hour from 05:00Z to 04:00Z across DST.
    stamps = pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"]).tz_localize("America/New_York")
    keys = [CalendarKey(kind="datetime", value=t.isoformat()) for t in stamps]
    assert not _uniform_axis(keys)


# ---------------------------------------------------------------------------
# 2. Multiline PPTX rendering & read-back preservation
# ---------------------------------------------------------------------------

def test_multiline_text_round_trips_identically_across_all_slide_slots(tmp_path):
    chart = ChartSpec(
        chart_type="bar",
        title="Series\nHeader",
        data_points=[
            ChartDataPoint(label="Cat\nOne", value=12.5),
            ChartDataPoint(label="Cat\nTwo", value=25.0),
        ],
    )
    spec = PresentationSpec(
        deck_title="Executive\nDeck",
        subtitle="Line A\nLine B",
        critic_score=0.95,
        analysis_mode="separate",
        slides=[
            SlideContent(slide_type="title", title="Ignored", speaker_notes="Notes line 1\nNotes line 2"),
            SlideContent(
                slide_type="finding",
                title="Slide\nTitle",
                metric_callout="Key\nCallout",
                body_bullets=["Bullet line 1\nBullet line 2", "Second bullet\twith tab"],
                chart=chart,
                speaker_notes="Finding notes\nLine two",
            ),
        ],
    )
    out = tmp_path / "multiline.pptx"
    render_pptx(spec, str(out))
    validate_rendered_pptx(out, spec)


async def test_multiline_excel_column_header_publishes_end_to_end_with_chart(tmp_path, runtime):
    wb = tmp_path / "headers.xlsx"
    pd.DataFrame({
        "Region": ["North", "South"],
        "Unit\nPrice": [15, 35],
    }).to_excel(wb, sheet_name="Sales", index=False)

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        res = await measure(ctx, "sum", table="Sales", column="Unit\nPrice",
                            grouping={"columns": ["Region"], "missing": "exclude"})
        assert res["status"] == "computed"
        return SimpleNamespace(output=draft_for(res["report_refs"][0], "Totals by region", chart="bar"))

    runtime.analyst.side_effect = analyst
    result = await missions.execute_analysis_mission(str(wb), target_sheet="Sales")
    assert result["validation_status"] == "scoped_checks_passed", result["reason"]
    assert result["presentation_status"] == "generated", result["reason"]
    deck = Presentation(result["pptx_path"])
    chart, = [s.chart for slide in deck.slides for s in slide.shapes if s.has_chart]
    assert "Unit\nPrice" in chart.series[0].name


# ---------------------------------------------------------------------------
# 3. Literal embedded chart workbook strings (formula-like, URL-like, scalar-like)
# ---------------------------------------------------------------------------

def test_embedded_workbook_preserves_formula_url_and_scalar_like_strings_literally(tmp_path):
    labels = [
        "=1+1",
        "{=SUM(A1)}",
        "mailto:ops@example.com",
        "internal:Sheet1!A1",
        "external:other.xlsx",
        "https://example.com/report",
        "TRUE",
    ]
    chart = ChartSpec(
        chart_type="bar",
        title="=SUM(B2:B8)",
        data_points=[ChartDataPoint(label=lbl, value=float(i + 1)) for i, lbl in enumerate(labels)],
    )
    spec = PresentationSpec(
        deck_title="Literal Workbook Check",
        subtitle="Sub",
        critic_score=1.0,
        analysis_mode="separate",
        slides=[SlideContent(slide_type="finding", title="Literal Chart", body_bullets=["Verified."], chart=chart)],
    )
    out = tmp_path / "literal_wb.pptx"
    render_pptx(spec, str(out))
    validate_rendered_pptx(out, spec)

    deck = Presentation(str(out))
    rendered_chart, = [s.chart for s in deck.slides[0].shapes if s.has_chart]
    book = load_workbook(BytesIO(rendered_chart.part.chart_workbook.xlsx_part.blob), read_only=False)
    try:
        ws = book.worksheets[0]
        assert not ws._hyperlinks
        rows = list(ws.rows)
        assert rows[0][1].data_type == "s" and rows[0][1].value == "=SUM(B2:B8)"
        assert [(r[0].value, r[0].data_type, r[1].value, r[1].data_type) for r in rows[1:]] == [
            (lbl, "s", i + 1, "n") for i, lbl in enumerate(labels)
        ]
    finally:
        book.close()


@pytest.mark.parametrize("table_name", ["=Summary", "mailto:ops", "internal:rev", "{=1+1}"])
def test_scalar_chart_with_formula_or_url_table_name_round_trips(tmp_path, table_name):
    frame = pd.DataFrame({"amount": [10, 20]})
    spec_m = MeasurementSpec(table=table_name, method="sum", column="amount")
    claim = ScalarClaim(spec=spec_m, result=calculate(spec_m, frame), evidence_id="ev1")
    report = AnalystOutput(
        claims=[claim], obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Ok."], hypothesis_validation="Confirmed [[1]].",
        final_report_markdown="Verified total [[1]].",
        charts=[ChartSpec(chart_type="bar", title="", claim_refs=[1])],
    )
    critic = CriticReport(approved=True, score=0.9, findings=[])
    sections = reviewed_sections(report, critic)
    pspec = PresentationSpec(
        deck_title=f"{table_name} Analysis", subtitle="Critic-reviewed report",
        slides=resolve_layout(default_layout(sections), sections),
        critic_score=0.9, analysis_mode="separate",
    )
    out = tmp_path / f"tbl_{abs(hash(table_name))}.pptx"
    render_pptx(pspec, str(out))
    validate_rendered_pptx(out, pspec)


def test_validate_rendered_pptx_rejects_injected_workbook_hyperlink_and_coerced_label(tmp_path):
    chart = ChartSpec(
        chart_type="bar", title="Checked",
        data_points=[ChartDataPoint(label="123", value=5.0)],
    )
    spec = PresentationSpec(
        deck_title="Deck", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
        slides=[SlideContent(slide_type="finding", title="Chart", body_bullets=["Note"], chart=chart)],
    )
    out = tmp_path / "tampered.pptx"
    render_pptx(spec, str(out))

    # 1. Inject hyperlink into workbook cell A2 -> must fail read-back.
    deck = Presentation(str(out))
    ch, = [s.chart for s in deck.slides[0].shapes if s.has_chart]
    book = load_workbook(BytesIO(ch.part.chart_workbook.xlsx_part.blob))
    book.active["A2"].hyperlink = "https://malicious.invalid"
    buf = BytesIO()
    book.save(buf)
    book.close()
    ch.part.chart_workbook.update_from_xlsx_blob(buf.getvalue())
    deck.save(str(out))
    with pytest.raises(ValueError, match="hyperlinks"):
        validate_rendered_pptx(out, spec)

    # 2. Coerce string label "123" to numeric int 123 in workbook -> must fail read-back.
    render_pptx(spec, str(out))
    deck = Presentation(str(out))
    ch, = [s.chart for s in deck.slides[0].shapes if s.has_chart]
    book = load_workbook(BytesIO(ch.part.chart_workbook.xlsx_part.blob))
    book.active["A2"] = 123
    buf = BytesIO()
    book.save(buf)
    book.close()
    ch.part.chart_workbook.update_from_xlsx_blob(buf.getvalue())
    deck.save(str(out))
    with pytest.raises(ValueError, match="Embedded chart data differs"):
        validate_rendered_pptx(out, spec)

    # 3. Replace literal string cell with an Excel formula -> must fail read-back.
    formula_chart = ChartSpec(
        chart_type="bar", title="Checked",
        data_points=[ChartDataPoint(label="=1+1", value=5.0)],
    )
    formula_spec = PresentationSpec(
        deck_title="Deck", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
        slides=[SlideContent(slide_type="finding", title="Chart", body_bullets=["Note"], chart=formula_chart)],
    )
    render_pptx(formula_spec, str(out))
    deck = Presentation(str(out))
    ch, = [s.chart for s in deck.slides[0].shapes if s.has_chart]
    book = load_workbook(BytesIO(ch.part.chart_workbook.xlsx_part.blob))
    book.active["A2"] = "=1+1"  # openpyxl sets data_type == "f"
    buf = BytesIO()
    book.save(buf)
    book.close()
    ch.part.chart_workbook.update_from_xlsx_blob(buf.getvalue())
    deck.save(str(out))
    with pytest.raises(ValueError, match="Embedded chart data differs"):
        validate_rendered_pptx(out, formula_spec)


def test_render_pptx_rejects_over_limit_chart_without_silent_truncation(tmp_path):
    eight_points = ChartSpec.model_construct(
        chart_type="bar",
        title="Series",
        data_points=[ChartDataPoint(label=f"P{i}", value=float(i + 1)) for i in range(8)],
        claim_refs=[],
    )
    spec = PresentationSpec(
        deck_title="Deck", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
        slides=[SlideContent(slide_type="finding", title="Chart", body_bullets=["Note"], chart=eight_points)],
    )
    with pytest.raises(ValueError, match="between one and seven data points"):
        render_pptx(spec, str(tmp_path / "over_limit.pptx"))


# ---------------------------------------------------------------------------
# 5. Value-free publication failure diagnostics (no exception message leakage)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("failing_stage,exc_cls", [
    ("layout", ValueError),
    ("render", ValueError),
    ("validate", RuntimeError),
    ("publish", OSError),
])
async def test_phase6_formatting_logs_value_free_stage_and_error_type_without_sentinel(
    tmp_path, monkeypatch, failing_stage, exc_cls,
):
    import pptx_renderer

    sentinel = "SENSITIVE_PAYROLL_SENTINEL_987654"
    private_path = "/private/client/confidential_hr_2026.xlsx"
    exc = exc_cls(f"Failure near {sentinel} in {private_path}")

    frame = pd.DataFrame({"amount": [10, 20]})
    spec_m = MeasurementSpec(table="Sales", method="sum", column="amount")
    claim = ScalarClaim(spec=spec_m, result=calculate(spec_m, frame), evidence_id="ev1")
    report = AnalystOutput(
        claims=[claim], obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Ok."], hypothesis_validation="Confirmed [[1]].",
        final_report_markdown="Verified total [[1]].",
        charts=[],
    )
    critic = CriticReport(approved=True, score=0.9, findings=[])
    from lib.presentation import build_presentation_preview
    critic.presentation_approved = True
    attempt = SimpleNamespace(
        presentation_preview=lambda: build_presentation_preview(report),
        review="rev-1",
        report=report,
        paired_decision=lambda: critic,
        publication_blocker=lambda: None,
    )
    strategy = SimpleNamespace(analysis_mode="separate")

    monkeypatch.setattr(missions, "OUTPUT_DIR", tmp_path)
    if failing_stage == "layout":
        monkeypatch.setattr(missions, "reviewed_sections", lambda *a, **k: (_ for _ in ()).throw(exc))
    elif failing_stage == "render":
        monkeypatch.setattr(pptx_renderer, "render_pptx", lambda *a, **k: (_ for _ in ()).throw(exc))
    elif failing_stage == "validate":
        monkeypatch.setattr(pptx_renderer, "validate_rendered_pptx", lambda *a, **k: (_ for _ in ()).throw(exc))
    elif failing_stage == "publish":
        orig_replace = missions.Path.replace
        def fail_replace(self, target):
            if self.name == "presentation.pptx":
                raise exc
            return orig_replace(self, target)
        monkeypatch.setattr(missions.Path, "replace", fail_replace)

    logged = []
    monkeypatch.setattr(missions.logfire, "error", lambda msg, **kwargs: logged.append((msg, kwargs)))

    out = await missions._shared_phase6_formatting("Deck Title", "deck.pptx", strategy, attempt)
    assert out is None
    assert logged == [(
        "Presentation generation failed",
        {"stage": failing_stage, "error_type": exc_cls.__name__},
    )]
    serialized = repr(logged)
    assert sentinel not in serialized
    assert private_path not in serialized


# ---------------------------------------------------------------------------
# 4. Transparent rejection of unsupported content (no silent alteration)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_spec,match", [
    (
        PresentationSpec(deck_title="", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
                         slides=[SlideContent(slide_type="title", title="T")]),
        "presentation title cannot be empty",
    ),
    (
        PresentationSpec(deck_title="Deck", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
                         slides=[SlideContent(slide_type="finding", title="", body_bullets=["Ok"])]),
        "slide title cannot be empty",
    ),
    (
        PresentationSpec(deck_title="Deck\r\nTwo", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
                         slides=[SlideContent(slide_type="title", title="T")]),
        "Unsupported control character",
    ),
    (
        PresentationSpec(deck_title="Deck", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
                         slides=[SlideContent(slide_type="finding", title="T", body_bullets=["Bad\x0cchar"])]),
        "Unsupported control character",
    ),
    (
        PresentationSpec(deck_title="Deck", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
                         slides=[SlideContent(slide_type="finding", title="T", body_bullets=["Bad\x0bchar"])]),
        "Unsupported control character",
    ),
    (
        PresentationSpec(deck_title="Deck", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
                         slides=[SlideContent(slide_type="finding", title="T", body_bullets=["Bad\x00char"])]),
        "Unsupported control character",
    ),
    (
        PresentationSpec(deck_title="Deck", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
                         slides=[SlideContent(slide_type="finding", title="T", body_bullets=["Ok"],
                                              chart=ChartSpec(chart_type="bar", title="",
                                                              data_points=[ChartDataPoint(label="A", value=1.0)]))]),
        "chart title cannot be empty",
    ),
    (
        PresentationSpec(deck_title="Deck", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
                         slides=[SlideContent(slide_type="finding", title="T", body_bullets=["Ok"],
                                              chart=ChartSpec(chart_type="bar", title="S",
                                                              data_points=[ChartDataPoint(label="", value=1.0)]))]),
        "chart label cannot be empty",
    ),
    (
        PresentationSpec(deck_title="Deck", subtitle="Sub", critic_score=1.0, analysis_mode="separate",
                         slides=[SlideContent(slide_type="finding", title="T", body_bullets=["Ok"],
                                              chart=ChartSpec(chart_type="bar", title="S",
                                                              data_points=[ChartDataPoint(label="A\x0bB", value=1.0)]))]),
        "Unsupported control character",
    ),
])
def test_render_pptx_rejects_unsupported_content_transparently(tmp_path, bad_spec, match):
    with pytest.raises(ValueError, match=match):
        render_pptx(bad_spec, str(tmp_path / "bad.pptx"))
