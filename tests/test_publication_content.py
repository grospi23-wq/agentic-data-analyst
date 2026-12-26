"""Offline checks against the candidate and published executive PowerPoint files."""

from io import BytesIO
from types import SimpleNamespace

import pandas as pd
import pytest
from openpyxl import load_workbook
from pptx import Presentation
from pptx.util import Inches

import missions
import pptx_renderer
from lib.report_compiler import evidence_ref
from lib.validation import VALIDATION_SCOPE
from test_mission_reliability import corrupt_compiled, draft_for, runtime
from test_validation_integrity import warning


CONCLUSION = "Retain the current policy until outcomes are recorded."
WORDS = "Nearly half of all orders failed."
LIMITATION = "Missing cost does not establish order failure."
HYPOTHESIS = "The failure hypothesis is inconclusive."
MISLEADING_TITLE = "Order failures surged"


@pytest.fixture
def reviewed_csv(tmp_path, runtime, request, monkeypatch):
    path = tmp_path / "Sales.csv"
    pd.DataFrame({"amount": [1, 2, 3], "cost": [None, 3, 4]}).to_csv(path, index=False)

    def analyst(prompt, *, deps):
        key = next(k for k, item in deps.evidence.records.items()
                   if item.source == "profiler" and item.spec
                   and item.spec.method == "missing_percent" and item.spec.column == "cost")
        draft = draft_for(evidence_ref(key), "Missing cost:", chart=getattr(request, "param", "bar"))
        draft.final_report_markdown += f". {WORDS}\n{CONCLUSION}"
        draft.hypothesis_validation = HYPOTHESIS
        draft.material_limitations = [LIMITATION]
        return SimpleNamespace(output=draft)

    def misleading_labels(report):
        chart = report.charts[0]
        chart.title, chart.x_label, chart.y_label = MISLEADING_TITLE, "Order failures", "Revenue loss"

    corrupt_compiled(monkeypatch, misleading_labels)
    runtime.analyst.side_effect = analyst
    runtime.critic.return_value.output.findings = [warning()]
    return path


@pytest.mark.parametrize("change", ["omit_limit", "unknown", "duplicate"])
async def test_incomplete_layout_cannot_drop_reviewed_content(change, reviewed_csv, runtime, monkeypatch):
    original = missions.default_layout

    def faulty(sections):
        layout = original(sections)
        order = layout.section_order
        if change == "omit_limit":
            order.remove("scope")
        elif change == "unknown":
            order[1] = "fabricated"
        else:
            order[1] = order[-1]
        return layout

    monkeypatch.setattr(missions, "default_layout", faulty)
    result = await missions.execute_analysis_mission(str(reviewed_csv))
    assert result["critic_decision"] == "approved" and result["validation_status"] == "scoped_checks_passed"
    assert result["presentation_status"] == "failed" and result["pptx_path"] is None
    assert not list(missions.OUTPUT_DIR.glob("*.pptx"))


def slide_text(slide):
    return "\n".join(shape.text for shape in slide.shapes if shape.has_text_frame)


def deck_notes(deck):
    return "\n".join(slide.notes_slide.notes_text_frame.text for slide in deck.slides if slide.has_notes_slide)


@pytest.mark.parametrize("reviewed_csv", ["bar", "line", "pie"], indirect=True)
async def test_publication_preserves_reviewed_prose_and_labels_only_checked_aggregates(reviewed_csv, runtime):
    result = await missions.execute_analysis_mission(str(reviewed_csv))
    assert result["presentation_status"] == "generated"
    deck = Presentation(result["pptx_path"])
    sections = [slide_text(s) for s in deck.slides]
    notes = deck_notes(deck)
    joined_visible = "\n".join(sections)

    assert 2 <= len(sections) <= 4
    assert HYPOTHESIS in sections[0]
    assert "STRATEGIC ANALYSIS | CONFIDENTIAL" not in joined_visible
    # Approved chart appears early (on opening slide) with verified labels and values.
    chart, = [s.chart for slide in deck.slides for s in slide.shapes if s.has_chart]
    assert any(s.has_chart for s in deck.slides[0].shapes)
    assert chart.series[0].name == "Verified scalar measurements"
    assert [p.label for p in chart.plots[0].categories] == ["Sales: Missing % of cost"]
    assert list(chart.series[0].values) == [33.3333333333333]
    # Limitations and Critic warnings remain visible; internal validation boilerplate lives in speaker notes.
    assert all(text in joined_visible for text in (LIMITATION, warning().reason))
    assert VALIDATION_SCOPE not in joined_visible
    # Full reviewed narrative and canonical provenance (once) are preserved in validated speaker notes.
    assert all(text in notes for text in (HYPOTHESIS, WORDS, CONCLUSION, LIMITATION, VALIDATION_SCOPE, warning().reason))
    assert "33.33%" in notes and "1/3" in notes
    assert notes.count("[C1] Sales [analytical rows]: missing percent(cost):") == 1
    assert all(label not in joined_visible and label not in notes for label in (MISLEADING_TITLE, "Revenue loss"))
    assert result["narrative"].startswith("Critic-reviewed interpretation")
    runtime.critic.assert_awaited_once()
    runtime.presentation.assert_awaited_once()


@pytest.mark.parametrize("change", ["percentage", "extra_claim", "conclusion", "limitation", "chart_title", "workbook", "notes", "table"])
async def test_staged_file_tampering_prevents_atomic_publication(change, reviewed_csv, runtime, monkeypatch):
    render = pptx_renderer.render_pptx
    altered = []

    def corrupt(spec, path):
        candidate = render(spec, path)
        deck = Presentation(candidate)
        if change == "extra_claim":
            deck.slides[0].shapes.add_textbox(0, 0, Inches(4), Inches(1)).text = "Demand doubled."
        elif change == "notes":
            deck.slides[0].notes_slide.notes_text_frame.text = "Raise prices immediately."
        elif change == "workbook":
            chart, = [s.chart for slide in deck.slides for s in slide.shapes if s.has_chart]
            workbook = chart.part.chart_workbook
            book = load_workbook(BytesIO(workbook.xlsx_part.blob))
            book.active["B2"] = 80
            content = BytesIO()
            book.save(content)
            book.close()
            workbook.update_from_xlsx_blob(content.getvalue())
        elif change == "chart_title":
            chart, = [s.chart for slide in deck.slides for s in slide.shapes if s.has_chart]
            chart.chart_title.text_frame.text = MISLEADING_TITLE
        elif change == "table":
            deck.slides[0].shapes.add_table(1, 1, 0, 0, Inches(3), Inches(1)).table.cell(0, 0).text = "Sales doubled."
        elif change in {"percentage", "conclusion"}:
            original, substitute = {
                "percentage": ("33.33%", "90%"),
                "conclusion": (CONCLUSION, "Replace the policy immediately."),
            }[change]
            target_slide = next(s for s in deck.slides if s.has_notes_slide and original in s.notes_slide.notes_text_frame.text)
            target_slide.notes_slide.notes_text_frame.text = target_slide.notes_slide.notes_text_frame.text.replace(
                original, substitute
            )
        else:
            target = next(s for slide in deck.slides for s in slide.shapes if s.has_text_frame and LIMITATION in s.text)
            target.text = target.text.replace(LIMITATION, "")
        deck.save(candidate)
        altered.append(candidate)
        return candidate

    monkeypatch.setattr(pptx_renderer, "render_pptx", corrupt)
    result = await missions.execute_analysis_mission(str(reviewed_csv))
    assert len(altered) == 1 and not altered[0].exists()
    assert result["presentation_status"] == "failed" and result["pptx_path"] is None
    assert list(missions.OUTPUT_DIR.iterdir()) == []
