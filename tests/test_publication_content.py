"""Offline checks against the candidate and published PowerPoint files."""

from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from openpyxl import load_workbook
from pptx import Presentation
from pptx.util import Inches

import missions
import pptx_renderer
from lib.validation import VALIDATION_SCOPE
from schema import AggregateClaim, AnalystOutput, ChartSpec, FormatterLayout
from test_mission_reliability import runtime
from test_validation_integrity import warning


CONCLUSION = "Retain the current policy until outcomes are recorded."
WORDS = "Nearly half of all orders failed."
LIMITATION = "Missing cost does not establish order failure."
HYPOTHESIS = "The failure hypothesis is inconclusive."
MISLEADING_TITLE = "Order failures surged"


@pytest.fixture
def reviewed_csv(tmp_path, runtime, request):
    path = tmp_path / "Sales.csv"
    pd.DataFrame({"amount": [1, 2, 3], "cost": [None, 3, 4]}).to_csv(path, index=False)

    def analyst(prompt, *, deps):
        key = next(k for k, item in deps.evidence.records.items() if item.missing_column == "cost")
        claim = AggregateClaim(table="Sales", missing_column="cost", unit="percent", numerator=1,
                               denominator=3, value=33.33, evidence_id=key)
        chart = ChartSpec(chart_type=getattr(request, "param", "bar"), title=MISLEADING_TITLE, x_label="Order failures",
                          y_label="Revenue loss", data_points=[{"label": claim.label, "value": claim.value}])
        return SimpleNamespace(output=AnalystOutput(
            final_report_markdown=f"Missing cost: [[1]]. {WORDS}\n{CONCLUSION}",
            hypothesis_validation=HYPOTHESIS, claims=[claim], validation_notes=[],
            material_limitations=[LIMITATION], charts=[chart]))

    runtime.analyst.side_effect = analyst
    runtime.critic.return_value.output.findings = [warning()]
    return path


def approved_order(prompt):
    sections = json.loads(prompt)["sections"]
    return [sections[0], *reversed(sections[1:])]


@pytest.mark.parametrize("change", ["percentage", "new_fact", "conclusion", "omit_limit", "unknown", "duplicate"])
async def test_formatter_cannot_edit_or_drop_reviewed_content(change, reviewed_csv, runtime):
    def formatter(prompt):
        order = approved_order(prompt)
        fields = {"section_order": order}
        if change == "omit_limit":
            order.remove("limitations")
        elif change == "unknown":
            order[1] = "fabricated"
        elif change == "duplicate":
            order[1] = order[-1]
        else:
            fields["body_bullets"] = [{"percentage": "Missing cost: 80%.", "new_fact": "Orders doubled.",
                                      "conclusion": "Replace the policy immediately."}[change]]
        return SimpleNamespace(output=Mock(model_dump=lambda: fields))

    runtime.formatter.side_effect = formatter
    result = await missions.execute_analysis_mission(str(reviewed_csv))
    assert result["critic_decision"] == "approved" and result["validation_status"] == "scoped_checks_passed"
    assert result["presentation_status"] == "failed" and result["pptx_path"] is None
    assert not list(missions.OUTPUT_DIR.glob("*.pptx"))


def slide_text(slide):
    return "\n".join(shape.text for shape in slide.shapes if shape.has_text_frame)


@pytest.mark.parametrize("reviewed_csv", ["bar", "line", "pie"], indirect=True)
async def test_publication_preserves_reviewed_prose_and_labels_only_checked_aggregates(reviewed_csv, runtime):
    runtime.formatter.side_effect = lambda prompt: SimpleNamespace(output=FormatterLayout(section_order=approved_order(prompt)))
    result = await missions.execute_analysis_mission(str(reviewed_csv))
    assert result["presentation_status"] == "generated"
    deck = Presentation(result["pptx_path"])
    sections = [slide_text(s) for s in deck.slides]
    assert len(sections) == 6
    assert "Limitations and validation scope" in sections[1]
    assert all(text in sections[1] for text in (LIMITATION, VALIDATION_SCOPE, warning().reason))
    assert "Whole-frame aggregate measurements" in sections[2]
    chart, = [s.chart for s in deck.slides[2].shapes if s.has_chart]
    assert chart.series[0].name == "Whole-frame aggregate measurements"
    assert [p.label for p in chart.plots[0].categories] == ["Sales: missing cost (percent)"]
    assert list(chart.series[0].values) == [33.33]
    assert "Deterministically verified aggregates" in sections[3] and "33.33% (1/3)" in sections[3]
    assert WORDS not in sections[3] and CONCLUSION not in sections[3]
    assert all(text in sections[4] for text in ("Critic-reviewed interpretation", WORDS, CONCLUSION))
    assert HYPOTHESIS in sections[5] and "Critic-reviewed hypothesis assessment" in sections[5]
    assert all(label not in "\n".join(sections) for label in (MISLEADING_TITLE, "Revenue loss"))
    assert result["narrative"].startswith("Critic-reviewed interpretation")
    runtime.critic.assert_awaited_once()
    runtime.formatter.assert_awaited_once()


@pytest.mark.parametrize("change", ["percentage", "extra_claim", "conclusion", "limitation", "chart_title", "workbook", "notes", "table"])
async def test_staged_file_tampering_prevents_atomic_publication(change, reviewed_csv, runtime, monkeypatch):
    runtime.formatter.side_effect = lambda prompt: SimpleNamespace(output=FormatterLayout(section_order=approved_order(prompt)))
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
        else:
            original, substitute = {"percentage": ("33.33%", "90%"), "limitation": (LIMITATION, ""),
                                    "conclusion": (CONCLUSION, "Replace the policy immediately.")}[change]
            target = next(s for slide in deck.slides for s in slide.shapes if s.has_text_frame and original in s.text)
            target.text = target.text.replace(original, substitute)
        deck.save(candidate)
        altered.append(candidate)
        return candidate

    monkeypatch.setattr(pptx_renderer, "render_pptx", corrupt)
    result = await missions.execute_analysis_mission(str(reviewed_csv))
    assert len(altered) == 1 and not altered[0].exists()
    assert result["presentation_status"] == "failed" and result["pptx_path"] is None
    assert list(missions.OUTPUT_DIR.iterdir()) == []
