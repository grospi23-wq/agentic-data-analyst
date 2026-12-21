"""
pptx_renderer.py
----------------
Bulletproof Executive PPTX Renderer for Agentic Data Analyst.
Final Version: Integrated Auto-Scaling and Overflow Protection.
"""

from contextlib import contextmanager
from io import BytesIO
import re

from openpyxl import load_workbook
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.chart.xlsx import CategoryWorkbookWriter
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pathlib import Path
from typing import Optional
from xlsxwriter import Workbook

from schema import PresentationSpec, SlideContent

_UNSUPPORTED_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\r]")


def _validate_text(value: str, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string.")
    if not allow_empty and not value:
        raise ValueError(f"{label} cannot be empty.")
    if _UNSUPPORTED_TEXT.search(value) is not None:
        raise ValueError(f"Unsupported control character in {label}.")
    return value


def _set_single_paragraph_text(tf, text: str) -> None:
    """Write text into one paragraph so embedded newlines become soft line breaks matching read-back."""
    tf.paragraphs[0].text = text


class _LiteralWorkbookWriter(CategoryWorkbookWriter):
    """Write chart labels and series titles as literal strings without formula or URL coercion."""

    @contextmanager
    def _open_worksheet(self, xlsx_file):
        workbook = Workbook(xlsx_file, {
            "in_memory": True,
            "strings_to_formulas": False,
            "strings_to_urls": False,
            "strings_to_numbers": False,
        })
        worksheet = workbook.add_worksheet()
        yield workbook, worksheet
        workbook.close()

    def _write_cat_column(self, worksheet, col, level, num_format):
        worksheet.set_column(col, col, 10)
        for off, name in level:
            worksheet.write_string(off + 1, col, str(name), num_format)

    def _write_series(self, workbook, worksheet):
        col_offset = self._chart_data.categories.depth
        for idx, series in enumerate(self._chart_data):
            num_format = workbook.add_format({"num_format": series.number_format})
            series_col = idx + col_offset
            worksheet.write_string(0, series_col, str(series.name))
            worksheet.write_column(1, series_col, series.values, num_format)


class _LiteralCategoryChartData(CategoryChartData):
    @property
    def _workbook_writer(self):
        return _LiteralWorkbookWriter(self)

# --- High-End Executive Palette ---
COLORS = {
    "BG": RGBColor(0x0A, 0x19, 0x2F),         
    "ACCENT": RGBColor(0x64, 0xFF, 0xDA),     
    "TEXT_MAIN": RGBColor(0xCC, 0xD6, 0xF6),  
    "TEXT_BOLD": RGBColor(0xFF, 0xFF, 0xFF),  
    "BOX_BG": RGBColor(0x11, 0x22, 0x40),     
    "GREEN": RGBColor(0x10, 0xB9, 0x81),      
    "RED": RGBColor(0xF4, 0x3F, 0x5E),        
    "GRAY": RGBColor(0x4B, 0x55, 0x63)        
}

CHART_TYPES = {
    "bar": XL_CHART_TYPE.COLUMN_CLUSTERED,
    "line": XL_CHART_TYPE.LINE,
    "pie": XL_CHART_TYPE.PIE
}

W = Inches(13.33)
H = Inches(7.5)

def _set_dark_bg(slide):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = COLORS["BG"]

def _apply_text_style(tf, size: int, color: RGBColor, bold: bool = False, align=PP_ALIGN.LEFT, auto_size=False):
    """Systematic font application with overflow protection."""
    if auto_size:
        tf.word_wrap = True
    
    for paragraph in tf.paragraphs:
        paragraph.alignment = align
        for run in paragraph.runs:
            run.font.name = "Segoe UI"
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color

def _add_executive_footer(slide, page_num: int):
    tag_box = slide.shapes.add_textbox(Inches(0.5), H - Inches(0.5), Inches(4), Inches(0.3))
    tag_box.text_frame.text = "STRATEGIC ANALYSIS | CONFIDENTIAL"
    _apply_text_style(tag_box.text_frame, 10, COLORS["GRAY"])
    
    num_box = slide.shapes.add_textbox(W - Inches(1.5), H - Inches(0.5), Inches(1), Inches(0.3))
    num_box.text_frame.text = f"PAGE {page_num}"
    _apply_text_style(num_box.text_frame, 10, COLORS["GRAY"], align=PP_ALIGN.RIGHT)

def _add_accent_header(slide, title_text: str, color: Optional[RGBColor] = None):
    accent_color = color if color else COLORS["ACCENT"]
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent_color
    bar.line.fill.background()
    
    # Title Protection Logic: Dynamic font size based on length
    font_size = 34
    if len(title_text) > 40: font_size = 28
    if len(title_text) > 60: font_size = 24

    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.4), W - Inches(1.5), Inches(1))
    tf = title_box.text_frame
    tf.word_wrap = True
    _set_single_paragraph_text(tf, _validate_text(title_text, "slide title"))
    _apply_text_style(tf, font_size, COLORS["TEXT_BOLD"], bold=True)

def _add_native_chart(slide, chart_spec, x, y, cx, cy):
    """Injects a native, editable PowerPoint chart customized for the dark theme."""
    series_title = _validate_text(chart_spec.title, "chart title")
    if not chart_spec.data_points or len(chart_spec.data_points) > 7:
        raise ValueError("A chart requires between one and seven data points.")
    points = chart_spec.data_points
    if any(dp.value is None for dp in points):
        raise ValueError("A chart cannot contain missing numerical values.")
    categories = [_validate_text(dp.label, "chart label") for dp in points]
    chart_data = _LiteralCategoryChartData()
    chart_data.categories = categories
    chart_data.add_series(series_title, [dp.value for dp in points])

    graphic_frame = slide.shapes.add_chart(
        CHART_TYPES[chart_spec.chart_type], x, y, cx, cy, chart_data
    )
    chart = graphic_frame.chart

    # Dark theme styling for the chart text
    chart.font.color.rgb = COLORS["TEXT_MAIN"]
    if chart.has_legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.color.rgb = COLORS["TEXT_MAIN"]

    return chart

def _populate_title_slide(slide, spec: PresentationSpec):
    
    _set_dark_bg(slide)
    
    # Cinematic line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, W/2 - Inches(1), H/2 - Inches(1.5), Inches(2), Inches(0.04))
    line.fill.solid()
    line.fill.fore_color.rgb = COLORS["ACCENT"]
    line.line.fill.background()
    
    # Title Scaling for long titles
    main_title = _validate_text(spec.deck_title, "presentation title").upper()
    subtitle_text = _validate_text(spec.subtitle, "presentation subtitle", allow_empty=True)
    title_font_size = 52
    if len(main_title) > 30: title_font_size = 42
    if len(main_title) > 50: title_font_size = 32

    title_box = slide.shapes.add_textbox(Inches(0.5), H/2 - Inches(1), W - Inches(1), Inches(2))
    tf = title_box.text_frame
    _set_single_paragraph_text(tf, main_title)
    _apply_text_style(tf, title_font_size, COLORS["ACCENT"], bold=True, align=PP_ALIGN.CENTER, auto_size=True)
    
    sub_box = slide.shapes.add_textbox(Inches(1), H/2 + Inches(1.2), W - Inches(2), Inches(0.8))
    tf_sub = sub_box.text_frame
    _set_single_paragraph_text(tf_sub, f"{subtitle_text} | EXECUTIVE SUMMARY")
    _apply_text_style(tf_sub, 20, COLORS["TEXT_MAIN"], align=PP_ALIGN.CENTER, auto_size=True)

def _render_finding_slide(slide, slide_spec: SlideContent, page_num: int):

    _add_executive_footer(slide, page_num)
    
    # Check if a chart was generated
    has_chart = getattr(slide_spec, "chart", None) is not None
    
    if slide_spec.metric_callout:
        callout_text = _validate_text(slide_spec.metric_callout, "metric callout")
        # Dynamic placement: shorter and higher if a chart is sharing the right side
        box_y = Inches(1.2) if has_chart else Inches(1.5)
        box_h = Inches(1.5) if has_chart else Inches(2.2)
        
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, W - Inches(4.2), box_y, Inches(3.8), box_h)
        box.fill.solid()
        box.fill.fore_color.rgb = COLORS["BOX_BG"]
        box.line.color.rgb = COLORS["ACCENT"]
        box.line.width = Pt(1.5)
        
        tf = box.text_frame
        tf.word_wrap = True
        _set_single_paragraph_text(tf, callout_text)
        # Callout Font Scaling
        c_font_size = 32
        if len(callout_text) > 30: c_font_size = 24
        if len(callout_text) > 50: c_font_size = 18
        
        _apply_text_style(tf, c_font_size, COLORS["ACCENT"], bold=True, align=PP_ALIGN.CENTER)

    if has_chart:
        # Dynamic placement: below the callout, or taking the full right space
        chart_y = Inches(2.9) if slide_spec.metric_callout else Inches(1.5)
        chart_h = Inches(3.8) if slide_spec.metric_callout else Inches(5.0)
        _add_native_chart(
            slide, 
            slide_spec.chart, 
            x=W - Inches(4.5), 
            y=chart_y, 
            cx=Inches(4.2), 
            cy=chart_h
        )

    # Core Body with wrap protection (Left side)
    body_box = slide.shapes.add_textbox(Inches(0.6), Inches(1.6), Inches(8.0), Inches(5.2))
    tf = body_box.text_frame
    tf.word_wrap = True
    
    for i, bullet in enumerate(slide_spec.body_bullets):
        bullet_text = _validate_text(bullet, "slide body text", allow_empty=True)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {bullet_text}"
        p.space_before = Pt(14)
        _apply_text_style(tf, 18, COLORS["TEXT_MAIN"])

def _render_action_plan(slide, slide_spec: SlideContent, page_num: int):
    _set_dark_bg(slide)
    _add_accent_header(slide, "STRATEGIC EXECUTION ROADMAP")
    _add_executive_footer(slide, page_num)
    
    for i, action in enumerate(slide_spec.body_bullets[:4]):
        top_offset = Inches(1.6 + (i * 1.35))
        circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.6), top_offset + Inches(0.1), Inches(0.6), Inches(0.6))
        circle.fill.solid()
        circle.fill.fore_color.rgb = COLORS["ACCENT"]
        circle.line.fill.background()
        
        c_tf = circle.text_frame
        c_tf.text = str(i + 1)
        _apply_text_style(c_tf, 18, COLORS["BG"], bold=True, align=PP_ALIGN.CENTER)
        
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.4), top_offset, Inches(11.4), Inches(0.9))
        bar.fill.solid()
        bar.fill.fore_color.rgb = COLORS["BOX_BG"]
        bar.line.color.rgb = COLORS["GRAY"]
        
        b_tf = bar.text_frame
        b_tf.word_wrap = True
        b_tf.text = action
        # Scaling for long action items
        a_font_size = 18
        if len(action) > 100: a_font_size = 14
        _apply_text_style(b_tf, a_font_size, COLORS["TEXT_BOLD"], bold=True)

def render_pptx(spec: PresentationSpec, output_path: str) -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    for i, slide_spec in enumerate(spec.slides):
        page_idx = i + 1
        slide = prs.slides.add_slide(prs.slide_layouts[6])

        if slide_spec.slide_type == "title":
            _populate_title_slide(slide, spec)
        elif slide_spec.slide_type == "action_plan":
            _render_action_plan(slide, slide_spec, page_idx)
        else:
            # For Findings, Hypothesis, Limitations, etc.
            header_color = None
            if slide_spec.slide_type == "hypothesis" and spec.hypothesis_verdict:
                v = spec.hypothesis_verdict.upper()
                if "REJECTED" in v: header_color = COLORS["RED"]
                elif "CONFIRMED" in v: header_color = COLORS["GREEN"]

            _set_dark_bg(slide)
            _add_accent_header(slide, slide_spec.title, color=header_color)
            _render_finding_slide(slide, slide_spec, page_idx)

        if slide_spec.speaker_notes:
            slide.notes_slide.notes_text_frame.text = _validate_text(slide_spec.speaker_notes, "speaker notes")

    final_path = Path(output_path)
    prs.save(str(final_path))
    return final_path


def validate_rendered_pptx(path: Path, spec: PresentationSpec) -> None:
    """Read back the staged file and compare its publication layouts with the reviewed content."""
    deck = Presentation(str(path))
    if len(deck.slides) != len(spec.slides):
        raise ValueError("Rendered slide count differs from the approved layout.")
    allowed_shapes = {MSO_SHAPE_TYPE.AUTO_SHAPE, MSO_SHAPE_TYPE.TEXT_BOX, MSO_SHAPE_TYPE.CHART}
    for page, (slide, source) in enumerate(zip(deck.slides, spec.slides), 1):
        if source.slide_type == "title":
            expected = [
                _validate_text(spec.deck_title, "presentation title").upper(),
                f"{_validate_text(spec.subtitle, 'presentation subtitle', allow_empty=True)} | EXECUTIVE SUMMARY",
            ]
        elif source.slide_type in {"finding", "hypothesis", "conclusion", "limitation"}:
            expected = [_validate_text(source.title, "slide title"), "STRATEGIC ANALYSIS | CONFIDENTIAL", f"PAGE {page}"]
            if source.metric_callout:
                expected.append(_validate_text(source.metric_callout, "metric callout"))
            expected.extend(
                f"•  {_validate_text(line, 'slide body text', allow_empty=True)}"
                for line in source.body_bullets
            )
        else:
            raise ValueError("Unknown publication layout.")
        if any(shape.shape_type not in allowed_shapes for shape in slide.shapes):
            raise ValueError("Unexpected content in the rendered slide.")
        actual = [p.text for shape in slide.shapes if shape.has_text_frame
                  for p in shape.text_frame.paragraphs if p.text]
        # Embedded newlines in single-paragraph text frames are PowerPoint soft line breaks.
        if actual != [line.replace("\n", "\v") for line in expected]:
            raise ValueError("Rendered text differs from the reviewed content.")
        expected_notes = _validate_text(source.speaker_notes, "speaker notes", allow_empty=True)
        notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        if notes != expected_notes:
            raise ValueError("Rendered speaker notes differ from the reviewed content.")
        charts = [shape.chart for shape in slide.shapes if shape.has_chart]
        if len(charts) != int(source.chart is not None):
            raise ValueError("Rendered chart count differs from the approved layout.")
        if source.chart:
            chart, = charts
            series_title = _validate_text(source.chart.title, "chart title")
            points = source.chart.data_points
            if not points or len(points) > 7 or any(p.value is None for p in points):
                raise ValueError("Chart specification contains unsupported data points.")
            expected_labels = [_validate_text(p.label, "chart label") for p in points]
            if (chart.chart_type != CHART_TYPES[source.chart.chart_type] or chart.has_title
                    or chart._chartSpace.xpath(".//c:title | .//c:dLbl | .//c:txPr//a:t")
                    or len(chart.plots) != 1 or len(chart.series) != 1
                    or chart.series[0].name != series_title
                    or [c.label for c in chart.plots[0].categories] != expected_labels
                    or list(chart.series[0].values) != [p.value for p in points]):
                raise ValueError("Rendered chart differs from the checked aggregate chart.")
            # PowerPoint also stores an editable workbook alongside the chart cache.
            part = chart.part.chart_workbook.xlsx_part
            if part is None:
                raise ValueError("Rendered chart data workbook is missing.")
            book = load_workbook(BytesIO(part.blob), read_only=False)
            try:
                last = len(points) + 1
                refs = [node.text for node in chart._chartSpace.xpath(".//c:f")]
                ws = book.worksheets[0] if book.worksheets else None
                if book.sheetnames != ["Sheet1"] or len(book.worksheets) != 1 or ws is None or refs != [
                    "Sheet1!$B$1", f"Sheet1!$A$2:$A${last}", f"Sheet1!$B$2:$B${last}"
                ]:
                    raise ValueError("Native chart workbook references differ from the checked ranges.")
                cells = list(ws.rows)
                if ws._hyperlinks or any(cell.hyperlink is not None for row in cells for cell in row):
                    raise ValueError("Embedded chart workbook cannot contain hyperlinks.")
                rows = [(None, series_title), *((label, point.value) for label, point in zip(expected_labels, points))]
                if (len(cells) != len(rows)
                        or any(len(row) != 2 for row in cells)
                        or any(cell.data_type in {"b", "f", "e"} for row in cells for cell in row)
                        or cells[0][1].data_type != "s"
                        or any(row[0].data_type != "s" or row[1].data_type != "n" for row in cells[1:])
                        or [tuple(cell.value for cell in row) for row in cells] != rows):
                    raise ValueError("Embedded chart data differs from the checked aggregates.")
            finally:
                book.close()
