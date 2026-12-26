"""
pptx_renderer.py
----------------
Editable 16:9 Executive PPTX Renderer and Read-Back Validator for Agentic Data Analyst.
Renders clean, high-contrast executive slides with native PowerPoint charts, native tables,
and validated speaker notes, then verifies every rendered text frame, table cell, chart cache,
embedded workbook, and speaker note after re-opening the staged file.
"""

from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import re
from typing import Optional

from openpyxl import load_workbook
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.chart.xlsx import CategoryWorkbookWriter
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from xlsxwriter import Workbook

from schema import PresentationSpec, SlideContent, TableSpec

_UNSUPPORTED_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\r]")

# --- High-Contrast Executive Light Palette ---
COLORS = {
    "BG": RGBColor(0xF8, 0xFA, 0xF9),
    "INK": RGBColor(0x0F, 0x29, 0x37),
    "BODY": RGBColor(0x33, 0x4E, 0x5E),
    "MUTED": RGBColor(0x5B, 0x70, 0x80),
    "TEAL": RGBColor(0x0D, 0x7A, 0x6F),
    "BLUE": RGBColor(0x25, 0x63, 0xEB),
    "BANNER_BG": RGBColor(0x0F, 0x29, 0x37),
    "BANNER_TAG": RGBColor(0x5E, 0xEA, 0xD4),
    "BANNER_TEXT": RGBColor(0xFF, 0xFF, 0xFF),
    "CARD_BG": RGBColor(0xEE, 0xF3, 0xF2),
    "CAVEAT_BG": RGBColor(0xFD, 0xF8, 0xEC),
    "CAVEAT_ACCENT": RGBColor(0xB4, 0x53, 0x09),
    "RULE": RGBColor(0xCB, 0xD5, 0xE1),
    "WHITE": RGBColor(0xFF, 0xFF, 0xFF),
    "RED": RGBColor(0xB9, 0x1C, 0x1C),
    "GREEN": RGBColor(0x0D, 0x7A, 0x6F),
}

CHART_TYPES = {
    "bar": XL_CHART_TYPE.BAR_CLUSTERED,
    "line": XL_CHART_TYPE.LINE,
    "pie": XL_CHART_TYPE.PIE,
}

W = Inches(13.333)
H = Inches(7.5)
FONT_NAME = "Segoe UI"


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
        worksheet.set_column(col, col, 18)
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


def _set_light_bg(slide) -> None:
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = COLORS["BG"]


def _apply_text_style(
    tf,
    size: int,
    color: RGBColor,
    *,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
    wrap: bool = True,
) -> None:
    tf.word_wrap = wrap
    for paragraph in tf.paragraphs:
        paragraph.alignment = align
        for run in paragraph.runs:
            run.font.name = FONT_NAME
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color


def _add_rect(slide, x, y, cx, cy, fill_color: RGBColor):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, cx, cy)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.fill.background()
    return shape


def _add_executive_header(
    slide,
    title_text: str,
    *,
    kicker: str = "",
    subtitle: str = "",
    accent: Optional[RGBColor] = None,
) -> float:
    """Render clean kicker, prominent headline (30-34 pt scaling down safely), and optional subtitle.

    Returns the vertical y offset (in inches) where the main content area begins.
    """
    accent_color = accent or COLORS["TEAL"]
    if kicker:
        _add_rect(slide, Inches(0.6), Inches(0.36), Inches(0.08), Inches(0.24), accent_color)
        k_box = slide.shapes.add_textbox(Inches(0.78), Inches(0.31), Inches(11.95), Inches(0.32))
        _set_single_paragraph_text(k_box.text_frame, _validate_text(kicker, "slide kicker"))
        _apply_text_style(k_box.text_frame, 11, accent_color, bold=True)
        title_y = 0.68
    else:
        _add_rect(slide, 0, 0, W, Inches(0.06), accent_color)
        title_y = 0.40

    validated_title = _validate_text(title_text, "slide title")
    font_size = 32
    if len(validated_title) > 58:
        font_size = 28
    if len(validated_title) > 105:
        font_size = 24
    title_h = 0.96 if len(validated_title) > 58 else 0.78

    title_box = slide.shapes.add_textbox(Inches(0.6), Inches(title_y), Inches(12.13), Inches(title_h))
    _set_single_paragraph_text(title_box.text_frame, validated_title)
    _apply_text_style(title_box.text_frame, font_size, COLORS["INK"], bold=True)

    next_y = title_y + title_h + 0.08
    if subtitle:
        validated_sub = _validate_text(subtitle, "slide subtitle")
        sub_size = 18 if len(validated_sub) <= 125 else 16
        sub_h = 0.62 if len(validated_sub) <= 125 else 0.76
        sub_box = slide.shapes.add_textbox(Inches(0.6), Inches(next_y), Inches(12.13), Inches(sub_h))
        _set_single_paragraph_text(sub_box.text_frame, validated_sub)
        _apply_text_style(sub_box.text_frame, sub_size, COLORS["BODY"])
        next_y += sub_h + 0.14
    return next_y


def _add_executive_footer(slide, deck_title: str, page_num: int, total_pages: int) -> None:
    _add_rect(slide, Inches(0.6), Inches(6.88), Inches(12.13), Inches(0.015), COLORS["RULE"])
    left_box = slide.shapes.add_textbox(Inches(0.6), Inches(6.96), Inches(10.0), Inches(0.32))
    _set_single_paragraph_text(left_box.text_frame, _validate_text(deck_title, "presentation title"))
    _apply_text_style(left_box.text_frame, 11, COLORS["MUTED"])

    right_box = slide.shapes.add_textbox(Inches(11.1), Inches(6.96), Inches(1.63), Inches(0.32))
    _set_single_paragraph_text(right_box.text_frame, f"{page_num:02d} / {total_pages:02d}")
    _apply_text_style(right_box.text_frame, 11, COLORS["TEAL"], bold=True, align=PP_ALIGN.RIGHT)


def _add_native_chart(slide, chart_spec, x, y, cx, cy):
    """Inject an editable native PowerPoint chart with legible >=16 pt labels and literal workbook safety."""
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
    chart.font.name = FONT_NAME
    chart.font.size = Pt(16)
    chart.font.color.rgb = COLORS["INK"]

    plot = chart.plots[0]
    plot.has_data_labels = True
    data_labels = plot.data_labels
    data_labels.font.name = FONT_NAME
    data_labels.font.size = Pt(16)
    data_labels.font.bold = True
    data_labels.font.color.rgb = COLORS["INK"]
    value_format = _validate_text(chart_spec.value_format, "chart value format", allow_empty=True)
    if value_format:
        data_labels.number_format = value_format
        data_labels.number_format_is_linked = False

    if chart_spec.chart_type == "bar":
        chart.has_legend = False
        series = chart.series[0]
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = COLORS["TEAL"]
        cat_axis = chart.category_axis
        cat_axis.reverse_order = True
        cat_axis.tick_labels.font.name = FONT_NAME
        cat_axis.tick_labels.font.size = Pt(16)
        cat_axis.tick_labels.font.color.rgb = COLORS["INK"]
        val_axis = chart.value_axis
        val_axis.tick_labels.font.name = FONT_NAME
        val_axis.tick_labels.font.size = Pt(14)
        val_axis.tick_labels.font.color.rgb = COLORS["MUTED"]
        if value_format:
            val_axis.tick_labels.number_format = value_format
            val_axis.tick_labels.number_format_is_linked = False
    elif chart_spec.chart_type == "line":
        chart.has_legend = False
        series = chart.series[0]
        series.format.line.color.rgb = COLORS["BLUE"]
        series.format.line.width = Pt(2.75)
        chart.category_axis.tick_labels.font.name = FONT_NAME
        chart.category_axis.tick_labels.font.size = Pt(15)
        chart.category_axis.tick_labels.font.color.rgb = COLORS["INK"]
        chart.value_axis.tick_labels.font.name = FONT_NAME
        chart.value_axis.tick_labels.font.size = Pt(14)
        chart.value_axis.tick_labels.font.color.rgb = COLORS["MUTED"]
        if value_format:
            chart.value_axis.tick_labels.number_format = value_format
            chart.value_axis.tick_labels.number_format_is_linked = False
    else:
        chart.has_legend = True
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.name = FONT_NAME
        chart.legend.font.size = Pt(16)
        chart.legend.font.color.rgb = COLORS["INK"]

    return chart


def _add_native_table(slide, table_spec: TableSpec, x: float, y: float, cx: float, cy: float) -> None:
    """Render a verified, editable native PowerPoint table with crisp executive styling."""
    caption = _validate_text(table_spec.caption, "table caption")
    cap_box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(cx), Inches(0.34))
    _set_single_paragraph_text(cap_box.text_frame, caption)
    _apply_text_style(cap_box.text_frame, 14, COLORS["MUTED"], bold=True)

    headers = [_validate_text(h, "table header") for h in table_spec.headers]
    body_rows = [[_validate_text(c, "table cell") for c in row] for row in table_spec.rows]
    n_rows = 1 + len(body_rows)
    n_cols = len(headers)
    if any(len(row) != n_cols for row in body_rows):
        raise ValueError("Table rows must match the header column count.")

    table_y = y + 0.38
    footnote_reserve = 0.42 if table_spec.footnote else 0.0
    table_h = max(1.2, min(cy - 0.42 - footnote_reserve, 0.52 * n_rows + 0.12))
    table_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(table_y), Inches(cx), Inches(table_h))
    table = table_shape.table

    # Proportional column widths based on max text length per column (bounded cleanly).
    weights = []
    for col_i in range(n_cols):
        max_len = max([len(headers[col_i]), *(len(r[col_i]) for r in body_rows)])
        weights.append(max(8, min(max_len, 42)))
    total_w = sum(weights)
    for col_i, w in enumerate(weights):
        table.columns[col_i].width = Inches(cx * (w / total_w))

    cell_font = 16 if len(body_rows) <= 5 else 14
    highlight_set = set(table_spec.highlight_rows)

    for col_i, h_text in enumerate(headers):
        cell = table.cell(0, col_i)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = COLORS["INK"]
        _set_single_paragraph_text(cell.text_frame, h_text)
        _apply_text_style(
            cell.text_frame, cell_font, COLORS["WHITE"], bold=True,
            align=PP_ALIGN.LEFT if col_i == 0 else PP_ALIGN.CENTER,
        )

    for row_i, row in enumerate(body_rows):
        is_highlight = row_i in highlight_set
        bg_color = COLORS["CARD_BG"] if (is_highlight or row_i % 2 == 1) else COLORS["WHITE"]
        for col_i, val in enumerate(row):
            cell = table.cell(row_i + 1, col_i)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_color
            _set_single_paragraph_text(cell.text_frame, val)
            _apply_text_style(
                cell.text_frame, cell_font, COLORS["INK"],
                bold=(is_highlight or col_i == 0),
                align=PP_ALIGN.LEFT if col_i == 0 else PP_ALIGN.CENTER,
            )

    if table_spec.footnote:
        fn_text = _validate_text(table_spec.footnote, "table footnote")
        fn_box = slide.shapes.add_textbox(Inches(x), Inches(table_y + table_h + 0.08), Inches(cx), Inches(0.36))
        _set_single_paragraph_text(fn_box.text_frame, fn_text)
        _apply_text_style(fn_box.text_frame, 12, COLORS["MUTED"])


def _add_bottom_bands(slide, slide_spec: SlideContent) -> float:
    """Render optional next-step banner and/or scoped caveats above the footer.

    Returns the maximum bottom y (in inches) available to the main content zone.
    """
    bottom_y = 6.72
    if slide_spec.next_step:
        banner_h = 0.74
        banner_y = bottom_y - banner_h
        _add_rect(slide, Inches(0.6), Inches(banner_y), Inches(12.13), Inches(banner_h), COLORS["BANNER_BG"])
        tag_box = slide.shapes.add_textbox(Inches(0.84), Inches(banner_y + 0.18), Inches(1.6), Inches(0.36))
        _set_single_paragraph_text(tag_box.text_frame, "NEXT STEP")
        _apply_text_style(tag_box.text_frame, 12, COLORS["BANNER_TAG"], bold=True)

        step_text = _validate_text(slide_spec.next_step, "next step")
        step_size = 17 if len(step_text) <= 95 else 15
        step_box = slide.shapes.add_textbox(Inches(2.45), Inches(banner_y + 0.11), Inches(10.05), Inches(banner_h - 0.18))
        _set_single_paragraph_text(step_box.text_frame, step_text)
        _apply_text_style(step_box.text_frame, step_size, COLORS["BANNER_TEXT"], bold=True)
        bottom_y = banner_y - 0.14

    if slide_spec.caveats:
        caveat_lines = [_validate_text(c, "scoped caveat") for c in slide_spec.caveats]
        total_chars = sum(len(c) for c in caveat_lines)
        cav_h = 0.64 if (len(caveat_lines) == 1 and total_chars <= 110) else 0.92
        cav_y = bottom_y - cav_h
        _add_rect(slide, Inches(0.6), Inches(cav_y), Inches(12.13), Inches(cav_h), COLORS["CAVEAT_BG"])
        _add_rect(slide, Inches(0.6), Inches(cav_y), Inches(0.08), Inches(cav_h), COLORS["CAVEAT_ACCENT"])
        cav_box = slide.shapes.add_textbox(Inches(0.82), Inches(cav_y + 0.08), Inches(11.75), Inches(cav_h - 0.14))
        tf = cav_box.text_frame
        tf.word_wrap = True
        cav_size = 15 if total_chars <= 170 else 13
        for idx, line in enumerate(caveat_lines):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = line
            p.space_after = Pt(4)
        _apply_text_style(tf, cav_size, COLORS["INK"])
        bottom_y = cav_y - 0.14

    return bottom_y


def _render_executive_slide(slide, spec: PresentationSpec, slide_spec: SlideContent, page_num: int, total_pages: int) -> None:
    _set_light_bg(slide)
    accent = COLORS["CAVEAT_ACCENT"] if slide_spec.slide_type == "scope" else COLORS["TEAL"]
    content_top = _add_executive_header(
        slide,
        slide_spec.title,
        kicker=slide_spec.kicker,
        subtitle=slide_spec.subtitle,
        accent=accent,
    )
    _add_executive_footer(slide, spec.deck_title, page_num, total_pages)
    content_bottom = _add_bottom_bands(slide, slide_spec)
    content_h = max(1.6, content_bottom - content_top)

    has_chart = slide_spec.chart is not None
    has_table = slide_spec.table is not None

    if has_chart:
        has_panel = bool(slide_spec.callout_heading or slide_spec.callout_bullets)
        chart_w = 7.45 if has_panel else 12.13
        _add_native_chart(
            slide,
            slide_spec.chart,
            x=Inches(0.6),
            y=Inches(content_top),
            cx=Inches(chart_w),
            cy=Inches(content_h),
        )
        if has_panel:
            _add_rect(slide, Inches(8.26), Inches(content_top + 0.06), Inches(0.015), Inches(content_h - 0.12), COLORS["RULE"])
            panel_y = content_top
            if slide_spec.callout_heading:
                h_box = slide.shapes.add_textbox(Inches(8.50), Inches(panel_y), Inches(4.23), Inches(0.40))
                _set_single_paragraph_text(h_box.text_frame, _validate_text(slide_spec.callout_heading, "callout heading"))
                _apply_text_style(h_box.text_frame, 18, COLORS["INK"], bold=True)
                panel_y += 0.44
            if slide_spec.callout_bullets:
                p_box = slide.shapes.add_textbox(Inches(8.50), Inches(panel_y), Inches(4.23), Inches(max(1.0, content_bottom - panel_y)))
                tf = p_box.text_frame
                tf.word_wrap = True
                total_chars = sum(len(b) for b in slide_spec.callout_bullets)
                b_size = 18 if total_chars <= 220 else (16 if total_chars <= 380 else 14)
                for idx, bullet in enumerate(slide_spec.callout_bullets):
                    p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
                    p.text = _validate_text(bullet, "callout text", allow_empty=True)
                    p.space_after = Pt(12)
                _apply_text_style(tf, b_size, COLORS["BODY"])
    elif has_table:
        assert slide_spec.table is not None
        _add_native_table(slide, slide_spec.table, 0.6, content_top, 12.13, content_h)
        if slide_spec.body_bullets:
            # Rarely present alongside a table; render compactly only if needed.
            extra_y = min(content_bottom - 0.55, content_top + 0.38 + 0.56 * (1 + len(slide_spec.table.rows)) + 0.18)
            if extra_y < content_bottom - 0.35:
                box = slide.shapes.add_textbox(Inches(0.6), Inches(extra_y), Inches(12.13), Inches(content_bottom - extra_y))
                tf = box.text_frame
                tf.word_wrap = True
                for idx, bullet in enumerate(slide_spec.body_bullets):
                    p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
                    p.text = f"•  {_validate_text(bullet, 'slide body text', allow_empty=True)}"
                    p.space_after = Pt(6)
                _apply_text_style(tf, 15, COLORS["BODY"])
    elif slide_spec.body_bullets:
        body_box = slide.shapes.add_textbox(Inches(0.6), Inches(content_top), Inches(12.13), Inches(content_h))
        tf = body_box.text_frame
        tf.word_wrap = True
        total_chars = sum(len(b) for b in slide_spec.body_bullets)
        b_size = 19 if (len(slide_spec.body_bullets) <= 4 and total_chars <= 380) else (16 if total_chars <= 700 else 14)
        for idx, bullet in enumerate(slide_spec.body_bullets):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = f"•  {_validate_text(bullet, 'slide body text', allow_empty=True)}"
            p.space_after = Pt(12)
        _apply_text_style(tf, b_size, COLORS["BODY"])


# --- Legacy Slide Renderers (preserved for direct SlideContent unit tests) ---

def _populate_legacy_title_slide(slide, spec: PresentationSpec) -> None:
    _set_light_bg(slide)
    _add_rect(slide, W / 2 - Inches(1), H / 2 - Inches(1.5), Inches(2), Inches(0.05), COLORS["TEAL"])
    main_title = _validate_text(spec.deck_title, "presentation title").upper()
    subtitle_text = _validate_text(spec.subtitle, "presentation subtitle", allow_empty=True)
    title_font_size = 44 if len(main_title) <= 30 else (36 if len(main_title) <= 50 else 30)

    title_box = slide.shapes.add_textbox(Inches(0.6), H / 2 - Inches(1.0), W - Inches(1.2), Inches(1.8))
    _set_single_paragraph_text(title_box.text_frame, main_title)
    _apply_text_style(title_box.text_frame, title_font_size, COLORS["INK"], bold=True, align=PP_ALIGN.CENTER)

    sub_box = slide.shapes.add_textbox(Inches(1.0), H / 2 + Inches(1.0), W - Inches(2.0), Inches(0.8))
    _set_single_paragraph_text(sub_box.text_frame, f"{subtitle_text} | EXECUTIVE SUMMARY")
    _apply_text_style(sub_box.text_frame, 18, COLORS["BODY"], align=PP_ALIGN.CENTER)


def _render_legacy_finding_slide(slide, spec: PresentationSpec, slide_spec: SlideContent, page_num: int, total_pages: int) -> None:
    _set_light_bg(slide)
    accent = COLORS["TEAL"]
    if slide_spec.slide_type == "hypothesis" and spec.hypothesis_verdict:
        v = spec.hypothesis_verdict.upper()
        if "REJECTED" in v:
            accent = COLORS["RED"]
        elif "CONFIRMED" in v:
            accent = COLORS["GREEN"]

    content_top = _add_executive_header(slide, slide_spec.title, accent=accent)
    _add_executive_footer(slide, spec.deck_title, page_num, total_pages)
    has_chart = slide_spec.chart is not None

    if slide_spec.metric_callout:
        callout_text = _validate_text(slide_spec.metric_callout, "metric callout")
        box_y = Inches(1.35) if has_chart else Inches(1.6)
        box_h = Inches(1.4) if has_chart else Inches(2.0)
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, W - Inches(4.4), box_y, Inches(3.8), box_h)
        box.fill.solid()
        box.fill.fore_color.rgb = COLORS["CARD_BG"]
        box.line.color.rgb = COLORS["TEAL"]
        box.line.width = Pt(1.5)
        _set_single_paragraph_text(box.text_frame, callout_text)
        c_size = 28 if len(callout_text) <= 30 else (22 if len(callout_text) <= 50 else 18)
        _apply_text_style(box.text_frame, c_size, COLORS["TEAL"], bold=True, align=PP_ALIGN.CENTER)

    if has_chart:
        chart_y = Inches(2.9) if slide_spec.metric_callout else Inches(content_top)
        chart_h = Inches(3.75) if slide_spec.metric_callout else Inches(6.65 - content_top)
        _add_native_chart(slide, slide_spec.chart, x=W - Inches(5.8), y=chart_y, cx=Inches(5.2), cy=chart_h)

    body_w = Inches(6.7) if has_chart else Inches(12.13)
    body_box = slide.shapes.add_textbox(Inches(0.6), Inches(content_top), body_w, Inches(6.65 - content_top))
    tf = body_box.text_frame
    tf.word_wrap = True
    for idx, bullet in enumerate(slide_spec.body_bullets):
        bullet_text = _validate_text(bullet, "slide body text", allow_empty=True)
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = f"•  {bullet_text}"
        p.space_before = Pt(12)
    _apply_text_style(tf, 18, COLORS["BODY"])


def render_pptx(spec: PresentationSpec, output_path: str) -> Path:
    """Render PresentationSpec to an editable 16:9 PowerPoint deck."""
    _validate_text(spec.deck_title, "presentation title")
    _validate_text(spec.subtitle, "presentation subtitle", allow_empty=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    total = len(spec.slides)

    for idx, slide_spec in enumerate(spec.slides, 1):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        if slide_spec.slide_type in {"opening", "evidence", "scope"}:
            _render_executive_slide(slide, spec, slide_spec, idx, total)
        elif slide_spec.slide_type == "title":
            _populate_legacy_title_slide(slide, spec)
        elif slide_spec.slide_type in {"finding", "hypothesis", "conclusion", "limitation"}:
            _render_legacy_finding_slide(slide, spec, slide_spec, idx, total)
        else:
            raise ValueError(f"Unsupported slide layout: {slide_spec.slide_type!r}.")

        if slide_spec.speaker_notes:
            slide.notes_slide.notes_text_frame.text = _validate_text(slide_spec.speaker_notes, "speaker notes")

    final_path = Path(output_path)
    prs.save(str(final_path))
    return final_path


def _expected_slide_paragraphs(spec: PresentationSpec, source: SlideContent, page: int, total: int) -> list[str]:
    footer = [_validate_text(spec.deck_title, "presentation title"), f"{page:02d} / {total:02d}"]
    if source.slide_type in {"opening", "evidence", "scope"}:
        expected: list[str] = []
        if source.kicker:
            expected.append(_validate_text(source.kicker, "slide kicker"))
        expected.append(_validate_text(source.title, "slide title"))
        if source.subtitle:
            expected.append(_validate_text(source.subtitle, "slide subtitle"))
        expected.extend(footer)
        if source.next_step:
            expected.append("NEXT STEP")
            expected.append(_validate_text(source.next_step, "next step"))
        if source.caveats:
            expected.extend(_validate_text(c, "scoped caveat") for c in source.caveats)
        if source.chart is not None:
            if source.callout_heading:
                expected.append(_validate_text(source.callout_heading, "callout heading"))
            expected.extend(_validate_text(b, "callout text", allow_empty=True) for b in source.callout_bullets)
        elif source.table is not None:
            expected.append(_validate_text(source.table.caption, "table caption"))
            if source.table.footnote:
                expected.append(_validate_text(source.table.footnote, "table footnote"))
            if source.body_bullets:
                expected.extend(
                    f"•  {_validate_text(b, 'slide body text', allow_empty=True)}"
                    for b in source.body_bullets
                )
        elif source.body_bullets:
            expected.extend(
                f"•  {_validate_text(b, 'slide body text', allow_empty=True)}"
                for b in source.body_bullets
            )
        return expected

    if source.slide_type == "title":
        return [
            _validate_text(spec.deck_title, "presentation title").upper(),
            f"{_validate_text(spec.subtitle, 'presentation subtitle', allow_empty=True)} | EXECUTIVE SUMMARY",
        ]
    if source.slide_type in {"finding", "hypothesis", "conclusion", "limitation"}:
        expected = [_validate_text(source.title, "slide title"), *footer]
        if source.metric_callout:
            expected.append(_validate_text(source.metric_callout, "metric callout"))
        expected.extend(
            f"•  {_validate_text(line, 'slide body text', allow_empty=True)}"
            for line in source.body_bullets
        )
        return expected
    raise ValueError("Unknown publication layout.")


def validate_rendered_pptx(path: Path, spec: PresentationSpec) -> None:
    """Read back the staged file and verify every slide's text, tables, charts, workbooks, and speaker notes."""
    deck = Presentation(str(path))
    total = len(spec.slides)
    if len(deck.slides) != total:
        raise ValueError("Rendered slide count differs from the approved layout.")

    for page, (slide, source) in enumerate(zip(deck.slides, spec.slides), 1):
        expected = _expected_slide_paragraphs(spec, source, page, total)
        allowed_shapes = {MSO_SHAPE_TYPE.AUTO_SHAPE, MSO_SHAPE_TYPE.TEXT_BOX, MSO_SHAPE_TYPE.CHART}
        if source.table is not None:
            allowed_shapes.add(MSO_SHAPE_TYPE.TABLE)
        if any(shape.shape_type not in allowed_shapes for shape in slide.shapes):
            raise ValueError("Unexpected content in the rendered slide.")

        actual = [
            p.text
            for shape in slide.shapes
            if shape.has_text_frame
            for p in shape.text_frame.paragraphs
            if p.text
        ]
        # Embedded newlines in single-paragraph text frames are PowerPoint soft line breaks.
        if actual != [line.replace("\n", "\v") for line in expected]:
            raise ValueError("Rendered text differs from the reviewed content.")

        expected_notes = _validate_text(source.speaker_notes, "speaker notes", allow_empty=True)
        notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        if notes != expected_notes:
            raise ValueError("Rendered speaker notes differ from the reviewed content.")

        # Validate tables (must match exact TableSpec when expected, and 0 tables otherwise).
        tables = [shape.table for shape in slide.shapes if shape.has_table]
        if len(tables) != int(source.table is not None):
            raise ValueError("Rendered table count differs from the approved layout.")
        if source.table is not None:
            tbl, = tables
            exp_rows = [
                [_validate_text(h, "table header").replace("\n", "\v") for h in source.table.headers],
                *[[_validate_text(c, "table cell").replace("\n", "\v") for c in row] for row in source.table.rows],
            ]
            if len(tbl.rows) != len(exp_rows) or len(tbl.columns) != len(exp_rows[0]):
                raise ValueError("Rendered table dimensions differ from the verified specification.")
            actual_rows = [
                [tbl.cell(r_i, c_i).text for c_i in range(len(tbl.columns))]
                for r_i in range(len(tbl.rows))
            ]
            if actual_rows != exp_rows:
                raise ValueError("Rendered table data differs from the verified specification.")

        # Validate charts and embedded literal Excel workbooks.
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
            expected_fmt = _validate_text(source.chart.value_format, "chart value format", allow_empty=True)
            if (
                chart.chart_type != CHART_TYPES[source.chart.chart_type]
                or chart.has_title
                or chart._chartSpace.xpath(".//c:title | .//c:dLbl | .//c:dLbls//c:tx | .//c:txPr//a:t")
                or len(chart.plots) != 1
                or len(chart.series) != 1
                or chart.series[0].name != series_title
                or [c.label for c in chart.plots[0].categories] != expected_labels
                or list(chart.series[0].values) != [p.value for p in points]
                or (expected_fmt and chart.plots[0].data_labels.number_format != expected_fmt)
            ):
                raise ValueError("Rendered chart differs from the checked aggregate chart.")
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
                if (
                    len(cells) != len(rows)
                    or any(len(row) != 2 for row in cells)
                    or any(cell.data_type in {"b", "f", "e"} for row in cells for cell in row)
                    or cells[0][1].data_type != "s"
                    or any(row[0].data_type != "s" or row[1].data_type != "n" for row in cells[1:])
                    or [tuple(cell.value for cell in row) for row in cells] != rows
                ):
                    raise ValueError("Embedded chart data differs from the checked aggregates.")
            finally:
                book.close()
