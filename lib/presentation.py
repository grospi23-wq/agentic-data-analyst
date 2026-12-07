"""Resolve an order of section references into content bound to a Critic decision."""

from collections.abc import Iterator
from textwrap import wrap
from typing import Literal

from lib.validation import VALIDATION_SCOPE, describe_claim, publication_chart, render_claims
from schema import AnalystOutput, CriticReport, FormatterLayout, SlideContent


def _text_pages(title: str, text: str, slide_type: Literal["hypothesis", "conclusion", "finding", "limitation"]) -> list[SlideContent]:
    """Paginate without summarizing or reordering the reviewed text."""
    return [SlideContent(slide_type=slide_type, title=title, body_bullets=["".join(page)])
            for page in _page_fragments(text)]


def _page_fragments(text: str) -> Iterator[list[str]]:
    page = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines(keepends=True):
        # Retain the original characters and use wrapping only to estimate available space.
        for fragment in wrap(line, width=56, replace_whitespace=False, drop_whitespace=False,
                             expand_tabs=False) or [line]:
            if len(page) == 9:
                yield page
                page = []
            page.append(fragment)
    if page:
        yield page


def reviewed_sections(report: AnalystOutput, critic: CriticReport) -> dict[str, list[SlideContent]]:
    sections = {"title": [SlideContent(slide_type="title", title="Executive summary",
                                       speaker_notes=VALIDATION_SCOPE)]}
    sections["hypothesis"] = _text_pages("Critic-reviewed hypothesis assessment",
                                         render_claims(report.hypothesis_validation, report), "hypothesis")
    sections["report"] = _text_pages("Critic-reviewed interpretation",
                                     render_claims(report.final_report_markdown, report), "conclusion")
    sections["aggregates"] = _text_pages("Deterministically verified aggregates",
                                         "\n".join([*map(describe_claim, report.claims), *report.join_limitations]), "finding")
    for index, chart in enumerate(report.charts, 1):
        checked = publication_chart(chart, report.claims)
        sections[f"chart-{index}"] = [SlideContent(slide_type="finding", title=checked.title, chart=checked,
                                                   body_bullets=["Graphical values use up to 15 significant digits. See verified aggregates for canonical values."])]
    limits = [VALIDATION_SCOPE, *report.population_limitations, *report.numeric_limitations,
              *(render_claims(item, report) for item in report.material_limitations)]
    limits.extend(f"Critic caution ({finding.affected_insight}): {finding.reason}"
                  for finding in critic.findings if finding.severity == "warn")
    sections["limitations"] = _text_pages("Limitations and validation scope", "\n".join(limits), "limitation")
    return sections


def default_layout(sections: dict[str, list[SlideContent]]) -> FormatterLayout:
    """Fixed order: title, hypothesis, report, aggregates, charts (original order), limitations."""
    fixed = {"title", "hypothesis", "report", "aggregates", "limitations"}
    charts = [name for name in sections if name not in fixed]
    return FormatterLayout(section_order=["title", "hypothesis", "report", "aggregates", *charts, "limitations"])


def resolve_layout(layout: FormatterLayout, sections: dict[str, list[SlideContent]]) -> list[SlideContent]:
    order = layout.section_order
    if order[0] != "title" or len(order) != len(sections) or set(order) != sections.keys():
        raise ValueError("The layout must include each reviewed section exactly once, with the title first.")
    return [slide for section in order for slide in sections[section]]
