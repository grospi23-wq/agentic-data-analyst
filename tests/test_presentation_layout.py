"""Deterministic executive presentation layout: order, strict completeness, coverage, and no model dependency."""

import pytest
from pydantic import ValidationError

import agents
import missions
from lib.presentation import default_layout, resolve_layout
from schema import FormatterLayout, SlideContent


def sections(charts=2):
    # Sections are inserted out of presentation order on purpose; opening stays first and scope stays last.
    names = [
        "scope",
        "finding-Q1",
        "finding-Q2",
        "opening",
        *[f"chart-{i}" for i in range(1, charts + 1)],
    ]
    return {n: [SlideContent(slide_type="opening" if n == "opening" else "evidence", title=n)] for n in names}


@pytest.mark.parametrize("charts", [0, 1, 3])
def test_default_order_keeps_opening_first_charts_ordered_and_scope_last(charts):
    assert default_layout(sections(charts)).section_order == [
        "opening",
        "finding-Q1",
        "finding-Q2",
        *[f"chart-{i}" for i in range(1, charts + 1)],
        "scope",
    ]


def test_every_section_is_emitted_once_with_content_unchanged():
    data = sections(2)
    slides = resolve_layout(default_layout(data), data)
    assert sorted(s.title for s in slides) == sorted(data)
    assert [s for name in default_layout(data).section_order for s in data[name]] == slides


@pytest.mark.parametrize("fault", ["omit", "unknown", "duplicate", "opening_not_first"])
def test_resolve_layout_stays_strict(fault):
    data = sections(1)
    order = default_layout(data).section_order
    if fault == "omit":
        order.remove("scope")
    elif fault == "unknown":
        order[1] = "fabricated"
    elif fault == "duplicate":
        order[1] = order[-1]
    else:
        order[0], order[1] = order[1], order[0]
    with pytest.raises(ValueError):
        resolve_layout(FormatterLayout(section_order=order), data)


def test_layout_rejects_content_fields():
    with pytest.raises(ValidationError):
        FormatterLayout.model_validate({"section_order": ["opening"], "body_bullets": ["Orders doubled."]})


def test_no_formatter_model_remains():
    assert not hasattr(agents, "formatter_agent") and not hasattr(missions, "formatter_agent")
