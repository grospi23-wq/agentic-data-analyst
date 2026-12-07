"""Deterministic presentation layout: order, strict completeness and no model dependency."""

import pytest
from pydantic import ValidationError

import agents
import missions
from lib.presentation import default_layout, resolve_layout
from schema import FormatterLayout, SlideContent


def sections(charts=2):
    # Fixed sections are inserted out of presentation order on purpose; charts keep their order.
    names = ["limitations", "aggregates", "report", "hypothesis", "title",
             *[f"chart-{i}" for i in range(1, charts + 1)]]
    return {n: [SlideContent(slide_type="finding", title=n)] for n in names}


@pytest.mark.parametrize("charts", [0, 1, 3])
def test_default_order_is_fixed_with_charts_in_original_order(charts):
    assert default_layout(sections(charts)).section_order == [
        "title", "hypothesis", "report", "aggregates",
        *[f"chart-{i}" for i in range(1, charts + 1)], "limitations"]


def test_every_section_is_emitted_once_with_content_unchanged():
    data = sections(2)
    slides = resolve_layout(default_layout(data), data)
    assert sorted(s.title for s in slides) == sorted(data)
    assert [s for name in default_layout(data).section_order for s in data[name]] == slides


@pytest.mark.parametrize("fault", ["omit", "unknown", "duplicate", "title_not_first"])
def test_resolve_layout_stays_strict(fault):
    data = sections(1)
    order = default_layout(data).section_order
    if fault == "omit":
        order.remove("limitations")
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
        FormatterLayout.model_validate({"section_order": ["title"], "body_bullets": ["Orders doubled."]})


def test_no_formatter_model_remains():
    assert not hasattr(agents, "formatter_agent") and not hasattr(missions, "formatter_agent")
