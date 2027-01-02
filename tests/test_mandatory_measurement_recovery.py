"""Offline unit checks for authoritative absent/ambiguous column detection in lib/measurements.py."""

import pandas as pd
import pytest

from lib.measurements import MeasurementSpec, absent_or_ambiguous_columns
from test_scalar_measurements import pred


@pytest.mark.parametrize("role,spec_kwargs", [
    ("column", {"method": "sum", "column": "missing_col"}),
    ("second_column", {"method": "pearson", "column": "revenue", "second_column": "missing_second"}),
    ("ratio_numerator", {
        "method": "ratio_of_sums", "numerator_column": "missing_num", "denominator_column": "revenue",
        "missing_policy": "complete_pairs", "ratio_scale": "ratio",
    }),
    ("ratio_denominator", {
        "method": "ratio_of_sums", "numerator_column": "revenue", "denominator_column": "missing_den",
        "missing_policy": "complete_pairs", "ratio_scale": "ratio",
    }),
    ("filter_column", {
        "method": "sum", "column": "revenue",
        "filters": [pred("missing_filter", "eq", "text", "x")],
    }),
    ("event_column", {
        "method": "event_count",
        "event": pred("missing_event", "eq", "boolean", "true"),
    }),
    ("grouping_column", {
        "method": "sum", "column": "revenue",
        "grouping": {"columns": ["missing_group"], "missing": "exclude"},
    }),
])
def test_absent_column_detection_covers_every_column_role(role, spec_kwargs):
    frame = pd.DataFrame({"revenue": [10, 20], "region": ["East", "West"]})
    spec = MeasurementSpec.model_validate({"table": "Sales", **spec_kwargs})
    assert absent_or_ambiguous_columns(spec, frame)


def test_ambiguous_duplicate_column_detected():
    dup_frame = pd.DataFrame([[10, 20], [30, 40]], columns=["revenue", "revenue"])
    spec = MeasurementSpec.model_validate({"table": "Sales", "method": "sum", "column": "revenue"})
    assert absent_or_ambiguous_columns(spec, dup_frame) == ["revenue"]
