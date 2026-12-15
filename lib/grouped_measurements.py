"""Rank disjoint observed groups and compare the same measure at a common grain."""
from collections import defaultdict
from datetime import date, datetime
from fractions import Fraction

import numpy as np
import pandas as pd

from lib.measurements import (
    CalendarKey, GroupedResult, GroupRow, MeasurementError, NUMERIC, Operand,
    _published, _scalar_result, native, numeric_observation, plain,
)


def _key_part(raw):
    if isinstance(raw, (datetime, np.datetime64)):
        stamp = pd.Timestamp(raw)
        return None if pd.isna(stamp) else CalendarKey(kind="datetime", value=stamp.isoformat())
    if isinstance(raw, date):
        return CalendarKey(kind="date", value=raw.isoformat())
    kind, value = native(raw)
    if kind is None:
        return None
    if kind == "decimal":
        text = plain(value)
    elif kind == "boolean":
        text = "true" if value else "false"
    elif kind == "float":
        text = repr(value)
    else:
        text = str(value)
    return Operand(kind=kind, value=text)


def _compare(operation, baseline, target, unit):
    delta = target - baseline
    if operation == "relative_change":
        if baseline <= 0:
            raise MeasurementError("Relative change requires a strictly positive baseline.")
        return delta * 100 / baseline, "percent change"
    if operation == "absolute_difference":
        delta = abs(delta)
    return delta, "percentage points" if unit == "percent" else unit


def grouped_result(spec, selected, source_rows, filter_unknown):
    grouping = spec.grouping
    partitions = defaultdict(list)
    missing_rows = 0
    for pos, values in enumerate(selected[list(grouping.columns)].itertuples(index=False, name=None)):
        key = tuple(_key_part(v) for v in values)
        if None in key:
            missing_rows += 1
            if grouping.missing == "exclude":
                continue
        partitions[key].append(pos)

    rows = []
    valid = unknown = 0
    reason = None if partitions else "The grouped population is empty."
    ratio_issues = set()
    shares = grouping.view != "rank"
    floating = False
    numeric_columns = (spec.column,) if spec.method in NUMERIC else ()
    if spec.method == "ratio_of_sums":
        numeric_columns = (spec.numerator_column, spec.denominator_column)
    families = {column: set() for column in numeric_columns}
    for key, positions in partitions.items():
        group = selected.iloc[positions]
        for column, kinds in families.items():
            for raw in group[column]:
                observation = numeric_observation(raw)
                if observation is not None:
                    kind, value = observation
                    kinds.add(kind)
                    if shares and spec.method == "sum" and value < 0:
                        raise MeasurementError("Contributions require nonnegative source amounts.")
        measure, exact = _scalar_result(spec, group, len(group), 0)
        valid += measure.valid
        unknown += measure.unknown
        floating |= measure.precision.startswith("binary")
        if exact is None:
            reason = "A group has an undefined measure; ranking the full population is unavailable."
            if measure.ratio and measure.limitation:
                ratio_issues.add(measure.limitation)
        rows.append((key, measure, exact))
    if any(len(kinds) > 1 for kinds in families.values()):
        raise MeasurementError("Grouped numeric measures require a homogeneous type across groups.")
    if reason and ratio_issues:
        reason += " " + " ".join(sorted(ratio_issues))
    # Canonical typed keys break exact ties, independently of input order.
    rows.sort(key=lambda r: tuple(p.model_dump_json() if p else "" for p in r[0]))
    rows.sort(key=lambda r: (r[2] is not None, r[2]), reverse=True)
    total = sum((r[2] for r in rows), Fraction()) if shares and not reason else None
    if shares and total == 0:
        reason = "The full-population contribution denominator is zero."
    visible = []
    needed = {}
    comparison = grouping.comparison
    running = Fraction()
    rank = 0
    previous = None
    for index, (key, measure, exact) in enumerate(rows, 1):
        if index == 1 or previous != exact:
            rank = index
        previous = exact
        if index > grouping.limit and (not comparison or key not in (comparison.target, comparison.baseline)):
            continue
        if index <= grouping.limit and exact is not None:
            running += exact
        row = GroupRow(key=key, rank=rank, measure=measure,
                       share=_published(100 * exact / total, floating) if total else None,
                       cumulative=_published(100 * running / total, floating)
                       if total and grouping.view == "pareto" and index <= grouping.limit else None)
        if index <= grouping.limit:
            visible.append(row)
        if comparison and key in (comparison.target, comparison.baseline):
            needed[key] = (row, exact)
    change = unit = None
    operands = ()
    if comparison and not reason:
        if len(needed) != 2:
            reason = "A comparison group is absent from the stated population."
        else:
            left, right = needed[comparison.baseline], needed[comparison.target]
            operands = (left[0], right[0])
            try:
                value, unit = _compare(comparison.operation, left[1], right[1], left[0].measure.unit)
                change = _published(value, floating)
            except MeasurementError as exc:
                reason = str(exc)
    return GroupedResult(source_rows=source_rows, eligible=len(selected), filter_unknown=filter_unknown,
                         valid=valid, unknown=unknown, group_count=len(rows),
                         omitted_groups=len(rows)-len(visible), missing_key_rows=missing_rows,
                         groups=tuple(visible), total=_published(total, floating) if total is not None else None,
                         comparison=change, comparison_groups=operands, comparison_unit=unit, limitation=reason)
