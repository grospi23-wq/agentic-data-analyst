"""Resolve chart references and bound native workbook representations."""
import calendar
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import json
import math
import sys

from lib.measurements import GroupedResult, ScalarClaim
from schema import ChartDataPoint, ChartSpec


def graphical_value(exact):
    """Use the spreadsheet's 15 significant decimal digits, then binary64."""
    if not exact.is_finite():
        raise ValueError("A chart requires finite numerical values.")
    with localcontext(Context(prec=15, rounding=ROUND_HALF_EVEN)):
        number = float(+exact)
    if not math.isfinite(number) or (exact and abs(number) < sys.float_info.min):
        raise ValueError("Chart value is outside the normal spreadsheet range.")
    q, plotted = Fraction(exact), Fraction(number)
    if q.denominator == 1 and q != plotted:
        raise ValueError("The chart would change an integer value.")
    if abs(q - plotted) * 10**16 > abs(q) * 51:
        raise ValueError("The chart exceeds its decimal conversion error bound.")
    return number


def _uniform_axis(keys):
    if len(keys) <= 2:
        return True
    if keys[0].kind not in {"date", "datetime"}:
        # Use canonical decimal-display strings so binary64 float steps (e.g. 0.1, 0.2, 0.3) stay uniform.
        numbers = [Fraction(k.value) for k in keys]
        return len({b - a for a, b in zip(numbers, numbers[1:])}) == 1
    values = [k.native() for k in keys]
    gaps = [b - a for a, b in zip(values, values[1:])]
    if len(set(gaps)) == 1:
        return True
    months = [v.year * 12 + v.month for v in values]
    month_gaps = {b - a for a, b in zip(months, months[1:])}
    if len(month_gaps) != 1 or next(iter(month_gaps)) <= 0:
        return False
    if len({v.isoformat()[7:] for v in values}) == 1:
        return True
    return (
        len({v.isoformat()[10:] for v in values}) == 1
        and all(v.day == calendar.monthrange(v.year, v.month)[1] for v in values)
    )


def _group_series(chart, claim):
    r = claim.result
    if not r.defined or not 1 <= len(r.groups) <= 7:
        raise ValueError("A group chart needs one to seven defined groups.")
    rows = list(r.groups)
    series = chart.group_series
    if chart.chart_type == "pie":
        if r.omitted_groups or not r.total or Decimal(r.total.value) <= 0 or series == "cumulative":
            raise ValueError("A pie requires all nonnegative parts of a verified additive whole.")
    if chart.chart_type == "line" and series != "cumulative":
        kinds = {p.kind if p else None for row in rows for p in row.key}
        if (len(claim.spec.grouping.columns) != 1 or len(kinds) != 1
                or not kinds <= {"decimal", "integer", "float", "date", "datetime"} or r.omitted_groups):
            raise ValueError("A line requires a complete numeric or calendar axis, or cumulative rank.")
        if kinds == {"datetime"} and len({row.key[0].native().tz is None for row in rows}) != 1:
            raise ValueError("A timestamp axis requires a consistent time zone convention.")
        rows.sort(key=lambda row: row.key[0].native())
        if not _uniform_axis([row.key[0] for row in rows]):
            raise ValueError("A categorical line chart requires evenly spaced observations.")
    labels, values = [], []
    ranks = {}
    for row in rows:
        number = getattr(row, series)
        if number is None or number.value is None or row.measure.value is None:
            raise ValueError("The chart requests an unavailable group series.")
        canonical = Decimal(number.value)
        if series in {"measure", "share"} and ranks.setdefault(canonical, row.rank) != row.rank:
            raise ValueError("Reported precision cannot distinguish different group ranks.")
        if series == "cumulative" and values and canonical == values[-1] and Decimal(row.measure.value) > 0:
            raise ValueError("Reported precision cannot distinguish an increase in cumulative share.")
        labels.append(", ".join("missing" if p is None else f"{p.kind} {json.dumps(p.value, ensure_ascii=False)}"
                                for p in row.key))
        values.append(canonical)
    title = {"measure": "Group measurements", "share": "Individual shares (%)",
             "cumulative": "Cumulative shares by rank (%)"}[series]
    return f"{title}: {claim.label}", labels, values


def _measure_identity(claim):
    if isinstance(claim, ScalarClaim):
        return claim.spec.model_dump_json(exclude={"filters"})
    return (claim.table, claim.population, claim.unit, claim.missing_column)


def publication_chart(chart, claims=()):
    """Only canonical evidence supplies the rendered labels, numbers and series title."""
    kind = chart.chart_type
    if chart.claim_refs:
        if chart.data_points or max(chart.claim_refs) > len(claims) or len(set(chart.claim_refs)) != len(chart.claim_refs):
            raise ValueError("Chart references must be distinct valid claims without proposed data points.")
        selected = [claims[i-1] for i in chart.claim_refs]
    else:
        selected = []
        for point in chart.data_points:
            matches = [c for c in claims if c.label == point.label]
            if len(matches) != 1:
                raise ValueError("Chart labels must identify unique checked claims.")
            c = matches[0]
            if isinstance(c, ScalarClaim):
                if isinstance(c.result, GroupedResult) or c.result.value is None:
                    raise ValueError("Use a claim reference for grouped charts.")
                value = Decimal(c.result.value)
                if Decimal.from_float(point.value) != value or Decimal(format(point.value, ".15g")) != value:
                    raise ValueError("Use a claim reference for a graphical approximation.")
            elif point.value != c.value:
                raise ValueError("Chart values must match checked aggregates.")
            selected.append(c)
    if not selected:
        raise ValueError("An empty chart cannot be published.")
    if kind == "pie" and any(isinstance(c, ScalarClaim) and c.spec.method == "ratio_of_sums" for c in selected):
        raise ValueError("Ratios are not additive parts of a whole.")
    grouped = [c for c in selected if isinstance(c, ScalarClaim) and isinstance(c.result, GroupedResult)]
    if grouped:
        if len(selected) != 1:
            raise ValueError("A grouped series must come from one common measurement.")
        title, labels, values = _group_series(chart, grouped[0])
    else:
        if chart.group_series != "measure" or len({_measure_identity(c) for c in selected}) != 1:
            raise ValueError("This chart needs compatible measurements of one quantity.")
        if kind != "bar":
            if len(selected) > 1:
                raise ValueError("Use grouped evidence for ordered lines or parts of a whole.")
            kind = "bar"  # An isolated scalar has neither a trend nor a partition.
        labels = [c.label for c in selected]
        values = []
        for c in selected:
            if isinstance(c, ScalarClaim):
                if isinstance(c.result, GroupedResult):
                    raise ValueError("A scalar chart requires scalar measurements.")
                value = c.result.value
            else:
                value = str(c.value)
            if value is None:
                raise ValueError("A chart cannot include an undefined measurement.")
            values.append(Decimal(value))
        title = "Verified scalar measurements" if isinstance(selected[0], ScalarClaim) else "Whole-frame aggregate measurements"
    if len(set(labels)) != len(labels):
        raise ValueError("Chart categories must be unambiguous.")
    if kind == "pie" and any(v < 0 for v in values):
        raise ValueError("Pie slices require nonnegative values.")
    numbers = [graphical_value(v) for v in values]
    for i, value in enumerate(values):
        for j in range(i):
            gap = Fraction(value) - Fraction(values[j])
            plotted_gap = Fraction(numbers[i]) - Fraction(numbers[j])
            if abs(gap - plotted_gap) * 1000 > abs(gap):
                raise ValueError("The graphical representation distorts the separation between values.")
    return ChartSpec(chart_type=kind, title=title,
                     data_points=[ChartDataPoint(label=k, value=v) for k, v in zip(labels, numbers)])
