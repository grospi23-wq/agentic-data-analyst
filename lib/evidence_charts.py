"""Resolve chart references, clean unambiguous labels, and bound native workbook representations."""
import calendar
from collections.abc import Sequence
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import json
import math
import re
import sys

from lib.measurements import GroupedResult, ScalarClaim
from schema import ChartDataPoint, ChartSpec


class ChartCompatibilityError(ValueError):
    """Verified measurements cannot be represented by the requested visual."""


KeyId = tuple[str, str] | None

_METHOD_DISPLAY = {
    "row_count": "Row count",
    "filtered_count": "Filtered row count",
    "missing_count": "Missing count",
    "nonmissing_count": "Non-missing count",
    "missing_percent": "Missing %",
    "event_count": "Event count",
    "event_rate": "Event rate (%)",
    "ratio_of_sums": "Ratio of sums",
    "sum": "Sum",
    "mean": "Mean",
    "median": "Median",
    "min": "Min",
    "max": "Max",
    "variance_population": "Population variance",
    "variance_sample": "Sample variance",
    "std_population": "Population std. dev.",
    "std_sample": "Sample std. dev.",
    "q1": "Q1 (25th pct.)",
    "q3": "Q3 (75th pct.)",
    "iqr": "IQR",
    "outlier_count": "Outlier count",
    "outlier_rate": "Outlier rate (%)",
    "pearson": "Pearson r",
}


def typed_key_id(part) -> KeyId:
    """Return a collision-free typed key identity (None for missing, (kind, value) for non-missing)."""
    if part is None:
        return None
    return (str(part.kind), str(part.value))


def disambiguate_key_labels(key_ids: Sequence[KeyId]) -> dict[KeyId, str]:
    """Build concise human-readable labels for typed keys, disambiguating any collisions explicitly."""
    distinct = list(dict.fromkeys(key_ids))
    base: dict[KeyId, str] = {}
    for kid in distinct:
        if kid is None:
            base[kid] = "(missing key)"
        else:
            base[kid] = kid[1]
    counts: dict[str, int] = {}
    for lbl in base.values():
        counts[lbl] = counts.get(lbl, 0) + 1
    out: dict[KeyId, str] = {}
    for kid in distinct:
        lbl = base[kid]
        if counts[lbl] == 1:
            out[kid] = lbl
        elif kid is None:
            out[kid] = "(missing key)"
        else:
            kind, value = kid
            candidate = f"{value} ({kind})"
            if candidate in counts:
                candidate = f"{json.dumps(value, ensure_ascii=False)} ({kind})"
            out[kid] = candidate
    return out


def display_measure_phrase(spec) -> str:
    """Return a concise, domain-agnostic display phrase for a verified MeasurementSpec."""
    method = spec.method
    if method == "ratio_of_sums":
        base = f"sum({spec.numerator_column}) / sum({spec.denominator_column})"
        return f"{base} (%)" if spec.ratio_scale == "percent" else base
    if method == "pearson":
        return f"Pearson r ({spec.column}, {spec.second_column})"
    if method in {"event_count", "event_rate"} and spec.event is not None:
        ev = f"{spec.event.column} {spec.event.op}"
        if spec.event.operands:
            ev += " " + ", ".join(op.value for op in spec.event.operands)
        label = "Event rate (%)" if method == "event_rate" else "Event count"
        return f"{label}: {ev}"
    name = _METHOD_DISPLAY.get(method, method.replace("_", " ").capitalize())
    if spec.column is not None:
        return f"{name} of {spec.column}"
    return name


def _filter_suffix(spec) -> str:
    if not spec.filters:
        return ""
    parts = []
    for pred in spec.filters:
        if pred.operands:
            vals = ", ".join(op.value for op in pred.operands)
            parts.append(f"{pred.column} {pred.op} {vals}")
        else:
            parts.append(f"{pred.column} {pred.op}")
    return f" [{'; '.join(parts)}]"


def display_scalar_label(claim, *, include_table: bool = True) -> str:
    """Concise, unambiguous display label for a scalar or aggregate claim without internal population tags."""
    if isinstance(claim, ScalarClaim):
        phrase = display_measure_phrase(claim.spec) + _filter_suffix(claim.spec)
        if claim.spec.population == "joined_rows":
            phrase += " (joined)"
        return f"{claim.spec.table}: {phrase}" if include_table else phrase
    metric = "Row count" if claim.missing_column is None else (
        f"Missing % of {claim.missing_column}" if claim.unit == "percent" else f"Missing count of {claim.missing_column}"
    )
    if claim.population == "joined_rows":
        metric += " (joined)"
    return f"{claim.table}: {metric}" if include_table else metric


def display_grouped_title(claim: ScalarClaim, series: str) -> str:
    """Concise, unambiguous chart/table title for a grouped claim."""
    assert claim.spec.grouping is not None
    by_cols = " and ".join(claim.spec.grouping.columns)
    if series == "share":
        col = claim.spec.column or display_measure_phrase(claim.spec)
        return f"Share of {col} (%) by {by_cols}"
    if series == "cumulative":
        col = claim.spec.column or display_measure_phrase(claim.spec)
        return f"Cumulative share of {col} (%) by {by_cols}"
    phrase = display_measure_phrase(claim.spec) + _filter_suffix(claim.spec)
    return f"{phrase} by {by_cols}"


def distinguishing_decimals(values: Sequence[Decimal], *, base_decimals: int = 2, max_decimals: int = 12) -> int:
    """Return the minimum decimal places keeping every distinct Decimal numerically distinct after rounding."""
    distinct = list(dict.fromkeys(values))
    if not distinct:
        return 0
    if all(v == v.to_integral_value() for v in distinct):
        return 0
    decimals = base_decimals
    while decimals <= max_decimals:
        quant = Decimal("1").scaleb(-decimals)
        rounded = {v.quantize(quant, rounding=ROUND_HALF_EVEN) for v in distinct}
        if len(rounded) == len(distinct):
            return decimals
        decimals += 1
    return max_decimals


def chart_number_format(values: Sequence[Decimal], *, is_percent: bool) -> str:
    """Build a clean Excel/PowerPoint number format without altering underlying numeric values."""
    distinct = list(dict.fromkeys(values))
    if not distinct:
        return '0"%"' if is_percent else "#,##0"
    if all(v == v.to_integral_value() for v in distinct):
        return '0"%"' if is_percent else "#,##0"
    base = 1 if is_percent else 2
    dec = distinguishing_decimals(distinct, base_decimals=base)
    if dec == 0:
        return '0"%"' if is_percent else "#,##0"
    zeros = "0" * dec
    return f'0.{zeros}"%"' if is_percent else f"#,##0.{zeros}"


def graphical_value(exact):
    """Use the spreadsheet's 15 significant decimal digits, then binary64."""
    if not exact.is_finite():
        raise ValueError("A chart requires finite numerical values.")
    with localcontext(Context(prec=15, rounding=ROUND_HALF_EVEN)):
        number = float(+exact)
    if not math.isfinite(number) or (exact and abs(number) < sys.float_info.min):
        raise ChartCompatibilityError("Chart value is outside the normal spreadsheet range.")
    q, plotted = Fraction(exact), Fraction(number)
    if q.denominator == 1 and q != plotted:
        raise ChartCompatibilityError("The chart would change an integer value.")
    if abs(q - plotted) * 10**16 > abs(q) * 51:
        raise ChartCompatibilityError("The chart exceeds its decimal conversion error bound.")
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
        raise ChartCompatibilityError("A group chart needs one to seven defined groups.")
    rows = list(r.groups)
    series = chart.group_series
    if chart.chart_type == "pie":
        if r.omitted_groups or not r.total or Decimal(r.total.value) <= 0 or series == "cumulative":
            raise ChartCompatibilityError("A pie requires all nonnegative parts of a verified additive whole.")
    if chart.chart_type == "line" and series != "cumulative":
        kinds = {p.kind if p else None for row in rows for p in row.key}
        if (len(claim.spec.grouping.columns) != 1 or len(kinds) != 1
                or not kinds <= {"decimal", "integer", "float", "date", "datetime"} or r.omitted_groups):
            raise ChartCompatibilityError("A line requires a complete numeric or calendar axis, or cumulative rank.")
        if kinds == {"datetime"} and len({row.key[0].native().tz is None for row in rows}) != 1:
            raise ChartCompatibilityError("A timestamp axis requires a consistent time zone convention.")
        rows.sort(key=lambda row: row.key[0].native())
        if not _uniform_axis([row.key[0] for row in rows]):
            raise ChartCompatibilityError("A categorical line chart requires evenly spaced observations.")

    n_cols = len(claim.spec.grouping.columns)
    col_maps = [
        disambiguate_key_labels([typed_key_id(row.key[col_i]) for row in rows])
        for col_i in range(n_cols)
    ]

    labels, values = [], []
    ranks = {}
    for row in rows:
        number = getattr(row, series)
        if number is None or number.value is None or row.measure.value is None:
            raise ChartCompatibilityError("The chart requests an unavailable group series.")
        canonical = Decimal(number.value)
        if series in {"measure", "share"} and ranks.setdefault(canonical, row.rank) != row.rank:
            raise ChartCompatibilityError("Reported precision cannot distinguish different group ranks.")
        if series == "cumulative" and values and canonical == values[-1] and Decimal(row.measure.value) > 0:
            raise ChartCompatibilityError("Reported precision cannot distinguish an increase in cumulative share.")
        labels.append(" / ".join(col_maps[col_i][typed_key_id(row.key[col_i])] for col_i in range(n_cols)))
        values.append(canonical)

    is_percent = (
        series in {"share", "cumulative"}
        or any(row.measure.unit == "percent" for row in rows)
    )
    title = display_grouped_title(claim, series)
    return title, labels, values, is_percent


def _measure_identity(claim):
    if isinstance(claim, ScalarClaim):
        return claim.spec.model_dump_json(exclude={"filters"})
    return (claim.table, claim.population, claim.unit, claim.missing_column)


def publication_chart(chart, claims=()):
    """Only canonical evidence supplies the rendered labels, numbers, series title, and display format."""
    kind = chart.chart_type
    if chart.claim_refs:
        if (chart.data_points or any(type(i) is not int or not 1 <= i <= len(claims) for i in chart.claim_refs)
                or len(set(chart.claim_refs)) != len(chart.claim_refs)):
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
        raise ChartCompatibilityError("Ratios are not additive parts of a whole.")
    grouped = [c for c in selected if isinstance(c, ScalarClaim) and isinstance(c.result, GroupedResult)]
    if grouped:
        if len(selected) != 1:
            raise ChartCompatibilityError("A grouped series must come from one common measurement.")
        title, labels, values, is_percent = _group_series(chart, grouped[0])
    else:
        if chart.group_series != "measure" or len({_measure_identity(c) for c in selected}) != 1:
            raise ChartCompatibilityError("This chart needs compatible measurements of one quantity.")
        if kind != "bar":
            if len(selected) > 1:
                raise ChartCompatibilityError("Use grouped evidence for ordered lines or parts of a whole.")
            kind = "bar"  # An isolated scalar has neither a trend nor a partition.
        labels = [display_scalar_label(c, include_table=True) for c in selected]
        if len(set(labels)) != len(labels):
            labels = [c.label for c in selected]
        values = []
        is_percent = False
        for c in selected:
            if isinstance(c, ScalarClaim):
                if isinstance(c.result, GroupedResult):
                    raise ValueError("A scalar chart requires scalar measurements.")
                value = c.result.value
                is_percent = is_percent or (c.result.unit == "percent")
            else:
                value = str(c.value)
                is_percent = is_percent or (c.unit == "percent")
            if value is None:
                raise ValueError("A chart cannot include an undefined measurement.")
            values.append(Decimal(value))
        title = "Verified scalar measurements" if isinstance(selected[0], ScalarClaim) else "Whole-frame aggregate measurements"
    if any(not text.strip() or re.search(r"[\x00-\x08\x0b-\x1f]", text) for text in [title, *labels]):
        raise ChartCompatibilityError("A chart title or category cannot be displayed safely.")
    if len(set(labels)) != len(labels):
        raise ChartCompatibilityError("Chart categories must be unambiguous.")
    if kind == "pie" and any(v < 0 for v in values):
        raise ChartCompatibilityError("Pie slices require nonnegative values.")
    numbers = [graphical_value(v) for v in values]
    for i, value in enumerate(values):
        for j in range(i):
            gap = Fraction(value) - Fraction(values[j])
            plotted_gap = Fraction(numbers[i]) - Fraction(numbers[j])
            if abs(gap - plotted_gap) * 1000 > abs(gap):
                raise ChartCompatibilityError("The graphical representation distorts the separation between values.")
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, max(v.adjusted() for v in values) + 16)
        value_format = chart_number_format(values, is_percent=is_percent)
    return ChartSpec(
        chart_type=kind,
        claim_refs=chart.claim_refs or [claims.index(c) + 1 for c in selected],
        group_series=chart.group_series,
        title=title,
        value_format=value_format,
        data_points=[ChartDataPoint(label=k, value=v) for k, v in zip(labels, numbers)],
    )
