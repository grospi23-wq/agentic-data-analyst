"""Bounded scalar measurement specifications and deterministic, read-only evaluation."""

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import json
import math
from numbers import Integral
import operator
import re
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from lib.joins import JoinAudit
from lib.numeric_literals import DIGIT_LIMIT, decimal_in_bounds, display_float
from lib.descriptive_statistics import signed_squared_pearson, square_root, univariate


NumberText = Annotated[str, Field(min_length=1, max_length=1100, pattern=r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")]
Method = Literal["row_count", "missing_count", "nonmissing_count", "missing_percent", "filtered_count",
                 "event_count", "event_rate", "ratio_of_sums", "sum", "mean", "median", "min", "max",
                 "variance_population", "variance_sample", "std_population", "std_sample", "q1", "q3",
                 "iqr", "outlier_count", "outlier_rate", "pearson"]
NUMERIC = {"sum", "mean", "median", "min", "max"}
STATS = {"variance_population", "variance_sample", "std_population", "std_sample", "q1", "q3",
         "iqr", "outlier_count", "outlier_rate", "pearson"}
ORDERED = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}
INTEGER_FLOAT = {"integer", "float"}


class MeasurementError(ValueError):
    """Safe diagnostic about the requested contract, without source values."""


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def bounded_decimal(value):
    if not decimal_in_bounds(value):
        raise MeasurementError("A decimal value exceeds the supported finite precision range.")
    return value


def plain(value):
    if not value:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


class Operand(Frozen):
    kind: Literal["text", "integer", "decimal", "float", "boolean"]
    value: str = Field(max_length=1024)

    @field_validator("value")
    @classmethod
    def canonical(cls, value, info):
        kind = info.data.get("kind")
        if kind == "integer":
            if not re.fullmatch(r"-?(?:0|[1-9][0-9]{0,511})", value):
                raise ValueError("Use a bounded integer literal.")
            return str(int(value))
        if kind in {"decimal", "float"}:
            if not re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,4})?", value):
                raise ValueError("Use a finite numeric literal.")
            dec = bounded_decimal(Decimal(value))
            if kind == "decimal":
                return plain(dec)
            number = display_float(dec)
            if number is None:
                raise ValueError("Float operands must round-trip through their binary64 display.")
            return repr(number) if number else "0.0"
        if kind == "boolean" and value not in {"false", "true"}:
            raise ValueError("Boolean literals are true or false.")
        return value

    def native(self):
        if self.kind == "boolean":
            return self.value == "true"
        return {"text": str, "integer": int, "decimal": Decimal, "float": float}[self.kind](self.value)


class CalendarKey(Frozen):
    kind: Literal["date", "datetime"]
    value: str = Field(max_length=64)

    @field_validator("value")
    @classmethod
    def canonical(cls, value, info):
        if info.data.get("kind") == "date":
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                raise ValueError("Use an ISO calendar date (YYYY-MM-DD).")
            try:
                return date.fromisoformat(value).isoformat()
            except ValueError:
                raise ValueError("Use an ISO calendar date (YYYY-MM-DD).") from None
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
                            r"(?:\.[0-9]{1,9})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?", value):
            raise ValueError("Use an ISO calendar timestamp.")
        try:
            instant = pd.Timestamp(value)
        except ValueError:
            raise ValueError("Use a valid ISO calendar timestamp.") from None
        if not 1 <= instant.year <= 9999:
            raise ValueError("Use a valid ISO calendar timestamp.")
        if instant.tz is not None:
            instant = instant.tz_convert("UTC")
            if not 1 <= instant.year <= 9999:
                raise ValueError("Use a valid ISO calendar timestamp.")
        return instant.isoformat()

    def native(self):
        return date.fromisoformat(self.value) if self.kind == "date" else pd.Timestamp(self.value)


PredicateOperand = Annotated[Operand | CalendarKey, Field(discriminator="kind")]


class Predicate(Frozen):
    column: str
    op: Literal["eq", "ne", "lt", "le", "gt", "ge", "in", "is_missing", "not_missing"]
    operands: tuple[PredicateOperand, ...] = Field(default=(), max_length=16)

    @field_validator("operands")
    @classmethod
    def canonical_set(cls, values, info):
        if info.data.get("op") != "in":
            return values
        return tuple(sorted(set(values), key=lambda x: (x.kind, x.value)))

    @model_validator(mode="after")
    def valid_predicate(self):
        n = len(self.operands)
        if self.op in {"is_missing", "not_missing"}:
            if n:
                raise ValueError("Missingness checks take no operands.")
        elif not n or (self.op != "in" and n != 1) or len({x.kind for x in self.operands}) != 1:
            raise ValueError("Use one typed operand, or a nonempty homogeneous membership set.")
        elif self.op in ORDERED and self.operands[0].kind not in {"integer", "decimal", "float", "date", "datetime"}:
            raise ValueError("Ordered predicates require numeric or calendar operands.")
        elif self.operands[0].kind == "datetime" and len({x.native().tz is None for x in self.operands}) != 1:
            raise ValueError("Datetime predicate operands must share a consistent timezone awareness.")
        return self

    def describe(self):
        if not self.operands:
            return f"{self.column} {self.op}"
        values = ", ".join(json.dumps(x.value, ensure_ascii=False) for x in self.operands)
        return f"{self.column} {self.op} {self.operands[0].kind}({values})"


GroupKey = Annotated[tuple[Operand | CalendarKey | None, ...], Field(min_length=1, max_length=3)]


class GroupComparison(Frozen):
    operation: Literal["difference", "absolute_difference", "relative_change", "percentage_points"]
    baseline: GroupKey
    target: GroupKey


class Grouping(Frozen):
    columns: tuple[str, ...] = Field(min_length=1, max_length=3)
    missing: Literal["include", "exclude"]
    view: Literal["rank", "contribution", "pareto"] = "rank"
    limit: int = Field(default=7, ge=1, le=20, strict=True)
    comparison: GroupComparison | None = None

    @model_validator(mode="after")
    def valid_keys(self):
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Grouping columns must be distinct.")
        if self.comparison:
            keys = (self.comparison.baseline, self.comparison.target)
            if keys[0] == keys[1] or any(len(k) != len(self.columns) for k in keys):
                raise ValueError("Compare two distinct keys at the declared grain.")
        return self


class MeasurementOptions(Frozen):
    method: Method
    population: Literal["analytical_rows", "joined_rows"] = "analytical_rows"
    filters: tuple[Predicate, ...] = Field(default=(), max_length=8)
    column: str | None = None
    event: Predicate | None = None
    denominator_policy: Literal["known", "all_eligible"] | None = None

    second_column: str | None = None
    grouping: Grouping | None = None
    numerator_column: str | None = Field(default=None, min_length=1, exclude_if=lambda v: v is None)
    denominator_column: str | None = Field(default=None, min_length=1, exclude_if=lambda v: v is None)
    missing_policy: Literal["complete_pairs", "all_eligible"] | None = Field(default=None, exclude_if=lambda v: v is None)
    ratio_scale: Literal["ratio", "percent"] | None = Field(default=None, exclude_if=lambda v: v is None)

    @field_validator("filters")
    @classmethod
    def canonical_conjunction(cls, filters):
        return tuple(sorted(set(filters), key=lambda p: p.model_dump_json()))

    @model_validator(mode="after")
    def validate_method(self):
        needs_column = self.method in STATS | NUMERIC | {"missing_count", "nonmissing_count", "missing_percent"}
        if needs_column != (self.column is not None):
            raise ValueError("The target column does not match the method.")
        if (self.method in {"event_count", "event_rate"}) != (self.event is not None):
            raise ValueError("Only event methods require an event predicate.")
        if (self.method == "event_rate") != (self.denominator_policy is not None):
            raise ValueError("Only event rates require an explicit denominator policy.")
        if self.method == "filtered_count" and not self.filters:
            raise ValueError("A filtered count requires a population predicate.")
        if (self.method == "pearson") != (self.second_column is not None):
            raise ValueError("Pearson correlation requires a second column.")
        operands = (self.numerator_column, self.denominator_column)
        if self.method == "ratio_of_sums":
            if any(not c or not c.strip() for c in operands) or self.numerator_column == self.denominator_column:
                raise ValueError("A ratio of sums requires two distinct named columns.")
            if self.missing_policy is None or self.ratio_scale is None:
                raise ValueError("A ratio of sums requires a missing policy and scale.")
        elif any(v is not None for v in (*operands, self.missing_policy, self.ratio_scale)):
            raise ValueError("Ratio fields apply only to a ratio of sums.")
        if self.grouping:
            if self.method == "pearson" and self.grouping.comparison:
                raise ValueError("Grouped Pearson coefficients support ranking only.")
            if self.method in STATS and self.method != "pearson":
                raise ValueError("Request statistical summaries for a single filtered population.")
            if self.grouping.view != "rank" and self.method not in {
                "row_count", "filtered_count", "event_count", "missing_count", "nonmissing_count", "sum"
            }:
                raise ValueError("Shares require a nonnegative additive measure.")
            comparison = self.grouping.comparison
            percent = self.method in {"event_rate", "missing_percent", "outlier_rate"} or self.ratio_scale == "percent"
            if comparison and comparison.operation == "percentage_points" and not percent:
                raise ValueError("Percentage points require a percentage measure.")
        return self


class MeasurementSpec(MeasurementOptions):
    table: str

    def label(self):
        grain = "joined rows" if self.population == "joined_rows" else "analytical rows"
        label = f"{self.table} [{grain}]: {self.method.replace('_', ' ')}"
        if self.column is not None:
            label += f"({self.column}, {self.second_column})" if self.second_column is not None else f"({self.column})"
        if self.method == "ratio_of_sums":
            coverage = "complete pairs" if self.missing_policy == "complete_pairs" else "all eligible pairs required"
            label += f" (sum({self.numerator_column}) / sum({self.denominator_column}), {self.ratio_scale}, {coverage})"
        if self.filters:
            label += " where " + " AND ".join(p.describe() for p in self.filters)
        if self.event:
            label += " event " + self.event.describe()
        if self.denominator_policy:
            label += " / known event outcomes" if self.denominator_policy == "known" else " / all eligible rows"
        if self.grouping:
            label += f" grouped by {', '.join(self.grouping.columns)} ({self.grouping.missing} missing keys)"
        return label


Count = Annotated[int, Field(ge=0, strict=True)]


class PublishedNumber(Frozen):
    value: NumberText
    precision: str


class RatioSupport(Frozen):
    """Sums cover the same complete pairs. Each missing count includes rows missing both."""
    numerator_sum: PublishedNumber | None
    denominator_sum: PublishedNumber | None
    missing_numerator: Count
    missing_denominator: Count
    missing_both: Count
    zero_denominators: Count
    negative_denominators: Count


class MeasurementResult(Frozen):
    source_rows: Count
    eligible: Count
    filter_unknown: Count
    valid: Count
    unknown: Count
    numerator: Count | None
    denominator: Count | None
    value: NumberText | None
    unit: Literal["rows", "percent", "ratio", "source column units", "squared source column units", "correlation coefficient"]
    precision: Literal["exact", "rounded (34 significant digits)", "binary floating input (17 significant digits)", "undefined"]
    limitation: str | None = None
    ratio: RatioSupport | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def defined(self):
        return self.value is not None


class GroupRow(Frozen):
    key: GroupKey
    rank: Count
    measure: MeasurementResult
    share: PublishedNumber | None = None
    cumulative: PublishedNumber | None = None


class GroupedResult(Frozen):
    source_rows: Count
    eligible: Count
    filter_unknown: Count
    missing_key_rows: Count
    valid: Count
    unknown: Count
    group_count: Count
    omitted_groups: Count
    groups: tuple[GroupRow, ...] = Field(max_length=20)
    total: PublishedNumber | None = None
    comparison: PublishedNumber | None = None
    comparison_groups: tuple[GroupRow, ...] = Field(default=(), max_length=2)
    comparison_unit: str | None = None
    limitation: str | None = None

    @property
    def defined(self):
        return self.limitation is None


def count_and_population(result: MeasurementResult | GroupedResult | None) -> tuple[int, int] | None:
    """Extract the legacy count only from an exact, defined row-count result."""
    if (not isinstance(result, MeasurementResult) or result.unit != "rows" or result.precision != "exact"
            or result.value is None or not result.value.isascii() or not result.value.isdecimal()):
        return None
    count = int(result.value)
    return (count, result.eligible) if count <= result.eligible else None


class ScalarClaim(Frozen):
    spec: MeasurementSpec
    result: MeasurementResult | GroupedResult
    evidence_id: str

    @model_validator(mode="after")
    def match_result_kind(self):
        if (self.spec.grouping is not None) != isinstance(self.result, GroupedResult):
            raise ValueError("The result must have the requested measurement grain.")
        if isinstance(self.result, GroupedResult) and self.result.comparison is not None:
            if self.spec.grouping is None or self.spec.grouping.comparison is None or len(self.result.comparison_groups) != 2:
                raise ValueError("A group comparison needs a comparison contract and both operands.")
        return self

    @property
    def label(self):
        return self.spec.label()


def native(value):
    """Return a type family and comparable native scalar. Preserve identifier and numeric types."""
    if isinstance(value, Decimal):
        if value.is_qnan():
            return None, None
        return "decimal", bounded_decimal(value)
    if value is None or value is pd.NA or value is pd.NaT:
        return None, None
    if isinstance(value, (bool, np.bool_)):
        return "boolean", bool(value)
    if isinstance(value, Integral):
        number = int(value)
        if number.bit_length() > 1701 or len(str(abs(number))) > DIGIT_LIMIT:
            raise MeasurementError("An integer exceeds the supported precision range.")
        return "integer", number
    if isinstance(value, (float, np.floating)):
        if isinstance(value, np.floating) and value.dtype.itemsize > 8:
            raise MeasurementError("Extended floating types are unsupported.")
        number = float(value)
        if math.isnan(number):
            return None, None
        if not math.isfinite(number):
            raise MeasurementError("Non-finite numeric observations are unsupported.")
        return "float", number
    if isinstance(value, str):
        return "text", value
    if isinstance(value, (datetime, np.datetime64)):
        try:
            stamp = pd.Timestamp(value)
        except (TypeError, ValueError):
            raise MeasurementError("Unsupported observation type.") from None
        if pd.isna(stamp):
            return None, None
        if stamp.tz is not None:
            stamp = stamp.tz_convert("UTC")
        return "datetime", stamp
    if isinstance(value, date):
        return "date", value
    raise MeasurementError("Unsupported observation type.")


def _compatible(left, right):
    return left == right or (left in INTEGER_FLOAT and right in INTEGER_FLOAT)


def _temporal_kind(present: pd.Series) -> str:
    kinds: set[str] = set()
    for raw in present:
        if isinstance(raw, (datetime, np.datetime64)):
            try:
                stamp = pd.Timestamp(raw)
            except (TypeError, ValueError):
                return "temporal"
            if pd.isna(stamp):
                continue
            kinds.add("datetime (tz-aware)" if stamp.tz is not None else "datetime")
        elif isinstance(raw, date):
            kinds.add("date")
        else:
            return "temporal"
        if len(kinds) > 1:
            return "mixed-temporal"
    return next(iter(kinds), "empty")


def _tz_label(aware: bool) -> str:
    return "timezone-aware" if aware else "timezone-naive"


def column_operand_kind(series: pd.Series) -> str:
    """Return a concise structural operand/value kind for schema context without source values."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(dtype):
        return "integer"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    if isinstance(dtype, pd.StringDtype):
        return "text"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime (tz-aware)" if getattr(dtype, "tz", None) is not None else "datetime"
    if pd.api.types.is_timedelta64_dtype(dtype) or isinstance(dtype, pd.PeriodDtype):
        return "temporal"
    present = series.dropna()
    if present.empty:
        return "empty"
    inferred = pd.api.types.infer_dtype(present, skipna=True)
    if inferred in {"datetime", "datetime64", "date"}:
        return _temporal_kind(present)
    return {
        "integer": "integer",
        "floating": "float",
        "mixed-integer-float": "integer/float",
        "decimal": "decimal",
        "boolean": "boolean",
        "string": "text",
        "time": "temporal",
        "timedelta": "temporal",
        "timedelta64": "temporal",
        "period": "temporal",
    }.get(inferred, "mixed" if inferred.startswith("mixed") else "other")


def outcomes(frame, predicate):
    series = frame[predicate.column]
    if predicate.op in {"is_missing", "not_missing"}:
        missing = series.isna()
        return (missing if predicate.op == "is_missing" else ~missing).tolist()
    # Compare Python scalars directly, including for membership. Python compares
    # int and float without rounding a large integer to the nearest binary64.
    values = {v.native() for v in predicate.operands}
    operand = next(iter(values))
    kind = predicate.operands[0].kind
    operand_tz_aware = kind == "datetime" and operand.tz is not None
    dtype = series.dtype
    declared = None
    declared_tz_aware = False
    if pd.api.types.is_bool_dtype(dtype):
        declared = "boolean"
    elif pd.api.types.is_integer_dtype(dtype):
        declared = "integer"
    elif pd.api.types.is_float_dtype(dtype):
        declared = "float"
    elif isinstance(dtype, pd.StringDtype):
        declared = "text"
    elif pd.api.types.is_datetime64_any_dtype(dtype):
        declared = "datetime"
        declared_tz_aware = getattr(dtype, "tz", None) is not None
    elif pd.api.types.is_timedelta64_dtype(dtype) or isinstance(dtype, pd.PeriodDtype):
        raise MeasurementError(
            f"Predicate on column {predicate.column!r} does not support {dtype} observations."
        )
    if declared is not None and not _compatible(declared, kind):
        raise MeasurementError(
            f"Predicate on column {predicate.column!r} requires {declared} operands (got {kind})."
        )
    if declared == "datetime" and declared_tz_aware != operand_tz_aware:
        raise MeasurementError(
            f"Predicate on column {predicate.column!r} requires {_tz_label(declared_tz_aware)} "
            f"datetime operands (got {_tz_label(operand_tz_aware)})."
        )
    answers = []
    for raw in series:
        observed, value = native(raw)
        if observed is None:
            answer = None
        elif not _compatible(observed, kind):
            raise MeasurementError(
                f"Predicate on column {predicate.column!r} requires {observed} operands (got {kind})."
            )
        elif observed == "datetime" and (value.tz is not None) != operand_tz_aware:
            raise MeasurementError(
                f"Predicate on column {predicate.column!r} requires {_tz_label(value.tz is not None)} "
                f"datetime operands (got {_tz_label(operand_tz_aware)})."
            )
        elif predicate.op in ORDERED:
            answer = ORDERED[predicate.op](value, operand)
        elif predicate.op == "ne":
            answer = value != operand
        else:
            answer = value in values
        answers.append(answer)
    return answers


def numeric_text(q, floating):
    """Serialize rational results without ambient Decimal rounding or binary64 conversion."""
    if not floating:
        denominator = q.denominator
        twos = (denominator & -denominator).bit_length() - 1
        denominator >>= twos
        fives = 0
        while denominator % 5 == 0:
            denominator //= 5
            fives += 1
        if denominator == 1:
            scale = max(twos, fives)
            coefficient = abs(q.numerator) * 2**(scale-twos) * 5**(scale-fives)
            digits = str(coefficient).zfill(scale + 1)
            text = digits if not scale else digits[:-scale] + "." + digits[-scale:]
            value = ("-" if q < 0 else "") + text
            if len(value) > 1100:
                raise MeasurementError("Exact result exceeds the reporting bound.")
            return value, "exact"
    with localcontext(Context(prec=17 if floating else 34, rounding=ROUND_HALF_EVEN)):
        value = plain(Decimal(q.numerator) / Decimal(q.denominator))
    if len(value) > 1100:
        raise MeasurementError("Result exceeds the reporting bound.")
    return value, "binary floating input (17 significant digits)" if floating else "rounded (34 significant digits)"


def _check_ratio_grain(spec: MeasurementSpec, audit: JoinAudit, rows: int) -> None:
    if audit.contract.result_name != spec.table or audit.expected_rows != rows or audit.actual_rows != rows:
        raise MeasurementError("The ratio requires a reconciled audit for the named join.")
    for operand in (spec.numerator_column, spec.denominator_column):
        origins = [root for root in audit.lineage for col in root.columns if col.output_column == operand]
        if len(origins) != 1:
            raise MeasurementError(f"Ratio operand {operand!r} requires a single audited source column.")
        if origins[0].repeated_rows or origins[0].max_copies > 1:
            raise MeasurementError(
                f"Repeated ratio operand {operand!r} requires a calculation on the original table {origins[0].source!r}."
            )


def spec_columns(spec: MeasurementSpec) -> set[str]:
    """Return every column name referenced across all roles of a measurement contract."""
    columns = {p.column for p in spec.filters}
    if spec.event is not None:
        columns.add(spec.event.column)
    inputs = (spec.column, spec.second_column, spec.numerator_column, spec.denominator_column)
    columns.update(c for c in inputs if c is not None)
    if spec.grouping:
        columns.update(spec.grouping.columns)
    return columns


def absent_or_ambiguous_columns(spec: MeasurementSpec, frame: pd.DataFrame) -> list[str]:
    """Return sorted column names referenced by spec that are absent or duplicated in frame."""
    return [
        c for c in sorted(spec_columns(spec))
        if c not in frame or not isinstance(frame.columns.get_loc(c), Integral)
    ]


def calculate(spec: MeasurementSpec, frame: pd.DataFrame, audit: JoinAudit | None = None) -> MeasurementResult | GroupedResult:
    expected_population = "joined_rows" if audit else "analytical_rows"
    if spec.population != expected_population:
        raise MeasurementError(
            f"Measurement grain differs from table {spec.table!r}; expected population={expected_population}."
        )
    inputs = (spec.column, spec.second_column, spec.numerator_column, spec.denominator_column)
    bad_columns = absent_or_ambiguous_columns(spec, frame)
    if bad_columns:
        raise MeasurementError(
            f"Measurement column is absent or ambiguous in {spec.table!r}: {', '.join(repr(c) for c in bad_columns)}."
        )
    if audit and spec.method == "ratio_of_sums":
        _check_ratio_grain(spec, audit, len(frame))
    if audit and spec.method in STATS | {"sum", "mean", "median"}:
        for root in audit.lineage:
            if root.repeated_rows:
                repeated = [c.output_column for c in root.columns if c.output_column in (spec.column, spec.second_column)]
                if repeated:
                    raise MeasurementError(
                        f"Repeated source measure {', '.join(repr(c) for c in repeated)} "
                        f"requires a calculation on the original table {root.source!r}."
                    )

    selected = frame
    selection = None
    filter_unknown = 0
    if spec.filters:
        # Pandas nullable booleans implement three-valued AND (False dominates unknown).
        for pred in spec.filters:
            matches = pd.array(outcomes(frame, pred), dtype="boolean")
            selection = matches if selection is None else selection & matches
        filter_unknown = int(selection.isna().sum())
        selection = selection.fillna(False)
        selected = frame.loc[selection]
    if spec.event is not None:
        outcomes(frame, spec.event)  # Validate predicate types even outside the selected cohort.
    numeric = {}
    if spec.method in NUMERIC | STATS | {"ratio_of_sums"}:
        numeric = {c: _numeric_column(frame[c], selection, column=c) for c in dict.fromkeys(inputs) if c is not None}
    if spec.grouping:
        from lib.grouped_measurements import grouped_result
        return grouped_result(spec, selected, len(frame), filter_unknown, numeric)
    return _scalar_result(spec, selected, len(frame), filter_unknown, numeric)[0]


@dataclass(frozen=True)
class _NumericColumn:
    values: list[Fraction | None]
    floating: bool

    def take(self, positions):
        return _NumericColumn([self.values[i] for i in positions], self.floating)


def _scan_numeric(series, selection=None, values=None, *, column: str | None = None):
    """Validate the entire input. Only calculations collect selected rational values."""
    kinds = set()
    large_integer = False
    for i, raw in enumerate(series):
        observed, value = native(raw)
        if observed is not None:
            if observed not in INTEGER_FLOAT and observed != "decimal":
                target = f"Column {column!r}" if column is not None else "Numeric statistics"
                raise MeasurementError(
                    f"{target} requires integer, float or Decimal observations (observed {observed})."
                )
            kinds.add(observed)
            if "decimal" in kinds and len(kinds) > 1:
                raise MeasurementError("Decimal cannot mix with other numeric types within or across groups.")
            if observed == "integer" and abs(value) > 2**53:
                large_integer = True
        if values is not None and (selection is None or selection[i]):
            values.append(None if observed is None else Fraction(value))
    floating = "float" in kinds
    if floating and large_integer:
        raise MeasurementError("Mixed integer/float measurements require integer magnitudes at most 2**53.")
    return kinds


def supports_numeric_measurement(series) -> bool:
    """Require at least one observation and the same input contract as calculate."""
    try:
        return bool(_scan_numeric(series))
    except MeasurementError:
        return False


def _numeric_column(series, selection, *, column: str | None = None) -> _NumericColumn:
    values = []
    kinds = _scan_numeric(series, selection, values, column=column)
    return _NumericColumn(values, "float" in kinds)


def _published(value: Fraction, floating: bool) -> PublishedNumber:
    text, precision = numeric_text(value, floating)
    return PublishedNumber(value=text, precision=precision)


def _ratio_result(spec, selected, source_rows, filter_unknown, numeric):
    """Accumulate both operands on exactly the same rows before any rounding."""
    xs = numeric[spec.numerator_column]
    ys = numeric[spec.denominator_column]
    numerator = denominator = Fraction()
    valid = missing_x = missing_y = missing_both = zeros = negatives = 0
    for x, y in zip(xs.values, ys.values, strict=True):
        if x is None or y is None:
            missing_x += x is None
            missing_y += y is None
            missing_both += x is None and y is None
            continue
        numerator += x
        denominator += y
        zeros += y == 0
        negatives += y < 0
        valid += 1
    unknown = len(selected) - valid
    support = RatioSupport(
        numerator_sum=_published(numerator, xs.floating) if valid else None,
        denominator_sum=_published(denominator, ys.floating) if valid else None,
        missing_numerator=missing_x, missing_denominator=missing_y, missing_both=missing_both,
        zero_denominators=zeros, negative_denominators=negatives,
    )
    reason = None
    if not valid:
        reason = "A ratio requires at least one complete pair."
    elif unknown and spec.missing_policy == "all_eligible":
        reason = "Missing operands prevent an all-eligible ratio."
    elif negatives:
        reason = "A ratio requires nonnegative denominator observations on complete pairs."
    elif denominator == 0:
        reason = "The denominator sum is zero."
    scale = 100 if spec.ratio_scale == "percent" else 1
    q = None if reason else scale * numerator / denominator
    value, precision = (None, "undefined") if q is None else numeric_text(q, xs.floating or ys.floating)
    return MeasurementResult(source_rows=source_rows, eligible=len(selected), filter_unknown=filter_unknown,
                             valid=valid, unknown=unknown, numerator=None, denominator=None, ratio=support,
                             value=value, precision=precision, unit=spec.ratio_scale, limitation=reason), q


def _scalar_result(spec, selected, source_rows, filter_unknown, numeric):
    """Return the published result and its exact ranking key (signed square for Pearson)."""
    if spec.method == "ratio_of_sums":
        return _ratio_result(spec, selected, source_rows, filter_unknown, numeric)
    eligible = len(selected)
    valid = eligible
    unknown = 0
    num = den = reason = None
    unit = "rows"
    floating = False
    q = None
    rounded_root = False
    if spec.method in {"missing_count", "nonmissing_count", "missing_percent"}:
        series = selected[spec.column]
        unknown = int(series.isna().sum())
        valid = eligible - unknown
    if spec.method in {"row_count", "filtered_count", "missing_count", "nonmissing_count"}:
        count = {"missing_count": unknown, "nonmissing_count": valid}.get(spec.method, eligible)
        q = Fraction(count)
    elif spec.method == "missing_percent":
        unit, num, den = "percent", unknown, eligible
    elif spec.event is not None:
        matches = pd.array(outcomes(selected, spec.event), dtype="boolean")
        unknown = int(matches.isna().sum())
        valid = eligible - unknown
        num = int(matches.sum())
        if spec.method == "event_count":
            q = Fraction(num)
        else:
            unit = "percent"
            den = valid if spec.denominator_policy == "known" else eligible
            if unknown and spec.denominator_policy == "all_eligible":
                reason = "Unknown event outcomes prevent an all-eligible rate."
    else:
        unit = "source column units"
        numbers = numeric[spec.column]
        floating = numbers.floating
        if spec.method == "pearson":
            ys = numeric[spec.second_column]
            floating |= ys.floating
            pairs = [(x, y) for x, y in zip(numbers.values, ys.values, strict=True) if x is not None and y is not None]
            valid, unknown = len(pairs), eligible - len(pairs)
            unit = "correlation coefficient"
            q, reason = signed_squared_pearson([x for x, _ in pairs], [y for _, y in pairs])
        else:
            observations = [v for v in numbers.values if v is not None]
            if spec.grouping and spec.grouping.view != "rank" and any(v < 0 for v in observations):
                raise MeasurementError("Contributions require nonnegative source amounts.")
            valid, unknown = len(observations), eligible - len(observations)
            q, rounded_root, reason = univariate(spec.method, observations, 17 if floating else 34)
            if spec.method.startswith("variance_"):
                unit = "squared source column units"
            elif spec.method in {"outlier_count", "outlier_rate"}:
                unit = "rows" if spec.method == "outlier_count" else "percent"
                num = int(q) if q is not None else None
                den = valid if spec.method == "outlier_rate" else None
                floating = False
    if den is not None and not reason:
        if den:
            q = Fraction(100 * num, den)
        else:
            reason = "The denominator is zero."
    rank_key = q
    if spec.method == "pearson" and q is not None:
        magnitude, rounded_root = square_root(abs(q), 17 if floating else 34)
        q = -magnitude if q < 0 else magnitude
    value, precision = (None, "undefined") if q is None else numeric_text(q, floating)
    if rounded_root and not floating:
        precision = "rounded (34 significant digits)"
    return MeasurementResult(source_rows=source_rows, eligible=eligible, filter_unknown=filter_unknown,
                             valid=valid, unknown=unknown, numerator=num, denominator=den, value=value,
                             precision=precision, unit=unit, limitation=reason), rank_key
