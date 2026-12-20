"""
Data Profiling & Statistical Library for Pandas DataFrames.
Provides rich, agent-readable Pydantic models for statistical insights aligned
with the verified descriptive statistics engine.
"""

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import combinations_with_replacement
from math import isfinite, sqrt
from numbers import Integral
import statistics
from sys import float_info
from typing import Any, Dict, List, Literal, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from lib.descriptive_statistics import (
    _to_fraction, signed_squared_pearson, sorted_outlier_bounds, square_root,
)
from lib.numeric_literals import DIGIT_LIMIT
from lib.population import numeric_profile_column

# Tukey 1.5*IQR fences require at least 4 valid observations and at least 2 distinct values (non-constant).
MIN_OUTLIER_OBSERVATIONS = 4
MIN_OUTLIER_DISTINCT = 2
_CORR_ULP_TOL = 16 * float_info.epsilon
_EXACT_SUBTRACT_PREC = 2 * DIGIT_LIMIT + 192


def is_outlier_eligible(valid_count: int, distinct_count: int) -> bool:
    """Return whether a numeric column can mathematically exhibit Tukey 1.5*IQR outliers."""
    return valid_count >= MIN_OUTLIER_OBSERVATIONS and distinct_count >= MIN_OUTLIER_DISTINCT


class OutlierReport(BaseModel):
    """Detailed report for outliers in a specific column."""
    model_config = ConfigDict(allow_inf_nan=False)
    column: str
    outlier_count: int
    valid_count: int
    outlier_pct: float
    q1: float
    q3: float
    sample_values: List[float]
    severity: Literal["low", "medium", "high"]


class MissingDataReport(BaseModel):
    """Report for missing data across the dataframe."""
    total_missing: int
    column_stats: Dict[str, Dict[str, float]]  # {col: {"count": X, "pct": Y}}
    critical_columns: List[str]  # Columns with > 50% missing


class ProfilerReport(BaseModel):
    """Consolidated statistical report for an analyst agent."""
    numeric_limitations: list[str] = Field(default_factory=list)
    outliers: List[OutlierReport]
    missing_data: MissingDataReport
    correlations: Dict[str, Dict[str, float]]


@dataclass(frozen=True)
class ColumnProfileAssessment:
    """Shared numeric profiling eligibility and metadata for one column."""
    eligible: bool
    kind: Literal["integer", "float", "decimal", "mixed_float", "nonfinite", "boolean", "temporal", "empty", "other"]
    valid_count: int = 0
    distinct_count: int = 0
    needs_exact_shift: bool = False
    large_integer: bool = False
    has_missing: bool = False
    has_nonfinite: bool = False
    omission_reason: str | None = None
    auto_note: str | None = None
    approx_note: str | None = None
    projected: pd.Series | None = None

    @property
    def outlier_eligible(self) -> bool:
        return self.eligible and is_outlier_eligible(self.valid_count, self.distinct_count)


def _append_unique(notes: list[str], note: str | None) -> None:
    if note and note not in notes:
        notes.append(note)


def _is_nonfinite_scalar(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, Decimal):
        return not value.is_qnan() and not value.is_finite()
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return not pd.isna(number) and not isfinite(number)
    return False


def _is_temporal_dtype(dtype: Any) -> bool:
    return (
        isinstance(dtype, (pd.DatetimeTZDtype, pd.PeriodDtype))
        or pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
    )


def assess_profile_column(series: pd.Series) -> ColumnProfileAssessment:
    """Evaluate numeric profiling eligibility using one contract shared by discovery and profiling."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return ColumnProfileAssessment(False, "boolean", omission_reason="Boolean columns are excluded from numeric profiling")
    if _is_temporal_dtype(dtype):
        return ColumnProfileAssessment(False, "temporal", omission_reason="temporal columns are excluded from numeric profiling")
    if pd.api.types.is_complex_dtype(dtype):
        return ColumnProfileAssessment(False, "other", omission_reason="complex numbers are unsupported for numeric profiling")
    if isinstance(dtype, pd.CategoricalDtype):
        return ColumnProfileAssessment(False, "other", omission_reason="categorical columns are excluded from numeric profiling")

    if pd.api.types.is_integer_dtype(dtype):
        present = series.dropna()
        valid_count = len(present)
        if valid_count == 0:
            return ColumnProfileAssessment(False, "empty", omission_reason="no valid numeric observations")
        arr = present.to_numpy(copy=False)
        low, high = int(arr.min()), int(arr.max())
        max_abs = max(abs(low), abs(high))
        span = high - low
        large_int = low < -(2**53) or high > 2**53
        needs_shift = large_int or (span > 0 and span * 1_000_000 < max_abs)
        return ColumnProfileAssessment(
            eligible=True, kind="integer", valid_count=valid_count, distinct_count=int(present.nunique()),
            needs_exact_shift=needs_shift, large_integer=large_int, has_missing=valid_count < len(series),
            projected=series,
        )

    if pd.api.types.is_float_dtype(dtype):
        if isinstance(dtype, np.dtype) and dtype.itemsize > 8:
            return ColumnProfileAssessment(
                False, "other",
                omission_reason="extended floating types are unsupported for numeric profiling",
                auto_note=f"{series.name}: numeric profiling omitted (extended floating types are unsupported).",
            )
        present = series.dropna()
        valid_count = len(present)
        if valid_count == 0:
            return ColumnProfileAssessment(False, "empty", omission_reason="no valid numeric observations")
        arr = present.to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(arr).all():
            return ColumnProfileAssessment(
                False, "nonfinite", has_missing=valid_count < len(series), has_nonfinite=True,
                omission_reason="non-finite numeric observations",
            )
        low, high = float(arr.min()), float(arr.max())
        max_abs = max(abs(low), abs(high))
        nonzero = arr[arr != 0.0]
        min_nonzero = float(np.abs(nonzero).min()) if len(nonzero) else 0.0
        span = high - low
        max_mag = float_info.max ** 0.25 / (4 * max(1, valid_count) ** 0.5)
        min_mag = float_info.min ** 0.25
        needs_shift = (
            not isfinite(span)
            or max_abs > max_mag
            or (min_nonzero > 0.0 and min_nonzero < min_mag)
            or (span > 0.0 and span < 1e-6 * max_abs)
        )
        return ColumnProfileAssessment(
            eligible=True, kind="float", valid_count=valid_count, distinct_count=int(present.nunique()),
            needs_exact_shift=needs_shift, has_missing=valid_count < len(series), projected=series,
        )

    if pd.api.types.is_object_dtype(dtype):
        has_decimal = any(isinstance(x, Decimal) for x in series)
        if has_decimal:
            notes: list[str] = []
            projected = numeric_profile_column(series, notes)
            if not pd.api.types.is_numeric_dtype(projected):
                if not notes:
                    return ColumnProfileAssessment(False, "empty", omission_reason="no valid numeric observations")
                has_inf = any(isinstance(x, Decimal) and not x.is_qnan() and not x.is_finite() for x in series)
                detail = notes[0].split("(", 1)[-1].rstrip(").") if "(" in notes[0] else notes[0].split(": ", 1)[-1].rstrip(".")
                return ColumnProfileAssessment(
                    False, "nonfinite" if has_inf else "other", has_nonfinite=has_inf,
                    omission_reason=detail, auto_note=notes[0],
                )
            valid_values = [v for v in series if isinstance(v, Decimal) and not v.is_qnan()]
            if not valid_values:
                return ColumnProfileAssessment(False, "empty", omission_reason="no valid numeric observations")
            return ColumnProfileAssessment(
                eligible=True, kind="decimal", valid_count=len(valid_values), distinct_count=len(set(valid_values)),
                needs_exact_shift=True, has_missing=len(valid_values) < len(series),
                approx_note=notes[0] if notes else None, projected=projected,
            )

        present = series.dropna()
        if present.empty:
            return ColumnProfileAssessment(False, "empty", omission_reason="no valid numeric observations")
        inferred = pd.api.types.infer_dtype(present, skipna=True)
        if inferred == "mixed-integer-float":
            notes = []
            projected = numeric_profile_column(series, notes)
            if not pd.api.types.is_numeric_dtype(projected):
                has_inf = any(_is_nonfinite_scalar(v) for v in present)
                reason = "non-finite numeric observations" if has_inf else "mixed numeric statistics omitted to preserve integer precision"
                return ColumnProfileAssessment(
                    False, "nonfinite" if has_inf else "other", has_nonfinite=has_inf,
                    omission_reason=reason, auto_note=notes[0] if notes else None,
                )
            valid_values = [v.item() if isinstance(v, np.generic) else v for v in present]
            return ColumnProfileAssessment(
                eligible=True, kind="mixed_float", valid_count=len(valid_values), distinct_count=len(set(valid_values)),
                needs_exact_shift=True, has_missing=len(valid_values) < len(series), projected=projected,
            )
        if inferred == "floating":
            valid_values = [float(v) for v in present]
            if not all(isfinite(v) for v in valid_values):
                return ColumnProfileAssessment(
                    False, "nonfinite", has_missing=len(valid_values) < len(series), has_nonfinite=True,
                    omission_reason="non-finite numeric observations",
                )
            return ColumnProfileAssessment(
                eligible=True, kind="float", valid_count=len(valid_values), distinct_count=len(set(valid_values)),
                needs_exact_shift=True, has_missing=len(valid_values) < len(series),
                projected=pd.to_numeric(series),
            )
        if inferred == "integer":
            note = (f"{series.name}: integers exceed native storage. Use verified measurements for exact "
                    "summaries. Numeric profiling is unavailable.")
            return ColumnProfileAssessment(
                False, "other",
                omission_reason="integers exceed native storage; use verified measurements for exact summaries",
                auto_note=note,
            )
        if inferred == "boolean":
            return ColumnProfileAssessment(False, "boolean", omission_reason="Boolean columns are excluded from numeric profiling")
        if inferred in {"datetime", "datetime64", "date", "time", "timedelta", "timedelta64", "period"}:
            return ColumnProfileAssessment(False, "temporal", omission_reason="temporal columns are excluded from numeric profiling")

    return ColumnProfileAssessment(False, "other", omission_reason="non-numeric column is excluded from numeric profiling")


def _extract_valid_values(series: pd.Series, assessment: ColumnProfileAssessment) -> tuple[Any, Any]:
    """Return (original_order_values, sorted_values) using native arrays where safe."""
    if assessment.kind == "integer":
        arr = series.dropna().to_numpy(copy=False)
        return arr, np.sort(arr)
    if assessment.kind == "float":
        if pd.api.types.is_float_dtype(series.dtype):
            arr = series.dropna().to_numpy(dtype=np.float64, copy=False)
        else:
            arr = np.array([float(v) for v in series.dropna()], dtype=np.float64)
        return arr, np.sort(arr)
    if assessment.kind == "decimal":
        values = [v for v in series if isinstance(v, Decimal) and not v.is_qnan()]
        return values, sorted(values)
    values = [v.item() if isinstance(v, np.generic) else v for v in series.dropna()]
    return values, sorted(values)


def _format_outlier_pct(count: int, valid_count: int) -> float:
    if count == 0:
        return 0.0
    pct = float(Fraction(100 * count, valid_count))
    return round(pct, 2) if pct >= 0.01 else float(f"{pct:.2g}")


def _outlier_report_from_assessment(series: pd.Series, column: str, assessment: ColumnProfileAssessment) -> OutlierReport:
    if not assessment.eligible:
        reason = assessment.omission_reason or "column is ineligible for numeric outlier detection"
        raise ValueError(f"Column '{column}' cannot be analyzed for outliers ({reason}).")
    original_vals, ordered = _extract_valid_values(series, assessment)
    valid_count = len(ordered)
    if valid_count == 0:
        raise ValueError(f"Column '{column}' has no valid numeric observations.")

    q1, q3, low_count, high_start = sorted_outlier_bounds(ordered)
    count = low_count + (valid_count - high_start)
    pct_exact = Fraction(100 * count, valid_count)
    if pct_exact > 10:
        severity: Literal["low", "medium", "high"] = "high"
    elif pct_exact > 5:
        severity = "medium"
    else:
        severity = "low"

    q1_float, q3_float = float(q1), float(q3)
    if not (isfinite(q1_float) and isfinite(q3_float)):
        raise ValueError(f"Column '{column}' quartiles exceed finite binary64 display range.")

    sample_values: List[float] = []
    if count > 0:
        low_cut = ordered[low_count - 1] if low_count > 0 else None
        high_cut = ordered[high_start] if high_start < valid_count else None
        if isinstance(original_vals, np.ndarray):
            mask = np.zeros(valid_count, dtype=bool)
            if low_cut is not None:
                mask |= original_vals <= low_cut
            if high_cut is not None:
                mask |= original_vals >= high_cut
            sample_values = [float(x) for x in original_vals[mask][:5].tolist()]
        else:
            for value in original_vals:
                if (low_cut is not None and value <= low_cut) or (high_cut is not None and value >= high_cut):
                    sample_values.append(float(value))
                    if len(sample_values) == 5:
                        break
        if not all(isfinite(v) for v in sample_values):
            raise ValueError(f"Column '{column}' outlier samples exceed finite binary64 display range.")

    return OutlierReport(
        column=column,
        outlier_count=count,
        valid_count=valid_count,
        outlier_pct=_format_outlier_pct(count, valid_count),
        q1=q1_float,
        q3=q3_float,
        sample_values=sample_values,
        severity=severity,
    )


def detect_outliers(df: pd.DataFrame, column: str) -> OutlierReport:
    """Detect outliers using exact Tukey 1.5*IQR fences over valid observations."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found")
    series = df[column]
    return _outlier_report_from_assessment(series, column, assess_profile_column(series))


def _unit_interval(values: list[Any]) -> list[float]:
    """Subtract the paired minimum in exact precision before projecting variation to binary64."""
    exact: list[Decimal | int] = []
    all_ints = True
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("Boolean columns are excluded from Pearson correlation")
        if isinstance(value, Integral):
            exact.append(int(value))
            continue
        all_ints = False
        if isinstance(value, Decimal):
            if value.is_qnan() or not value.is_finite():
                raise ValueError("non-finite paired observation")
            exact.append(value)
        elif isinstance(value, (float, np.floating)):
            if isinstance(value, np.floating) and value.dtype.itemsize > 8:
                raise ValueError("extended floating types are unsupported")
            number = float(value)
            if not isfinite(number):
                raise ValueError("non-finite paired observation")
            exact.append(Decimal.from_float(number))
        else:
            raise ValueError("unsupported numeric partner")

    if all_ints:
        ints = cast(list[int], exact)
        low_i, high_i = min(ints), max(ints)
        if low_i == high_i:
            raise ValueError("constant on the paired observations")
        span_i = high_i - low_i
        with localcontext(Context(prec=40)):
            denom = Decimal(span_i)
            return [float(Decimal(v - low_i) / denom) for v in ints]

    decimals = [Decimal(v) if isinstance(v, int) else v for v in exact]
    low_d, high_d = min(decimals), max(decimals)
    if low_d == high_d:
        raise ValueError("constant on the paired observations")
    with localcontext(Context(prec=_EXACT_SUBTRACT_PREC)):
        span_d = high_d - low_d
        shifted = [v - low_d for v in decimals]
    with localcontext(Context(prec=40)):
        return [float(offset / span_d) for offset in shifted]


def _vectorized_scaled_corr(xa: np.ndarray, ya: np.ndarray) -> float | None:
    """Fast shift-and-scale float64 correlation for well-conditioned large arrays; None triggers exact fallback."""
    low_x, high_x = float(xa.min()), float(xa.max())
    low_y, high_y = float(ya.min()), float(ya.max())
    if low_x == high_x or low_y == high_y:
        raise ValueError("constant on the paired observations")
    span_x, span_y = high_x - low_x, high_y - low_y
    max_x, max_y = max(abs(low_x), abs(high_x)), max(abs(low_y), abs(high_y))
    if (not isfinite(span_x) or not isfinite(span_y)
            or span_x < 1e-6 * max_x or span_y < 1e-6 * max_y):
        return None
    ux = (xa - low_x) / span_x
    uy = (ya - low_y) / span_y
    dx = ux - ux.mean()
    dy = uy - uy.mean()
    denom = sqrt(float(np.dot(dx, dx)) * float(np.dot(dy, dy)))
    if denom == 0.0 or not isfinite(denom):
        raise ValueError("constant on the paired observations")
    return float(np.dot(dx, dy)) / denom


def _pair_has_nonfinite(x: pd.Series, y: pd.Series) -> bool:
    present = x.notna() & y.notna()
    if not present.any():
        return False
    for series in (x[present], y[present]):
        if pd.api.types.is_float_dtype(series.dtype):
            arr = series.to_numpy(dtype=np.float64, copy=False)
            if not np.isfinite(arr).all():
                return True
        elif pd.api.types.is_object_dtype(series.dtype):
            if any(_is_nonfinite_scalar(v) for v in series):
                return True
    return False


def _verified_pearson_fallback(x_values: list[Any], y_values: list[Any]) -> float:
    """Recompute a tiny ULP-overshoot pair with the verified exact rational Pearson engine."""
    xs = [_to_fraction(v) for v in x_values]
    ys = [_to_fraction(v) for v in y_values]
    signed_r2, reason = signed_squared_pearson(xs, ys)
    if signed_r2 is None:
        raise ValueError(reason or "undefined Pearson correlation")
    magnitude, _ = square_root(abs(signed_r2), 17)
    return float(-magnitude if signed_r2 < 0 else magnitude)


def _validate_pearson(value: float, x: pd.Series, y: pd.Series) -> float:
    if isfinite(value) and -1.0 <= value <= 1.0:
        return value
    if isfinite(value) and 1.0 < abs(value) <= 1.0 + _CORR_ULP_TOL:
        present = x.notna() & y.notna()
        value = _verified_pearson_fallback(x[present].tolist(), y[present].tolist())
        if isfinite(value) and -1.0 <= value <= 1.0:
            return value
    raise ValueError("undefined, non-finite or outside the Pearson bounds")


def _correlations(
    original: pd.DataFrame,
    assessments: dict[str, ColumnProfileAssessment],
    requested: list[str] | None,
    excluded: set[str],
    repeated: set[str],
    limitations: list[str],
) -> Dict[str, Dict[str, float]]:
    if requested is not None and len(requested) == 0:
        return {}

    if requested is None:
        columns = [
            col for col, item in assessments.items()
            if col not in excluded and col not in repeated and (item.eligible or item.has_nonfinite)
        ]
    else:
        columns = []
        for col in dict.fromkeys(requested):
            if col not in original.columns:
                _append_unique(limitations, f"{col}: Pearson correlation omitted (column not found).")
                continue
            if col in excluded:
                _append_unique(limitations, f"{col}: Pearson correlation omitted (column excluded from numerical profiling).")
                continue
            if col in repeated:
                continue  # Fan-out omission is already disclosed once per repeated column.
            item = assessments[col]
            if item.eligible or item.has_nonfinite:
                columns.append(col)
            else:
                reason = item.omission_reason or "column is ineligible for Pearson correlation"
                _append_unique(limitations, f"{col}: Pearson correlation omitted ({reason}).")
        if len(columns) < 2:
            return {}

    if not columns:
        return {}

    fast_ordinary = [
        c for c in columns
        if assessments[c].eligible and assessments[c].kind in {"integer", "float"}
        and not assessments[c].needs_exact_shift and not assessments[c].has_missing
    ]
    baseline = None
    if len(fast_ordinary) >= 2:
        fast_frame = pd.DataFrame(
            {c: cast(pd.Series, assessments[c].projected) for c in fast_ordinary},
            index=original.index,
        )
        baseline = fast_frame.corr()

    used_columns: set[str] = set()
    result: Dict[str, Dict[str, float]] = {c: {} for c in columns}
    for a, b in combinations_with_replacement(columns, 2):
        item_a, item_b = assessments[a], assessments[b]
        try:
            if item_a.has_nonfinite or item_b.has_nonfinite:
                if _pair_has_nonfinite(original[a], original[b]):
                    raise ValueError("non-finite paired observation")
                raise ValueError("non-finite column observation")
            if baseline is not None and a in fast_ordinary and b in fast_ordinary:
                value = float(baseline.at[a, b])
                if not isfinite(value):
                    raise ValueError("undefined, non-finite or outside the Pearson bounds")
            else:
                x, y = original[a], original[b]
                present = x.notna() & y.notna()
                n_pairs = int(present.sum())
                if n_pairs < 2:
                    raise ValueError("fewer than two paired observations")
                used_fast = False
                value = 0.0
                if (n_pairs > 256 and item_a.kind in {"integer", "float"} and item_b.kind in {"integer", "float"}
                        and not item_a.needs_exact_shift and not item_b.needs_exact_shift):
                    xa = x[present].to_numpy(dtype=np.float64, copy=False)
                    ya = y[present].to_numpy(dtype=np.float64, copy=False)
                    fast_val = _vectorized_scaled_corr(xa, ya)
                    if fast_val is not None:
                        value = 1.0 if a == b else fast_val
                        used_fast = True
                if not used_fast:
                    left = _unit_interval(x[present].tolist())
                    value = 1.0 if a == b else statistics.correlation(left, _unit_interval(y[present].tolist()))
            value = _validate_pearson(value, original[a], original[b])
        except ValueError as exc:
            _append_unique(limitations, f"{a} / {b}: Pearson correlation omitted ({exc}).")
            continue
        used_columns.add(a)
        used_columns.add(b)
        result[a][b] = result[b][a] = value

    for col in used_columns:
        _append_unique(limitations, assessments[col].approx_note)

    return {column: row for column, row in result.items() if row}


def get_full_profile(
    df: pd.DataFrame,
    skip_discrete_outliers: bool = True,
    *,
    outlier_columns: list[str] | None = None,
    correlation_columns: list[str] | None = None,
    excluded_columns: list[str] | None = None,
    repeated_columns: set[str] | list[str] | None = None,
) -> ProfilerReport:
    """Run a comprehensive profiling suite aligned with the verified measurement contract."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    if len(df) == 0:
        return ProfilerReport(
            outliers=[],
            correlations={},
            missing_data=MissingDataReport(
                total_missing=0,
                column_stats={str(col): {"count": 0} for col in df.columns},
                critical_columns=[],
            ),
        )

    excluded = set(excluded_columns or [])
    repeated = set(repeated_columns or [])
    limitations: list[str] = []

    # Assess non-excluded columns once. Missingness still covers every column.
    explicit_targets = set(outlier_columns or []) | set(correlation_columns or [])
    assessments: dict[str, ColumnProfileAssessment] = {}
    for col in df.columns:
        if col in excluded:
            continue
        item = assess_profile_column(df[col])
        if col in repeated:
            if item.eligible or item.has_nonfinite or col in explicit_targets:
                _append_unique(
                    limitations,
                    f"{col}: numerical profiling omitted because join fan-out repeats source rows; "
                    "profile the original source table.",
                )
            continue
        assessments[col] = item
        if item.auto_note:
            _append_unique(limitations, item.auto_note)

    # 1. Analyze Outliers using exact Tukey 1.5*IQR fences over valid observations.
    outlier_reports: List[OutlierReport] = []
    if outlier_columns is None:
        for col, item in assessments.items():
            if item.has_nonfinite:
                _append_unique(limitations, f"{col}: outlier analysis omitted (non-finite numeric observations).")
                continue
            if not item.eligible:
                continue
            if skip_discrete_outliers and not item.outlier_eligible:
                continue
            outlier_reports.append(_outlier_report_from_assessment(df[col], col, item))
            _append_unique(limitations, item.approx_note)
            if item.large_integer:
                _append_unique(
                    limitations,
                    f"{col}: integers exceed exact binary64 precision; displayed quartile and sample floats "
                    "are approximate while outlier counts preserve integer precision.",
                )
    else:
        for col in dict.fromkeys(outlier_columns):
            if col not in df.columns:
                _append_unique(limitations, f"{col}: outlier analysis omitted (column not found).")
                continue
            if col in excluded:
                _append_unique(limitations, f"{col}: outlier analysis omitted (column excluded from numerical profiling).")
                continue
            if col in repeated:
                continue  # Fan-out omission is already disclosed.
            item = assessments[col]
            if not item.eligible:
                reason = item.omission_reason or "column is ineligible for outlier analysis"
                _append_unique(limitations, f"{col}: outlier analysis omitted ({reason}).")
                continue
            outlier_reports.append(_outlier_report_from_assessment(df[col], col, item))
            _append_unique(limitations, item.approx_note)
            if item.large_integer:
                _append_unique(
                    limitations,
                    f"{col}: integers exceed exact binary64 precision; displayed quartile and sample floats "
                    "are approximate while outlier counts preserve integer precision.",
                )

    # 2. Analyze Missing Data (covers every column of df regardless of numerical exclusions).
    missing_counts = df.isnull().sum()
    missing_pcts = (missing_counts / len(df)) * 100
    col_stats = {
        str(col): {
            "count": float(int(cast(Any, missing_counts[col]))),
            "pct": float(round(cast(Any, missing_pcts[col]), 2)),
        }
        for col in df.columns
    }
    critical = [
        str(col) for col, pct in missing_pcts.items()
        if float(cast(Any, pct)) > 50
    ]
    missing_report = MissingDataReport(
        total_missing=int(cast(Any, missing_counts.sum())),
        column_stats=col_stats,
        critical_columns=critical,
    )

    # 3. Analyze Pearson Correlations (real numeric only; Booleans excluded).
    corr_matrix = _correlations(df, assessments, correlation_columns, excluded, repeated, limitations)

    return ProfilerReport(
        outliers=outlier_reports,
        missing_data=missing_report,
        correlations=corr_matrix,
        numeric_limitations=limitations,
    )


__all__ = [
    "MIN_OUTLIER_OBSERVATIONS",
    "MIN_OUTLIER_DISTINCT",
    "is_outlier_eligible",
    "ColumnProfileAssessment",
    "assess_profile_column",
    "ProfilerReport",
    "OutlierReport",
    "MissingDataReport",
    "get_full_profile",
    "detect_outliers",
]
