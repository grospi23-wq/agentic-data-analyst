"""
Data Profiling & Statistical Library for Pandas DataFrames.
Provides rich, agent-readable Pydantic models for statistical insights.
"""

import statistics
from decimal import Context, Decimal, localcontext
from itertools import combinations_with_replacement
from math import isfinite
from numbers import Integral
from typing import Any, Dict, List, Literal, cast

import pandas as pd
from pydantic import BaseModel, Field

from lib.population import numeric_profile_column

MIN_OUTLIER_DISTINCT = 20


class OutlierReport(BaseModel):
    """Detailed report for outliers in a specific column."""
    column: str
    outlier_count: int
    outlier_pct: float
    q1: float
    q3: float
    sample_values: List[float]
    severity: Literal["low", "medium", "high"]


class MissingDataReport(BaseModel):
    """Report for missing data across the dataframe."""
    total_missing: int
    column_stats: Dict[str, Dict[str, float]] # {col: {"count": X, "pct": Y}}
    critical_columns: List[str] # Columns with > 50% missing


class ProfilerReport(BaseModel):
    """Consolidated statistical report for an analyst agent."""
    numeric_limitations: list[str] = Field(default_factory=list)
    outliers: List[OutlierReport]
    missing_data: MissingDataReport
    correlations: Dict[str, Dict[str, float]]


def detect_outliers(df: pd.DataFrame, column: str) -> OutlierReport:
    """Detect outliers using IQR and return a structured report."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found")
    
    col_data = df[column].dropna()
    
    # Cast to Any to bypass Pandas return type ambiguity (Series | float)
    q1_raw = col_data.quantile(0.25)
    q3_raw = col_data.quantile(0.75)
    
    q1 = float(cast(Any, q1_raw))
    q3 = float(cast(Any, q3_raw))
    iqr = q3 - q1
    
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    # Filtering outliers
    outliers = col_data[(col_data < lower_bound) | (col_data > upper_bound)]
    count = int(len(outliers))
    pct = (count / len(df)) * 100
    
    severity: Literal["low", "medium", "high"] = "low"
    if pct > 10:
        severity = "high"
    elif pct > 5:
        severity = "medium"
        
    # Direct slicing [:5] is compatible with both ndarray and Series
    # This avoids the 'iloc is unknown' error while maintaining type safety for Pydantic
    sample_values = [float(x) for x in outliers[:5].tolist()]

    return OutlierReport(
        column=column,
        outlier_count=count,
        outlier_pct=round(pct, 2),
        q1=round(q1, 2),
        q3=round(q3, 2),
        sample_values=sample_values,
        severity=severity
    )


def _unit_interval(values):
    """Subtract the paired minimum in native precision before projecting the variation to floats."""
    exact = []
    for value in values:
        if isinstance(value, Integral):
            value = int(value)
        if not isinstance(value, (Decimal, int, float)):
            raise ValueError("unsupported numeric partner")
        number = Decimal(value) if not isinstance(value, float) else Decimal.from_float(value)
        if not number.is_finite():
            raise ValueError("non-finite paired observation")
        exact.append(number)
    low, high = min(exact), max(exact)
    if low == high:
        raise ValueError("constant on the paired observations")
    with localcontext(Context(prec=40)):
        span = high - low
        return [float((value - low) / span) for value in exact]


def _correlations(projected, original, decimals, requested, limitations):
    numeric = projected.select_dtypes(include=["number", "bool"], exclude=["timedelta"])
    columns = list(numeric) if requested is None else [c for c in dict.fromkeys(requested) if c in numeric]
    if requested is not None and len(columns) < 2:
        return {}
    ordinary = [c for c in columns if c not in decimals]
    baseline = numeric[ordinary].corr()
    result = {c: {} for c in columns}
    for a, b in combinations_with_replacement(columns, 2):
        try:
            if a in decimals or b in decimals:
                x, y = original[a], original[b]
                present = x.notna() & y.notna()
                if present.sum() < 2:
                    raise ValueError("fewer than two paired observations")
                left = _unit_interval(x[present].tolist())
                value = 1.0 if a == b else statistics.correlation(left, _unit_interval(y[present].tolist()))
            else:
                value = baseline.at[a, b]
            if not isfinite(value) or not -1 <= value <= 1:
                raise ValueError("undefined, non-finite or outside the Pearson bounds")
        except ValueError as exc:
            limitations.append(f"{a} / {b}: Pearson correlation omitted ({exc}).")
            continue
        result[a][b] = result[b][a] = value
    return {column: row for column, row in result.items() if row}


def get_full_profile(df: pd.DataFrame, skip_discrete_outliers: bool = True, *,
                     correlation_columns: list[str] | None = None,
                     excluded_columns: list[str] | None = None) -> ProfilerReport:
    """Run a comprehensive profiling suite and return a structured report."""
    
    if len(df) == 0:
        return ProfilerReport(outliers=[], correlations={}, missing_data=MissingDataReport(
            total_missing=0, column_stats={str(col): {"count": 0} for col in df.columns}, critical_columns=[]))

    # Numerical exclusions never narrow the source frame used for missingness.
    projected = df.drop(columns=excluded_columns or [], errors="ignore")
    limitations = []
    decimals = set()
    for col, dtype in projected.dtypes.items():
        if pd.api.types.is_object_dtype(dtype):
            numeric = numeric_profile_column(df[col], limitations)
            if pd.api.types.is_numeric_dtype(numeric):
                projected[col] = numeric
                if any(isinstance(value, Decimal) for value in df[col]):
                    decimals.add(col)

    # 1. Analyze Outliers (Bug #3 Fix: Filtering low-cardinality numeric columns)
    outlier_reports = []
    numeric_cols = projected.select_dtypes(include=['number'], exclude=['timedelta']).columns
    for col in numeric_cols:
        # Skip columns like status codes where IQR is meaningless
        if skip_discrete_outliers and int(cast(Any, projected[col].nunique())) < MIN_OUTLIER_DISTINCT:
            continue
        outlier_reports.append(detect_outliers(projected, col))
        
    # 2. Analyze Missing Data (Hardened for strict type checkers)
    missing_counts = df.isnull().sum()
    missing_pcts = (missing_counts / len(df)) * 100
    
    # Using cast(Any, ...) to resolve ambiguity between Series and Scalar values
    col_stats = {
        str(col): {
            "count": float(int(cast(Any, missing_counts[col]))),
            "pct": float(round(cast(Any, missing_pcts[col]), 2))
        }
        for col in df.columns
    }
    
    # Type-safe list comprehension for critical columns
    critical = [
        str(col) for col, pct in missing_pcts.items() 
        if float(cast(Any, pct)) > 50
    ]
    
    missing_report = MissingDataReport(
        total_missing=int(cast(Any, missing_counts.sum())),
        column_stats=col_stats,
        critical_columns=critical
    )
    
    corr_matrix = _correlations(projected, df, decimals, correlation_columns, limitations)
    
    return ProfilerReport(
        outliers=outlier_reports,
        missing_data=missing_report,
        correlations=corr_matrix,
        numeric_limitations=limitations,
    )


__all__ = [
    "ProfilerReport",
    "OutlierReport",
    "MissingDataReport",
    "get_full_profile",
    "detect_outliers",
]
