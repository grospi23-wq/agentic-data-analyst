"""Model-facing profile serialization. Internal ProfilerReport objects are never altered."""

import json
from typing import Any

CORRELATION_FORMAT = "symmetric_upper_triangle_v1"
GUIDE = ("Pearson matrix is exactly symmetric: each unordered pair appears once, under whichever column comes "
         "first in columns; corr(b,a)=corr(a,b). Diagonal entries (a,a) are computed values. "
         "A pair that is absent was not computed and never means zero.")


def compact_correlations(matrix: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Send each unordered pair once, or return the original matrix unless exact symmetry is established.

    Layout: {"format", "guide", "columns", "values"}. "columns" is the row order. Row `a` in "values" lists only
    columns at or after `a` in that order, including a diagonal entry when computed. An absent pair was
    not computed; it never means zero.
    """
    if not matrix:
        return matrix
    columns = list(matrix)
    position = {column: i for i, column in enumerate(columns)}
    for a, row in matrix.items():
        for b, value in row.items():
            mirror = matrix.get(b, {}).get(a)
            if b not in position or mirror is None or repr(mirror) != repr(value):
                return matrix  # Sparse-by-direction, NaN or sign-of-zero differences: keep the original form.
    values = {a: {b: v for b, v in row.items() if position[b] >= position[a]} for a, row in matrix.items()}
    return {"format": CORRELATION_FORMAT, "guide": GUIDE, "columns": columns,
            "values": {a: row for a, row in values.items() if row}}


def expand_correlations(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Reconstruct the full mirrored matrix from either representation."""
    if not isinstance(payload.get("format"), str):
        return payload
    matrix = {column: {} for column in payload["columns"]}
    for a, row in payload["values"].items():
        for b, value in row.items():
            matrix[a][b] = matrix[b][a] = value
    return matrix


def model_profile(report) -> dict[str, Any]:
    """Profile dump for Analyst and Critic prompts: private samples excluded, correlations compacted."""
    profile = report.model_dump(exclude={"outliers": {"__all__": {"sample_values"}}})
    original = profile["correlations"]
    compact = compact_correlations(original)
    # Adaptive: use the compact form, including its guide, only when it is strictly smaller.
    if compact is not original and len(json.dumps(compact)) < len(json.dumps(original)):
        profile["correlations"] = compact
    return profile
