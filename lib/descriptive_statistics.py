"""Exact rational intermediates for bounded descriptive statistics."""
from fractions import Fraction
from math import isqrt


def _to_fraction(value):
    if isinstance(value, Fraction):
        return value
    if hasattr(value, "item"):
        value = value.item()
    return Fraction(value)


def quartile(ordered, quarter):
    pos, remainder = divmod((len(ordered) - 1) * quarter, 4)
    lower = _to_fraction(ordered[pos])
    if remainder == 0:
        return lower
    return lower + (_to_fraction(ordered[pos + 1]) - lower) * remainder / 4


def quartiles_and_fences(ordered):
    """Return exact rational (q1, q3, low, high) from a nonempty sorted sequence.

    Only the boundary elements needed for inclusive linear interpolation are converted to Fraction.
    """
    q1, q3 = quartile(ordered, 1), quartile(ordered, 3)
    spread = q3 - q1
    return q1, q3, q1 - 3 * spread / 2, q3 + 3 * spread / 2


def sorted_outlier_bounds(ordered):
    """Return exact (q1, q3, low_count, high_start) for a nonempty sorted sequence.

    Uses O(log n) Fraction comparisons against the exact Tukey 1.5*IQR fences,
    matching univariate('outlier_count', ...) bit-for-bit without O(n) Fraction allocation.
    """
    q1, q3, low, high = quartiles_and_fences(ordered)
    n = len(ordered)
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if _to_fraction(ordered[mid]) < low:
            lo = mid + 1
        else:
            hi = mid
    low_count = lo
    lo, hi = low_count, n
    while lo < hi:
        mid = (lo + hi) // 2
        if _to_fraction(ordered[mid]) <= high:
            lo = mid + 1
        else:
            hi = mid
    return q1, q3, low_count, lo


def square_root(q, precision):
    """Round an irrational root once, by comparing exact squares to the half-unit boundary."""
    a, b = q.numerator, q.denominator
    na, nb = isqrt(a), isqrt(b)
    if na * na == a and nb * nb == b:
        return Fraction(na, nb), False
    exponent = len(str(a)) - len(str(b))
    if q < Fraction(10) ** exponent:
        exponent -= 1
    unit = Fraction(10) ** (exponent // 2 - precision + 1)
    scaled = q / (unit * unit)
    a, b = scaled.numerator, scaled.denominator
    lower = isqrt(a // b)
    midpoint = b * (2 * lower + 1) ** 2
    upper = 4 * a > midpoint or (4 * a == midpoint and lower % 2)
    return (lower + int(upper)) * unit, True


def centered(values):
    mean = sum(values, Fraction()) / len(values)
    return [v - mean for v in values]


def signed_squared_pearson(xs, ys):
    """Return r * abs(r), an exact rational that orders coefficients before rounding."""
    if len(xs) < 2:
        return None, "Pearson correlation requires at least two paired observations."
    x, y = centered(xs), centered(ys)
    ss = sum(v*v for v in x) * sum(v*v for v in y)
    if not ss:
        return None, "Pearson correlation is undefined for a constant paired column."
    cross = sum(a*b for a, b in zip(x, y))
    squared = cross * cross / ss
    if squared > 1:
        raise ArithmeticError("Invalid exact Pearson coefficient.")
    return (-squared if cross < 0 else squared), None


def univariate(method, values, precision):
    """Return a rational value, an irrational-root rounding flag and any undefined reason.

    For outlier rates the value here is the positive count; the caller attaches the denominator.
    """
    if not values:
        return None, False, "No valid numeric observations."
    if method.startswith(("variance_", "std_")):
        divisor = len(values) - int(method.endswith("_sample"))
        if not divisor:
            return None, False, "Sample dispersion requires at least two valid observations."
        variance = sum(v*v for v in centered(values)) / divisor
        if method.startswith("std_"):
            root, rounded = square_root(variance, precision)
            return root, rounded, None
        return variance, False, None
    if method in {"median", "q1", "q3", "iqr", "outlier_count", "outlier_rate"}:
        ordered = sorted(values)
        if method in {"q1", "median", "q3"}:
            return quartile(ordered, {"q1": 1, "median": 2, "q3": 3}[method]), False, None
        q1, q3, low, high = quartiles_and_fences(ordered)
        if method == "iqr":
            return q3 - q1, False, None
        return Fraction(sum(v < low or v > high for v in values)), False, None
    if method in {"sum", "mean"}:
        total = sum(values, Fraction())
        return total if method == "sum" else total / len(values), False, None
    if method in {"min", "max"}:
        return (min(values) if method == "min" else max(values)), False, None
    raise ValueError("Unsupported numeric summary.")
