"""Exact rational intermediates for bounded descriptive statistics."""
from fractions import Fraction
from math import isqrt


def quartile(ordered, quarter):
    pos, remainder = divmod((len(ordered) - 1) * quarter, 4)
    lower = ordered[pos]
    return lower if remainder == 0 else lower + (ordered[pos + 1] - lower) * remainder / 4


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
        q1, q3 = quartile(ordered, 1), quartile(ordered, 3)
        spread = q3 - q1
        if method == "iqr":
            return spread, False, None
        low, high = q1 - 3 * spread / 2, q3 + 3 * spread / 2
        return Fraction(sum(v < low or v > high for v in values)), False, None
    if method in {"sum", "mean"}:
        total = sum(values, Fraction())
        return total if method == "sum" else total / len(values), False, None
    if method in {"min", "max"}:
        return (min(values) if method == "min" else max(values)), False, None
    raise ValueError("Unsupported numeric summary.")
