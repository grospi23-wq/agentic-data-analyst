"""Numeric bounds shared by CSV ingestion and verified measurement operands."""
from decimal import Decimal
import math

DIGIT_LIMIT = 512


def decimal_in_bounds(value: Decimal) -> bool:
    parts = value.as_tuple()
    return (value.is_finite() and len(parts.digits) <= DIGIT_LIMIT and isinstance(parts.exponent, int)
            and abs(parts.exponent) <= DIGIT_LIMIT and value.adjusted() < DIGIT_LIMIT)


def display_float(value: Decimal) -> float | None:
    """Check decimal display compatibility, without claiming exact binary representation."""
    number = float(value)
    return number if math.isfinite(number) and Decimal(str(number)) == value else None
