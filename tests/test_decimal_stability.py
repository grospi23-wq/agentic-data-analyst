"""Numerical regression checks through the mission's Decimal profiling entry point."""
from decimal import Decimal, localcontext

import pandas as pd
import pytest

import missions
from lib.frame_integrity import frame_digest
from schema import SheetAnalysisPlan


async def profile(frame, columns=("rate", "units")):
    plan = SheetAnalysisPlan(sheet_name="Rates", should_profile=True, primary_focus="Rates",
                             id_like_columns=[], excluded_from_profiling=[], correlation_columns=list(columns))
    _, report = await missions._profile_sheet_async(frame, plan)
    return report


def reference(x, y):
    # Independent Pearson identity using raw sums at high decimal precision.
    with localcontext() as ctx:
        ctx.prec = 100
        n = len(x)
        xy = n * sum(a*b for a, b in zip(x, y)) - sum(x)*sum(y)
        xx = n * sum(a*a for a in x) - sum(x)**2
        yy = n * sum(b*b for b in y) - sum(y)**2
        return float(xy / (xx*yy).sqrt())


@pytest.mark.parametrize("digits", [("2", "4", "7"), ("0", "2", "7")])
async def test_pearson_preserves_near_constant_decimal_spacing(digits):
    rates = [Decimal("1.000000000000000" + digit) for digit in digits]
    units = [0, 1, 2]
    frame = pd.DataFrame({"rate": rates, "units": units})
    before = frame_digest(frame)
    report = await profile(frame)
    expected = reference(rates, units)
    assert report.correlations["rate"]["units"] == pytest.approx(expected, abs=2e-15, rel=0)
    assert report.correlations["units"]["rate"] == report.correlations["rate"]["units"]
    assert frame_digest(frame) == before and frame.rate.tolist() == rates


async def test_pairwise_missing_values_and_large_integer_partner():
    rates = [Decimal("1.0000000000000002"), Decimal("1.0000000000000004"), Decimal("1.0000000000000007")]
    units = [2**60+i for i in range(3)]
    frame = pd.DataFrame({"rate": [Decimal("9000"), *rates, None],
                          "units": pd.array([None, *units, 1], dtype="Int64")})
    report = await profile(frame)
    assert report.correlations["rate"]["units"] == pytest.approx(reference(rates, units), abs=2e-15, rel=0)
    assert report.missing_data.total_missing == 2


@pytest.mark.parametrize("units,reason", [([0, 1, None], "constant"), ([None, None, 2], "two")])
async def test_undefined_decimal_pairs_are_omitted_with_reason(units, reason):
    frame = pd.DataFrame({"rate": [Decimal("2.50"), Decimal("2.50"), Decimal("3.75")], "units": units})
    report = await profile(frame)
    assert "units" not in report.correlations.get("rate", {})
    assert "rate" not in report.correlations.get("units", {})
    assert any(reason in note and "rate" in note and "units" in note for note in report.numeric_limitations)


@pytest.mark.parametrize("invalid", [1.0606601717798212, -1.01, float("inf"), float("nan")])
async def test_invalid_computed_coefficients_never_enter_report(monkeypatch, invalid):
    import statistics
    monkeypatch.setattr(statistics, "correlation", lambda x, y: invalid)
    report = await profile(pd.DataFrame({"rate": [Decimal("1.50"), Decimal("2.75")], "units": [2, 3]}))
    assert report.correlations == {"rate": {"rate": 1.0}, "units": {"units": 1.0}}
    assert any("rate / units" in note and "bounds" in note for note in report.numeric_limitations)


async def test_monetary_outliers_keep_original_units_and_missingness():
    amounts = [Decimal("100.25")+i for i in range(20)] + [Decimal("1000.25")]
    units = list(range(len(amounts)))
    frame = pd.DataFrame({"rate": [*amounts, None], "units": [*units, -1]})
    before = frame_digest(frame)
    report = await profile(frame)
    assert report.correlations["rate"]["units"] == pytest.approx(reference(amounts, units), abs=2e-15, rel=0)
    outliers = next(item for item in report.outliers if item.column == "rate")
    assert (outliers.q1, outliers.q3, outliers.sample_values) == (105.25, 115.25, [1000.25])
    assert report.missing_data.column_stats["rate"]["count"] == 1 and frame_digest(frame) == before


async def test_nonfinite_partner_and_disabled_correlation():
    frame = pd.DataFrame({"rate": [Decimal("1.50"), Decimal("2.75")], "units": [float("inf"), 2]})
    report = await profile(frame)
    assert "units" not in report.correlations["rate"]
    assert any("non-finite paired observation" in note for note in report.numeric_limitations)
    plan = SheetAnalysisPlan(sheet_name="Fees", should_profile=True, primary_focus="Fees",
                             id_like_columns=[], excluded_from_profiling=[], correlation_columns=[])
    _, disabled = await missions._profile_sheet_async(frame, plan, correlations_enabled=False)
    assert disabled.correlations == {} and not any("Pearson" in n for n in disabled.numeric_limitations)
