"""Deterministic WP03 regression tests for statistical correctness across discovery, profiling, and measurements."""

from decimal import Decimal
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

import missions
from generated_modules.data_profiler import detect_outliers, get_full_profile
from lib.data_discovery_lib import _create_sheet_metadata, load_file_discovery
from lib.frame_integrity import frame_digest
from lib.joins import JoinInstruction, run_join_plan
from lib.measurements import MeasurementSpec, calculate
from lib.profile_payload import model_profile
from schema import SheetAnalysisPlan
from test_mission_reliability import draft_for, runtime  # noqa: F401
from test_scalar_measurements import measure


def _stat(frame, method, **fields):
    return calculate(MeasurementSpec.model_validate({"table": "T", "method": method, **fields}), frame)


# ---------------------------------------------------------------------------
# 1. Outlier denominators, exact Tukey fences, small scales & eligibility
# ---------------------------------------------------------------------------

def test_outlier_denominator_uses_valid_observations_and_matches_measurements():
    values = [float(i) for i in range(1, 20)] + [1000.0 + i for i in range(5)] + [float("nan")] * 476
    frame = pd.DataFrame({"x": values})
    before = frame_digest(frame)

    profile = get_full_profile(frame)
    report, = profile.outliers
    m_count = _stat(frame, "outlier_count", column="x")
    m_rate = _stat(frame, "outlier_rate", column="x")

    assert report.outlier_count == int(m_count.value) == 5
    assert report.valid_count == m_rate.denominator == 24
    assert report.outlier_pct == pytest.approx(float(m_rate.value), abs=0.01)
    assert report.outlier_pct == 20.83
    assert report.severity == "high"
    assert frame_digest(frame) == before


def test_outlier_severity_uses_exact_unrounded_boundary_and_preserves_tiny_pct():
    # Exact 5% (1/20) -> low; exact 10% (2/20) -> medium; 3/20 (15%) -> high.
    base = [float(i) for i in range(1, 20)]
    r_5 = detect_outliers(pd.DataFrame({"x": base + [1000.0]}), "x")
    assert (r_5.outlier_count, r_5.valid_count, r_5.outlier_pct, r_5.severity) == (1, 20, 5.0, "low")

    base18 = [float(i) for i in range(1, 19)]
    r_10 = detect_outliers(pd.DataFrame({"x": base18 + [1000.0, 2000.0]}), "x")
    assert (r_10.outlier_count, r_10.valid_count, r_10.outlier_pct, r_10.severity) == (2, 20, 10.0, "medium")

    # 1 outlier in 20,000 valid rows (0.005%) must not collapse to 0.0%.
    tiny = [float(i % 100) for i in range(19_999)] + [1e6]
    r_tiny = detect_outliers(pd.DataFrame({"x": tiny}), "x")
    assert r_tiny.outlier_count == 1 and r_tiny.valid_count == 20_000 and r_tiny.outlier_pct == 0.005


def test_exact_tukey_fences_match_measurements_for_decimal_and_float_boundaries():
    # 21 distinct exact Decimals with Q1=0.1, Q3=1.2, upper fence=2.85 exactly (in-range).
    q1d, q3d, highd = Decimal("0.1"), Decimal("1.2"), Decimal("2.85")
    low_part = [q1d - Decimal(5 - i) * Decimal("0.001") for i in range(5)]
    mid_part = [q1d + (q3d - q1d) * Decimal(i) / Decimal(10) for i in range(1, 10)]
    hi_part = [q3d + Decimal(i) * Decimal("0.001") for i in range(1, 5)]
    dec_frame = pd.DataFrame({"x": low_part + [q1d] + mid_part + [q3d] + hi_part + [highd]})

    dec_profile = get_full_profile(dec_frame)
    dec_measure = _stat(dec_frame, "outlier_count", column="x")
    assert dec_profile.outliers[0].outlier_count == int(dec_measure.value) == 0

    # Binary64 [0.1, 0.1, 0.2, 0.3, 0.6]: exact Fractions of stored floats place 0.6 strictly above fence.
    flt_frame = pd.DataFrame({"x": [0.1, 0.1, 0.2, 0.3, 0.6]})
    assert detect_outliers(flt_frame, "x").outlier_count == int(_stat(flt_frame, "outlier_count", column="x").value) == 1


def test_small_scale_quartiles_do_not_collapse_to_zero():
    frame = pd.DataFrame({"rate": [0.0001 * i for i in range(1, 21)] + [0.009]})
    report, = get_full_profile(frame).outliers
    assert report.q1 == pytest.approx(0.0006, abs=1e-12)
    assert report.q3 == pytest.approx(0.0016, abs=1e-12)
    assert report.outlier_count == 1 and report.sample_values == [0.009]


def test_principled_outlier_eligibility_avoids_arbitrary_20_distinct_cutoff():
    frame = pd.DataFrame({
        "monthly_rev": [100.0 + i for i in range(11)] + [5000.0],      # n=12, distinct=12 -> eligible
        "delivery_days": [1, 2, 3, 1, 2, 3, 1, 2, 3, 50, None, None],  # n=10, distinct=4 -> eligible
        "two_level_spike": [10, 10, 10, 100] + [None] * 8,             # n=4, distinct=2 -> legitimate Tukey outlier
        "constant": [7.0] * 12,                                        # distinct=1 -> impossible for Tukey IQR
        "tiny_n": [1.0, 2.0, 100.0] + [None] * 9,                      # n=3 < 4 -> impossible for Tukey IQR
    })
    meta = _create_sheet_metadata(frame, "Sales")
    profile = get_full_profile(frame)

    discovered = {c.name for c in meta.columns if c.outlier_eligible}
    profiled = {r.column for r in profile.outliers}
    assert discovered == profiled == {"monthly_rev", "delivery_days", "two_level_spike"}
    by_col = {r.column: r for r in profile.outliers}
    assert by_col["monthly_rev"].outlier_count == int(_stat(frame, "outlier_count", column="monthly_rev").value) == 1
    assert by_col["delivery_days"].outlier_count == int(_stat(frame, "outlier_count", column="delivery_days").value) == 1
    spike = by_col["two_level_spike"]
    assert (spike.outlier_count, spike.valid_count, spike.outlier_pct, spike.severity) == (1, 4, 25.0, "high")
    assert spike.outlier_count == int(_stat(frame, "outlier_count", column="two_level_spike").value) == 1


def test_empty_and_all_null_numeric_columns_never_crash_or_emit_nan():
    empty_df = pd.DataFrame({"x": pd.Series([], dtype="float64")})
    with pytest.raises(ValueError, match="no valid"):
        detect_outliers(empty_df, "x")
    assert get_full_profile(empty_df).outliers == []

    all_null = pd.DataFrame({
        "f64": pd.Series([None] * 6, dtype="Float64"),
        "i64": pd.Series([None] * 6, dtype="Int64"),
        "ref": [1.0, 2.0, 3.0, 4.0, 5.0, 100.0],
    })
    for skip_discrete in (True, False):
        prof = get_full_profile(all_null, skip_discrete_outliers=skip_discrete)
        assert [o.column for o in prof.outliers] == ["ref"]
        assert set(prof.correlations) == {"ref"}
        assert prof.numeric_limitations == []
        json.dumps(model_profile(prof), allow_nan=False)


# ---------------------------------------------------------------------------
# 2. Non-finite, Decimal qNaN, Boolean, temporal & complex alignment
# ---------------------------------------------------------------------------

def test_nonfinite_floats_are_omitted_explicitly_and_never_leak_nan_or_silent_corr():
    # 2a: >=25% +inf must not mask -1e9 or emit NaN/Inf into OutlierReport.
    frame_inf = pd.DataFrame({
        "x": [-1e9] + [float(i) for i in range(19)] + [float("inf")] * 8,
        "y": [float(i) for i in range(28)],
        "z": [Decimal(i) for i in range(28)],
    })
    meta = _create_sheet_metadata(frame_inf, "T")
    x_meta = next(c for c in meta.columns if c.name == "x")
    assert (x_meta.value_family, x_meta.profile, x_meta.outlier_eligible, x_meta.numeric_measurement) == (
        "numeric", "none", False, False
    )

    prof = get_full_profile(frame_inf)
    assert "x" not in {o.column for o in prof.outliers}
    assert "x" not in prof.correlations
    assert "x" not in prof.correlations.get("y", {})
    assert "x" not in prof.correlations.get("z", {})
    assert any("x" in note and "non-finite" in note for note in prof.numeric_limitations)
    assert any("x / y" in note and "non-finite" in note for note in prof.numeric_limitations)
    assert any("x / z" in note and "non-finite" in note for note in prof.numeric_limitations)
    json.dumps(model_profile(prof), allow_nan=False)

    # 2b: Mixed int/float object column with inf is also rejected consistently.
    mixed_inf = pd.DataFrame({"m": pd.Series([1, 2.5, 3, 4.5, float("inf")], dtype=object), "y": [1, 2, 3, 4, 5]})
    m_meta = _create_sheet_metadata(mixed_inf, "T").columns[0]
    assert (m_meta.profile, m_meta.outlier_eligible, m_meta.numeric_measurement) == ("none", False, False)
    m_prof = get_full_profile(mixed_inf)
    assert "m" not in {o.column for o in m_prof.outliers}
    assert "m" not in m_prof.correlations
    assert any("non-finite" in note for note in m_prof.numeric_limitations)


def test_quiet_decimal_nan_is_missing_consistently_across_all_layers():
    frame = pd.DataFrame({
        "d": pd.Series([Decimal("1.0"), Decimal("2.0"), Decimal("3.0"), Decimal("4.0"), Decimal("100.0"), Decimal("NaN")], dtype=object),
        "y": [1, 2, 3, 4, 5, 6],
    })
    meta = _create_sheet_metadata(frame, "T").columns[0]
    assert (meta.value_family, meta.profile, meta.outlier_eligible, meta.numeric_measurement) == (
        "numeric", "numeric", True, True
    )
    assert meta.nonmissing_count == 5

    prof = get_full_profile(frame)
    assert prof.missing_data.column_stats["d"]["count"] == 1.0
    d_out = next(o for o in prof.outliers if o.column == "d")
    m_out = _stat(frame, "outlier_count", column="d")
    assert d_out.outlier_count == int(m_out.value) == 1 and d_out.valid_count == 5
    m_corr = _stat(frame, "pearson", column="d", second_column="y")
    assert prof.correlations["d"]["y"] == pytest.approx(float(m_corr.value), abs=1e-12)


def test_boolean_columns_preserve_nullable_storage_and_are_excluded_from_correlations(tmp_path):
    # Real Excel & SQLite sources with both full and nullable Booleans.
    xlsx = tmp_path / "flags.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "Data"
    ws.append(["x", "flag_full", "flag_null"])
    for row in [(1, True, True), (2, False, False), (3, True, None), (4, False, True), (5, True, False)]:
        ws.append(row)
    wb.save(xlsx)

    disc_x, dfs_x = load_file_discovery(xlsx)
    df_x = dfs_x["Data"]
    assert str(df_x["flag_full"].dtype) == "bool"
    assert str(df_x["flag_null"].dtype) == "boolean"

    meta_by_name = {c.name: c for c in disc_x.sheets["Data"].columns}
    for name in ("flag_full", "flag_null"):
        m = meta_by_name[name]
        assert (m.value_family, m.profile, m.outlier_eligible, m.numeric_measurement) == ("boolean", "none", False, False)

    prof = get_full_profile(df_x)
    assert "flag_full" not in prof.correlations and "flag_null" not in prof.correlations
    assert {o.column for o in prof.outliers} == {"x"}

    # Explicit Boolean correlation request yields empty matrix + explicit omission reason.
    explicit = get_full_profile(df_x, correlation_columns=["x", "flag_null"])
    assert explicit.correlations == {}
    assert any("flag_null" in note and "Boolean" in note for note in explicit.numeric_limitations)

    # Measurements still support Boolean event predicates on nullable BooleanDtype from Excel.
    event = _stat(df_x, "event_count", event={"column": "flag_null", "op": "eq", "operands": [{"kind": "boolean", "value": "true"}]})
    assert event.value == "2" and event.unknown == 1


def test_complex_and_temporal_columns_never_crash_profiler():
    frame = pd.DataFrame({
        "cplx": [complex(i, i) for i in range(6)],
        "dt": pd.date_range("2025-01-01", periods=6, freq="D"),
        "td": pd.to_timedelta(range(6), unit="D"),
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 100.0],
    })
    meta = {c.name: c for c in _create_sheet_metadata(frame, "T").columns}
    assert meta["cplx"].profile == "none" and not meta["cplx"].outlier_eligible
    assert meta["dt"].profile == "none" and meta["td"].profile == "none"

    prof = get_full_profile(frame)
    assert [o.column for o in prof.outliers] == ["x"]
    assert set(prof.correlations) == {"x"}


# ---------------------------------------------------------------------------
# 3. Precision & profiler/measurement consistency (large int64, 1e160, 1-ULP)
# ---------------------------------------------------------------------------

def test_large_native_int64_and_uint64_preserve_exact_outliers_and_correlations():
    # 3a: Linear int64 > 2^53 (previously corrupted to r=0.6708).
    df_corr = pd.DataFrame({
        "a": pd.Series([2**54 + i for i in range(4)], dtype="int64"),
        "b": pd.Series([0, 1, 2, 3], dtype="int64"),
        "u": pd.array([2**63 + i for i in range(4)], dtype="UInt64"),
    })
    prof = get_full_profile(df_corr)
    assert prof.correlations["a"]["b"] == pytest.approx(1.0, abs=1e-15)
    assert prof.correlations["u"]["b"] == pytest.approx(1.0, abs=1e-15)
    assert prof.correlations["a"]["u"] == pytest.approx(1.0, abs=1e-15)
    assert _stat(df_corr, "pearson", column="a", second_column="b").value == "1"

    # 3b: Uniform int64 around 2^60 has 0 outliers (previously fabricated 3 high-severity outliers).
    df_uniform = pd.DataFrame({"x": pd.Series([2**60 + 8 * i for i in range(20)], dtype="int64")})
    prof_u = get_full_profile(df_uniform)
    assert prof_u.outliers[0].outlier_count == int(_stat(df_uniform, "outlier_count", column="x").value) == 0
    assert any("2**53" in note or "binary64" in note for note in prof_u.numeric_limitations)

    # 3c: Real outlier +50 above 2^60 is detected (previously missed as 0).
    df_real = pd.DataFrame({"x": pd.Series([2**60 + i for i in range(20)] + [2**60 + 50], dtype="int64")})
    prof_r = get_full_profile(df_real)
    assert prof_r.outliers[0].outlier_count == int(_stat(df_real, "outlier_count", column="x").value) == 1


@pytest.mark.parametrize("xs,ys", [
    ([1e160, 2e160, 3e160, 4e160], [1.0, 2.0, 3.0, 4.0]),
    ([1e-165, 2e-165, 3e-165, 4e-165], [1.0, 2.0, 3.0, 4.0]),
    ([-1e308, -5e307, 5e307, 1e308], [1.0, 2.0, 3.0, 4.0]),
    ([1e8 + 1e-7 * i for i in range(4)], [0.0, 1.0, 2.0, 3.0]),
])
def test_extreme_and_near_constant_float64_correlations_match_measurements(xs, ys):
    frame = pd.DataFrame({"x": xs, "y": ys})
    prof = get_full_profile(frame)
    expected = float(_stat(frame, "pearson", column="x", second_column="y").value)
    assert prof.correlations["x"]["y"] == pytest.approx(expected, abs=1e-12)


def test_near_constant_integers_within_2_to_53_preserve_exact_pearson():
    frame = pd.DataFrame({
        "x": pd.Series([2**53, 2**53 - 1, 2**53 - 1, 2**53 - 2], dtype="int64"),
        "y": pd.Series([0, 1, 1, 2], dtype="int64"),
    })
    prof = get_full_profile(frame)
    expected = _stat(frame, "pearson", column="x", second_column="y")
    assert expected.value == "-1"
    assert prof.correlations["x"]["y"] == -1.0
    assert prof.correlations["y"]["x"] == -1.0


def test_collinear_decimal_float_pair_uses_verified_ulp_fallback_not_blind_clamp(monkeypatch):
    import statistics
    from sys import float_info

    # 1. Real 1-ULP overshoot on collinear Decimal/float resolves via verified fallback to 1.0.
    frame = pd.DataFrame({
        "a": [Decimal("44"), Decimal("43"), Decimal("41")],
        "b": [13.2, 12.9, 12.299999999999999],
    })
    prof = get_full_profile(frame)
    assert prof.correlations["a"]["b"] == 1.0
    assert prof.correlations["b"]["a"] == 1.0
    assert _stat(frame, "pearson", column="a", second_column="b").value == "1"

    # 2. A non-1.0 pair given a 1-ULP overshoot recomputes its true exact correlation (never clamped to 1.0).
    non_collinear = pd.DataFrame({"a": [Decimal("1"), Decimal("2"), Decimal("3")], "b": [1, 2, 4]})
    true_r = float(_stat(non_collinear, "pearson", column="a", second_column="b").value)
    monkeypatch.setattr(statistics, "correlation", lambda x, y: 1.0 + float_info.epsilon)
    prof_fallback = get_full_profile(non_collinear)
    assert prof_fallback.correlations["a"]["b"] == pytest.approx(true_r, abs=1e-15)
    assert prof_fallback.correlations["a"]["b"] < 0.99

    # 3. Overshoot larger than the ULP threshold (e.g., 1e-12) is rejected instead of clamped.
    monkeypatch.setattr(statistics, "correlation", lambda x, y: 1.0 + 1e-12)
    prof_rejected = get_full_profile(frame)
    assert "b" not in prof_rejected.correlations.get("a", {})
    assert any("a / b" in note and "bounds" in note for note in prof_rejected.numeric_limitations)


def test_large_array_fast_path_with_missing_values_matches_exact_pearson():
    rng = np.random.default_rng(7)
    x = rng.normal(loc=100.0, scale=15.0, size=600)
    y = 2.5 * x - 10.0 + rng.normal(scale=5.0, size=600)
    x[0] = np.nan
    y[10] = np.nan
    frame = pd.DataFrame({"x": x, "y": y})
    prof = get_full_profile(frame)
    expected = float(_stat(frame, "pearson", column="x", second_column="y").value)
    assert prof.correlations["x"]["y"] == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Explicit profiling requests, correlation opt-out & join fan-out protection
# ---------------------------------------------------------------------------

async def test_sheet_plan_correlation_opt_out_and_explicit_outlier_targets():
    frame = pd.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0, 5.0, 100.0],
        "b": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        "c": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })
    plan = SheetAnalysisPlan(
        sheet_name="Sales", should_profile=True, primary_focus="Outliers only",
        id_like_columns=[], excluded_from_profiling=[],
        correlation_columns=[],
        run_correlation_matrix=False,
        run_outlier_detection=True,
        target_columns_for_outliers=["a", "missing_col"],
    )
    _, profile = await missions._profile_sheet_async(frame, plan)
    assert profile.correlations == {}
    assert [o.column for o in profile.outliers] == ["a"]
    assert any("missing_col" in note and "not found" in note for note in profile.numeric_limitations)
    assert not any("Pearson" in note for note in profile.numeric_limitations)


async def test_explicit_correlation_omissions_disclose_reasons():
    frame = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8], "id": [10, 20, 30, 40], "label": ["x"] * 4})
    plan = SheetAnalysisPlan(
        sheet_name="Sales", should_profile=True, primary_focus="Check",
        id_like_columns=["id"], excluded_from_profiling=[],
        correlation_columns=["a", "id", "label", "absent"],
    )
    _, profile = await missions._profile_sheet_async(frame, plan)
    assert profile.correlations == {}
    assert any("id" in note and "excluded" in note for note in profile.numeric_limitations)
    assert any("label" in note for note in profile.numeric_limitations)
    assert any("absent" in note and "not found" in note for note in profile.numeric_limitations)


async def test_joined_table_profiling_uses_join_lineage_to_omit_repeated_source_columns():
    frames = {
        "Invoices": pd.DataFrame({
            "id": [1, 2, 3, 4, 5],
            "fee": [10.0, 20.0, 30.0, 40.0, 500.0],
            "note": ["a", "b", "c", "d", "e"],
        }),
        "Payments": pd.DataFrame({
            "id": [1, 1, 1, 1, 2, 3, 4, 5],
            "paid": [2.0, 3.0, 2.5, 2.5, 20.0, 30.0, 40.0, 500.0],
            "tax": [0.2, 0.3, 0.25, 0.25, 2.0, 3.0, 4.0, 50.0],
        }),
    }
    join = JoinInstruction(
        left_sheet="Invoices", right_sheet="Payments", on_column="id", join_type="inner",
        expected_cardinality="one_to_many", result_name="InvoicePayments",
        purpose="Inspect payment lines against invoice headers.",
        output_grain="right_row", preserve="all_right",
    )
    batch = run_join_plan(frames, [join])
    audit = batch.audits["InvoicePayments"]

    plan = SheetAnalysisPlan(
        sheet_name="InvoicePayments", should_profile=True, primary_focus="Payments",
        id_like_columns=["id"], excluded_from_profiling=[], correlation_columns=[],
    )
    _, profile = await missions._profile_sheet_async(frames["InvoicePayments"], plan, True, audit)

    # Repeated parent measure 'fee' is excluded from joined-table outliers and correlations.
    assert "fee" not in {o.column for o in profile.outliers}
    assert "fee" not in profile.correlations
    assert any("fee" in note and "fan-out" in note for note in profile.numeric_limitations)
    # Repeated text column 'note' does not emit spurious numeric fan-out noise.
    assert not any(note.startswith("note:") for note in profile.numeric_limitations)

    # Unrepeated child measures 'paid' and 'tax' ARE profiled accurately.
    assert {o.column for o in profile.outliers} == {"paid", "tax"}
    assert set(profile.correlations) == {"paid", "tax"}
    assert profile.correlations["paid"]["tax"] == pytest.approx(1.0, abs=1e-12)

    # Missingness still covers every column of the joined table, including 'fee'.
    assert set(profile.missing_data.column_stats) == {"id", "fee", "note", "paid", "tax"}


async def test_multi_sheet_mission_propagates_join_audit_to_phase4_profiling(tmp_path, runtime):
    source = tmp_path / "fanout.xlsx"
    with pd.ExcelWriter(source) as writer:
        pd.DataFrame({"id": [1, 2, 3, 4], "fee": [10.0, 20.0, 30.0, 500.0]}).to_excel(
            writer, sheet_name="Invoices", index=False
        )
        pd.DataFrame({
            "id": [1, 1, 1, 2, 3, 4],
            "paid": [3.0, 3.0, 4.0, 20.0, 30.0, 500.0],
            "tax": [0.3, 0.3, 0.4, 2.0, 3.0, 50.0],
        }).to_excel(writer, sheet_name="Payments", index=False)

    multi = runtime.multi.return_value.output
    multi.analysis_mode = "both"
    multi.joins_to_execute = [
        JoinInstruction(
            left_sheet="Invoices", right_sheet="Payments", on_column="id", join_type="inner",
            expected_cardinality="one_to_many", result_name="Lines",
            purpose="Inspect payments with invoice metadata.",
            output_grain="right_row", preserve="all_right",
        )
    ]
    multi.per_sheet_plans = [
        SheetAnalysisPlan(sheet_name="Invoices", should_profile=True, primary_focus="Invoices",
                          id_like_columns=["id"], excluded_from_profiling=[], correlation_columns=[]),
        SheetAnalysisPlan(sheet_name="Lines", should_profile=True, primary_focus="Lines",
                          id_like_columns=["id"], excluded_from_profiling=[], correlation_columns=[]),
    ]

    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Lines", population="joined_rows", column="paid")
        return SimpleNamespace(output=draft_for(row["report_refs"][0]))

    runtime.analyst.side_effect = analyst
    result = await missions.execute_multi_sheet_mission(str(source))
    assert result["presentation_status"] == "generated", result["reason"]

    lines_profile = result["profile_results"]["Lines"]
    assert "fee" not in {o.column for o in lines_profile.outliers}
    assert "fee" not in lines_profile.correlations
    assert any("fee" in note and "fan-out" in note for note in lines_profile.numeric_limitations)
    assert {o.column for o in lines_profile.outliers} == {"paid", "tax"}
    assert set(lines_profile.correlations) == {"paid", "tax"}

    # Original Invoices table still profiles 'fee' cleanly.
    inv_profile = result["profile_results"]["Invoices"]
    assert [o.column for o in inv_profile.outliers] == ["fee"]


async def test_relational_mission_respects_explicit_outlier_targets_below_20_distinct(tmp_path, runtime):
    source = tmp_path / "small.xlsx"
    with pd.ExcelWriter(source) as writer:
        pd.DataFrame({
            "id": list(range(1, 11)),
            "revenue": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 500.0],
            "cost": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0],
        }).to_excel(writer, sheet_name="Sales", index=False)
        pd.DataFrame({"id": [1, 2], "region": ["A", "B"]}).to_excel(writer, sheet_name="Regions", index=False)

    multi = runtime.multi.return_value.output
    multi.analysis_mode = "separate"
    multi.joins_to_execute = []
    plan = multi.per_sheet_plans[0]
    plan.run_outlier_detection = True
    plan.target_columns_for_outliers = ["revenue"]
    plan.run_correlation_matrix = False
    plan.correlation_columns = []

    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), "outlier_count", table="Sales", column="revenue")
        return SimpleNamespace(output=draft_for(row["report_refs"][0]))

    runtime.analyst.side_effect = analyst
    result = await missions.execute_multi_sheet_mission(str(source))
    assert result["presentation_status"] == "generated", result["reason"]

    profile = result["profile_results"]["Sales"]
    assert profile.correlations == {}
    assert [o.column for o in profile.outliers] == ["revenue"]
    assert profile.outliers[0].outlier_count == 1 and profile.outliers[0].valid_count == 10
