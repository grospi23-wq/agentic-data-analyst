"""Verified measurements on the same observations from three real readers."""
import csv
from dataclasses import replace
from decimal import Decimal
import sqlite3

from openpyxl import Workbook
import pandas as pd
import pytest

import missions
from lib.data_discovery_lib import load_file_discovery
from lib.frame_integrity import frame_digest
from lib.joins import JoinError, run_join_plan
from lib.measurements import MeasurementError
from lib.validation import check_claims
from test_analytical_capabilities import grouped_stat, stat
from test_join_integrity import contract
from test_scalar_measurements import context, measure, pred, report_for


BINARY = "binary floating input (17 significant digits)"
GROUP = {"columns": ["team"], "missing": "exclude"}
RATIO = dict(numerator_column="x", denominator_column="y", missing_policy="complete_pairs", ratio_scale="ratio")
ROWS = [("A", 2, 3, 1), ("A", 4, 6, 0.1), ("B", 1, 1.5, -1), ("B", 2.5, 3.75, None), ("B", None, 9, None)]


@pytest.fixture(params=["csv", "xlsx", "sqlite"])
def loaded(request, tmp_path):
    path = tmp_path / f"Records.{request.param}"
    header = ("team", "x", "y", "delta")
    if request.param == "sqlite":
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE Records(team TEXT, x, y, delta)")
            db.executemany("INSERT INTO Records VALUES (?, ?, ?, ?)", ROWS)
        discovery, frames = missions._load_sql_source(f"sqlite:///{path}")
    else:
        if request.param == "xlsx":
            book = Workbook()
            sheet = book.active
            sheet.title = "Records"
            for row in (header, *ROWS):
                sheet.append(row)
            book.save(path)
        else:
            with path.open("w", newline="") as f:
                csv.writer(f).writerows([header, *ROWS])
        discovery, frames = load_file_discovery(path)
    frame = frames["Records"]
    assert frame.x.dtype == frame.y.dtype == object
    assert [type(x) for x in frame.x] == [int, int, int, float, type(None)]
    assert [type(y) for y in frame.y] == [int, int, float, float, int]
    meta = discovery.sheets["Records"]
    ctx = context(frame)
    ctx.deps.evidence.populations["Records"] = meta.population
    yield ctx
    assert frame_digest(frame) == meta._frame_digest == ctx.deps.evidence.source_fingerprints["Records"]


@pytest.mark.parametrize("method,fields,expected,groups", [
    ("sum", {"column": "x"}, "9.5", ["6", "3.5"]),
    ("mean", {"column": "x"}, "2.375", ["3", "1.75"]),
    ("pearson", {"column": "x", "second_column": "y"}, "1", ["1", "1"]),
    ("ratio_of_sums", RATIO, "0.66666666666666667", ["0.66666666666666667"] * 2),
])
@pytest.mark.parametrize("grouped", [False, True])
async def test_ingested_numeric_claims(loaded, method, fields, expected, groups, grouped):
    row = await measure(loaded, method, **fields, **({"grouping": GROUP} if grouped else {}))
    assert row["status"] == "computed", row["reason"]
    result = row["result"]
    assert (result["valid"], result["unknown"]) == (4, 1)
    if grouped:
        measures = [r["measure"] for r in result["groups"]]
        assert [r["key"][0]["value"] for r in result["groups"]] == ["A", "B"]
        assert [m["value"] for m in measures] == groups
        assert [(m["valid"], m["unknown"]) for m in measures] == [(2, 0), (2, 1)]
    else:
        assert result["value"] == expected
        measures = [result]
    assert all(m["precision"] == BINARY for m in measures)
    if method == "ratio_of_sums":
        sums = [("6", "9"), ("3.5", "5.25")] if grouped else [("9.5", "14.25")]
        for m, (x, y) in zip(measures, sums, strict=True):
            assert m["ratio"]["numerator_sum"] == {"value": x, "precision": BINARY}
            assert m["ratio"]["denominator_sum"] == {"value": y, "precision": BINARY}
    assert not check_claims(report_for(row["claim"]), loaded.deps.evidence, loaded.frames, set())


async def test_ingested_tenth_uses_stored_binary_value(loaded):
    row = await measure(loaded, "sum", column="delta")
    result = row["result"]
    # 1 + (3602879701896397 / 2**55) - 1, rounded once to 17 significant digits.
    assert (result["value"], result["precision"]) == ("0.10000000000000001", BINARY)
    assert (result["valid"], result["unknown"]) == (3, 2)
    assert not check_claims(report_for(row["claim"]), loaded.deps.evidence, loaded.frames, set())


@pytest.mark.parametrize("kind", ["integer", "float"])
async def test_ingested_predicates_and_filtered_provenance(loaded, kind):
    cut = pred("x", "ge", kind, "2")
    count = await measure(loaded, "filtered_count", filters=[cut])
    assert count["status"] == "computed", count["reason"]
    assert (count["result"]["value"], count["result"]["filter_unknown"]) == ("3", 1)
    row = await measure(loaded, "event_count", event=pred("x", "in", kind, "1", "4"), grouping=GROUP)
    assert [(g["measure"]["value"], g["measure"]["unknown"]) for g in row["result"]["groups"]] == [
        ("1", 0), ("1", 1)]
    mean = await measure(loaded, "mean", column="x", filters=[pred("team", "eq", "text", "A")])
    assert (mean["result"]["value"], mean["result"]["precision"]) == ("3", BINARY)
    assert not check_claims(report_for(mean["claim"]), loaded.deps.evidence, loaded.frames, set())


async def test_filtered_group_cannot_forge_exact_precision(loaded):
    row = await measure(loaded, "sum", column="x", filters=[pred("team", "eq", "text", "A")])
    ledger = loaded.deps.evidence
    assert not check_claims(report_for(row["claim"]), ledger, loaded.frames, set())
    key = row["evidence_id"]
    record = ledger.records[key]
    forged = record.result.model_copy(update={"precision": "exact"})
    ledger.records[key] = replace(record, result=forged)
    row["claim"]["result"]["precision"] = "exact"
    issues = check_claims(report_for(row["claim"]), ledger, loaded.frames, set())
    assert "A required scalar measurement differs from its specification or source." in issues
    assert "Claim 1 differs from the current verified scalar measurement." in issues


def test_measurement_preserves_join_key_contract(loaded):
    frame = loaded.frames["Records"]
    assert stat(frame, "sum", column="x").value == "9.5"
    tables = {"Invoices": frame, "Payments": pd.DataFrame({"x": [2.0]})}
    with pytest.raises(JoinError, match="mixed join key types"):
        run_join_plan(tables, [contract(on_column="x")])
    assert "Combined" not in tables


def test_declared_csv_float_key_is_joinable(tmp_path):
    path = tmp_path / "Invoices.csv"
    path.write_text("x\n2\n2.5\n", encoding="utf-8")
    _, tables = load_file_discovery(path, csv_schema={"x": "float"})
    assert tables["Invoices"].x.dtype == "float64"
    tables["Payments"] = pd.DataFrame({"x": [2.0]})
    run_join_plan(tables, [contract(on_column="x")])
    assert tables["Combined"].x.tolist() == [2.0]


@pytest.mark.parametrize("sign", [-1, 1])
def test_mixed_integer_boundary_and_exact_predicate_comparisons(sign):
    edge = sign * 2**53
    frame = pd.DataFrame({"x": [edge, 0.5, -edge]}, dtype=object)
    result = stat(frame, "sum", column="x")
    assert (result.value, result.precision) == ("0.5", BINARY)
    frame = pd.DataFrame({"x": [edge + sign, float(edge)], "team": ["A", "B"]}, dtype=object)
    for kind, threshold in [("integer", str(edge + sign)), ("float", str(edge))]:
        assert stat(frame, "filtered_count", filters=[pred("x", "eq", kind, threshold)]).value == "1"
    op = "gt" if sign > 0 else "lt"
    assert stat(frame, "event_count", event=pred("x", op, "float", str(edge))).value == "1"
    with pytest.raises(MeasurementError, match=r"2\*\*53"):
        stat(frame, "sum", column="x", filters=[pred("team", "eq", "text", "B")])
    with pytest.raises(MeasurementError, match=r"2\*\*53"):
        grouped_stat(frame, "mean", column="x", grouping=GROUP)


async def test_sqlite_large_integer_is_preserved_even_on_an_incomplete_pair(tmp_path):
    path = tmp_path / "large.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE Records(x, y)")
        db.executemany("INSERT INTO Records VALUES (?, ?)", [(2**53 + 1, None), (0.5, 1)])
    discovery, frames = missions._load_sql_source(f"sqlite:///{path}")
    frame = frames["Records"]
    ctx = context(frame)
    row = await measure(ctx, "ratio_of_sums", **RATIO)
    assert row["status"] == "failed" and row["claim"] is None and "2**53" in row["reason"]
    assert frame.x.tolist() == [2**53 + 1, 0.5] and type(frame.x.iloc[0]) is int
    assert frame_digest(frame) == discovery.sheets["Records"]._frame_digest


@pytest.mark.parametrize("bad", [True, "2", Decimal("2.0"), float("inf"), float("-inf")])
def test_incompatible_types_cannot_hide_behind_filters_or_groups(bad):
    frame = pd.DataFrame({"x": [1, 1.5, bad], "team": ["A", "A", "B"]}, dtype=object)
    with pytest.raises(MeasurementError):
        stat(frame, "mean", column="x", filters=[pred("team", "eq", "text", "A")])
    with pytest.raises(MeasurementError):
        grouped_stat(frame, "sum", column="x", grouping=GROUP)
    with pytest.raises(MeasurementError):
        stat(frame, "filtered_count", filters=[pred("x", "gt", "float", "0")])


def test_binary_values_and_separate_ratio_provenance():
    frame = pd.DataFrame({"x": [1, 0.1, -1, None], "y": [1, 1, 1, 2]}, dtype=object)
    assert stat(frame, "sum", column="x").value == "0.10000000000000001"
    result = stat(frame, "ratio_of_sums", **RATIO)
    assert (result.value, result.precision) == ("0.033333333333333335", BINARY)
    assert result.ratio.numerator_sum.precision == BINARY
    assert result.ratio.denominator_sum.precision == "exact"


def test_filtered_group_shares_and_comparison_keep_source_precision():
    frame = pd.DataFrame({"team": ["A", "B", "A", "B"], "x": [3, 0.5, 2, 5]}, dtype=object, index=[7] * 4)
    grouping = dict(GROUP, view="pareto", comparison={
        "operation": "difference", "baseline": [{"kind": "text", "value": "A"}],
        "target": [{"kind": "text", "value": "B"}]})
    result = grouped_stat(frame, "sum", column="x", grouping=grouping, filters=[pred("x", "gt", "float", "0.5")])
    assert [g.measure.value for g in result.groups] == ["5", "5"]
    assert result.comparison.value == "0" and result.total.value == "10"
    assert [(g.share.value, g.cumulative.value) for g in result.groups] == [("50", "50"), ("50", "100")]
    assert result.total.precision == result.comparison.precision == BINARY
    assert all(g.measure.precision == g.share.precision == g.cumulative.precision == BINARY for g in result.groups)


@pytest.mark.parametrize("values", [[1, 2, 3], [1.0, 2.0, 3.0], [1.0, 2, 3]])
def test_fractional_predicate_works_on_all_integer_float_representations(values):
    frame = pd.DataFrame({"x": pd.Series(values, dtype=object)})
    for op, expected in [("lt", "2"), ("le", "2"), ("eq", "0"), ("ne", "3"), ("gt", "1"), ("ge", "1")]:
        assert stat(frame, "event_count", event=pred("x", op, "float", "2.5")).value == expected


def test_pearson_ranks_before_rounding_and_uses_complete_pairs():
    frame = pd.DataFrame({"team": ["A"] * 4 + ["B"] * 4 + ["C"] * 4, "x": [0, 1, 2, None] * 3,
                          "y": [0, 1, 2.0000000001, 5, 0, 1, 2, 5, 1, 1, 0.5, 5]}, dtype=object)
    result = grouped_stat(frame, "pearson", column="x", second_column="y", grouping=GROUP)
    # A and B display alike but only B is perfectly linear. C has r = -sqrt(3)/2.
    assert [(g.key[0].value, g.rank, g.measure.value, g.measure.precision) for g in result.groups] == [
        ("B", 1, "1", BINARY), ("A", 2, "1", BINARY), ("C", 3, "-0.86602540378443865", BINARY)]
    assert (result.valid, result.unknown) == (9, 3)
