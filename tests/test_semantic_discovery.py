"""Semantic discovery through actual source readers, planning and offline evidence."""
from decimal import Decimal
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook
from sqlalchemy import create_engine

from generated_modules.data_profiler import get_full_profile
from lib.data_discovery_lib import _create_sheet_metadata, _detect_by_name, load_file_discovery, run_sql_discovery
from lib.measurements import calculate, MeasurementError, MeasurementSpec
from lib.population import frame_digest
from memory_schema import generate_schema_hash
from service_layer import run_analysis_pipeline
from test_mission_reliability import runtime


def column(values, name="amount", dtype=None):
    frame = pd.DataFrame({name: pd.Series(values, dtype=dtype)})
    before = frame_digest(frame)
    meta, = _create_sheet_metadata(frame, "Sales", csv_source=True).columns
    assert frame_digest(frame) == before
    return meta


def test_excel_mixed_distinct_count_preserves_boolean_and_integer_values(tmp_path):
    path = tmp_path / "mixed.xlsx"
    book = Workbook()
    book.active.append(["value"])
    for value in [False, 0, True, 1]:
        book.active.append([value])
    book.save(path)
    original = path.read_bytes()
    discovery, frames = load_file_discovery(path)
    frame = frames["Sheet"]
    sheet = discovery.sheets["Sheet"]
    meta, = sheet.columns
    assert frame["value"].tolist() == [False, 0, True, 1]
    assert [type(v) for v in frame["value"]] == [bool, int, bool, int]
    assert frame_digest(frame) == sheet._frame_digest and path.read_bytes() == original
    assert meta.value_family == "mixed" and not meta.numeric_measurement and meta.profile == "none"
    assert meta.distinct_count == meta.nonmissing_count == 4


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_distinct_count_respects_numeric_equality(reverse):
    values = [False, np.bool_(False), 0, -0.0, True, np.bool_(True), Decimal("1.0"),
              np.int64(1), 1.0, "1", None, 2**53 + 1, float(2**53)]
    meta = column(values[::-1] if reverse else values, dtype=object)
    assert meta.nonmissing_count == 12
    # Two Booleans, numeric zero and one, text one, and two different large numbers.
    assert meta.distinct_count == 7


@pytest.mark.parametrize("values", [list(range(60)), [i * 1.25 for i in range(200)],
                                    list(range(100)) * 3, [1, 2] * 80])
def test_distinctness_never_turns_measures_into_ids(values):
    meta = column(values)
    assert "category" not in meta.model_dump()
    assert meta.inferred_role == "measure_candidate"
    assert meta.distinct_count == len(set(values))
    assert meta.numeric_measurement and meta.profile == "numeric"


@pytest.mark.parametrize("name", ["ID", "Key", " customer id ", "CustomerID", "customer-id",
                                  "customer.key", "Customer_Key", "PK", "fk", "UUID"])
def test_identifier_candidates_retain_capability_and_labels(name):
    meta = column([1, 1, 2, None], name, "Int64")
    assert meta.name == name and meta.inferred_role == "identifier_candidate"
    assert meta.value_family == "numeric" and meta.numeric_measurement
    assert (meta.nonmissing_count, meta.distinct_count, meta.unit_step) == (3, 2, None)


@pytest.mark.parametrize("name", ["paid", "valid", "grid", "monkey", "amount_num", "score_no", "salesCode"])
def test_ambiguous_names_and_sequences_remain_available(name):
    meta = column([100, 101, 102], name)
    assert "category" not in meta.model_dump()
    assert meta.inferred_role != "identifier_candidate" and meta.numeric_measurement
    assert meta.unit_step == 1
    if name in {"paid", "valid", "grid", "monkey"}:
        assert meta.name_hint is None


@pytest.mark.parametrize("values,dtype,family,profile,measurable", [
    ([Decimal("1.25"), Decimal("2.5")], object, "numeric", "numeric", True),
    ([Decimal("1.00000000000000001"), Decimal("2")], object, "numeric", "none", True),
    ([Decimal("1"), 2], object, "mixed", "none", False),
    ([Decimal("1e513")], object, "numeric", "none", False),
    ([2**70, 2**70+1], object, "numeric", "none", True),
    ([2**53, 1.25], object, "numeric", "numeric", True),
    ([2**53+1, 1.25], object, "numeric", "none", False),
    ([1, float("inf")], None, "numeric", "none", False),
    ([True, None, False], "boolean", "boolean", "none", False),
    ([Decimal("1.25"), Decimal("NaN"), Decimal("2.5")], object, "numeric", "numeric", True),
    ([True, 2], object, "mixed", "none", False),
    (["1", "2"], "str", "text", "none", False),
    ([pd.Timestamp("2025-01-01")], None, "temporal", "none", False),
    (pd.to_timedelta(range(25), unit="D"), None, "temporal", "none", False),
    ([None, None], "Float64", "empty", "none", False),
    ([], "int64", "empty", "none", False),
])
def test_capabilities_match_contracts(values, dtype, family, profile, measurable):
    meta = column(values, dtype=dtype)
    assert (meta.value_family, meta.profile, meta.numeric_measurement) == (family, profile, measurable)
    frame = pd.DataFrame({"amount": pd.Series(values, dtype=dtype)})
    spec = MeasurementSpec(table="Sales", method="sum", column="amount")
    if measurable:
        assert calculate(spec, frame).value is not None
    elif family != "empty":
        with pytest.raises(MeasurementError):
            calculate(spec, frame)


def test_representation_and_schema_identity(tmp_path):
    values = [1, 2.5, 4, None, 7]
    data = pd.DataFrame({"Customer ID": range(5), "amount": pd.Series(values, dtype=object)})
    csv, book, db = (tmp_path / f"Sales.{ext}" for ext in ("csv", "xlsx", "sqlite"))
    data.to_csv(csv, index=False)
    data.to_excel(book, sheet_name="Sales", index=False)
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE Sales ("Customer ID" integer, amount)')
        conn.executemany("INSERT INTO Sales VALUES (?, ?)", enumerate(values))
    engine = create_engine(f"sqlite:///{db}")
    try:
        maps = [load_file_discovery(path)[0] for path in (csv, book)] + [run_sql_discovery(engine, "db")]
    finally:
        engine.dispose()
    results = []
    for discovery in maps:
        sheet = discovery.sheets["Sales"]
        results.append([c.model_dump(exclude={"sample_values", "dtype"}) for c in sheet.columns])
        legacy = discovery.model_dump()
        legacy["sheets"]["Sales"]["columns"] = [{"name": c.name, "category": "id_like"} for c in sheet.columns]
        assert generate_schema_hash(legacy) == generate_schema_hash(discovery.model_dump())
    assert results[0] == results[1] == results[2]
    assert results[0][1]["numeric_measurement"] and results[0][1]["nonmissing_count"] == 4


@pytest.mark.parametrize("sheets", [1, 2, 11])
async def test_strategy_and_excluded_missingness(tmp_path, runtime, sheets):
    path = tmp_path / "source.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"id": [1, None, None], "amount": [1, 2, 3], "cost": [4, 6, 9],
                      "label": ["PRIVATE_SAMPLE", None, "other"]}).to_excel(writer, sheet_name="Sales", index=False)
        for n in range(1, sheets):
            pd.DataFrame({"value": [1, 2]}).to_excel(writer, sheet_name=f"Other{n}", index=False)
    multi = runtime.multi.return_value.output
    multi.analysis_mode = "separate"
    multi.joins_to_execute = []
    if sheets > 1:
        multi.per_sheet_plans[0].excluded_from_profiling = ["label"]
    result = await run_analysis_pipeline(str(path))
    assert result["analysis_status"] == "completed" and result["presentation_status"] == "generated"
    profile = result["profile_results"]["Sales"]
    assert profile.missing_data.total_missing == 3
    assert profile.missing_data.critical_columns == ["id"]
    assert profile.missing_data.column_stats["id"] == {"count": 2, "pct": 66.67}
    assert set(profile.correlations) == {"amount", "cost"}
    deps = runtime.analyst.await_args.kwargs["deps"]
    assert any(
        e.source == "profiler" and e.spec and e.spec.method == "missing_count"
        and e.spec.column == "id" and e.result.value == "2"
        for e in deps.evidence.records.values()
    )
    if sheets == 1:
        prompt = runtime.analyst.await_args.args[0]
        assert "PRIVATE_SAMPLE" not in prompt and "sample_values" not in prompt and "sample_rows" not in prompt
        marker = "DISCOVERY DIAGNOSTIC HINTS"
        hints_section = prompt[prompt.index(marker):]
        sheet, _ = json.JSONDecoder().raw_decode(hints_section[hints_section.index("{"):])
    else:
        prompt = runtime.multi.await_args.args[0]
        assert "PRIVATE_SAMPLE" not in prompt and "sample_values" not in prompt and "sample_rows" not in prompt
        payload, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("{"):])
        sheet = payload["sheets"]["Sales"]
        assert ("Lean Context" in prompt) == (sheets > 10)
    fields = {c["name"]: c for c in sheet["columns"]}
    assert sheet["inspected_rows"] == sheet["row_count"] == 3
    assert fields["id"]["inferred_role"] == "identifier_candidate"
    assert fields["amount"]["numeric_measurement"] and fields["amount"]["unit_step"] == 1
    assert fields["cost"]["value_family"] == "numeric" and fields["cost"]["profile"] == "numeric"


def test_numeric_storage_and_row_order_affect_only_observed_facts():
    for values, dtype in [([3, 2, 1], "Int64"), ([3, 2, 1], float),
                          ([3, 2.0, 1], object), (list(map(Decimal, [3, 2, 1])), object)]:
        meta = column(values, dtype=dtype)
        assert (meta.unit_step, meta.distinct_count) == (-1, 3)
        assert meta.inferred_role == "measure_candidate" and meta.numeric_measurement
        shuffled = column([values[i] for i in [1, 2, 0]], dtype=dtype)
        assert shuffled.unit_step is None
        exclude = {"sample_values", "unit_step"}
        assert shuffled.model_dump(exclude=exclude) == meta.model_dump(exclude=exclude)
    assert column([2**70, 2**70 + 1, 2**70 + 2], dtype=object).unit_step == 1


def test_profiler_contract_with_temporal_boolean_and_precision_boundaries():
    frame = pd.DataFrame({
        "duration": pd.to_timedelta(range(25), unit="D"),
        "flag": [i % 2 == 0 for i in range(25)],
        "decimal": [Decimal(i) for i in range(25)],
        "precise": [Decimal(f"{i}.00000000000000001") for i in range(25)],
        "mixed": pd.Series([i if i % 2 else i + 0.5 for i in range(25)], dtype=object),
        "huge": pd.Series([2**70 + i for i in range(25)], dtype=object),
    })
    meta = _create_sheet_metadata(frame, "Sales")
    report = get_full_profile(frame)
    assert {c.name for c in meta.columns if c.outlier_eligible} == {r.column for r in report.outliers} == {
        "decimal", "mixed"}
    assert {c.name for c in meta.columns if c.profile != "none"} == set(report.correlations) == {
        "decimal", "mixed"}
    assert {c.name for c in meta.columns if c.numeric_measurement} == {"decimal", "precise", "mixed", "huge"}
    assert set(report.missing_data.column_stats) == set(frame)


def test_sample_scope_is_distinct_from_sql_population():
    engine = create_engine("sqlite://")
    try:
        pd.DataFrame({"amount": range(505)}).to_sql("Sales", engine, index=False)
        sheet = run_sql_discovery(engine, "db").sheets["Sales"]
    finally:
        engine.dispose()
    assert sheet.row_count == sheet.population.loaded_count == 505
    assert sheet.inspected_rows == sheet.columns[0].nonmissing_count == 500


@pytest.mark.parametrize("label", ["CustomerID", "Customer Id", "customer-key", "customer.code"])
def test_normalized_join_hints_preserve_exact_labels(label):
    frames = {"Customers": pd.DataFrame({"ID": range(100)}), "Orders": pd.DataFrame({label: range(100)})}
    hint, = _detect_by_name({name: _create_sheet_metadata(df, name) for name, df in frames.items()})
    assert (hint.column_a, hint.column_b) == ("ID", label)
