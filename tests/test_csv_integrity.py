"""CSV record and value fidelity through discovery, evidence and the public service."""
from decimal import Decimal
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from pptx import Presentation

from lib.data_discovery_lib import load_file_discovery, run_dataset_discovery
from lib.frame_integrity import frame_digest
from lib.measurements import MeasurementError, Operand
from lib.population import PopulationError
from lib.validation import check_claims
from service_layer import run_analysis_pipeline
from test_analytical_capabilities import stat
from test_mission_reliability import draft_for, runtime, sources
from test_scalar_measurements import context, measure, pred, report_for


def write_csv(tmp_path, text):
    path = tmp_path / "Sales.csv"
    path.write_bytes(text.encode("utf-8"))
    return path


def read(tmp_path, text, **options):
    discovery, frames = load_file_discovery(write_csv(tmp_path, text), **options)
    return discovery.sheets["Sales"], frames["Sales"]


def test_lexical_columns_and_literal_missing_tokens(tmp_path):
    meta, frame = read(tmp_path, "id,tag,flag,day\n001,NA,True,2026-01-01\n1,N/A,False,2026-01-02\n"
                                 "02,NULL,True,2026-01-03\n2,None,True,2026-01-04\n3,NaN,False,2026-01-05\n")
    assert frame.id.tolist() == ["001", "1", "02", "2", "3"]
    assert frame.tag.tolist() == ["NA", "N/A", "NULL", "None", "NaN"]
    assert frame.flag.tolist() == ["True", "False", "True", "True", "False"]
    assert frame.day.iloc[0] == "2026-01-01"
    assert meta.population.included_ranges == ((1, 5),)
    assert stat(frame, "filtered_count", filters=[pred("id", "eq", "text", "001")]).value == "1"


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
def test_csv_logical_record_membership_and_quotes(tmp_path, ending):
    text = ending.join(['\ufeffcode,note', '01,"a,""b""', 'שלום"', '', '1,雪', ',', ''])
    meta, frame = read(tmp_path, text)
    assert list(frame.columns) == ["code", "note"]
    assert frame.note.iloc[0] == 'a,"b"' + ending + 'שלום'
    assert frame.iloc[2].tolist() == ["1", "雪"]
    assert frame.isna().all(axis=1).tolist() == [False, True, False, True]
    assert meta.population.included_ranges == ((1, 4),)
    assert meta.row_count == meta.population.loaded_count == 4
    assert frame_digest(frame) == meta._frame_digest == read(tmp_path, text)[0]._frame_digest


def test_single_column_blank_records_including_last(tmp_path):
    meta, frame = read(tmp_path, 'v\n\n7\n""\n\n9\n\n')
    assert frame.v.isna().tolist() == [True, False, True, True, False, True]
    assert frame.v.dropna().tolist() == [7, 9]
    assert meta.population.included_count == 6
    assert stat(frame, "missing_count", column="v").value == "4"
    assert read(tmp_path, "v\n")[1].empty


@pytest.mark.parametrize("text", [
    "", "\n1\n", "a,a\n1,2\n", "a,\n1,2\n", " ,b\n1,2\n", "a, a\n1,2\n",
    "a,b\n1\n", "a,b\n1,2,3\n", "a,b\n1,2\n3,4,5\n", 'a\n"secret', 'a\n"secret"x\n', 'a\nsec"ret\n',
])
def test_bad_structure_fails_without_source_values(tmp_path, text):
    with pytest.raises(PopulationError, match="CSV") as error:
        read(tmp_path, text)
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("values,dtype", [
    ([sign * (2**53 + offset) for sign in (-1, 1) for offset in (-1, 0, 1)], "Int64"),
    ([-2**63, 2**63 - 1], "Int64"), ([0, 2**63, 2**64 - 1], "UInt64"),
    ([-1, 2**64 - 1], "object"), ([2**64, 2**64 + 1, -(2**65), 10**511], "object"),
])
def test_exact_nullable_integer_storage(tmp_path, values, dtype):
    meta, frame = read(tmp_path, "n\n" + "".join(f"{n}\n" for n in values) + "\n")
    assert str(frame.n.dtype) == dtype
    assert [int(n) for n in frame.n.dropna()] == values and pd.isna(frame.n.iloc[-1])
    assert stat(frame, "sum", column="n").value == str(sum(values))
    assert frame_digest(frame) == meta._frame_digest


@pytest.mark.parametrize("sign", [-1, 1])
def test_unsafe_mixed_integer_cannot_be_rounded(tmp_path, sign):
    n = sign * (2**53 + 1)
    meta, frame = read(tmp_path, f"x\n{n}\n0.5\n")
    assert type(frame.x.iloc[0]) is int and frame.x.iloc[0] == n
    assert type(frame.x.iloc[1]) is float and frame.x.iloc[1] == 0.5
    with pytest.raises(MeasurementError, match=r"2\*\*53"):
        stat(frame, "sum", column="x")
    assert stat(frame, "filtered_count", filters=[pred("x", "eq", "integer", str(n))]).value == "1"
    assert frame_digest(frame) == meta._frame_digest


@pytest.mark.parametrize("token", ["1e3", "12E34", "001", "+1", "-0", " 1", "1 ", "１", "1_2",
                                    ".5", "2.", "Infinity", "-inf", "NaN", "1.234567890123456789",
                                    "1.0e+309", "1.0e-400", "1.0e-513", "9" * 513])
def test_unsafe_or_ambiguous_column_retains_original_strings(tmp_path, token):
    meta, frame = read(tmp_path, f"x\n{token}\n2.50\n")
    assert frame.x.tolist() == [token, "2.50"]
    assert meta.numeric_limitations and "x" in meta.numeric_limitations[0]
    with pytest.raises(MeasurementError):
        stat(frame, "mean", column="x")


def test_scientific_notation_and_binary_input(tmp_path):
    _, frame = read(tmp_path, "x\n1e-3\n1.5E2\n2E+3\n0.1\n")
    assert frame.x.tolist() == [0.001, 150.0, 2000.0, 0.1]
    assert stat(frame, "mean", column="x").precision == "binary floating input (17 significant digits)"


@pytest.mark.parametrize("token", ["1000000000000000100.0", "1.0000000000000001e+18", "-10000000000000001000e-1"])
@pytest.mark.parametrize("kind", [None, "float", "decimal"])
def test_integral_csv_value_with_misleading_float_display(tmp_path, token, kind):
    exact = Decimal(token)
    # The shortest decimal display round-trips despite a 28-unit change in storage.
    assert Decimal(str(float(token))) == exact
    assert abs(int(float(token)) - int(exact)) == 28
    text = f"x\n0.10\n{token}\n"
    if kind == "float":
        with pytest.raises(PopulationError, match="record 2, column 1.*float") as error:
            read(tmp_path, text, csv_schema={"x": kind})
        assert token not in str(error.value)
    elif kind == "decimal":
        _, frame = read(tmp_path, text, csv_schema={"x": kind})
        assert frame.x.tolist() == [Decimal("0.10"), exact]
        assert all(isinstance(v, Decimal) for v in frame.x)
    else:
        meta, frame = read(tmp_path, text)
        assert frame.x.tolist() == ["0.10", token]
        assert any("retained as text" in note for note in meta.numeric_limitations)


@pytest.mark.parametrize("schema", [None, {"x": "float"}])
def test_csv_float_accepts_exact_large_integers_and_ordinary_fractions(tmp_path, schema):
    meta, frame = read(tmp_path, "x\n1000000000000000000.0\n-1.0E18\n0.1\n", csv_schema=schema)
    assert not meta.numeric_limitations and frame.x.dtype == "float64"
    assert [int(v) for v in frame.x.iloc[:2]] == [10**18, -(10**18)]
    assert frame.x.iloc[2] == 0.1
    assert stat(frame, "sum", column="x").value == "0.10000000000000001"


def test_csv_integral_guard_does_not_change_float_operand_semantics():
    operand = Operand(kind="float", value="1000000000000000100.0")
    assert operand.value == "1.0000000000000001e+18"
    assert int(operand.native()) == 1000000000000000128


def test_explicit_overrides_and_missing_conventions(tmp_path):
    options = dict(csv_schema={"version": "text", "price": "decimal", "quantity": "integer", "scale": "float"},
                   csv_missing_values={"version": [], "quantity": ["", "NA"], "price": ["-"]})
    text = "version,price,quantity,scale\n1.00,9007199254740993.01,2,1e2\n,-,NA,1.5\n2.10,0.09,,\n"
    meta, frame = read(tmp_path, text, **options)
    assert frame.version.tolist() == ["1.00", "", "2.10"]
    assert frame.price.tolist() == [Decimal("9007199254740993.01"), None, Decimal("0.09")]
    assert all(type(v) is Decimal for v in frame.price.dropna())
    assert stat(frame, "sum", column="price").value == "9007199254740993.1"
    assert frame.quantity.isna().tolist() == [False, True, True] and str(frame.quantity.dtype) == "Int64"
    assert frame.scale.dropna().tolist() == [100.0, 1.5] and str(frame.scale.dtype) == "float64"
    assert run_dataset_discovery(tmp_path / "Sales.csv", **options).sheets["Sales"]._frame_digest == meta._frame_digest


@pytest.mark.parametrize("options", [
    {"csv_schema": {"unknown": "text"}}, {"csv_schema": {"x": "date"}}, {"csv_schema": []},
    {"csv_schema": {"x": []}}, {"csv_missing_values": {"other": []}}, {"csv_missing_values": {"x": "NA"}},
    {"csv_missing_values": {"x": [None]}}, {"csv_missing_values": []},
])
def test_reject_bad_csv_configuration(tmp_path, options):
    with pytest.raises(PopulationError, match="CSV"):
        read(tmp_path, "x\nsecret\n", **options)


@pytest.mark.parametrize("kind,value", [
    ("integer", "1.0"), ("integer", " 5"), ("integer", "9" * 513), ("float", "9007199254740993"),
    ("float", "1000000000000000100"), ("float", "0.1234567890123456789"), ("float", "1e309"),
    ("float", "1e-400"), ("float", "NaN"), ("decimal", "Infinity"), ("decimal", "1e-513"),
    ("decimal", "1e512"), ("decimal", "１２"), ("decimal", "1_2"), ("decimal", "secret"),
])
def test_explicit_numeric_failure_is_value_safe(tmp_path, kind, value):
    with pytest.raises(PopulationError, match="CSV") as error:
        read(tmp_path, f"x\n{value}\n", csv_schema={"x": kind})
    assert value not in str(error.value)


async def test_service_schema_and_disclosure_reach_review_and_publication(tmp_path, runtime):
    path = write_csv(tmp_path, "id,amount,cost,precise\n001,0.10,1,1.00000000000000001\n1,0.20,2,3\n2,NA,3,4\n")
    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        return SimpleNamespace(output=draft_for(row["report_refs"][0]))
    runtime.analyst.side_effect = analyst
    result = await run_analysis_pipeline(str(path), csv_schema={"amount": "decimal"}, csv_missing_values={"amount": ["NA"]})
    assert result["presentation_status"] == "generated", result["reason"]
    critic_payload = json.loads(runtime.critic.await_args.args[0])
    report = critic_payload["report"]
    measure_result = runtime.validate.call_args.args[0].review_payload()["report"]["claims"][0]["result"]
    assert (measure_result["value"], measure_result["precision"], measure_result["unknown"]) == ("0.3", "exact", 1)
    assert critic_payload["cited_claims"][0]["value"] == "0.3" and critic_payload["cited_claims"][0]["precision"] == "exact"
    note, = [s for s in report["numeric_limitations"] if "precise" in s]
    assert "text" in note and "1.00000000000000001" not in note
    assert note in " ".join(s.text for slide in Presentation(result["pptx_path"]).slides for s in slide.shapes if s.has_text_frame)


async def test_invalid_policy_does_not_reach_planning(sources, runtime):
    for kind in ["one", "sql", "csv"]:
        result = await run_analysis_pipeline(sources[kind], is_sql=kind == "sql", csv_schema={"unknown": "text"})
        assert "CSV" in result["reason"]
    runtime.single.assert_not_called()
    runtime.multi.assert_not_called()


async def test_csv_membership_and_recomputation(tmp_path):
    meta, frame = read(tmp_path, "id,x\n01,1\n1,2.5\n\n01,3\n")
    ctx = context(frame)
    ledger = ctx.deps.evidence
    ledger.populations["Records"] = meta.population
    row = await measure(ctx, "sum", column="x", grouping={"columns": ["id"], "missing": "exclude"})
    assert row["status"] == "computed"
    assert [(g["key"][0]["value"], g["measure"]["value"]) for g in row["result"]["groups"]] == [
        ("01", "4"), ("1", "2.5")]
    assert row["result"]["missing_key_rows"] == 1
    report = report_for(row["claim"])
    assert not check_claims(report, ledger, ctx.frames, set())
    frame.iloc[0, 0] = "1"
    assert check_claims(report, ledger, ctx.frames, set())


def test_invalid_utf8_rejected_without_fallback(tmp_path):
    path = tmp_path / "Sales.csv"
    path.write_bytes(b"v\nsecret\xff\n")
    with pytest.raises(PopulationError, match="UTF-8") as error:
        load_file_discovery(path)
    assert "secret" not in str(error.value)


def test_missing_policy_replaces_defaults_and_applies_to_blank_records(tmp_path):
    meta, frame = read(tmp_path, 'a,b,c\nNA,"",NULL\n\n,NA,None\n',
                       csv_missing_values={"a": ["NA"], "b": [], "c": ["", "NULL"]})
    assert frame.a.isna().tolist() == [True, False, False]
    assert frame.a.dropna().tolist() == ["", ""]
    assert frame.b.tolist() == ["", "", "NA"]
    assert frame.c.isna().tolist() == [True, True, False] and frame.c.iloc[2] == "None"
    assert meta.population.included_ranges == ((1, 3),)


def test_header_only_or_all_missing_declarations_keep_numeric_types(tmp_path):
    for contents in ("x,y\n", "x,y\n,\n"):
        _, frame = read(tmp_path, contents, csv_schema={"x": "integer", "y": "float"})
        assert str(frame.x.dtype) == "Int64" and str(frame.y.dtype) == "float64"
        assert frame.isna().all().all()


def test_largest_integer_without_missing_and_extreme_decimal_exponents(tmp_path):
    large = "9" * 512
    meta, frame = read(tmp_path, f"n,d\n{large},1e-512\n1,1e511\n", csv_schema={"d": "decimal"})
    assert type(frame.n.iloc[0]) is int and frame.n.iloc[0] == int(large)
    assert frame.d.tolist() == [Decimal("1e-512"), Decimal("1e511")]
    assert stat(frame, "sum", column="n").value == "1" + "0" * 512
    assert large in meta.sample_rows
    assert any("profiling" in note for note in meta.numeric_limitations)


def test_float_display_compatibility_and_order_independent_fallback(tmp_path):
    for unsafe in ("0.10000000000000001", "1e-9999", "1.2e+9999", "1.234567890123456789", "9" * 513):
        for values in ([unsafe, "0.10"], ["0.10", unsafe]):
            meta, frame = read(tmp_path, "x\n" + "\n".join(values))
            assert frame.x.tolist() == values and meta.numeric_limitations
    _, frame = read(tmp_path, "x\n0.1\n5e-324\n")
    assert frame.x.tolist() == [0.1, 5e-324]
    assert Decimal.from_float(frame.x.iloc[0]) != Decimal("0.1")


def test_declared_integer_and_decimal_disambiguate_lexical_forms(tmp_path):
    _, frame = read(tmp_path, "x,y,z\n001,1E3,+2\n002,0.10,-3\n",
                    csv_schema={"x": "integer", "y": "decimal", "z": "float"})
    assert frame.x.tolist() == [1, 2]
    assert [v.as_tuple() for v in frame.y] == [Decimal("1E3").as_tuple(), Decimal("0.10").as_tuple()]
    assert frame.z.tolist() == [2.0, -3.0]


def test_dates_and_boolean_text_do_not_trigger_numeric_warnings(tmp_path):
    meta, frame = read(tmp_path, "date,flag\n2026-01-01,TRUE\n2026-01-02,FALSE\n")
    assert not meta.numeric_limitations
    assert frame.flag.tolist() == ["TRUE", "FALSE"]
