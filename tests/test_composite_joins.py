"""Offline regression checks for ordered join keys and Decimal profiling."""
from decimal import Decimal

import pandas as pd
import pytest
from sqlalchemy import Numeric, create_engine, literal, select, union_all

import missions
from lib.data_discovery_lib import read_sql_frame
from lib.frame_integrity import frame_digest
from lib.joins import JoinInstruction, run_join_plan
from schema import SheetAnalysisPlan
from test_mission_reliability import runtime


def plan(pairs, **changes):
    data = dict(left_sheet="Courses", right_sheet="Rooms", result_name="Schedule", join_type="inner",
                key_pairs=[{"left": a, "right": b} for a, b in pairs], expected_cardinality="one_to_one",
                output_grain="row_pair", preserve="join_semantics", purpose="Associate course slots with rooms.")
    return JoinInstruction(**(data | changes))


def test_ordered_components_determine_membership():
    frames = {"Courses": pd.DataFrame({"term": ["01", "01", "1"], "slot": [1, 2, 1]}),
              "Rooms": pd.DataFrame({"period": ["1", "01", "01"], "hour": [1, 1, 2], "room": ["C", "A", "B"]})}
    join = plan([("term", "period"), ("slot", "hour")])
    audit = run_join_plan(frames, [join]).audits["Schedule"]
    assert audit.actual_cardinality == "one_to_one" and audit.expected_rows == audit.actual_rows == 3
    assert frames["Schedule"].room.tolist() == ["A", "B", "C"]


async def test_sql_decimal_profile_preserves_source_values():
    engine = create_engine("sqlite://")
    def row(amount, units):
        return select(literal(amount, type_=Numeric(8, 2)).label("charge"), literal(units).label("units"))
    try:
        df = read_sql_frame(engine, union_all(row(Decimal("1.25"), 1), row(None, 2), row(Decimal("3.75"), 3)))
    finally:
        engine.dispose()
    before = frame_digest(df)
    profile_plan = SheetAnalysisPlan(sheet_name="Fees", should_profile=True, primary_focus="Charges",
                                    id_like_columns=[], excluded_from_profiling=[], correlation_columns=["charge", "units"])
    _, report = await missions._profile_sheet_async(df, profile_plan)
    assert set(report.correlations) == {"charge", "units"}
    assert report.missing_data.column_stats["charge"]["count"] == 1
    assert report.numeric_limitations and "approximate" in report.numeric_limitations[0]
    assert isinstance(df.charge.iloc[0], Decimal) and frame_digest(df) == before


@pytest.mark.parametrize("kwargs", [
    {"key_pairs": []}, {"on_column": "a"}, {"key_pairs": None},
    {"key_pairs": [{"left": "", "right": "id"}]},
    {"key_pairs": [{"left": "a", "right": "u"}, {"left": "a", "right": "v"}]},
    {"key_pairs": [{"left": "a", "right": "u"}, {"left": "b", "right": "u"}]},
])
def test_ambiguous_key_definitions_fail(kwargs):
    with pytest.raises(ValueError):
        plan([("a", "b")], **kwargs)


@pytest.mark.parametrize("how,expected_left,expected_right", [
    ("inner", ["match"], ["match"]),
    ("left", ["match", "partial", "left"], ["match", None, None]),
    ("outer", ["match", "partial", "left", None, None], ["match", None, None, "partial", "right"]),
])
def test_partial_nulls_membership_and_overlapping_names(how, expected_left, expected_right):
    size = 2**60 + 1
    frames = {"Courses": pd.DataFrame({"term": ["01", "01", "1"], "code": pd.array([size, None, size], "Int64"),
                                       "ref": ["match", "partial", "left"]}, index=[4, 4, 9]),
              "Rooms": pd.DataFrame({"term": ["01", "01", "1"], "ref": pd.array([size, None, size+1], "Int64"),
                                     "code": ["match", "partial", "right"]}, index=[0, 3, 1])}
    before = {k: frame_digest(v) for k, v in frames.items()}
    audit = run_join_plan(frames, [plan([("term", "term"), ("code", "ref")], join_type=how)]).audits["Schedule"]
    result = frames["Schedule"]
    assert list(result) == ["term", "code_x", "ref_x", "ref_y", "code_y"]
    assert result["ref_x"].astype(object).where(result.ref_x.notna(), None).tolist() == expected_left
    assert result["code_y"].astype(object).where(result.code_y.notna(), None).tolist() == expected_right
    assert result["code_x"].iloc[0] == size and result["term"].tolist() == (["01", "01", "1", "01", "1"][:len(result)])
    assert audit.left.null_rows == audit.right.null_rows == 1
    assert audit.left.unmatched_non_null_rows == audit.right.unmatched_non_null_rows == 1
    assert audit.expected_rows == audit.actual_rows == len(expected_left)
    assert all(frame_digest(frames[k]) == d for k, d in before.items())
    origins = [{c.source_column: c.output_column for c in root.columns} for root in audit.lineage]
    assert origins == [{"term": "term", "code": "code_x", "ref": "ref_x"},
                       {"term": "term", "ref": "ref_y", "code": "code_y"}]


@pytest.mark.parametrize("fault", ["mismatch", "resource", "missing", "incompatible", "partial_incompatible"])
def test_composite_preconditions_stop_before_allocation(fault, monkeypatch):
    from lib import joins
    frames = {"Courses": pd.DataFrame({"a": ["01"] * 3, "b": [1] * 3}),
              "Rooms": pd.DataFrame({"c": ["01"] * 2, "d": [1] * 2})}
    args = dict(expected_cardinality="many_to_many", expansion_justification="Enumerate all valid assignments.",
                max_output_rows=6)
    if fault == "mismatch":
        args["expected_cardinality"] = "one_to_many"
    elif fault == "resource":
        args["max_output_rows"] = 5
    elif fault == "missing":
        del frames["Rooms"]["d"]
    elif fault in {"incompatible", "partial_incompatible"}:
        frames["Rooms"]["d"] = ["1", "1"]
        if fault == "partial_incompatible":
            frames["Rooms"]["c"] = None
    monkeypatch.setattr(joins, "_match_positions", lambda *args: pytest.fail("Allocated a rejected join"))
    with pytest.raises(joins.JoinError) as error:
        run_join_plan(frames, [plan([("a", "c"), ("b", "d")], **args)])
    if fault in {"mismatch", "resource"}:
        assert error.value.rejection.prediction.expected_rows == 6
    assert set(frames) == {"Courses", "Rooms"}


def test_composite_many_to_many_and_chain_back_to_single_key():
    primes = [("port", "origin"), ("day", "date")]
    frames = {"Courses": pd.DataFrame({"port": ["X", "X", "X"], "day": [1, 1, 2]}),
              "Rooms": pd.DataFrame({"origin": ["X"] * 4, "date": [1, 1, 1, 2]}),
              "Ports": pd.DataFrame({"name": ["X"], "zone": ["north"]})}
    first = plan(primes, expected_cardinality="many_to_many", expansion_justification="Enumerate slot allocations.",
                 max_output_rows=7)
    second = plan([("origin", "name")], left_sheet="Schedule", right_sheet="Ports", result_name="Routed",
                  expected_cardinality="many_to_one", output_grain="left_row")
    audits = run_join_plan(frames, [first, second]).audits
    assert audits["Schedule"].expected_rows == audits["Routed"].actual_rows == 7
    assert frames["Routed"]["zone"].tolist() == ["north"] * 7
    assert [r.max_copies for r in audits["Routed"].lineage] == [3, 2, 7]
    assert any("source rows repeated" in limit for limit in audits["Routed"].limitations())


@pytest.mark.parametrize("fault", ["same_size_wrong_pairs", "wrong_size"])
def test_composite_reconciliation_is_independent(fault, monkeypatch):
    import numpy as np
    from lib import joins
    frames = {"Courses": pd.DataFrame({"a": ["ab", "a"], "b": ["c", "bc"]}),
              "Rooms": pd.DataFrame({"r": ["ab", "a"], "s": ["c", "bc"]})}
    pairs = ([0, 1], [1, 0]) if fault == "same_size_wrong_pairs" else ([0], [0])
    monkeypatch.setattr(joins, "_match_positions", lambda *args: tuple(np.array(v) for v in pairs))
    with pytest.raises(joins.JoinError) as caught:
        run_join_plan(frames, [plan([("a", "r"), ("b", "s")])])
    assert caught.value.rejection.prediction.expected_rows == 2 and "Schedule" not in frames


def test_exact_decimal_keys_remain_distinct_beyond_float_precision():
    a, b = Decimal("100.000000000000000001"), Decimal("100.000000000000000002")
    frames = {"Courses": pd.DataFrame({"rate": [a, b], "id": ["01", "01"]}),
              "Rooms": pd.DataFrame({"fee": [b, Decimal("100.0000000000000000010")],
                                     "ref": ["01", "01"], "region": ["west", "east"]})}
    run_join_plan(frames, [plan([("id", "ref"), ("rate", "fee")])])
    assert frames["Schedule"].region.tolist() == ["east", "west"]
    assert [x.as_tuple() for x in frames["Schedule"].fee] == [x.as_tuple() for x in frames["Rooms"].fee[::-1]]


@pytest.mark.parametrize("values,reason", [
    ([Decimal("1.00000000000000000001"), Decimal("1")], "precision"),
    ([Decimal("1e23"), Decimal("2")], "precision"),
    ([Decimal("1e9999"), None], "overflow"),
    ([Decimal("1e-9999"), None], "underflow"),
    ([Decimal("1e-100"), None], "magnitude"),
    ([Decimal("Infinity"), Decimal("1")], "non-finite"),
    ([Decimal("-Infinity"), Decimal("2")], "non-finite"),
    ([Decimal("1.5"), "1.5"], "mixed"),
])
async def test_unsafe_decimal_statistics_are_disclosed(values, reason):
    df = pd.DataFrame({"rate": pd.Series(values, dtype=object), "units": [1, 2], "text": ["01", "02"]})
    before = frame_digest(df)
    _, report = await missions._profile_sheet_async(df, SheetAnalysisPlan(sheet_name="Fees", should_profile=True,
        primary_focus="Charges", id_like_columns=[], excluded_from_profiling=[], correlation_columns=[]))
    assert "rate" not in report.correlations and "text" not in report.correlations
    assert "rate" in report.missing_data.column_stats and reason in report.numeric_limitations[0]
    assert frame_digest(df) == before


def test_signaling_decimal_nan_is_explicitly_rejected_on_import():
    from lib.population import PopulationError, source_column
    with pytest.raises(PopulationError, match="signaling Decimal NaN"):
        source_column(pd.Series([Decimal("sNaN")], dtype=object, name="rate"))


async def test_memory_distinguishes_composite_order_and_legacy_literal_names(tmp_path):
    import sqlite3
    from memory_manager import MemoryManager
    from memory_schema import AnalystMemoryStore, JoinMemoryRecord

    first = plan([("a", "u"), ("b", "v")])
    second = plan([("b", "v"), ("a", "u")])
    left = pd.DataFrame({"a": [1], "b": ["1"]})
    right = pd.DataFrame({"u": [1], "v": ["1"]})
    records = []
    for contract in [first, second]:
        audit = run_join_plan({"Courses": left, "Rooms": right}, [contract]).audits["Schedule"]
        records.append(JoinMemoryRecord.from_audit("family", audit, 0.95))
    legacy_name = records[0].storage_key().decode()
    db_path = tmp_path / "memory.sqlite"
    async with MemoryManager(db_path).session() as manager:
        await manager.persist(AnalystMemoryStore(schema_hash="family"), records, [], critic_approved=True)
    with sqlite3.connect(db_path) as db:
        db.execute("""INSERT INTO join_records SELECT schema_hash, left_sheet, right_sheet, ?, join_type,
                      'legacy', row_count_after_join, critic_score, created_at, last_seen_at FROM join_records LIMIT 1""",
                   (legacy_name,))
        assert db.execute("SELECT typeof(on_column), count(*) FROM join_records GROUP BY 1 ORDER BY 1").fetchall() == [
            ("blob", 2), ("text", 1)]
    async with MemoryManager(db_path).session() as manager:
        hints = (await manager.load("family")).successful_joins
    assert {tuple((p.left, p.right) for p in hint.pairs) for hint in hints} == {
        (("a", "u"), ("b", "v")), (("b", "v"), ("a", "u")), ((legacy_name, legacy_name),)}
    assert all(not hint.eligible_for_storage("family") for hint in hints)


def test_discovery_suggests_bounded_cross_name_pairs(tmp_path):
    from lib.data_discovery_lib import load_file_discovery
    path = tmp_path / "logistics.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"id": ["01", "02"], "alias": ["x", "y"]}).to_excel(writer, sheet_name="Depots", index=False)
        pd.DataFrame({"depot_code": ["01", "02"], "other": ["x", "y"]}).to_excel(writer, sheet_name="Loads", index=False)
    discovery, _ = load_file_discovery(path)
    assert [(r.column_a, r.column_b) for r in discovery.relationships] == [("id", "depot_code")]
    assert "Depots.id = Loads.depot_code" in discovery.suggested_joins[0]


@pytest.mark.parametrize("route", ["sql", "excel"])
async def test_composite_mission_publishes_reviewed_limitations(tmp_path, runtime, monkeypatch, route):
    import json
    import sqlite3
    from pptx import Presentation
    from service_layer import run_analysis_pipeline
    from test_join_integrity import configure_route

    configure_route(runtime)
    strategy = runtime.multi.return_value.output
    contract = plan([("code", "order_ref"), ("year", "year")], left_sheet="Orders", right_sheet="Events",
                    expected_cardinality="one_to_many", output_grain="right_row", result_name="Combined")
    strategy.joins_to_execute = [contract]
    if route == "sql":
        strategy.per_sheet_plans.append(strategy.per_sheet_plans[0].model_copy(update={"sheet_name": "Orders"}))
        path = tmp_path / "ledger.sqlite"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE Orders(code TEXT, year INTEGER, fee DECIMAL_TEXT, exact_fee DECIMAL_TEXT)")
            db.executemany("INSERT INTO Orders VALUES (?,?,?,?)",
                           [("01", 2001, "10.10", "1.0000000000000000001"), ("01", 2002, "20.25", "1.2")])
            db.execute("ALTER TABLE Orders ADD COLUMN levy DECIMAL_TEXT DEFAULT '4.50'")
            db.execute("CREATE TABLE Events(order_ref TEXT, year INTEGER)")
            db.executemany("INSERT INTO Events VALUES (?,?)", [("01", 2001), ("01", 2001), ("01", 2002)])
        monkeypatch.setitem(sqlite3.converters, "DECIMAL_TEXT", lambda raw: Decimal(raw.decode()))
        url = f"sqlite:///{path}"
        engine = create_engine(url, connect_args={"detect_types": sqlite3.PARSE_DECLTYPES})
        monkeypatch.setattr(missions, "resolve_sql_connection", lambda _: (engine, None))
        result = await run_analysis_pipeline(url, is_sql=True)
    else:
        path = tmp_path / "ledger.xlsx"
        with pd.ExcelWriter(path) as writer:
            pd.DataFrame({"code": ["01", "01"], "year": [2001, 2002], "fee": [10, 20]}).to_excel(
                writer, sheet_name="Orders", index=False)
            pd.DataFrame({"order_ref": ["01"] * 3, "year": [2001, 2001, 2002]}).to_excel(
                writer, sheet_name="Events", index=False)
        result = await run_analysis_pipeline(str(path))
    assert result["presentation_status"] == "generated", result["reason"]
    audit = result["join_audits"]["Combined"]
    assert audit.contract.pairs == contract.pairs and audit.expected_rows == audit.actual_rows == 3
    reviewed = json.loads(runtime.critic.await_args.args[0])["report"]
    visible = " ".join(shape.text for slide in Presentation(result["pptx_path"]).slides for shape in slide.shapes
                       if shape.has_text_frame)
    assert "source rows repeated" in visible and "Business relationship unverified" in visible
    assert reviewed["join_limitations"] == audit.limitations()
    if route == "sql":
        notes = reviewed["numeric_limitations"]
        assert any("Orders.fee" in note and "approximate" in note for note in notes)
        assert any("Orders.exact_fee" in note and "precision" in note for note in notes)
        assert any("Orders.levy" in note and "constant on the paired observations" in note for note in notes)
        assert any("Combined.fee" in note and "fan-out" in note for note in notes)
        assert "fee" not in result["profile_results"]["Combined"].correlations
        assert "levy" not in result["profile_results"]["Combined"].correlations
        assert "levy" not in result["profile_results"]["Orders"].correlations
        # Verify every numeric limitation appears on visible scope slides and in speaker notes.
        deck = Presentation(result["pptx_path"])
        scope_bodies = []
        for page in deck.slides:
            texts = [shape.text for shape in page.shapes if shape.has_text_frame]
            if any(t in {"Scope, limitations, and cautions", "Additional scope and limitations"} for t in texts):
                scope_bodies.extend(text.removeprefix("•  ") for text in texts if text.startswith("•  "))
        notes_text = "\n".join(page.notes_slide.notes_text_frame.text for page in deck.slides if page.has_notes_slide)
        assert all(note in "\n".join(scope_bodies) and note in notes_text for note in notes)


def test_cross_name_discovery_bounds_candidate_generation():
    from lib.data_discovery_lib import _classify_column, SheetMetadata, _detect_by_name
    sheets = {}
    for i in range(18):
        columns = [_classify_column(pd.Series(["a", "b"], name=f"role{j}_{'id' if i % 2 else 'code'}"))
                   for j in range(10)]
        sheets[str(i)] = SheetMetadata(name=str(i), columns=columns, row_count=2, inspected_rows=2)
    hints = [hint for hint in _detect_by_name(sheets) if hint.column_a != hint.column_b]
    assert len(hints) == 64 and all(int(hint.column_a[4]) < 8 for hint in hints)


def test_reconciliation_reads_original_components_independently(monkeypatch):
    from lib import joins
    frames = {"Courses": pd.DataFrame({"code": ["a", "b"], "day": [1, 1]}),
              "Rooms": pd.DataFrame({"ref": ["b", "a"], "when": [1, 1]})}
    # An erroneous key projection could produce perfectly balanced counts and unique pairs.
    monkeypatch.setattr(joins, "_key_vector", lambda frame, columns: pd.Series(range(len(frame))))
    with pytest.raises(joins.JoinError, match="invalid source-row pair"):
        run_join_plan(frames, [plan([("code", "ref"), ("day", "when")])])
    assert "Schedule" not in frames


def test_cross_name_suffix_collision_rejects_entire_plan():
    from lib.joins import JoinError
    frames = {"Courses": pd.DataFrame({"code": [1], "ref": ["other"], "ref_x": [3]}),
              "Rooms": pd.DataFrame({"ref": [1]})}
    with pytest.raises(JoinError, match="suffix"):
        run_join_plan(frames, [plan([("code", "ref")])])
    assert set(frames) == {"Courses", "Rooms"}


def test_decimal_key_and_float_component_are_incompatible():
    from lib.joins import JoinError
    frames = {"Courses": pd.DataFrame({"code": ["01"], "fee": [Decimal("0.1")]}),
              "Rooms": pd.DataFrame({"ref": ["01"], "value": [0.1]})}
    with pytest.raises(JoinError, match="Incompatible"):
        run_join_plan(frames, [plan([("code", "ref"), ("fee", "value")])])
