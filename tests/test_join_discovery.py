"""Offline discovery evidence, independent of join execution and agent choices."""
import json
import sqlite3

import pandas as pd
import pytest
from sqlalchemy import create_engine

import missions
from lib import data_discovery_lib as discovery
from lib.joins import JoinInstruction, run_join_plan
from lib.population import frame_digest
from service_layer import run_analysis_pipeline
from test_mission_reliability import runtime


def discover(frames):
    sheets = {k: discovery._create_sheet_metadata(v, k) for k, v in frames.items()}
    return discovery._verify_by_value_overlap(frames, discovery._detect_by_name(sheets))


def pair(a, b, label="item_id"):
    return {k: pd.DataFrame({label: pd.Series(v, dtype=object)}) for k, v in (("A", a), ("B", b))}


def test_shared_name_is_symmetric_and_preserves_directional_evidence():
    frames = pair(range(100), [1, 1, 2], "region")
    forward, = discover(frames)
    reverse, = discover(dict(reversed(list(frames.items()))))
    assert forward == reverse
    assert forward.cardinality == "one_to_many" and forward.shared_keys == 2
    assert forward.side_a.matched_rows == 2 and forward.side_b.matched_rows == 3
    assert forward.join_type_hint == "left" and forward.left_sheet_hint == "B"


def test_case_collision_never_silently_overwrites_a_label():
    frames = {"A": pd.DataFrame({"ID": [1], "id": [1]}), "B": pd.DataFrame({"Id": [1]})}
    assert discover(frames) == []
    frames["B"].columns = ["ID"]
    rel, = discover(frames)
    assert rel.column_a == rel.column_b == "ID"


@pytest.mark.parametrize("a,b", [
    ([1, 2.5], [1, 2.5]), ([True, 1], [True, 1]), ([1, 2], [1.0, 2.0]),
    ([0, 1], [False, True]), (["01", "02"], [1, 2]), ([None], [None]),
    ([2**53 + 1], [2**53]), (["01"], ["1"]),
])
def test_discovery_uses_exact_native_key_types_and_values(a, b):
    assert discover(pair(a, b)) == []


def test_large_overlap_is_invariant_to_order_and_frequency():
    frames = pair(range(100_000), range(99_999, -1, -1))
    rel, = discover(frames)
    assert rel.scope == "complete" and rel.shared_keys == rel.matched_pairs == 100_000
    assert rel.join_type_hint == "inner" and rel.cardinality == "one_to_one"
    frames["B"] = frames["B"].iloc[::-1]
    assert discover(frames) == [rel]
    rel, = discover(pair([2**63 + 1, 2**63 + 2], [2**63 + 1] * 10_000 + [2**63 + 2]))
    assert rel.shared_keys == 2 and rel.matched_pairs == 10_001


def test_preservation_matches_executor_for_nulls_and_partial_coverage():
    frames = pair([1, 1, 2, None, 3], [1, 2])
    digests = {k: frame_digest(v) for k, v in frames.items()}
    rel, = discover(frames)
    assert rel.join_type_hint == "left" and rel.left_sheet_hint == "A"
    assert rel.cardinality == "many_to_one" and rel.shared_keys == 2
    assert rel.side_a.null_rows == 1 and rel.side_a.unmatched_rows == 2
    assert rel.side_b.repeated_rows == 1 and rel.matched_pairs == 3
    assert {k: frame_digest(v) for k, v in frames.items()} == digests
    plan = JoinInstruction(left_sheet="A", right_sheet="B", on_column="item_id", result_name="result",
                           purpose="Preserve A", join_type=rel.join_type_hint, output_grain="left_row",
                           preserve="all_left", expected_cardinality=rel.cardinality)
    audit = run_join_plan(frames, [plan]).audits["result"]
    assert audit.actual_rows == 5 and audit.matched_pairs == rel.matched_pairs
    for observed, audited in [(rel.side_a, audit.left), (rel.side_b, audit.right)]:
        for key, value in observed.model_dump().items():
            assert getattr(audited, key) == value


@pytest.mark.parametrize("a,b,card,pairs", [
    ([1, 1, 2], [1, 1, 1, 2], "many_to_many", 7),
    ([1, None], [1], "one_to_one", 1),
    ([1, 2], [1, 3], "one_to_one", 1),
])
def test_no_default_join_when_population_or_grain_is_ambiguous(a, b, card, pairs):
    rel, = discover(pair(a, b))
    assert rel.join_type_hint == "unknown" and rel.left_sheet_hint is None
    assert rel.cardinality == card and rel.matched_pairs == pairs


def test_sql_sample_cannot_prove_uniqueness_or_hide_late_type_conflict(tmp_path):
    path = tmp_path / "late.db"
    with sqlite3.connect(path) as db:
        for name, tail in [("A", 500), ("B", 0), ("C", "1")]:
            db.execute(f"CREATE TABLE {name} (item_id)")
            db.executemany(f"INSERT INTO {name} VALUES (?)", [(i,) for i in range(500)] + [(tail,)])
    uri = f"sqlite:///{path}"
    engine = create_engine(uri)
    try:
        sample = discovery.run_sql_discovery(engine, "db")
    finally:
        engine.dispose()
    assert len(sample.relationships) == 3 and sample.suggested_joins == []
    for rel in sample.relationships:
        assert rel.scope == "sampled" and rel.shared_keys == 500
        assert rel.cardinality == rel.join_type_hint == "unknown"
    full, frames = missions._load_sql_source(uri)
    rel, = full.relationships
    assert (rel.sheet_a, rel.sheet_b, rel.cardinality) == ("A", "B", "one_to_many")
    assert rel.side_b.duplicate_keys == 1 and rel.scope == "complete"
    assert full.sheets["C"].inspected_rows == 501 and frames["C"].iloc[-1, 0] == "1"


@pytest.mark.parametrize("is_sql", [False, True])
async def test_full_mission_regenerates_relationships_for_strategy(tmp_path, runtime, is_sql):
    # No matching keys occur in the two SQL prefixes.
    sales = pd.DataFrame({"id": range(1000), "amount": range(1000), "cost": range(1000)})
    regions = pd.DataFrame({"id": [*range(500, 1000), *range(500)], "note": ["PRIVATE_VALUE"] * 1000})
    if is_sql:
        path = tmp_path / "orders.db"
        with sqlite3.connect(path) as db:
            sales.to_sql("Sales", db, index=False)
            regions.to_sql("Regions", db, index=False)
        source = f"sqlite:///{path}"
    else:
        path = tmp_path / "orders.xlsx"
        with pd.ExcelWriter(path) as writer:
            sales.to_excel(writer, sheet_name="Sales", index=False)
            regions.to_excel(writer, sheet_name="Regions", index=False)
        source = str(path)
    result = await run_analysis_pipeline(source, is_sql=is_sql)
    assert result["analysis_status"] == "completed" and result["presentation_status"] == "generated"
    prompt = runtime.multi.await_args.args[0]
    payload, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("{"):])
    assert len(payload["relationships"]) == 1
    assert "confidence" not in json.dumps(payload) and "PRIVATE_VALUE" not in prompt
    rel, = payload["relationships"]
    assert rel["scope"] == "complete" and rel["shared_keys"] == rel["matched_pairs"] == 1000
    assert rel["cardinality"] == "one_to_one" and rel["join_type_hint"] == "inner"
    assert all(s["inspected_rows"] == 1000 for s in payload["sheets"].values())
    assert result["join_audits"]["Joined sales"].actual_rows == 1000


def test_discovery_limits_work_reuses_summaries_and_discloses_skips(monkeypatch):
    frames = {k: pd.DataFrame({"item_id": [1, 2]}) for k in "ABCD"}
    sheets = {k: discovery._create_sheet_metadata(v, k) for k, v in frames.items()}
    calls = []
    summarize = discovery._key_summary

    def counted(series):
        calls.append(series.name)
        return summarize(series)

    monkeypatch.setattr(discovery, "_key_summary", counted)
    result = discovery._discovery_map("data", "excel", sheets, frames)
    assert len(result.relationships) == 6 and len(calls) == 4
    monkeypatch.setattr(discovery, "MAX_PLAN_CELLS", 8)
    result = discovery._discovery_map("data", "excel", sheets, frames)
    assert len(result.relationships) == 2
    assert any("skipped" in note for note in result.relationship_limitations)
    assert not result.suggested_joins and all(r.join_type_hint == "unknown" for r in result.relationships)
    assert any("output limits" in note for note in result.relationship_limitations)
    monkeypatch.setattr(discovery, "MAX_INPUT_ROWS", 3)
    result = discovery._discovery_map("data", "excel", sheets, frames)
    assert result.relationships == [] and result.relationship_limitations


def test_name_budget_prioritizes_identifiers_and_discloses_incomplete_search(monkeypatch):
    frames = {k: pd.DataFrame({"area": [1, 2], "z_id": [1, 2]}) for k in "AB"}
    sheets = {k: discovery._create_sheet_metadata(v, k) for k, v in frames.items()}
    monkeypatch.setattr(discovery, "MAX_SHARED_CANDIDATES", 1)
    result = discovery._discovery_map("data", "excel", sheets, frames)
    assert [r.column_a for r in result.relationships] == ["z_id"]
    assert any("candidate limit" in note for note in result.relationship_limitations)
    monkeypatch.setattr(discovery, "MAX_NAME_COMPARISONS", 1)
    result = discovery._discovery_map("data", "excel", sheets, frames)
    assert any("comparison limit" in note for note in result.relationship_limitations)


def test_tiny_overlap_reports_evidence_and_counts_duplicates_outside_overlap():
    rel, = discover(pair([*range(100), 0], [*range(99, 199), 198]))
    assert rel.shared_keys == rel.matched_pairs == 1
    assert rel.cardinality == "many_to_many" and rel.join_type_hint == "unknown"
    assert rel.side_a.repeated_rows == rel.side_b.repeated_rows == 0
    assert rel.side_a.unmatched_rows == rel.side_b.unmatched_rows == 100


def test_sql_regenerates_name_candidates_after_an_empty_prefix(tmp_path):
    path = tmp_path / "prefix.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE Orders (customer_id INTEGER)")
        db.executemany("INSERT INTO Orders VALUES (?)", [(None,)] * 500 + [(1,), (1,)])
        db.execute("CREATE TABLE Customers (id INTEGER)")
        db.execute("INSERT INTO Customers VALUES (1)")
    uri = f"sqlite:///{path}"
    engine = create_engine(uri)
    try:
        preview = discovery.run_sql_discovery(engine, "db")
    finally:
        engine.dispose()
    assert discovery._detect_by_name(preview.sheets) == []
    full, _ = missions._load_sql_source(uri)
    rel, = full.relationships
    assert (rel.column_a, rel.column_b) == ("id", "customer_id")
    assert rel.side_b.null_rows == 500 and rel.side_b.non_null_rows == 2
    assert rel.left_sheet_hint == "Orders" and rel.cardinality == "one_to_many"
    assert "Orders LEFT JOIN Customers" in full.suggested_joins[0]


def test_cross_name_evidence_is_stable_across_column_order_and_budget(monkeypatch):
    monkeypatch.setattr(discovery, "MAX_STEMS_PER_TABLE", 2)
    monkeypatch.setattr(discovery, "MAX_CROSS_CANDIDATES", 1)
    frames = {"A": pd.DataFrame({f"{k}_code": ["01", "02"] for k in "cba"}),
              "B": pd.DataFrame({f"{k}_id": ["01", "02"] for k in "abc"})}
    sheets = {k: discovery._create_sheet_metadata(v, k) for k, v in frames.items()}
    result = discovery._discovery_map("data", "excel", sheets, frames)
    rel, = result.relationships
    assert (rel.column_a, rel.column_b) == ("a_code", "a_id")
    assert len(result.relationship_limitations) == 3
    assert discover({k: frames[k].iloc[:, ::-1] for k in ("B", "A")}) == [rel]
