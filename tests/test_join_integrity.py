"""Synthetic relational integrity regressions, using source positions rather than entity assumptions."""

from types import SimpleNamespace

import pandas as pd
import pytest

import missions
from schema import JoinInstruction
from test_mission_reliability import runtime


def contract(**updates):
    fields = dict(left_sheet="Invoices", right_sheet="Payments", on_column="code", join_type="inner",
                  result_name="Combined", expected_cardinality="one_to_one", purpose="Compare recorded payments.",
                  output_grain="row_pair", preserve="join_semantics")
    return JoinInstruction(**(fields | updates))


def execute(tables, *instructions):
    return missions._run_joins_sync(tables, SimpleNamespace(joins_to_execute=list(instructions)))


def test_null_keys_never_match():
    tables = {"Invoices": pd.DataFrame({"code": ["A", None]}), "Payments": pd.DataFrame({"code": ["A", None]})}
    execute(tables, contract())
    assert tables["Combined"].code.tolist() == ["A"]


def test_unexpected_many_to_many_fails_before_merge():
    tables = {name: pd.DataFrame({"code": [7, 7]}) for name in ("Invoices", "Payments")}
    with pytest.raises(ValueError):
        execute(tables, contract())
    assert "Combined" not in tables


def test_collision_does_not_replace_source():
    tables = {name: pd.DataFrame({"code": [1]}) for name in ("Invoices", "Payments")}
    before = tables["Invoices"]
    with pytest.raises(ValueError):
        execute(tables, contract(result_name="Invoices"))
    assert tables["Invoices"] is before


@pytest.mark.parametrize("how,lrows,rrows,n", [
    ("inner", ["empty", "same"], ["empty", "same"], 2),
    ("left", ["absent", "empty", "null", "same"], ["empty", "same"], 4),
    ("outer", ["absent", "empty", "null", "same"], ["absent", "empty", "null", "same"], 6),
])
def test_key_membership_and_audit(how, lrows, rrows, n):
    tables = {"Invoices": pd.DataFrame({"code": ["left", "", None, "0"], "l": ["absent", "empty", "null", "same"]}),
              "Payments": pd.DataFrame({"code": ["right", "", None, "0"], "r": ["absent", "empty", "null", "same"]})}
    audit = execute(tables, contract(join_type=how)).audits["Combined"]
    output = tables["Combined"]
    assert sorted(output.l.dropna()) == sorted(lrows) and sorted(output.r.dropna()) == sorted(rrows)
    assert audit.expected_rows == audit.actual_rows == len(output) == n and audit.matched_pairs == 2
    for side in (audit.left, audit.right):
        assert (side.input_rows, side.non_null_rows, side.null_rows, side.distinct_keys) == (4, 3, 1, 3)
        assert (side.matched_rows, side.unmatched_rows, side.unmatched_non_null_rows) == (2, 2, 1)


@pytest.mark.parametrize("domain,keys_left,keys_right,card,grain,counts", [
    ("retail", [1, 2], [1, 2], "one_to_one", "left_row", (1, 1, 2)),
    ("finance", [1, 2], [1, 1, 2], "one_to_many", "right_row", (2, 1, 3)),
    ("logistics", [1, 1, 2], [1, 2], "many_to_one", "left_row", (1, 2, 3)),
    ("education", [1, 1, 2], [1, 1, 1, 2], "many_to_many", "row_pair", (3, 2, 7)),
])
def test_directional_multiplicity_and_amounts(domain, keys_left, keys_right, card, grain, counts):
    left = pd.DataFrame({"code": keys_left, "amount": range(10, 10 + len(keys_left))})
    right = pd.DataFrame({"code": keys_right, "tag": range(len(keys_right))})
    tables = {domain: left, "Related": right}
    plan = contract(left_sheet=domain, right_sheet="Related", expected_cardinality=card, output_grain=grain,
                    expansion_justification="Enumerate each eligible course and timetable pairing." if card == "many_to_many" else None,
                    max_output_rows=counts[2])
    audit = execute(tables, plan).audits["Combined"]
    assert (audit.left.max_copies, audit.right.max_copies, audit.actual_rows) == counts
    assert [root.max_copies for root in audit.lineage] == list(counts[:2])
    assert audit.expected_rows == counts[2] and audit.actual_cardinality == card
    assert len(tables[domain]) == len(keys_left)
    if card == "one_to_many":
        assert tables["Combined"].amount.sum() == 31 and left.amount.sum() == 21
        assert any("source-level" in line for line in audit.limitations())


@pytest.mark.parametrize("changes", [{"expected_cardinality": "many_to_many"},
    {"expected_cardinality": "many_to_many", "expansion_justification": "Compare pairs."},
    {"expected_cardinality": "many_to_many", "expansion_justification": "Compare pairs.", "max_output_rows": 8,
     "output_grain": "right_row"}, {"purpose": " "}])
def test_invalid_contracts(changes):
    with pytest.raises(ValueError):
        contract(**changes)


@pytest.mark.parametrize("overrides,reason", [
    ({"output_grain": "left_row"}, "grain"), ({"preserve": "all_left"}, "preservation"),
    ({"expected_cardinality": "many_to_one"}, "observed"), ({"max_output_rows": 1}, "bound")])
def test_contract_violations_do_not_reach_match(overrides, reason, monkeypatch):
    import lib.joins as joins
    monkeypatch.setattr(joins, "_match_positions", lambda *args: pytest.fail("Unsafe merge attempted"))
    tables = {"Invoices": pd.DataFrame({"code": [1, 2]}), "Payments": pd.DataFrame({"code": [1, 1]})}
    with pytest.raises(joins.JoinError, match=reason) as exc:
        execute(tables, contract(**({"expected_cardinality": "one_to_many"} | overrides)))
    assert exc.value.rejection.prediction.expected_rows == 2 and exc.value.rejection.actual_rows is None


def test_independent_application_bound_before_allocation(monkeypatch):
    import lib.joins as joins
    monkeypatch.setattr(joins, "MAX_OUTPUT_ROWS", 8)
    monkeypatch.setattr(joins, "_match_positions", lambda *args: pytest.fail("Expanded before bound check"))
    tables = {name: pd.DataFrame({"code": [1, 1, 1]}) for name in ("Invoices", "Payments")}
    with pytest.raises(joins.JoinError, match="bound") as exc:
        execute(tables, contract(expected_cardinality="many_to_many", max_output_rows=50,
                                 expansion_justification="Compare all allocations."))
    assert exc.value.rejection.prediction.expected_rows == 9


def test_incompatible_types_and_leading_zero_identifiers():
    left = pd.DataFrame({"code": ["01", "1", "000"]})
    tables = {"Invoices": left, "Payments": pd.DataFrame({"code": [1, 0]})}
    with pytest.raises(ValueError, match="types"):
        execute(tables, contract())
    tables["Payments"] = pd.DataFrame({"code": ["1", "0"]})
    execute(tables, contract())
    assert tables["Combined"].code.tolist() == ["1"] and tables["Invoices"].code.tolist() == ["01", "1", "000"]


def test_outer_zeros_and_nullable_large_integer_values_remain_exact():
    large = 2**53 + 3
    tables = {"Invoices": pd.DataFrame({"code": pd.array([0, large, None], dtype="Int64"), "amount": [1, large, 3]}),
              "Payments": pd.DataFrame({"code": pd.array([0, None, large + 1], dtype="Int64"), "rate": [large, 5, 6]})}
    execute(tables, contract(join_type="outer"))
    out = tables["Combined"]
    assert out.code.dropna().tolist() == [0, large, large + 1]
    assert out.rate.dropna().tolist() == [large, 5, 6] and out.amount.dropna().tolist() == [1, large, 3]
    assert out.code.isna().sum() == 2


@pytest.mark.parametrize("left,right,how,count", [
    ([], [], "inner", 0), ([], [2], "outer", 1), ([1], [], "left", 1),
    ([1], [2], "inner", 0), ([1], [2], "outer", 2)])
def test_empty_and_disjoint_sources(left, right, how, count):
    tables = {"Invoices": pd.DataFrame({"code": left}), "Payments": pd.DataFrame({"code": right})}
    audit = execute(tables, contract(join_type=how)).audits["Combined"]
    assert audit.matched_pairs == 0 and audit.actual_rows == count == len(tables["Combined"])


@pytest.mark.parametrize("fault", ["extra", "same_size_wrong_pair", "duplicate", "payload"])
def test_independent_reconciliation_fails_on_corrupt_output(fault, monkeypatch):
    import lib.joins as joins
    import numpy as np
    tables = {name: pd.DataFrame({"code": [1, 2], name: [4, 8]}) for name in ("Invoices", "Payments")}
    if fault == "payload":
        materialize = joins._materialize
        def corrupt(*args):
            output = materialize(*args)
            output["Payments"] = [8, 4]
            return output
        monkeypatch.setattr(joins, "_materialize", corrupt)
    else:
        lpos, rpos = {"extra": ([0, 1, 1], [0, 1, 1]), "same_size_wrong_pair": ([0, 1], [1, 0]),
                      "duplicate": ([0, 0], [0, 0])}[fault]
        monkeypatch.setattr(joins, "_match_positions", lambda *args: (np.array(lpos), np.array(rpos)))
    with pytest.raises(joins.JoinError) as exc:
        execute(tables, contract())
    assert exc.value.rejection.prediction.expected_rows == 2 and "Combined" not in tables


def test_chained_plan_tracks_original_multiplicity_and_discards_failed_batches():
    tables = {"Orders": pd.DataFrame({"code": [1, 2], "fee": [30, 60]}),
              "Items": pd.DataFrame({"code": [1, 1, 2], "sku": ["a", "b", "b"]}),
              "Warehouse": pd.DataFrame({"sku": ["a", "b"]})}
    first = contract(left_sheet="Orders", right_sheet="Items", expected_cardinality="one_to_many", output_grain="right_row")
    last = contract(left_sheet="Combined", right_sheet="Warehouse", on_column="sku", result_name="Routed",
                    expected_cardinality="many_to_one", output_grain="left_row")
    with pytest.raises(ValueError, match="collides") as caught:
        execute(tables, first, last.model_copy(update={"result_name": "Combined"}), last)
    rejection = caught.value.rejection
    assert [a.contract.result_name for a in rejection.discarded_audits] == ["Combined"]
    assert rejection.unattempted_results == ("Routed",)
    assert set(tables) == {"Orders", "Items", "Warehouse"}
    batch = execute(tables, first, last)
    roots = {r.source: r for r in batch.audits["Routed"].lineage}
    assert roots["Orders"].max_copies == 2 and roots["Orders"].role == "left/left"
    assert roots["Items"].max_copies == 1 and roots["Warehouse"].max_copies == 2
    assert batch.audits["Routed"].left.max_copies == 1


def relational_fixture(tmp_path, route, left_ids=("01", "1")):
    import sqlite3
    orders = pd.DataFrame({"code": list(left_ids), "fee": [100, 300]})
    events = pd.DataFrame({"code": ["01", "01", "1"], "status": ["open", "closed", "closed"]})
    if route == "sql":
        path = tmp_path / "operations.sqlite"
        with sqlite3.connect(path) as db:
            orders.to_sql("Orders", db, index=False, if_exists="replace")
            events.to_sql("Events", db, index=False, if_exists="replace")
        return f"sqlite:///{path}"
    path = tmp_path / "operations.xlsx"
    with pd.ExcelWriter(path) as writer:
        orders.to_excel(writer, sheet_name="Orders", index=False)
        events.to_excel(writer, sheet_name="Events", index=False)
    return str(path)


def configure_route(runtime, *, claim_scope="joined_rows"):
    import json
    import agents
    from schema import AggregateClaim, AnalystOutput

    instruction = contract(left_sheet="Orders", right_sheet="Events", expected_cardinality="one_to_many",
                           output_grain="right_row", preserve="all_right", purpose="Describe recorded events by order.")
    strategy = runtime.multi.return_value.output
    strategy.joins_to_execute = [instruction]
    strategy.per_sheet_plans = [strategy.per_sheet_plans[0].model_copy(update={"sheet_name": "Combined"})]

    async def analyst(prompt, *, deps):
        assert "one_to_many" in prompt and "matched_pairs" in prompt
        measured = json.loads(await agents.measure_table(SimpleNamespace(deps=deps), "Combined"))
        assert measured["population"] == "joined_rows" and measured["denominator"] == 3
        claim = AggregateClaim(table="Combined", population=claim_scope, unit="count", numerator=3, denominator=3,
                               value=3, evidence_id=measured["evidence_id"])
        return SimpleNamespace(output=AnalystOutput(claims=[claim], hypothesis_validation="Descriptive only.",
                    validation_notes=[], final_report_markdown="Event rows: [[1]]", join_limitations=["All fees are additive."]))
    runtime.analyst.side_effect = analyst


@pytest.mark.parametrize("route", ["excel", "sql"])
async def test_orchestrated_audit_publication_and_refresh(tmp_path, runtime, route):
    import json
    import sqlite3
    from pptx import Presentation
    from service_layer import run_analysis_pipeline

    configure_route(runtime)
    source = relational_fixture(tmp_path, route)
    good = await run_analysis_pipeline(source, is_sql=route == "sql")
    assert good["presentation_status"] == "generated" and "joined rows (count): 3 (3/3)" in good["narrative"]
    audit = good["join_audits"]["Combined"]
    assert audit.left.max_copies == 2 and audit.actual_rows == audit.expected_rows == 3
    deps = runtime.analyst.await_args.kwargs["deps"]
    assert deps.dfs["Combined"].fee.sum() == 500 and deps.dfs["Orders"].fee.sum() == 400
    payload = json.loads(runtime.critic.await_args.args[0])
    assert payload["join_audits"]["Combined"] == audit.model_dump(mode="json")
    assert payload["report"]["join_limitations"] == audit.limitations()
    visible = " ".join(shape.text for slide in Presentation(good["pptx_path"]).slides for shape in slide.shapes
                       if shape.has_text_frame)
    assert "source-level measures" in visible and "Business relationship unverified" in visible
    assert "All fees are additive" not in visible
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT row_count_after_join FROM join_records").fetchall() == [(3,)]
    # Same column schema and counts, but a duplicate replaces the unique second order.
    relational_fixture(tmp_path, route, left_ids=("01", "01"))
    bad = await run_analysis_pipeline(source, is_sql=route == "sql")
    assert bad["analysis_status"] == "incomplete" and bad["validation_status"] == "failed"
    assert bad["pptx_path"] is None and not bad["join_audits"]
    assert bad["join_failure"].prediction.actual_cardinality == "many_to_many"
    assert "planning suggestions" in runtime.multi.await_args.args[0]
    runtime.critic.assert_awaited_once()
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT row_count_after_join FROM join_records").fetchall() == [(3,)]


@pytest.mark.parametrize("fault", ["source_scope", "inflated_total", "mutation", "omit_join_scope"])
async def test_join_gates_remain_fail_closed(fault, tmp_path, runtime, monkeypatch):
    import sqlite3
    from service_layer import run_analysis_pipeline
    configure_route(runtime, claim_scope="analytical_rows" if fault == "source_scope" else "joined_rows")
    if fault == "mutation":
        synthesize = missions._shared_phase5_synthesis
        async def corrupt(deps, *args):
            deps.dfs["Combined"].loc[0, "fee"] = 123
            return await synthesize(deps, *args)
        monkeypatch.setattr(missions, "_shared_phase5_synthesis", corrupt)
    elif fault == "inflated_total":
        analyze = runtime.analyst.side_effect
        async def inflated(*args, **kwargs):
            result = await analyze(*args, **kwargs)
            duplicated_fees = int(kwargs["deps"].dfs["Combined"].fee.sum())
            result.output.claims[0] = result.output.claims[0].model_copy(
                update={"numerator": duplicated_fees, "value": duplicated_fees})
            return result
        runtime.analyst.side_effect = inflated
    elif fault == "omit_join_scope":
        from test_mission_reliability import break_layout
        break_layout(monkeypatch, omit="aggregates")
    result = await run_analysis_pipeline(relational_fixture(tmp_path, "excel"))
    assert result["pptx_path"] is None
    if fault == "omit_join_scope":
        assert result["presentation_status"] == "failed"
    else:
        assert result["validation_status"] == "failed"
        runtime.presentation.assert_not_called()
        with sqlite3.connect(runtime.memory) as db:
            assert db.execute("SELECT count(*) FROM join_records").fetchone() == (0,)


@pytest.mark.parametrize("mode", ["separate", "joined"])
async def test_inconsistent_join_mode_stops_before_analysis(mode, tmp_path, runtime):
    from service_layer import run_analysis_pipeline
    configure_route(runtime)
    strategy = runtime.multi.return_value.output
    strategy.analysis_mode = mode
    if mode == "joined":
        strategy.joins_to_execute = []
    result = await run_analysis_pipeline(relational_fixture(tmp_path, "excel"))
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    runtime.analyst.assert_not_called()


async def test_legacy_configuration_cannot_be_persisted_as_a_new_success(tmp_path):
    import sqlite3
    from memory_manager import MemoryManager
    from memory_schema import AnalystMemoryStore, JoinMemoryRecord

    path = tmp_path / "memory.sqlite"
    legacy = JoinMemoryRecord(schema_hash="test", left_sheet="A", right_sheet="B", on_column="id",
                              join_type="inner", result_name="ab", row_count_after_join=4, critic_score=.9)
    async with MemoryManager(path).session() as manager:
        store = AnalystMemoryStore(schema_hash="test")
        await manager.persist(store, [legacy], [], critic_approved=True)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM join_records").fetchone() == (0,)


@pytest.mark.parametrize("route", ["excel", "sql"])
def test_mixed_native_identifiers_fail_without_stringification(tmp_path, route):
    import sqlite3
    from lib.data_discovery_lib import load_file_discovery
    if route == "sql":
        path = tmp_path / "typed.sqlite"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE Invoices(code)")
            db.executemany("INSERT INTO Invoices VALUES (?)", [(1,), ("01",)])
            db.execute("CREATE TABLE Payments(code TEXT)")
            db.execute("INSERT INTO Payments VALUES ('1')")
        _, tables = missions._load_sql_source(f"sqlite:///{path}")
    else:
        path = tmp_path / "typed.xlsx"
        with pd.ExcelWriter(path) as writer:
            pd.DataFrame({"code": [1, "01"]}).to_excel(writer, sheet_name="Invoices", index=False)
            pd.DataFrame({"code": ["1"]}).to_excel(writer, sheet_name="Payments", index=False)
        _, tables = load_file_discovery(path)
    assert tables["Invoices"].code.tolist() == [1, "01"]
    with pytest.raises(ValueError, match="types"):
        execute(tables, contract())


def test_column_name_collision_after_suffixing_rolls_back():
    tables = {"Invoices": pd.DataFrame({"code": [0], "amount": [2], "amount_x": [4]}),
              "Payments": pd.DataFrame({"code": [0], "amount": [3]})}
    with pytest.raises(ValueError, match="suffix"):
        execute(tables, contract())
    assert "Combined" not in tables


@pytest.mark.parametrize("route", ["sql", "excel"])
async def test_mixed_numeric_key_stays_typed_while_measures_can_be_profiled(tmp_path, route, runtime):
    import sqlite3
    from lib.data_discovery_lib import load_file_discovery
    if route == "sql":
        path = tmp_path / "mixed.sqlite"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE Invoices(code, value)")
            db.executemany("INSERT INTO Invoices VALUES (?, ?)", [(1, 8), (2.5, 10.5)])
            db.execute("CREATE TABLE Payments(code REAL)")
            db.execute("INSERT INTO Payments VALUES (1.0)")
        _, tables = missions._load_sql_source(f"sqlite:///{path}")
    else:
        path = tmp_path / "mixed.xlsx"
        with pd.ExcelWriter(path) as writer:
            pd.DataFrame({"code": [1, 2.5], "value": [8, 10.5]}, dtype=object).to_excel(
                writer, sheet_name="Invoices", index=False)
            pd.DataFrame({"code": [1]}).to_excel(writer, sheet_name="Payments", index=False)
        _, tables = load_file_discovery(path)
    plan = runtime.multi.return_value.output.per_sheet_plans[0].model_copy(
        update={"sheet_name": "Invoices", "correlation_columns": ["code", "value"]})
    _, profile = await missions._profile_sheet_async(tables["Invoices"], plan)
    assert set(profile.correlations) == {"code", "value"}
    assert [type(v) for v in tables["Invoices"].code] == [int, float]
    with pytest.raises(ValueError, match="types"):
        execute(tables, contract())


async def test_agent_cannot_replace_application_owned_join_audit(tmp_path, runtime):
    import json
    from service_layer import run_analysis_pipeline
    configure_route(runtime)
    analyze = runtime.analyst.side_effect
    async def tamper(*args, **kwargs):
        result = await analyze(*args, **kwargs)
        audit = kwargs["deps"].evidence.join_audits["Combined"]
        kwargs["deps"].evidence.join_audits["Combined"] = audit.model_copy(update={"actual_rows": 999})
        return result
    runtime.analyst.side_effect = tamper
    result = await run_analysis_pipeline(relational_fixture(tmp_path, "excel"))
    assert result["presentation_status"] == "generated"
    payload = json.loads(runtime.critic.await_args.args[0])
    assert payload["join_audits"]["Combined"]["actual_rows"] == 3
    assert result["join_audits"]["Combined"].actual_rows == 3


def test_chained_column_origins_survive_suffixes():
    tables = {name: pd.DataFrame({"code": [7], "rate": [i]})
              for i, name in enumerate(["Invoices", "Payments", "Schools"])}
    second = contract(left_sheet="Combined", right_sheet="Schools", result_name="Chain")
    batch = execute(tables, contract(), second)
    audit = batch.audits["Chain"]
    columns = {r.source: {c.source_column: c.output_column for c in r.columns} for r in audit.lineage}
    assert columns["Invoices"]["rate"] == "rate_x" and columns["Payments"]["rate"] == "rate_y"
    assert columns["Schools"]["rate"] == "rate"
    assert tables["Chain"].iloc[0].to_dict() == {"code": 7, "rate_x": 0, "rate_y": 1, "rate": 2}


async def test_post_join_preflight_rechecks_derived_fingerprint(tmp_path, runtime, monkeypatch):
    from service_layer import run_analysis_pipeline
    configure_route(runtime)
    compute = missions._shared_phase3_joins
    async def corrupted(frames, *args):
        batch = await compute(frames, *args)
        frames["Combined"].loc[0, "fee"] = 0
        return batch
    monkeypatch.setattr(missions, "_shared_phase3_joins", corrupted)
    result = await run_analysis_pipeline(relational_fixture(tmp_path, "excel"))
    assert result["preflight"] == "failed" and result["pptx_path"] is None
    runtime.analyst.assert_not_called()


def test_zero_matches_cannot_seed_successful_memory():
    from memory_schema import JoinMemoryRecord
    tables = {"Invoices": pd.DataFrame({"code": [1]}), "Payments": pd.DataFrame({"code": [2]})}
    audit = execute(tables, contract(join_type="outer")).audits["Combined"]
    record = JoinMemoryRecord.from_audit("fixture", audit, .9)
    assert record.row_count_after_join == 2 and not record.eligible_for_storage("fixture")
