"""Review regressions for header provenance, frame identity and inferred exclusions."""
import json

import pandas as pd
import pytest
from openpyxl import Workbook
from openpyxl.worksheet.table import Table
from pptx import Presentation

from lib.data_discovery_lib import load_file_discovery
from lib.population import PopulationError, frame_digest
from service_layer import run_analysis_pipeline
from test_mission_reliability import runtime


def save_book(tmp_path, rows, *, merge=None, tables=(), auto=None, name="Transactions"):
    book = Workbook()
    sheet = book.active
    sheet.title = name
    for row in rows:
        sheet.append(row)
    if merge:
        sheet.merge_cells(merge)
    for i, ref in enumerate(tables):
        sheet.add_table(Table(displayName=f"Table{i}", ref=ref))
    sheet.auto_filter.ref = auto
    path = tmp_path / "fixture.xlsx"
    book.save(path)
    return path


@pytest.mark.parametrize("declaration", ["table", "filter"])
def test_header_below_merged_title(tmp_path, declaration):
    path = save_book(tmp_path, [["Monthly activity"], ["Customer", "Amount"], ["A", 100], ["B", 200]],
                     merge="A1:B1", tables=["A2:B4"] if declaration == "table" else (),
                     auto="A2:B4" if declaration == "filter" else None)
    discovery, frames = load_file_discovery(path)
    frame = frames["Transactions"]
    assert frame.columns.tolist() == ["Customer", "Amount"] and frame.Amount.tolist() == [100, 200]
    pop = discovery.sheets["Transactions"].population
    assert frame.index.tolist() == [3, 4] and pop.included_ranges == ((3, 4),)
    assert pop.header_row == 2 and pop.preamble_ranges == ((1, 1),)
    assert (pop.loaded_count, pop.included_count, pop.excluded_count) == (2, 2, 0)


@pytest.mark.parametrize("change", ["rename", "order", "label_type", "index_name", "index_kind", "dtype",
                                    "value", "membership", "shape", "index_order"])
def test_frame_identity(change):
    original = pd.DataFrame([[1, 1], [2, 2]], columns=[1, "units"])
    assert frame_digest(original.copy(deep=True)) == frame_digest(original)
    changed = original.copy()
    if change == "rename":
        changed.columns = [1, "cost"]
    elif change == "order":
        changed = changed.iloc[:, ::-1]
    elif change == "label_type":
        changed.columns = ["1", "units"]
    elif change == "index_name":
        changed.index.name = "source row"
    elif change == "index_kind":
        changed.index = pd.Index([0, 1], dtype="int64")
    elif change == "dtype":
        changed = changed.astype("Int64")
    elif change == "value":
        changed.iloc[0, 0] = 3
    elif change == "membership":
        changed.index = [4, 8]
    elif change == "shape":
        changed = changed.iloc[:0]
    else:
        changed = changed.iloc[::-1]
    assert frame_digest(changed) != frame_digest(original)


async def test_plausible_merged_record_is_an_inference_in_published_deck(tmp_path, runtime):
    path = save_book(tmp_path, [["id", "amount"], [1, 10], [2, 20], [], ["Pending shipment"]],
                     name="Sales", merge="A5:B5", auto="A1:B3")
    result = await run_analysis_pipeline(str(path))
    pop = result["populations"]["Sales"]
    assert pop.uncertain and pop.method == "separated_footer"
    assert result["presentation_status"] == "generated"
    assert (pop.loaded_count, pop.included_count, pop.excluded_count) == (4, 2, 2)
    payload = json.loads(runtime.critic.await_args.args[0])
    limits = payload["report"]["population_limitations"]
    body = "\n".join(s.text for slide in Presentation(result["pptx_path"]).slides
                     for s in slide.shapes if s.has_text_frame)
    assert all(limit in body for limit in limits)
    for required in ("inferred", "4 loaded", "2 included", "2 excluded", "separator", "merged"):
        assert required in " ".join(limits).lower()


@pytest.mark.parametrize("layout", ["no_declaration", "conflicting_starts", "conflicting_ends",
                                    "multiple_tables", "horizontal_offset", "possible_earlier_record"])
def test_ambiguous_layouts_fail_before_profiling(tmp_path, layout):
    rows = [["Dispatch log"], ["SKU", "Quantity"], ["Part", 4], ["Spare", 8]]
    options = {"merge": "A1:B1", "tables": ["A2:B4"]}
    if layout == "no_declaration":
        options["tables"] = []
    elif layout == "conflicting_starts":
        options["auto"] = "A1:B4"
    elif layout == "conflicting_ends":
        options["auto"] = "A2:B3"
    elif layout == "multiple_tables":
        rows.extend([["Code", "Stock"], ["New", 5]])
        options["tables"].append("A5:B6")
    elif layout == "horizontal_offset":
        rows = [[None, *row] for row in rows]
        options = {"merge": "B1:C1", "tables": ["B2:C4"]}
    else:
        rows[0] = ["Prior shipment", 12]
        options.pop("merge")
    path = save_book(tmp_path, rows, name="Inventory", **options)
    with pytest.raises(PopulationError):
        load_file_discovery(path)


@pytest.mark.parametrize("header,selection", [(True, []), (0, []), (8, []), (2, [(2, 3)]),
                                               (2, [(1, 1)]), (1, [(3, 3)])])
def test_header_and_selection_must_agree(tmp_path, header, selection):
    path = save_book(tmp_path, [["Overview"], ["Code", "Units"], ["Part", 5]], merge="A1:B1", tables=["A2:B3"])
    with pytest.raises(PopulationError):
        load_file_discovery(path, header_overrides={"Transactions": header}, population_overrides={"Transactions": selection})


async def test_explicit_header_and_disjoint_selection_through_service(tmp_path, runtime):
    path = save_book(tmp_path, [["Unstructured title"], [], ["id", "amount"], [1, 4], [2, 8], [3, 6]], name="Sales")
    result = await run_analysis_pipeline(str(path), header_overrides={"Sales": 3},
                                         population_overrides={"Sales": [(4, 4), (6, 6)]})
    assert result["presentation_status"] == "generated"
    pop = result["populations"]["Sales"]
    assert (pop.header_method, pop.method) == ("explicit", "explicit_override")
    assert pop.preamble_ranges == ((1, 2),) and pop.included_ranges == ((4, 4), (6, 6))
    assert [x.rows for x in pop.exclusions] == [(5, 5)]
    assert (pop.loaded_count, pop.included_count, pop.excluded_count) == (3, 2, 1)
    frame = runtime.analyst.await_args.kwargs["deps"].dfs["Sales"]
    assert frame.index.tolist() == [4, 6] and frame.amount.tolist() == [4, 6]


def test_moved_header_and_separated_footer_reconcile_together(tmp_path):
    path = save_book(tmp_path, [["Summary"], ["Account", "Balance"], ["Cash", 10], ["Accrual", 15],
                                [], ["Unallocated balance"]], merge="A6:B6", auto="A2:B4")
    discovery, frames = load_file_discovery(path, header_overrides={"Transactions": 2})
    pop = discovery.sheets["Transactions"].population
    assert pop.header_method == "explicit" and pop.method == "separated_footer" and pop.uncertain
    assert pop.preamble_ranges == ((1, 1),) and [x.rows for x in pop.exclusions] == [(5, 5), (6, 6)]
    assert frames["Transactions"].index.tolist() == [3, 4]


def test_typed_fields_and_index_metadata_have_distinct_encodings():
    def digest(values):
        return frame_digest(pd.DataFrame({"value": pd.Series(values, dtype=object)}))
    assert digest([1, "2"]) != digest(["1", 2])
    assert digest(["ab", "c"]) != digest(["a", "bc"])
    base = pd.DataFrame({"item": pd.Categorical(["x"], categories=["x", "unused"])})
    changed = base.assign(item=base.item.cat.remove_unused_categories())
    assert frame_digest(base) != frame_digest(changed)
    base.index = pd.MultiIndex.from_tuples([("batch", 7)], names=["lot", "item"])
    assert frame_digest(base) == frame_digest(base.copy())
    assert frame_digest(base) != frame_digest(base.rename_axis(index=["site", "item"]))


@pytest.mark.parametrize("stage", ["backend", "validation"])
async def test_runtime_schema_substitution_is_rejected(stage, tmp_path, runtime, monkeypatch):
    import missions
    path = save_book(tmp_path, [["id", "amount"], [1, 30], [2, 60]], name="Sales")
    if stage == "backend":
        original = missions.load_file_discovery
        def load(*args, **kwargs):
            discovery, dfs = original(*args, **kwargs)
            dfs["Sales"].rename(columns={"amount": "price"}, inplace=True)
            return discovery, dfs
        monkeypatch.setattr(missions, "load_file_discovery", load)
    else:
        original = missions._shared_phase5_synthesis
        async def synthesize(deps, *args, **kwargs):
            deps.dfs["Sales"].rename(columns={"amount": "price"}, inplace=True)
            return await original(deps, *args, **kwargs)
        monkeypatch.setattr(missions, "_shared_phase5_synthesis", synthesize)
    result = await run_analysis_pipeline(str(path))
    assert result["pptx_path"] is None
    if stage == "backend":
        assert result["preflight"] == "failed"
        runtime.multi.assert_not_called()
        runtime.analyst.assert_not_called()
    else:
        assert result["validation_status"] == "failed" and "reconciled source population" in result["reason"]
    runtime.presentation.assert_not_called()


@pytest.mark.parametrize("multi", [False, True])
async def test_prompts_exclude_source_samples_and_runtime_digest(tmp_path, runtime, multi):
    path = save_book(tmp_path, [["id", "amount", "memo"], [1, 30, "private-fixture-cell"], [2, 60, "other"]],
                     name="Sales")
    if multi:
        from openpyxl import load_workbook
        book = load_workbook(path)
        other = book.create_sheet("Regions")
        other.append(["id", "region"])
        other.append([1, "Example"])
        book.save(path)
        book.close()
    _, frames = load_file_discovery(path)
    fingerprint = frame_digest(frames["Sales"])
    result = await run_analysis_pipeline(str(path))
    assert result["presentation_status"] == "generated"
    for agent in runtime.agents:
        for call in agent.await_args_list:
            prompt = call.args[0]
            assert "private-fixture-cell" not in prompt and fingerprint not in prompt


def test_empty_selection_below_offset_header_preserves_schema(tmp_path):
    path = save_book(tmp_path, [[], [], ["Daily cash"], ["Code", "Balance"], ["Assets", 70]],
                     merge="A3:B3", auto="A4:B5")
    disc, frames = load_file_discovery(path, population_overrides={"Transactions": []})
    pop = disc.sheets["Transactions"].population
    assert frames["Transactions"].empty and frames["Transactions"].columns.tolist() == ["Code", "Balance"]
    assert (pop.loaded_count, pop.excluded_count) == (1, 1) and pop.exclusions[0].rows == (5, 5)


def test_table_column_definitions_must_match_offset_header(tmp_path):
    from openpyxl import load_workbook
    path = save_book(tmp_path, [[], ["Site", "Reading"], ["West", 15]], tables=["A2:B3"])
    book = load_workbook(path)
    book.active["A2"] = "Station"
    book.save(path)
    book.close()
    with pytest.raises(PopulationError, match="column definitions"):
        load_file_discovery(path)


def test_categorical_fingerprint_is_independent_of_display_options():
    series = pd.Categorical(["item-0"], categories=[f"item-{i}" for i in range(40)], ordered=True)
    frame = pd.DataFrame({"inventory": series})
    with pd.option_context("display.max_categories", 3):
        short_display = frame_digest(frame)
    with pd.option_context("display.max_categories", 40):
        assert frame_digest(frame) == short_display
    assert frame_digest(frame.assign(inventory=series.as_unordered())) != short_display
