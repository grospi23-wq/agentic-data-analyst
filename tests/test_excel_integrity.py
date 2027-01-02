"""Workbook integrity checks through real Excel discovery and offline publication."""
from datetime import datetime
import json
from types import SimpleNamespace

import pytest
from openpyxl.worksheet.filters import AutoFilter
from openpyxl.worksheet.table import Table
from pptx import Presentation

import missions
from lib.data_discovery_lib import load_file_discovery
from lib.population import PopulationError, frame_digest
from lib.validation import check_claims
from service_layer import run_analysis_pipeline
from test_mission_reliability import draft_for, runtime
from test_population_integrity import cache_formulas, workbook_path
from test_scalar_measurements import context, measure, report_for


async def test_string_headers_agree_with_metadata_and_measurements(tmp_path):
    stamp = datetime(2026, 12, 20)

    def setup(sheet):
        sheet.append([2026, stamp, "001"])
        sheet.append([10, 3.5, "01"])
        sheet.append([20, 2, "1"])
    path = workbook_path(tmp_path, setup)
    original = path.read_bytes()
    disc, frames = load_file_discovery(path)
    frame = frames["Sales"]
    meta = disc.sheets["Sales"]
    assert frame.columns.tolist() == [c.name for c in meta.columns] == ["2026", str(stamp), "001"]
    assert frame["2026"].tolist() == [10, 20] and frame["001"].tolist() == ["01", "1"]
    ctx = context(frame, "Sales")
    ctx.deps.evidence.populations["Sales"] = meta.population
    for label, expected in [("2026", "30"), (str(stamp), "5.5")]:
        row = await measure(ctx, "sum", table="Sales", column=label)
        assert row["result"]["value"] == expected
        assert not check_claims(report_for(row["claim"]), ctx.deps.evidence, frames)
    assert frame_digest(frame) == meta._frame_digest == load_file_discovery(path)[0].sheets["Sales"]._frame_digest
    assert path.read_bytes() == original


@pytest.mark.parametrize("label", [2026, datetime(2026, 12, 20)])
def test_header_collision_before_pandas_mangling(tmp_path, label):
    def setup(sheet):
        sheet.append([label, str(label)])
        sheet.append([1, 2])
    with pytest.raises(PopulationError, match="header"):
        load_file_discovery(workbook_path(tmp_path, setup))


@pytest.mark.parametrize("labels", [["id", " id "], [2026, "\t2026\u00a0"], ["id", ""], ["id", " \t"]])
def test_excel_header_whitespace_and_empty_labels(tmp_path, labels):
    def setup(sheet):
        sheet.append(labels)
        sheet.append([1])
    with pytest.raises(PopulationError, match="header"):
        load_file_discovery(workbook_path(tmp_path, setup))


def test_unique_excel_header_whitespace_is_preserved(tmp_path):
    labels = [" id ", "ID"]

    def setup(sheet):
        sheet.append(labels)
        sheet.append([1, 2])
    disc, frames = load_file_discovery(workbook_path(tmp_path, setup))
    assert frames["Sales"].columns.tolist() == [c.name for c in disc.sheets["Sales"].columns] == labels


def test_stored_empty_text_extends_population_but_formatting_does_not(tmp_path):
    def setup(sheet):
        sheet.append(["id", "note"])
        sheet.append([1, "first"])
        sheet["B4"] = ""
        sheet["D8"].number_format = "@"
    path = workbook_path(tmp_path, setup)
    disc, frames = load_file_discovery(path)
    frame = frames["Sales"]
    meta = disc.sheets["Sales"]
    assert meta.population.loaded_count == 3 and meta.population.included_ranges == ((2, 4),)
    assert frame.index.tolist() == [2, 3, 4] and frame.columns.tolist() == ["id", "note"]
    assert frame.loc[3].isna().all() and frame["id"].isna().tolist() == [False, True, True]
    assert frame.at[4, "note"] == "" and frame_digest(frame) == meta._frame_digest
    _, selected = load_file_discovery(path, population_overrides={"Sales": [(4, 4)]})
    assert selected["Sales"]["note"].to_dict() == {4: ""}


def test_stored_empty_text_is_not_a_blank_footer_separator(tmp_path):
    def setup(sheet):
        sheet.append(["id", "note"])
        sheet.append([1, "first"])
        sheet.auto_filter.ref = "A1:B2"
        sheet["A3"] = ""
        sheet.merge_cells("A4:B4")
        sheet["A4"] = "Notes"
    disc, frames = load_file_discovery(workbook_path(tmp_path, setup))
    assert disc.sheets["Sales"].population.uncertain
    assert frames["Sales"]["id"].tolist() == [1, "", "Notes"]


@pytest.mark.parametrize("case", ["uncached", "absent_string", "absent_number", "error", "cached_error"])
async def test_unknown_or_error_cells_block_before_strategy(tmp_path, case, runtime):
    def setup(sheet):
        sheet.append(["id", "amount"])
        sheet.append([1, 3])
        sheet.append([2, "#DIV/0!" if case == "error" else '=IF(TRUE,"private",0)'])
    path = workbook_path(tmp_path, setup)
    if case == "absent_string":
        cache_formulas(path, {"B3": ("str", None)})
    if case == "absent_number":
        cache_formulas(path, {"B3": ("n", None)})
    if case == "cached_error":
        cache_formulas(path, {"B3": ("e", "#VALUE!")})
    result = await run_analysis_pipeline(str(path))
    assert result["preflight"] == "failed" and result["pptx_path"] is None
    assert "B3" in result["reason"] and "private" not in result["reason"] and "#" not in result["reason"]
    assert ("error cell" if "error" in case else "no cached result") in result["reason"]
    for agent in runtime.agents:
        agent.assert_not_called()
    runtime.presentation.assert_not_called()
    _, frames = load_file_discovery(path, population_overrides={"Sales": [(2, 2)]})
    assert frames["Sales"].amount.tolist() == [3]


def test_cached_values_and_confirmed_empty_string_on_selected_sheet(tmp_path):
    def setup(sheet):
        sheet.append(["id"])
        sheet.append(["=1+2"])
        selected = sheet.parent.create_sheet("Other")
        selected.append(["key", "result"])
        for key, formula in enumerate(['=""', None, "=1-1", "=FALSE()", '="NA"']):
            selected.append([key, formula])
    path = workbook_path(tmp_path, setup)
    cache_formulas(path, {"B2": ("str", ""), "B4": ("n", "0"), "B5": ("b", "0"),
                          "B6": ("str", "NA")}, part="xl/worksheets/sheet2.xml")
    original = path.read_bytes()
    discovery, frames = load_file_discovery(path, "Other", single_sheet=True)
    values = frames["Other"].result
    assert values.isna().tolist() == [False, True, False, False, False]
    assert values.iloc[0] == "" and values.iloc[4] == "NA"
    assert type(values.iloc[2]) is int and values.iloc[2] == 0 and values.iloc[3] is False
    assert "cached" in discovery.sheets["Other"].population.limitation.lower()
    assert path.read_bytes() == original


def test_literal_error_text_and_empty_formula_only_final_row(tmp_path):
    def setup(sheet):
        sheet.append(["result"])
        sheet.append(["#N/A"])
        sheet["A2"].data_type = "s"
        sheet.append(['=""'])
    path = cache_formulas(workbook_path(tmp_path, setup), {"A3": ("str", "")})
    disc, frames = load_file_discovery(path)
    assert frames["Sales"].result.tolist() == ["#N/A", ""]
    assert disc.sheets["Sales"].population.included_ranges == ((2, 3),)


@pytest.mark.parametrize("with_fallback_name", [True, False])
async def test_direct_single_sheet_requires_explicit_choice(tmp_path, runtime, with_fallback_name):
    def setup(sheet):
        sheet.append(["id", "amount"])
        sheet.append([1, 40])
        other = sheet.parent.create_sheet("order_items" if with_fallback_name else "Other")
        other.append(["id"])
        other.append([2])
    path = workbook_path(tmp_path, setup)
    result = await missions.execute_analysis_mission(str(path))
    assert result["preflight"] == "failed" and "target_sheet" in result["reason"]
    runtime.multi.assert_not_called()
    runtime.analyst.assert_not_called()
    _, frames = load_file_discovery(path, target_sheet="Sales", single_sheet=True)
    assert list(frames) == ["Sales"]


def totals_book(tmp_path, *, first=2, shorter=True, footer=False, count=1, shown=True, tail=False):
    def setup(sheet):
        if first == 2:
            sheet.append(["Overview"])
            sheet.merge_cells("A1:B1")
        sheet.append(["id", "amount"])
        sheet.append([1, 10])
        sheet.append([2, 20])
        sheet.append(["Total", 30])
        table = Table(displayName="Records", ref=f"A{first}:B{first + 3}", totalsRowCount=count,
                      totalsRowShown=shown, autoFilter=AutoFilter(ref=f"A{first}:B{first + 3 - int(shorter)}"))
        sheet.add_table(table)
        if footer:
            sheet.cell(first + 5, 1, "Footer")
            sheet.merge_cells(start_row=first + 5, end_row=first + 5, start_column=1, end_column=2)
        if tail:
            sheet.append([3, 40])
    return workbook_path(tmp_path, setup)


@pytest.mark.parametrize("first,shorter,footer", [(1, True, False), (1, False, False),
                                                  (2, True, False), (2, True, True)])
def test_declared_totals_reconcile_with_table_and_footer(tmp_path, first, shorter, footer):
    path = totals_book(tmp_path, first=first, shorter=shorter, footer=footer)
    disc, frames = load_file_discovery(path)
    pop = disc.sheets["Sales"].population
    assert pop.header_row == first and pop.included_ranges == ((first + 1, first + 2),)
    assert frames["Sales"].index.tolist() == [first + 1, first + 2]
    assert frames["Sales"].amount.tolist() == [10, 20]
    assert pop.exclusions[0].rows == (first + 3, first + 3) and "total" in pop.exclusions[0].reason.lower()
    assert (pop.loaded_count, pop.included_count, pop.excluded_count) == ((5, 2, 3) if footer else (3, 2, 1))
    explicit_disc, explicit = load_file_discovery(path, population_overrides={"Sales": [(first + 3, first + 3)]})
    assert explicit["Sales"].amount.tolist() == [30]
    assert "Possible totals" in explicit_disc.sheets["Sales"].population.limitation


@pytest.mark.parametrize("options", [{"count": None}, {"shown": False}, {"tail": True}, {"count": 2},
                                     {"count": None, "shorter": False}])
def test_ambiguous_totals_do_not_truncate(tmp_path, options):
    path = totals_book(tmp_path, first=1, **options)
    disc, frames = load_file_discovery(path)
    pop = disc.sheets["Sales"].population
    assert pop.uncertain and not pop.exclusions
    assert frames["Sales"].amount.tolist() == ([10, 20, 30, 40] if options.get("tail") else [10, 20, 30])


@pytest.mark.parametrize("ref", ["A2:B3", "A2:A4", "A1:B4", "A2:B6"])
def test_totals_do_not_relax_other_offset_conflicts(tmp_path, ref):
    def setup(sheet):
        sheet.append([])
        sheet.append(["id", "amount"])
        for row in [[1, 10], [2, 20], ["Total", 30]]:
            sheet.append(row)
        sheet.add_table(Table(displayName="Records", ref="A2:B5", totalsRowCount=1,
                              autoFilter=AutoFilter(ref=ref)))
    with pytest.raises(PopulationError):
        load_file_discovery(workbook_path(tmp_path, setup))


def test_merge_across_total_boundary_keeps_ambiguous_rows(tmp_path):
    def setup(sheet):
        for row in [["id", "amount"], [1, 10], [2, 20], [None, 30]]:
            sheet.append(row)
        sheet.merge_cells("A3:A4")
        sheet.add_table(Table(displayName="Records", ref="A1:B4", totalsRowCount=1))
    disc, frames = load_file_discovery(workbook_path(tmp_path, setup))
    assert frames["Sales"].amount.tolist() == [10, 20, 30]
    assert disc.sheets["Sales"].population.uncertain


async def test_uncached_declared_total_excluded_and_disclosed(tmp_path, runtime):
    def setup(sheet):
        sheet.append(["id", "amount"])
        sheet.append([1, 10])
        sheet.append([2, 20])
        sheet.append(["Total", "=SUBTOTAL(109,B2:B3)"])
        sheet.add_table(Table(displayName="Records", ref="A1:B4", totalsRowCount=1,
                              autoFilter=AutoFilter(ref="A1:B3")))
    path = workbook_path(tmp_path, setup)
    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        return SimpleNamespace(output=draft_for(row["report_refs"][0]))
    runtime.analyst.side_effect = analyst
    result = await run_analysis_pipeline(str(path))
    assert result["presentation_status"] == "generated", result["reason"]
    critic_payload = json.loads(runtime.critic.await_args.args[0])
    report = critic_payload["report"]
    measured = runtime.validate.call_args.args[0].review_payload()["report"]["claims"][0]["result"]
    assert (measured["value"], measured["source_rows"], measured["unknown"]) == ("30", 2, 0)
    assert critic_payload["cited_claims"][0]["value"] == "30" and "of 2 rows" in critic_payload["cited_claims"][0]["counts"]
    limits = report["population_limitations"]
    assert "3 loaded, 2 included, 1 excluded" in " ".join(limits)
    assert "total" in " ".join(limits).lower()
    deck = " ".join(s.text for slide in Presentation(result["pptx_path"]).slides for s in slide.shapes if s.has_text_frame)
    assert all(note in deck for note in limits)
    with pytest.raises(PopulationError, match="B4"):
        load_file_discovery(path, population_overrides={"Sales": [(2, 4)]})
