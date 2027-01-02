"""Offline population resolution and publication regressions with synthetic workbooks."""

import json
from io import BytesIO
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest
from pptx import Presentation
import agents
import missions
from lib.population import ROW_SCOPE
from service_layer import run_analysis_pipeline
from test_mission_reliability import corrupt_compiled, draft_for, run_route, runtime, sources
from openpyxl import Workbook
from openpyxl.worksheet.table import Table

from lib.data_discovery_lib import load_file_discovery


def footer_sheet(sheet):
    sheet.append(["Title", "id", "amount"])
    for i in range(45):
        sheet.append([None if i < 33 else "Role", i, i + 1])
    sheet.auto_filter.ref = "A1:C46"
    for row in range(48, 56):
        sheet.cell(row, 1, "Explanatory note")
        sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=3)


def workbook_path(tmp_path, setup):
    book = Workbook()
    book.active.title = "Sales"
    setup(book.active)
    path = tmp_path / "populations.xlsx"
    book.save(path)
    return path


def cache_formulas(path, results, part="xl/worksheets/sheet1.xml"):
    """Add explicit OOXML cached results to synthetic formulas. None omits the value element."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(BytesIO(path.read_bytes())) as original, ZipFile(path, "w") as output:
        for info in original.infolist():
            data = original.read(info)
            if info.filename == part:
                sheet = ET.fromstring(data)
                for address, (kind, value) in results.items():
                    cell = sheet.find(f".//{ns}c[@r='{address}']")
                    assert cell is not None and cell.find(ns + "f") is not None
                    cell.set("t", kind)
                    old = cell.find(ns + "v")
                    if old is not None:
                        cell.remove(old)
                    if value is not None:
                        ET.SubElement(cell, ns + "v").text = value
                data = ET.tostring(sheet)
            output.writestr(info, data)
    return path


def test_filter_blank_separator_and_merged_footer(tmp_path):
    path = workbook_path(tmp_path, footer_sheet)
    original = path.read_bytes()
    discovery, frames = load_file_discovery(path)
    frame = frames["Sales"]
    assert (len(frame), int(frame.Title.isna().sum())) == (45, 33)
    assert round(100 * frame.Title.isna().mean(), 2) == 73.33
    pop = discovery.sheets["Sales"].population
    assert (pop.loaded_count, pop.included_count, pop.excluded_count) == (54, 45, 9)
    assert pop.included_ranges == ((2, 46),)
    assert path.read_bytes() == original


def test_stale_table_retains_rows_beyond_declared_range(tmp_path):
    def setup(sheet):
        sheet.append(["id", "Title"])
        for i in range(381):
            sheet.append([i, "Role"])
        sheet.add_table(Table(displayName="Records", ref="A1:B298"))
    discovery, frames = load_file_discovery(workbook_path(tmp_path, setup))
    assert len(frames["Sales"]) == 381
    assert discovery.sheets["Sales"].population.uncertain
    assert discovery.sheets["Sales"].population.included_ranges == ((2, 382),)


def test_explicit_population_override_selects_physical_rows(tmp_path):
    disc, frames = load_file_discovery(workbook_path(tmp_path, footer_sheet),
                                       population_overrides={"Sales": [(4, 5), (8, 8)]})
    assert frames["Sales"]["id"].tolist() == [2, 3, 6]
    assert disc.sheets["Sales"].population.included_ranges == ((4, 5), (8, 8))


@pytest.mark.parametrize("variant", ["sparse", "conflict", "offset", "oversized", "formula"])
def test_uncorroborated_tail_is_retained(tmp_path, variant):
    def setup(sheet):
        footer_sheet(sheet)
        if variant == "sparse":
            sheet.append([None, None, 77])
        elif variant == "conflict":
            sheet.add_table(Table(displayName="Conflicting", ref="A1:C42"))
        elif variant == "offset":
            sheet.auto_filter.ref = "B1:C46"
        elif variant == "oversized":
            sheet.auto_filter.ref = "A1:C90"
        else:
            sheet.cell(56, 2, "=SUM(C2:C3)")
    path = workbook_path(tmp_path, setup)
    if variant == "formula":
        cache_formulas(path, {"B56": ("n", "3")})
    discovery, frames = load_file_discovery(path)
    pop = discovery.sheets["Sales"].population
    assert pop.excluded_count == 0 and pop.uncertain
    assert frames["Sales"].index.tolist() == list(range(2, pop.loaded_count + 2))
    if variant == "formula":
        assert frames["Sales"].at[56, "id"] == 3


def test_internal_blank_duplicate_missing_identifier_and_repeated_header(tmp_path):
    def setup(sheet):
        for row in (["id", "title"], [None, "Role"], [None, None], [None, "Role"],
                    ["id", "title"], ["Total", "=SUBTOTAL(3,A2:A4)"]):
            sheet.append(row)
        sheet.auto_filter.ref = "A1:B6"
    path = cache_formulas(workbook_path(tmp_path, setup), {"B6": ("n", "0")})
    disc, frames = load_file_discovery(path)
    data = frames["Sales"]
    assert data.index.tolist() == [2, 3, 4, 5, 6]
    assert data.at[6, "title"] == 0
    assert data.iloc[1].isna().all() and data.iloc[0].equals(data.iloc[2])
    pop = disc.sheets["Sales"].population
    assert pop.uncertain and "repeated headers" in pop.limitation and "totals" in pop.limitation


def test_unmerged_text_requires_independent_footer_style(tmp_path):
    from openpyxl.styles import Font

    def setup(sheet):
        footer_sheet(sheet)
        sheet["A48"].font = Font(italic=True)
        sheet.unmerge_cells("A49:C49")
        sheet["A49"].font = Font(italic=True)
    path = workbook_path(tmp_path, setup)
    assert load_file_discovery(path)[0].total_rows == 45

    def ambiguous(sheet):
        setup(sheet)
        sheet["A49"].font = Font(bold=True)
    disc, _ = load_file_discovery(workbook_path(tmp_path, ambiguous))
    assert disc.total_rows == 54 and disc.sheets["Sales"].population.uncertain


@pytest.mark.parametrize("overrides", [
    {"Other": []}, {"Sales": [(1, 2)]}, {"Sales": [(2, 3), (3, 5)]}, {"Sales": [(2, 56)]},
    {"Sales": [(2, True)]}, {"Sales": None},
])
def test_invalid_override_fails_closed(tmp_path, overrides):
    with pytest.raises(ValueError):
        load_file_discovery(workbook_path(tmp_path, footer_sheet), population_overrides=overrides)


def test_multiple_sheets_have_independent_membership_and_memory_families(tmp_path):
    def setup(sheet):
        footer_sheet(sheet)
        other = sheet.parent.create_sheet("Other")
        other.append(["Title", "id"])
        other.append(["Total", None])
        other.append([None, 2])
    from memory_schema import generate_schema_hash
    path = workbook_path(tmp_path, setup)
    disc, frames = load_file_discovery(path)
    assert disc.total_rows == 47 and len(frames["Other"]) == 2
    assert disc.sheets["Sales"].population.method == "separated_footer"
    assert disc.sheets["Other"].population.uncertain
    first, _ = load_file_discovery(path, population_overrides={"Sales": [(2, 4)]})
    second, _ = load_file_discovery(path, population_overrides={"Sales": [(5, 7)]})
    def key(d):
        return generate_schema_hash(d.model_dump())
    legacy = disc.model_dump(exclude={"sheets": {"__all__": {"population"}}})
    assert len({key(disc), key(first), key(second), generate_schema_hash(legacy)}) == 4


def test_physical_ordinal_check_detects_wrong_parser_membership(tmp_path, monkeypatch):
    import pandas as pd
    parse = pd.ExcelFile.parse
    def wrong_rows(self, *args, **kwargs):
        # Include one excluded row and skip one legitimate row, keeping the same count.
        kwargs["skiprows"][0] = 1
        return parse(self, *args, **kwargs)
    monkeypatch.setattr(pd.ExcelFile, "parse", wrong_rows)
    with pytest.raises(ValueError, match="positions"):
        load_file_discovery(workbook_path(tmp_path, footer_sheet))


async def test_empty_override_stops_before_strategy(tmp_path, runtime):
    path = workbook_path(tmp_path, footer_sheet)
    result = await run_analysis_pipeline(str(path), population_overrides={"Sales": []})
    pop = result["populations"]["Sales"]
    assert (pop.loaded_count, pop.included_count, pop.excluded_count) == (54, 0, 54)
    assert result["preflight"] == "passed" and "zero rows" in result["reason"]
    runtime.multi.assert_not_called()
    runtime.analyst.assert_not_called()


@pytest.mark.parametrize("fault", ["none", "wrong_percentage", "entity_claim", "layout_omission"])
async def test_end_to_end_denominator_and_mandatory_scope(tmp_path, runtime, fault, monkeypatch):
    path = workbook_path(tmp_path, footer_sheet)

    async def analyst(prompt, *, deps):
        frame = deps.dfs["Sales"]
        assert list(frame.index) == list(range(2, 47))
        assert "Explanatory note" not in frame.Title.dropna().tolist()
        if "bounded_measurement" not in deps.namespace:
            assert '"included_count": 45' in prompt and '"count": 33' in prompt
            # Exploratory code may change its own tables. Fixed measurements retain the source population.
            deps.namespace["dfs"] = {"Sales": frame.iloc[:1]}
            measured = json.loads(await agents.measure_table(SimpleNamespace(deps=deps), "Sales", "Title"))
            assert (measured["numerator"], measured["denominator"]) == (33, 45)
            deps.namespace["bounded_measurement"] = measured["report_refs"][1]
        return SimpleNamespace(output=draft_for(deps.namespace["bounded_measurement"], "Missing titles:"))

    def change(report):
        if fault == "wrong_percentage":
            report.claims[0].denominator, report.claims[0].value = 54, 62.96
        elif fault == "entity_claim":
            report.claims[0].population = "business_entities"

    corrupt_compiled(monkeypatch, change)
    runtime.analyst.side_effect = analyst
    if fault == "layout_omission":
        from test_mission_reliability import break_layout
        break_layout(monkeypatch, omit="limitations")
    result = await run_analysis_pipeline(str(path))
    assert result["profile_results"]["Sales"].missing_data.column_stats["Title"] == {"count": 33, "pct": 73.33}
    assert '"row_count":45' in runtime.analyst.await_args.args[0]
    payload = json.loads(json.dumps(runtime.validate.call_args.args[0].review_payload()))
    assert runtime.critic.await_count == int(fault in {"none", "layout_omission"})
    assert payload["populations"]["Sales"]["included_ranges"] == [[2, 46]]
    limits = payload["report"]["population_limitations"]
    assert "Business entities are verified." not in limits
    assert ROW_SCOPE in limits and any("footer" in limit for limit in limits)
    assert "Explanatory note" not in json.dumps(payload)
    if fault == "none":
        assert result["presentation_status"] == "generated" and "73.33% (33/45)" in result["narrative"]
        body = "\n".join(shape.text for slide in Presentation(result["pptx_path"]).slides
                         for shape in slide.shapes if shape.has_text_frame)
        assert all(limit in body for limit in limits)
    elif fault == "layout_omission":
        assert result["presentation_status"] == "failed" and result["pptx_path"] is None
    else:
        assert result["validation_status"] == "failed" and result["pptx_path"] is None
        runtime.presentation.assert_not_called()


async def test_preflight_rejects_equal_size_row_substitution(tmp_path, runtime, monkeypatch):
    path = workbook_path(tmp_path, footer_sheet)
    def changed(*args, **kwargs):
        disc, frames = load_file_discovery(*args, **kwargs)
        frames["Sales"].iloc[0] = frames["Sales"].iloc[-1]
        return disc, frames
    monkeypatch.setattr(missions, "load_file_discovery", changed)
    result = await run_analysis_pipeline(str(path))
    assert result["preflight"] == "failed"
    runtime.multi.assert_not_called()
    runtime.analyst.assert_not_called()


@pytest.mark.parametrize("source", ["csv", "sql"])
async def test_ordinary_sources_keep_all_loaded_rows(source, sources, runtime):
    result = await run_route(source, sources)
    pop = result["populations"]["Sales"]
    assert pop.source == source and pop.method == "loaded_rows" and pop.included_ranges == ((1, 2),)
    assert pop.loaded_count == pop.included_count == 2 and pop.excluded_count == 0
    assert result["presentation_status"] == "generated"


def test_empty_sheet_has_no_percentage_and_override_keeps_blank_rows(tmp_path):
    from generated_modules.data_profiler import get_full_profile

    path = workbook_path(tmp_path, footer_sheet)
    _, frames = load_file_discovery(path, population_overrides={"Sales": []})
    empty = get_full_profile(frames["Sales"])
    assert empty.missing_data.column_stats["Title"] == {"count": 0}
    _, frames = load_file_discovery(path, population_overrides={"Sales": [(47, 47)]})
    assert frames["Sales"].index.tolist() == [47] and frames["Sales"].iloc[0].isna().all()


def test_excluded_cells_cannot_change_analytical_schema_or_numeric_inference(tmp_path):
    def setup(sheet):
        sheet.append(["amount"])
        sheet.append([100])
        sheet.append([20])
        sheet.append(["Explanatory note", "outside selected columns"])
        sheet.merge_cells("B4:E4")
    path = workbook_path(tmp_path, setup)
    _, frames = load_file_discovery(path, population_overrides={"Sales": [(2, 3)]})
    frame = frames["Sales"]
    assert frame.columns.tolist() == ["amount"] and frame.amount.sum() == 120


async def test_source_substitution_after_preflight_blocks_review(tmp_path, runtime, monkeypatch):
    path = workbook_path(tmp_path, footer_sheet)
    synthesize = missions._shared_phase5_synthesis
    async def change(deps, *args, **kwargs):
        deps.dfs["Sales"].index = list(reversed(deps.dfs["Sales"].index))
        return await synthesize(deps, *args, **kwargs)
    monkeypatch.setattr(missions, "_shared_phase5_synthesis", change)
    result = await run_analysis_pipeline(str(path))
    assert result["preflight"] == "passed" and result["critic_decision"] == "unavailable"
    runtime.correction.assert_not_called()
    runtime.critic.assert_not_called()
    assert result["validation_status"] == "failed" and "reconciled source population" in result["reason"]
    runtime.presentation.assert_not_called()


async def test_ambiguous_rows_publish_only_with_mandatory_uncertainty(tmp_path, runtime):
    def setup(sheet):
        sheet.append(["id", "amount"])
        sheet.append([1, 40])
        sheet.append([None, "Note or incomplete record"])
        sheet.auto_filter.ref = "A1:B2"
    path = workbook_path(tmp_path, setup)
    result = await run_analysis_pipeline(str(path))
    pop = result["populations"]["Sales"]
    assert pop.uncertain and pop.included_count == pop.loaded_count == 2
    assert result["presentation_status"] == "generated"
    body = "\n".join(shape.text for slide in Presentation(result["pptx_path"]).slides
                     for shape in slide.shapes if shape.has_text_frame)
    assert pop.limitation in body and ROW_SCOPE in body


def test_inconsistent_manifest_is_rejected():
    from lib.population import Population
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="partition"):
        Population(source="excel", loaded_count=3, included_count=2, excluded_count=1,
                   included_ranges=((2, 3),), exclusions=({"rows": (3, 3), "reason": "Override"},),
                   method="explicit_override")
