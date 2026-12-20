"""Physical row membership and conservative Excel boundary resolution."""

from collections import defaultdict
from decimal import Decimal
from io import BytesIO
from itertools import groupby
from math import isfinite
from numbers import Integral
from sys import float_info
from typing import Literal

import pandas as pd
from openpyxl.reader.excel import ExcelReader
from openpyxl.utils.cell import range_boundaries
from openpyxl.xml.constants import SHEET_MAIN_NS
from openpyxl.xml.functions import iterparse
from pydantic import BaseModel, ConfigDict, computed_field, model_validator

from lib.frame_integrity import frame_digest

RowRange = tuple[int, int]
PopulationOverrides = dict[str, list[RowRange]]
ROW_SCOPE = "Row counts do not establish distinct business entities."
_EXCEL_TEXT_TYPES = {"s", "inlineStr"}


class PopulationError(ValueError):
    """A safe, value-free explanation of a population selection failure."""


def ranges(rows) -> tuple[RowRange, ...]:
    result = []
    for row in rows:
        if result and row == result[-1][1] + 1:
            result[-1] = (result[-1][0], row)
        else:
            result.append((row, row))
    return tuple(result)


class Exclusion(BaseModel):
    model_config = ConfigDict(frozen=True)
    rows: RowRange
    reason: str


class Population(BaseModel):
    model_config = ConfigDict(frozen=True)
    scope: Literal["physical_rows"] = "physical_rows"
    business_population_verified: Literal[False] = False
    source: Literal["excel", "csv", "sql"]
    header_row: int | None = None
    header_method: Literal["first_row", "declared", "explicit"] | None = None
    loaded_count: int
    included_count: int
    excluded_count: int
    included_ranges: tuple[RowRange, ...]
    exclusions: tuple[Exclusion, ...] = ()
    method: Literal["loaded_rows", "declared_range", "separated_footer", "explicit_override"]
    uncertain: bool = False
    limitation: str = ""

    @computed_field
    @property
    def preamble_ranges(self) -> tuple[RowRange, ...]:
        return ((1, self.header_row - 1),) if self.header_row and self.header_row > 1 else ()

    @model_validator(mode="before")
    @classmethod
    def default_excel_header(cls, data):
        if isinstance(data, dict) and data.get("source") == "excel":
            return {"header_row": 1, "header_method": "first_row", **data}
        return data

    @model_validator(mode="after")
    def reconcile(self):
        if self.source == "excel":
            if self.header_row is None or self.header_row < 1 or not self.header_method:
                raise PopulationError("Excel provenance requires a physical header row.")
            if self.header_method == "first_row" and self.header_row != 1:
                raise PopulationError("The first-row convention requires worksheet row one.")
        elif self.header_row is not None or self.header_method is not None:
            raise PopulationError("Only Excel sources have a worksheet header.")
        if self.method == "separated_footer" and not self.uncertain:
            raise PopulationError("An inferred footer exclusion requires population uncertainty.")
        first = (self.header_row or 0) + 1
        cursor = first
        for start, end in sorted((*self.included_ranges, *(e.rows for e in self.exclusions))):
            if start != cursor or end < start:
                raise PopulationError("Source row ranges must form a disjoint, complete partition.")
            cursor = end + 1
        included = sum(b - a + 1 for a, b in self.included_ranges)
        if (cursor != first + self.loaded_count or included != self.included_count
                or self.loaded_count - included != self.excluded_count
                or self.included_ranges != tuple(sorted(self.included_ranges))):
            raise PopulationError("Source row counts and membership do not reconcile.")
        return self

    @classmethod
    def loaded(cls, source, count):
        first = 2 if source == "excel" else 1
        return cls(source=source, loaded_count=count, included_count=count, excluded_count=0,
                   included_ranges=((first, first + count - 1),) if count else (), method="loaded_rows")


def _override_ranges(intervals, header, last):
    selected = []
    for interval in intervals:
        if (not isinstance(interval, (list, tuple)) or len(interval) != 2
                or any(type(value) is not int for value in interval)):
            raise PopulationError("An Excel override requires inclusive integer row ranges.")
        start, end = interval
        if not header < start <= end <= last:
            raise PopulationError("Excel population overrides must select loaded rows below the header.")
        selected.append((start, end))
    cursor = header + 1
    excluded = []
    for start, end in sorted(selected):
        if start < cursor:
            raise PopulationError("Excel override ranges overlap.")
        if cursor < start:
            excluded.append(Exclusion(rows=(cursor, start - 1), reason="Outside explicit selection"))
        cursor = end + 1
    if cursor <= last:
        excluded.append(Exclusion(rows=(cursor, last), reason="Outside explicit selection"))
    return ranges(row for a, b in sorted(selected) for row in range(a, b + 1)), tuple(excluded)


def _separate_footer(sheet, occupied, width, header, end):
    if end + 1 in occupied or any(m.max_row >= header and m.min_row <= end for m in sheet.merged_cells.ranges):
        return False
    # Each occupied suffix row needs structural corroboration. An ordinary sparse
    # continuation anywhere in the tail invalidates the proposed truncation.
    tail = {r for r in occupied if r > end}
    text_rows = {r for r in tail if set(occupied[r]) == {1} and occupied[r][1].data_type in _EXCEL_TEXT_TYPES}
    if text_rows != tail:
        return False
    anchors = {m.min_row for m in sheet.merged_cells.ranges
               if m.min_col == 1 and m.max_col == width and width > 1
               and m.min_row == m.max_row and m.min_row in tail}
    if not anchors:
        return False
    body_styles = {c.style_id for row, cells in occupied.items() if header <= row <= end for c in cells.values()}
    footer_styles = {occupied[r][1].style_id for r in anchors if occupied[r][1].has_style} - body_styles
    return all(r in anchors or occupied[r][1].style_id in footer_styles for r in tail)


def _declared_bounds(sheet):
    if len(sheet.tables) > 1:
        raise PopulationError("Multiple logical tables on one worksheet are unsupported.")
    bounds = set()
    total_row = None
    if sheet.auto_filter.ref:
        bounds.add(range_boundaries(sheet.auto_filter.ref))
    for table in sheet.tables.values():
        extent = range_boundaries(table.ref)
        bounds.add(extent)
        if table.autoFilter and table.autoFilter.ref:
            bounds.add(range_boundaries(table.autoFilter.ref))
        # A filter can cover the table body while the table itself includes a total.
        # A visibility flag or a shorter filter alone does not declare a totals row.
        left, top, right, end = extent
        if (table.headerRowCount == 1 and table.totalsRowCount == 1 and table.totalsRowShown is not False
                and top is not None and end is not None and end > top
                and not any(m.min_row < end <= m.max_row for m in sheet.merged_cells.ranges)):
            bounds.discard((left, top, right, end - 1))
            total_row = end
    return bounds, total_row


def _resolve_header(sheet, occupied, bounds, override, last):
    tops = {top for _, top, _, _ in bounds}
    if len(tops) > 1 or None in tops:
        raise PopulationError("Conflicting or incomplete worksheet header declarations.")
    declared = next(iter(tops), None)
    if override is not None:
        if type(override) is not int or not 1 <= override <= last or (declared and override != declared):
            raise PopulationError("Header override is out of bounds or conflicts with the declared header.")
        row, method = override, "explicit"
    else:
        row, method = declared or 1, "declared" if declared else "first_row"

    # Empty worksheets still follow the established empty-population path.
    if not occupied and override is None and not bounds:
        return row, method
    labels = occupied.get(row, {})
    width = max(labels, default=0)
    if (not labels or set(labels) != set(range(1, width + 1))
            or any(m.min_row <= row <= m.max_row for m in sheet.merged_cells.ranges)
            or any(c.data_type in {"f", "e"} or c.value is None or not str(c.value).strip()
                   for c in labels.values())
            or len({c.value for c in labels.values()}) != width):
        raise PopulationError("A single, complete worksheet header is required; specify a supported header row.")
    if len({str(c.value).strip() for c in labels.values()}) != width:
        raise PopulationError("Worksheet header labels must be unique after conversion to text and trimming.")
    for table in sheet.tables.values():
        if table.headerRowCount == 0:
            raise PopulationError("Excel tables without a header are unsupported.")
        left, _, right, _ = range_boundaries(table.ref)
        names = [str(labels[col].value) if col in labels else None for col in range(left, right + 1)]
        if names != [col.name for col in table.tableColumns]:
            raise PopulationError("The Excel table column definitions conflict with the worksheet header.")
    if row > 1 and override is None:
        if len(bounds) != 1:
            raise PopulationError("A non-first-row header requires one agreed table or filter range.")
        left, _, right, end = next(iter(bounds))
        if left != 1 or right != width or end is None or not row < end <= last:
            raise PopulationError("The offset header does not match a supported declared range.")
        titles = {m.min_row for m in sheet.merged_cells.ranges
                  if m.min_row == m.max_row < row and m.min_col == 1 and m.max_col == width}
        for r, cells in occupied.items():
            if r < row and (r not in titles or set(cells) != {1} or cells[1].data_type not in _EXCEL_TEXT_TYPES):
                raise PopulationError("Rows above the proposed header are ambiguous; specify the header explicitly.")
    return row, method


def _declared_end(bounds, occupied, width, header, last):
    if not bounds:
        return None, "Worksheet boundary unresolved; all rows retained."
    if len(bounds) != 1:
        return None, "Conflicting declared ranges were found; all loaded rows were retained."
    left, top, right, end = next(iter(bounds))
    if (left != 1 or top != header or right != width or end is None or not header < end <= last
            or set(occupied.get(header, {})) != set(range(1, width + 1))):
        return None, "The declared range does not match the worksheet layout; all rows were retained."
    return end, ""


def resolve_excel(sheet, override: list[RowRange] | None, header_override: int | None = None):
    # Sparse worksheet storage avoids traversing the formatted-but-empty Excel grid.
    # openpyxl can return None for stored empty text. Count it just as _excel_value does.
    occupied = defaultdict(dict)
    for cell in sheet._cells.values():
        if cell.value is not None or cell.data_type == "e" or cell.data_type in _EXCEL_TEXT_TYPES:
            occupied[cell.row][cell.column] = cell
    last = max(occupied, default=1)
    bounds, total_row = _declared_bounds(sheet)
    header, header_method = _resolve_header(sheet, occupied, bounds, header_override, last)
    width = max((max(cells) for row, cells in occupied.items() if row >= header), default=0)
    included = ((header + 1, last),) if last > header else ()
    exclusions = ()
    if override is not None:
        included, exclusions = _override_ranges(override, header, last)
        method, uncertain, limitation = "explicit_override", False, "Worksheet rows were selected by explicit physical row range."
    else:
        end, limitation = _declared_end(bounds, occupied, width, header, last)
        if not bounds and header_method == "first_row":
            limitation = "Row one assumed as header; data extent unresolved."
        method, uncertain = "loaded_rows", True
        if end == last:
            method, uncertain, limitation = "declared_range", False, "The declared range covers the loaded rows."
        elif end is not None and _separate_footer(sheet, occupied, width, header, end):
            included = ((header + 1, end),)
            groups = groupby(range(end + 1, last + 1), lambda row: row not in occupied)
            exclusions = tuple(Exclusion(rows=span, reason="Blank footer separator" if blank else
                                         "Separate merged or footer-styled text section")
                               for blank, items in groups for span in ranges(items))
            method, uncertain, limitation = "separated_footer", True, "Inferred footer; excluded rows may be records."
        elif end is not None:
            limitation = "Rows beyond the declared range were retained; their business status is unresolved."

        if method in {"declared_range", "separated_footer"}:
            if total_row == end:
                exclusions = (Exclusion(rows=(end, end), reason="Declared Excel table totals row"), *exclusions)
                end -= 1
                included = ((header + 1, end),) if end > header else ()
                limitation += " The declared table totals row was excluded."
            labels = {col: c.value for col, c in occupied[header].items()}
            for row in range(header + 1, end + 1):
                cells = occupied.get(row, {})
                if not cells or {col: c.value for col, c in cells.items()} == labels:
                    uncertain = True
                    limitation += " Blank rows or repeated headers were retained."
                    break
            if width > 1 and any(len(occupied.get(row, {})) == 1 for row in range(header + 1, end + 1)):
                uncertain = True
                limitation += " Sparse rows were retained; their business status is unresolved."
            if any(m.max_row >= header and m.min_row <= end for m in sheet.merged_cells.ranges):
                uncertain = True
                limitation += " Merged cells within the declared range were retained."
    formulas = [cell for a, b in included for row in range(a, b + 1)
                for cell in occupied.get(row, {}).values() if cell.data_type == "f"]
    if formulas:
        limitation += " Formula results use cached values. Their freshness is unverified."
    possible_totals = any(str(c.value).upper().startswith(("=SUBTOTAL(", "=AGGREGATE(")) for c in formulas)
    for table in sheet.tables.values():
        if table.totalsRowCount or table.totalsRowShown:
            bottom = range_boundaries(table.ref)[3]
            possible_totals |= any(a <= bottom <= b for a, b in included)
    if possible_totals:
        uncertain = True
        limitation += " Possible totals were retained."
    if exclusions:
        # Cells present only on excluded rows must not introduce analytical columns.
        width = max((max(occupied[row]) for a, b in ((header, header), *included)
                     for row in range(a, b + 1) if row in occupied), default=0)
    if width > max(occupied.get(header, {}), default=0):
        raise PopulationError("Analytical rows extend outside the worksheet header; review the layout or row selection.")
    if header > 1 and header_method == "declared":
        uncertain = True
    count = sum(b - a + 1 for a, b in included)
    return Population(source="excel", header_row=header, header_method=header_method,
                      loaded_count=last - header, included_count=count, excluded_count=last - header - count,
                      included_ranges=included, exclusions=exclusions, method=method, uncertain=uncertain,
                      limitation=limitation), width


def source_column(series: pd.Series):
    """Infer native column storage without parsing text identifiers or rounding large integers."""
    if any(isinstance(x, Decimal) and x.is_snan() for x in series):
        raise PopulationError(f"{series.name}: signaling Decimal NaN has no supported missing-value semantics.")
    kind = pd.api.types.infer_dtype(series, skipna=True)
    if kind == "boolean" and series.isna().any():
        return pd.array(series, dtype="boolean")
    if kind == "integer" and series.isna().any():
        integers = series.dropna()
        if integers.min() >= 0 and integers.max() >= 2**63:
            if integers.max() < 2**64:
                return pd.array(series, dtype="UInt64")
            return series.array
        if integers.min() >= -(2**63) and integers.max() < 2**63:
            return pd.array(series, dtype="Int64")
        return series.array
    if kind == "mixed-integer-float":
        return series.array
    return series.infer_objects().array


def numeric_profile_column(series, limitations=None):
    """Build a statistics-only projection. Original values remain available for joins and evidence."""
    if not pd.api.types.is_object_dtype(series):
        return series
    if any(isinstance(x, Decimal) for x in series):
        converted = []
        reason = None
        valid_count = 0
        # Correlation implementations may multiply two sums of squared deviations.
        max_magnitude = float_info.max ** 0.25 / (4 * max(1, len(series)) ** 0.5)
        for value in series:
            if isinstance(value, Decimal):
                if value.is_snan():
                    raise PopulationError(f"{series.name}: signaling Decimal NaN has no supported missing-value semantics.")
                if value.is_qnan():
                    converted.append(float("nan"))
                    continue
                if not value.is_finite():
                    reason = "non-finite Decimal"
                    break
                number = float(value)
                if not isfinite(number):
                    reason = "binary64 overflow"
                    break
                if Decimal(str(number)) != value or (number.is_integer() and Decimal.from_float(number) != value):
                    reason = "loss of decimal precision or underflow in binary64"
                    break
                if number and not float_info.min ** 0.25 <= abs(number) <= max_magnitude:
                    reason = "magnitude outside the supported range for binary64 statistics"
                    break
                converted.append(number)
                valid_count += 1
            elif pd.api.types.is_scalar(value) and pd.isna(value):
                converted.append(float("nan"))
            else:
                reason = "mixed Decimal and other value types"
                break
        if not reason and valid_count == 0:
            return series
        if limitations is not None:
            note = (f"Decimal numeric statistics omitted ({reason})." if reason else
                    "Decimal statistics use approximate binary64 arithmetic.")
            limitations.append(f"{series.name}: {note}")
        if reason:
            return series
        return pd.Series(converted, dtype="float64", name=series.name, index=series.index)
    if pd.api.types.infer_dtype(series, skipna=True) == "mixed-integer-float":
        if any(not isinstance(x, Integral) and not isfinite(float(x))
               for x in series if not (pd.api.types.is_scalar(x) and pd.isna(x))):
            if limitations is not None:
                limitations.append(f"{series.name}: numeric statistics omitted (non-finite numeric observations).")
            return series
        if all(abs(int(x)) <= 2**53 for x in series if isinstance(x, Integral)):
            return pd.to_numeric(series)
        if limitations is not None:
            limitations.append(f"{series.name}: mixed numeric statistics omitted to preserve integer precision.")
    return series


def _verify_empty_formula_strings(snapshot, name, pending):
    """Distinguish an explicit empty string cache from a missing value element."""
    reader = ExcelReader(BytesIO(snapshot), keep_links=False)
    with reader.archive as archive:
        reader.read_manifest()
        reader.read_workbook()
        # Resolve the actual part by workbook relationship, never by sheet order.
        part = next(rel.target for sheet, rel in reader.parser.find_sheets() if sheet.name == name)
        ns = "{" + SHEET_MAIN_NS + "}"
        with archive.open(part) as stream:
            for _, element in iterparse(stream):
                if element.tag == ns + "c":
                    address = element.get("r")
                    if (address in pending and element.get("t") == "str"
                            and element.find(ns + "f") is not None and element.findtext(ns + "v") == ""):
                        pending.remove(address)
                        if not pending:
                            return
                    element.clear()
                elif element.tag == ns + "row":
                    element.clear()
    raise PopulationError(f"Excel formula at {min(pending)} has no cached result. Recalculate and save the workbook.")


def _excel_value(original, cached, pending):
    if original is None:
        return None
    if cached is None:
        raise PopulationError(f"Excel cell at {original.coordinate} is missing from the cached worksheet.")
    if original.data_type == "e" or cached.data_type == "e":
        raise PopulationError(f"Excel error cell at {original.coordinate}. Correct it or exclude the row explicitly.")
    if cached.value is not None:
        return cached.value
    if original.data_type == "f":
        if cached.data_type != "str":
            raise PopulationError(f"Excel formula at {original.coordinate} has no cached result. "
                                  "Recalculate and save the workbook.")
        pending.add(original.coordinate)
        return ""
    return "" if cached.data_type in _EXCEL_TEXT_TYPES else None


def parse_excel_population(workbook, structure, population, width, snapshot):
    """Import only selected rows, independently reading back their physical worksheet positions."""
    name = structure.title
    sheet = workbook.book[name]
    # Annotate only the private in-memory, cached-value workbook. It is never saved.
    # Pandas parses the marker with the cells, including selected all-blank or formula-only rows.
    marker_col = max([width, *(m.max_col for m in sheet.merged_cells.ranges)]) + 1
    header = population.header_row
    sheet.cell(header, marker_col, "__source_position__")
    for row in range(header + 1, header + population.loaded_count + 1):
        sheet.cell(row, marker_col, row)
    skip = list(range(header - 1)) + [row - 1 for e in population.exclusions for row in range(e.rows[0], e.rows[1] + 1)]
    # Bound physical input, including skipped rows between disjoint selections.
    markers = workbook.parse(name, skiprows=skip, usecols=[marker_col - 1],
                             nrows=population.loaded_count, dtype=object, na_filter=False)
    positions = markers.iloc[:, 0].tolist()
    if ranges(positions) != population.included_ranges or len(positions) != population.included_count:
        raise PopulationError("Parsed worksheet positions differ from the population manifest.")

    # Pandas can conflate False with 0 or turn errors into NaN even with dtype=object.
    # Read native values at the independently reconciled positions instead.
    labels = [str(structure.cell(header, col).value) for col in range(1, width + 1)]
    frame = pd.DataFrame(index=pd.Index(positions, dtype="int64"), columns=labels, dtype=object)
    pending = set()
    for col, label in enumerate(labels, 1):
        values = [_excel_value(structure._cells.get((row, col)), sheet._cells.get((row, col)), pending)
                  for row in positions]
        frame.isetitem(col - 1, source_column(pd.Series(values, dtype=object, name=label)))
    if pending:
        _verify_empty_formula_strings(snapshot, name, pending)
    return frame
