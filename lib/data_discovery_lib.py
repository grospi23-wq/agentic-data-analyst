"""
Discovery layer utilities for Phase 3.

This module produces a lightweight, structured metadata map over one dataset source
(CSV, Excel or SQL). It is intentionally limited to **Discovery** concerns:

- Build per-sheet / per-table column metadata (planning hints, capabilities, facts, samples).
- Detect likely cross-sheet relationships for downstream join planning.

Downstream layers (Strategy and Mission) consume the resulting `GlobalDiscoveryMap`.
"""
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Literal

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from pydantic import BaseModel, Field, PrivateAttr
from sqlalchemy import inspect, text

from generated_modules.data_profiler import MIN_OUTLIER_DISTINCT
from lib.csv_ingestion import CsvMissingValues, CsvSchema, read_csv_frame
from lib.joins import (
    MAX_INPUT_ROWS, MAX_OUTPUT_ROWS, MAX_PLAN_CELLS, Cardinality, JoinError, join_key_type,
    join_plan_cells, key_cardinality,
)
from lib.measurements import supports_numeric_measurement
from lib.population import (
    Population, PopulationError, PopulationOverrides, frame_digest, numeric_profile_column,
    parse_excel_population, resolve_excel, source_column,
)

ValueFamily = Literal["numeric", "boolean", "temporal", "text", "empty", "mixed", "other"]


class ColumnMetadata(BaseModel):
    """Planning evidence about the observed rows. Roles are deliberately tentative."""
    name: str
    dtype: str
    value_family: ValueFamily
    profile: Literal["numeric", "correlation_only", "none"]
    outlier_eligible: bool
    numeric_measurement: bool
    inferred_role: Literal["identifier_candidate", "code_candidate", "measure_candidate", "undetermined"]
    name_hint: str | None
    nonmissing_count: int
    distinct_count: int
    unit_step: Literal[-1, 1] | None
    sample_values: List[str] = Field(default_factory=list)


class SheetMetadata(BaseModel):
    """Metadata for a single sheet or CSV file."""
    name: str
    columns: List[ColumnMetadata]
    row_count: int
    inspected_rows: int
    population: Population | None = None
    numeric_limitations: list[str] = Field(default_factory=list, exclude_if=lambda notes: not notes)
    _frame_digest: str | None = PrivateAttr(default=None)
    sample_rows: str = Field(default="", description="Markdown representation of a data sample")


class KeyCoverage(BaseModel):
    """Counts for one inspected input. Unmatched rows include null keys."""
    input_rows: int = Field(ge=0)
    non_null_rows: int = Field(ge=0)
    null_rows: int = Field(ge=0)
    distinct_keys: int = Field(ge=0)
    duplicate_keys: int = Field(ge=0)
    matched_rows: int = Field(ge=0)
    unmatched_rows: int = Field(ge=0)
    repeated_rows: int = Field(ge=0)


class ColumnRelationship(BaseModel):
    """A planning candidate. Observations concern only the two inspected columns."""
    sheet_a: str
    column_a: str
    sheet_b: str
    column_b: str
    name_basis: Literal["identifier", "shared_name", "shared_stem"] = "shared_name"
    detection_method: Literal["name_match", "combined"] = "name_match"
    scope: Literal["unverified", "sampled", "complete"] = "unverified"
    side_a: KeyCoverage | None = None
    side_b: KeyCoverage | None = None
    shared_keys: int | None = Field(default=None, ge=0)
    matched_pairs: int | None = Field(default=None, ge=0)
    cardinality: Cardinality | Literal["unknown"] = "unknown"
    join_type_hint: Literal["inner", "left", "unknown"] = "unknown"
    left_sheet_hint: str | None = None


class GlobalDiscoveryMap(BaseModel):
    """
    Consolidated Discovery output for a single dataset source.

    For Excel, this includes all sheets; for CSV, this includes one virtual sheet keyed
    by the filename stem. Relationship fields are best-effort heuristics to support the
    Strategy layer (e.g., join planning) and should be treated as suggestions.
    """
    source_path: str
    source_type: str  # "excel", "csv" or "sql"
    sheets: Dict[str, SheetMetadata]
    total_rows: int
    
    # Phase 3 additions: cross-sheet relationship hints for Strategy.
    relationships: List[ColumnRelationship] = Field(default_factory=list)
    suggested_joins: List[str] = Field(default_factory=list)  # Human-readable for the CDO
    relationship_limitations: list[str] = Field(default_factory=list, exclude_if=lambda notes: not notes)


_KEY_TOKENS = {"id", "key", "pk", "fk", "uuid", "guid"}
_KEY_OR_CODE = _KEY_TOKENS | {"code"}
_NAME_HINTS = _KEY_OR_CODE | {"num", "no", "number"}


def _name_tokens(label: str) -> list[str]:
    """Split at separators and camel-case boundaries, never inside words like paid or monkey."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", label)
    return re.findall(r"[^\W_]+", spaced.casefold())


def _name_hint(label: str) -> str | None:
    tokens = _name_tokens(label)
    if tokens and tokens[-1] in _NAME_HINTS:
        return tokens[-1]
    return None


def _value_family(present: pd.Series) -> ValueFamily:
    if present.empty:
        return "empty"
    kind = pd.api.types.infer_dtype(present, skipna=True)
    if kind in {"integer", "floating", "mixed-integer-float", "decimal"}:
        return "numeric"
    if kind == "boolean":
        return "boolean"
    if kind in {"datetime", "datetime64", "date", "time", "timedelta", "timedelta64", "period"}:
        return "temporal"
    if kind == "string":
        return "text"
    return "mixed" if kind.startswith("mixed") else "other"


def _distinct_count(present: pd.Series, family: ValueFamily) -> int:
    if family != "mixed":
        return present.nunique()
    # Python equates False/True with 0/1. Tag Booleans separately while keeping
    # native numeric equality across integers, floats and Decimal.
    keys = set()
    for value in present:
        if isinstance(value, np.generic) and value.dtype.kind in "biuf":
            value = value.item()
        keys.add((isinstance(value, bool), value))
    return len(keys)


def _unit_step(present: pd.Series) -> Literal[-1, 1] | None:
    """Check consecutive whole values in observed order, without projecting to float."""
    if len(present) < 3:
        return None
    previous = None
    step: Literal[-1, 1] | None = None
    for value in present:
        current = int(value)
        if current != value:
            return None
        if previous is not None:
            delta = current - previous
            if delta not in (-1, 1) or (step is not None and delta != step):
                return None
            step = 1 if delta == 1 else -1
        previous = current
    return step


def _classify_column(series: pd.Series) -> ColumnMetadata:
    name = str(series.name)
    present = series.dropna()
    family = _value_family(present)
    hint = _name_hint(name)
    if hint in _KEY_TOKENS:
        role = "identifier_candidate"
    elif hint == "code":
        role = "code_candidate"
    elif family == "numeric" and hint is None:
        role = "measure_candidate"
    else:
        role = "undetermined"

    # Keep the two numerical contracts independent. Neither implies business meaning.
    measurable = family == "numeric" and supports_numeric_measurement(series)
    projected = numeric_profile_column(series)
    profile = "none"
    if family == "numeric" and pd.api.types.is_numeric_dtype(projected):
        profile = "numeric"
    elif family == "boolean" and pd.api.types.is_bool_dtype(projected):
        profile = "correlation_only"
    return ColumnMetadata(
        name=name, dtype=str(series.dtype), value_family=family, inferred_role=role, name_hint=hint,
        profile=profile, numeric_measurement=measurable,
        outlier_eligible=profile == "numeric" and projected.nunique() >= MIN_OUTLIER_DISTINCT,
        nonmissing_count=len(present), distinct_count=_distinct_count(present, family),
        unit_step=_unit_step(present) if measurable else None,
        sample_values=present.head(3).apply(str).tolist(),
    )


def _create_sheet_metadata(df: pd.DataFrame, sheet_name: str, *, csv_source: bool = False) -> SheetMetadata:
    """Create metadata for a single sheet or CSV file."""
    return SheetMetadata(
        name=sheet_name,
        columns=[_classify_column(series) for _, series in df.items()],
        row_count=len(df),
        inspected_rows=len(df),
        sample_rows=get_semantic_sample(df, n_rows=5, preserve_values=csv_source)
    )


def _identifier_stem(column: ColumnMetadata, table: str) -> str | None:
    """Keep differently named candidates limited to the existing ID/key/code conventions."""
    if column.name_hint not in {"id", "key", "code"}:
        return None
    tokens = _name_tokens(column.name)[:-1] or _name_tokens(table)
    return "_".join(tokens).removesuffix("s")


def _low_distinct_count(column: ColumnMetadata) -> bool:
    # Legacy low-distinctness thresholds are join hints only.
    if column.value_family == "numeric":
        return column.distinct_count < 20
    return column.value_family in {"text", "boolean"} and column.distinct_count < 15


# Limits apply per discovery call. Name matching never enumerates composite keys.
MAX_SHARED_CANDIDATES = 256
MAX_CROSS_CANDIDATES = 64
MAX_STEMS_PER_TABLE = 8
MAX_NAME_COMPARISONS = 10_000  # per index, including ineligible pairs


def _detect_by_name(sheets_meta: Dict[str, SheetMetadata], *, limitations=None) -> List[ColumnRelationship]:
    """Index labels once and apply deterministic bounds independently of sheet order."""
    notes = [] if limitations is None else limitations
    names, stems = defaultdict(list), defaultdict(list)
    for table in sorted(sheets_meta):
        columns = sorted(sheets_meta[table].columns, key=lambda c: (c.name.casefold(), c.name))
        counts = Counter(c.name.casefold() for c in columns)
        stem_count = 0
        for col in columns:
            folded = col.name.casefold()
            ambiguous = counts[folded] > 1
            names[folded].append((table, col, ambiguous))
            stem = _identifier_stem(col, table)
            if stem and not ambiguous:
                if stem_count < MAX_STEMS_PER_TABLE:
                    stems[stem].append((table, col, False))
                stem_count += 1
        if stem_count > MAX_STEMS_PER_TABLE:
            notes.append(f"{table}: only the first {MAX_STEMS_PER_TABLE} sorted identifier stems were considered.")

    def candidates(index, cross, limit):
        checked = 0
        found = []
        label = "Cross-name" if cross else "Shared-name"
        groups = index.values()
        if not cross:
            groups = sorted(groups, key=lambda g: not any(c.name_hint in _KEY_OR_CODE for _, c, _ in g))
        for group in groups:
            for (a, x, ambiguous_x), (b, y, ambiguous_y) in combinations(group, 2):
                if checked >= MAX_NAME_COMPARISONS:
                    notes.append(f"{label} comparison limit ({MAX_NAME_COMPARISONS}) reached.")
                    return found
                checked += 1
                if a == b or x.value_family != y.value_family or x.value_family in {"empty", "mixed"}:
                    continue
                if cross:
                    if x.name.casefold() == y.name.casefold():
                        continue
                    basis = "shared_stem"
                else:
                    if (ambiguous_x or ambiguous_y) and x.name != y.name:
                        continue
                    if not (x.name_hint or y.name_hint or _low_distinct_count(x) or _low_distinct_count(y)):
                        continue
                    basis = "identifier" if {x.name_hint, y.name_hint} & _KEY_OR_CODE else "shared_name"
                if len(found) == limit:
                    notes.append(f"{label} candidate limit ({limit}) reached.")
                    return found
                found.append(ColumnRelationship(sheet_a=a, column_a=x.name, sheet_b=b, column_b=y.name,
                                                name_basis=basis))
        return found

    shared = candidates(names, False, MAX_SHARED_CANDIDATES)
    cross = candidates(stems, True, MAX_CROSS_CANDIDATES)
    return sorted(shared + cross, key=lambda r: r.name_basis == "shared_name")


@dataclass
class _KeySummary:
    kind: str
    counts: Counter
    rows: int
    nulls: int
    duplicates: int

    def coverage(self, matched: int, repeated: int) -> KeyCoverage:
        return KeyCoverage(input_rows=self.rows, non_null_rows=self.rows - self.nulls,
                           null_rows=self.nulls, distinct_keys=len(self.counts),
                           duplicate_keys=self.duplicates, matched_rows=matched,
                           unmatched_rows=self.rows - matched, repeated_rows=repeated)


def _key_summary(series: pd.Series) -> _KeySummary | None:
    try:
        kind = join_key_type(series)
    except JoinError:
        return None
    if not kind:
        return None
    counts = Counter(series.dropna().tolist())
    return _KeySummary(kind, counts, len(series), len(series) - counts.total(),
                       sum(n > 1 for n in counts.values()))


def _observe_pair(rel, a, b, complete):
    """Inspect native non-null key counts without allocating any joined rows."""
    if a is None or b is None or a.kind != b.kind:
        return None
    shared = pairs = matched_a = matched_b = repeated_a = repeated_b = 0
    for key in min((a.counts, b.counts), key=len):
        x, y = a.counts[key], b.counts[key]
        if x and y:
            shared += 1
            pairs += x * y
            matched_a += x
            matched_b += y
            if y > 1:
                repeated_a += x
            if x > 1:
                repeated_b += y
    if not shared:
        return None

    side_a = a.coverage(matched_a, repeated_a)
    side_b = b.coverage(matched_b, repeated_b)
    card = "unknown"
    hint, left = "unknown", None
    if complete:
        card = key_cardinality(a.duplicates > 0, b.duplicates > 0)
        if card == "one_to_one" and not (side_a.unmatched_rows or side_b.unmatched_rows):
            hint = "inner"
        elif card in {"many_to_one", "one_to_many"}:
            hint = "left"
            left = rel.sheet_a if card == "many_to_one" else rel.sheet_b
    return rel.model_copy(update=dict(detection_method="combined", scope="complete" if complete else "sampled",
                                      side_a=side_a, side_b=side_b, shared_keys=shared, matched_pairs=pairs,
                                      cardinality=card, join_type_hint=hint, left_sheet_hint=left))


def _verify_by_value_overlap(dfs, candidates, *, partial=(), limitations=None):
    """Bound counter storage and cumulative pair work. Never infer exactness from a sample."""
    notes = [] if limitations is None else limitations
    cache = {}
    cached_rows = 0
    remaining = MAX_PLAN_CELLS
    verified = []
    for rel in candidates:
        keys = ((rel.sheet_a, rel.column_a), (rel.sheet_b, rel.column_b))
        if any(t not in dfs or c not in dfs[t] for t, c in keys):
            continue
        rows = sum(len(dfs[t]) for t, _ in keys)
        if rows > MAX_INPUT_ROWS or rows > remaining:
            note = (f"Some candidates were skipped under the {MAX_INPUT_ROWS} input rows per pair "
                    f"or {MAX_PLAN_CELLS} total key observations limit.")
            if note not in notes:
                notes.append(note)
            continue
        remaining -= rows
        if cached_rows + sum(len(dfs[t]) for t, c in keys if (t, c) not in cache) > MAX_INPUT_ROWS:
            cache.clear()
            cached_rows = 0
        for t, c in keys:
            if (t, c) not in cache:
                cache[t, c] = _key_summary(dfs[t][c])
                cached_rows += len(dfs[t])
        complete = rel.sheet_a not in partial and rel.sheet_b not in partial
        observed = _observe_pair(rel, cache[keys[0]], cache[keys[1]], complete)
        if observed is None:
            continue
        if observed.join_type_hint != "unknown":
            # Both offered orientations preserve one row per row of the proposed left input.
            left = observed.left_sheet_hint or rel.sheet_a
            output = len(dfs[left])
            cells = join_plan_cells(output, dfs[rel.sheet_a], dfs[rel.sheet_b],
                                    int(rel.column_a == rel.column_b), roles=2)
            if output > MAX_OUTPUT_ROWS or cells > MAX_PLAN_CELLS:
                observed.join_type_hint, observed.left_sheet_hint = "unknown", None
                notes.append(f"Join hint withheld for {rel.sheet_a} and {rel.sheet_b} under output limits "
                             f"({MAX_OUTPUT_ROWS} rows, {MAX_PLAN_CELLS} plan cells).")
        verified.append(observed)
    return verified


def _suggestion(rel):
    condition = f"{rel.sheet_a}.{rel.column_a} = {rel.sheet_b}.{rel.column_b}"
    evidence = f"Observed {rel.shared_keys} shared keys and {rel.matched_pairs} matching pairs."
    if rel.join_type_hint == "inner":
        return f"{evidence} For {condition}, INNER preserves both populations if the relationship is meaningful."
    other = rel.sheet_b if rel.left_sheet_hint == rel.sheet_a else rel.sheet_a
    return (f"{evidence} If preserving {rel.left_sheet_hint} rows, consider {rel.left_sheet_hint} LEFT JOIN {other} "
            f"ON {condition} (all_left, left_row). Check coverage and repeated {other} measures.")


def _discovery_map(source_path, source_type, sheets, dfs):
    notes = []
    partial = {name for name, sheet in sheets.items() if sheet.inspected_rows != sheet.row_count}
    candidates = _detect_by_name(sheets, limitations=notes)
    relationships = _verify_by_value_overlap(dfs, candidates, partial=partial, limitations=notes)
    return GlobalDiscoveryMap(
        source_path=str(source_path), source_type=source_type, sheets=sheets,
        total_rows=sum(m.row_count for m in sheets.values()), relationships=relationships,
        suggested_joins=[_suggestion(r) for r in relationships if r.join_type_hint != "unknown"],
        relationship_limitations=notes,
    )


def run_dataset_discovery(file_path: str | Path, *, csv_schema: CsvSchema | None = None,
                          csv_missing_values: CsvMissingValues | None = None) -> GlobalDiscoveryMap:
    """
    Run dataset discovery for a single source (CSV or Excel workbook).

    Returns:
        A `GlobalDiscoveryMap` containing per-sheet metadata and (when applicable)
        cross-sheet relationship hints for the Strategy layer.
    """
    discovery, _ = load_file_discovery(file_path, csv_schema=csv_schema, csv_missing_values=csv_missing_values)
    return discovery


def load_file_discovery(
    file_path: str | Path, target_sheet: str | None = None, *, single_sheet: bool = False,
    population_overrides: PopulationOverrides | None = None, header_overrides: dict[str, int] | None = None,
    csv_schema: CsvSchema | None = None, csv_missing_values: CsvMissingValues | None = None
) -> tuple[GlobalDiscoveryMap, dict[str, pd.DataFrame]]:
    """Load the mission frames once and derive discovery from those same frames."""
    file_path = Path(file_path)
    populations = {}
    if file_path.suffix.lower() != ".csv" and (csv_schema is not None or csv_missing_values is not None):
        raise PopulationError("CSV policies apply only to CSV files.")
    if file_path.suffix.lower() == ".xlsx":
        # Both structural and cached-value views must describe the same file snapshot.
        snapshot = file_path.read_bytes()
        structure = load_workbook(BytesIO(snapshot), data_only=False)
        try:
            with pd.ExcelFile(BytesIO(snapshot), engine="openpyxl", engine_kwargs={"read_only": False}) as workbook:
                names = workbook.sheet_names
                if target_sheet is not None:
                    if target_sheet not in names:
                        raise PopulationError("The requested Excel worksheet is unavailable.")
                    names = [target_sheet]
                elif single_sheet and len(names) != 1:
                    raise PopulationError("Single-sheet analysis requires an explicit target_sheet for this workbook.")
                overrides = population_overrides or {}
                headers = header_overrides or {}
                if (overrides.keys() | headers.keys()) - set(names):
                    raise PopulationError("A population override names an unselected worksheet.")
                dfs = {}
                for name in names:
                    if name in overrides and not isinstance(overrides[name], list):
                        raise PopulationError("An override must be a list of inclusive row ranges.")
                    if name in headers and type(headers[name]) is not int:
                        raise PopulationError("A header override requires an integer worksheet row.")
                    pop, width = resolve_excel(structure[name], overrides.get(name), headers.get(name))
                    dfs[name] = parse_excel_population(workbook, structure[name], pop, width, snapshot)
                    populations[name] = pop
        finally:
            structure.close()
        source_type = "excel"
    else:
        if population_overrides or header_overrides:
            raise PopulationError("Population overrides apply to Excel worksheets only.")
        frame, limitations = read_csv_frame(file_path, csv_schema, csv_missing_values)
        dfs = {file_path.stem: frame}
        source_type = "csv"
        populations[file_path.stem] = Population.loaded("csv", len(dfs[file_path.stem]))
    sheets_meta = {name: _create_sheet_metadata(df, name, csv_source=source_type == "csv") for name, df in dfs.items()}
    if source_type == "csv":
        sheets_meta[file_path.stem].numeric_limitations = limitations
    for name, meta in sheets_meta.items():
        meta.population = populations[name]
        meta._frame_digest = frame_digest(dfs[name])

    return _discovery_map(file_path, source_type, sheets_meta, dfs), dfs


def get_semantic_sample(df: pd.DataFrame, n_rows: int = 5, *, preserve_values: bool = False) -> str:
    """
    Generates a token-efficient Markdown sample of the dataframe.
    Optimized for LLM semantic understanding of cross-sheet relationships.
    """
    if df.empty:
        return "Empty DataFrame"

    # 1. Representative sampling (better than .head() for Discovery prompts).
    # random_state ensures consistent results across agent calls.
    sample_size = min(n_rows, len(df))
    sample_df = df.sample(n=sample_size, random_state=42).copy()
    if preserve_values:
        # Tabulate otherwise reinterprets text and can overflow on bounded Python integers.
        text = sample_df.map(str, na_action="ignore").astype(object).where(sample_df.notna(), None)
        return text.to_markdown(index=False, disable_numparse=True)

    # 2. Token optimization: round floats to reduce numeric noise while preserving intent.
    for col in sample_df.select_dtypes(include=['float']).columns:
        sample_df[col] = sample_df[col].round(4)

    # 3. Markdown formatting keeps the sample compact and LLM-friendly.
    # index=False avoids confusing index values with source data.
    return sample_df.astype(object).where(sample_df.notna(), None).to_markdown(index=False) # type: ignore

def read_sql_frame(engine, query):
    """Keep driver scalars intact until column inference; mixed identifiers stay distinguishable."""
    with engine.connect() as connection:
        result = connection.execute(query)
        frame = pd.DataFrame(result.fetchall(), columns=list(result.keys()), dtype=object)
    for i in range(len(frame.columns)):
        frame.isetitem(i, source_column(frame.iloc[:, i]))
    return frame


def load_sql_discovery(engine, source_path: str, *, sample_only: bool = False):
    """Build candidates and evidence from the same frames returned to the mission."""
    dfs, sheets = {}, {}
    for table in inspect(engine).get_table_names():
        quoted_table = engine.dialect.identifier_preparer.quote(table)
        limit = " LIMIT 500" if sample_only else ""
        frame = read_sql_frame(engine, text(f"SELECT * FROM {quoted_table}{limit}"))
        dfs[table] = frame
        meta = _create_sheet_metadata(frame, table)
        count = pd.read_sql(text(f"SELECT COUNT(*) FROM {quoted_table}"), engine)
        meta.row_count = int(count.iloc[0, 0])
        meta.population = Population.loaded("sql", meta.row_count)
        if not sample_only:
            meta._frame_digest = frame_digest(frame)
        sheets[table] = meta
    return _discovery_map(source_path, "sql", sheets, dfs), dfs


def run_sql_discovery(engine, source_path: str) -> GlobalDiscoveryMap:
    """Standalone preview of at most 500 rows per table."""
    return load_sql_discovery(engine, source_path, sample_only=True)[0]


__all__ = [
    "run_dataset_discovery",
    "run_sql_discovery",
    "load_sql_discovery",
    "get_semantic_sample",
    "GlobalDiscoveryMap",
    "SheetMetadata",
    "ColumnMetadata",
    "ColumnRelationship",
    "KeyCoverage",
    "ValueFamily",
]
