"""
Discovery layer utilities for Phase 3.

This module produces a lightweight, structured metadata map over one dataset source
(CSV, Excel or SQL). It is intentionally limited to **Discovery** concerns:

- Build per-sheet / per-table column metadata (planning hints, capabilities, facts, samples).
- Detect likely cross-sheet relationships for downstream join planning.

Downstream layers (Strategy and Mission) consume the resulting `GlobalDiscoveryMap`.
"""
import re
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Literal

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from pydantic import BaseModel, Field, PrivateAttr
from sqlalchemy import inspect, text

from generated_modules.data_profiler import MIN_OUTLIER_DISTINCT
from lib.csv_ingestion import CsvMissingValues, CsvSchema, read_csv_frame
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


class ColumnRelationship(BaseModel):
    """Represents a potential link between two different sheets."""
    sheet_a: str
    column_a: str
    sheet_b: str
    column_b: str
    confidence: float = Field(..., ge=0, le=1)  # Probability-like score in [0.0, 1.0]
    detection_method: Literal["name_match", "value_overlap", "combined"]
    cardinality: Literal["one_to_many", "many_to_one", "many_to_many", "one_to_one", "unknown"] = "unknown"
    join_type_hint: Literal["inner", "left", "unknown"] = "unknown"

class GlobalDiscoveryMap(BaseModel):
    """
    Consolidated Discovery output for a single dataset source.

    For Excel, this includes all sheets; for CSV, this includes one virtual sheet keyed
    by the filename stem. Relationship fields are best-effort heuristics to support the
    Strategy layer (e.g., join planning) and should be treated as suggestions.
    """
    source_path: str
    source_type: str  # "excel" or "csv"
    sheets: Dict[str, SheetMetadata]
    total_rows: int
    
    # Phase 3 additions: cross-sheet relationship hints for Strategy.
    relationships: List[ColumnRelationship] = Field(default_factory=list)
    suggested_joins: List[str] = Field(default_factory=list)  # Human-readable for the CDO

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


def _detect_by_name(sheets_meta: Dict[str, SheetMetadata]) -> List[ColumnRelationship]:
    """
    Find relationship candidates by column-name matching (fast, low-cost heuristic).
    """
    relationships = []
    sheet_names = list(sheets_meta.keys())
    remaining_cross_name = 64
    identifiers = {}
    for table, sheet in sheets_meta.items():
        identifiers[table] = []
        for col in sheet.columns:
            stem = _identifier_stem(col, table)
            if stem:
                identifiers[table].append((col.name, stem))
                if len(identifiers[table]) == 8:
                    break

    # Nested loop to compare every sheet with every other sheet
    for i, name_a in enumerate(sheet_names):
        for name_b in sheet_names[i + 1:]:
            # Get column lists for both sheets
            cols_a = {c.name.lower(): c for c in sheets_meta[name_a].columns}
            cols_b = {c.name.lower(): c for c in sheets_meta[name_b].columns}
            
            # Find shared column names (case-insensitive match)
            shared_names = set(cols_a.keys()) & set(cols_b.keys())

            for col_name in sorted(shared_names):
                meta_a = cols_a[col_name]
                meta_b = cols_b[col_name]

                # Camel-case boundaries may only be visible on one side of a name match.
                hint = meta_a.name_hint or meta_b.name_hint
                if hint is None and not _low_distinct_count(meta_a):
                    continue
                base_confidence = 0.9 if hint in _KEY_OR_CODE else 0.7

                relationships.append(ColumnRelationship(
                    sheet_a=name_a,
                    column_a=meta_a.name,
                    sheet_b=name_b,
                    column_b=meta_b.name,
                    confidence=base_confidence,
                    detection_method="name_match"
                ))

            # Bound both the comparisons and suggestions for differently named columns.
            if not remaining_cross_name:
                continue
            for a, stem_a in identifiers[name_a]:
                for b, stem_b in identifiers[name_b]:
                    if remaining_cross_name and stem_a == stem_b and a.casefold() != b.casefold():
                        relationships.append(ColumnRelationship(sheet_a=name_a, column_a=a, sheet_b=name_b,
                            column_b=b, confidence=0.65, detection_method="name_match"))
                        remaining_cross_name -= 1

    return relationships

def _verify_by_value_overlap(
    dfs: Dict[str, pd.DataFrame],
    candidates: List[ColumnRelationship],
    sample_size: int = 500  # Increased sample for better statistical significance
) -> List[ColumnRelationship]:
    """
    Verify relationship candidates using sampled value overlap and uniqueness checks.

    This step intentionally trades completeness for speed; it is a heuristic designed
    to inform join planning, not to guarantee referential integrity.
    """
    verified = []

    for rel in candidates:
        if rel.sheet_a not in dfs or rel.sheet_b not in dfs:
            verified.append(rel)
            continue

        df_a = dfs[rel.sheet_a]
        df_b = dfs[rel.sheet_b]

        if rel.column_a not in df_a.columns or rel.column_b not in df_b.columns:
            continue

        # 1. Prepare data (dropping NaNs is crucial for ID matching)
        col_a = df_a[rel.column_a].dropna()
        col_b = df_b[rel.column_b].dropna()

        if col_a.empty or col_b.empty:
            continue
        if pd.api.types.infer_dtype(col_a) != pd.api.types.infer_dtype(col_b):
            continue

        # 2. Compute Value Overlap using samples
        sample_a = set(col_a.sample(min(sample_size, len(col_a)), random_state=42))
        sample_b = set(col_b.sample(min(sample_size, len(col_b)), random_state=42))
        
        common_values = sample_a.intersection(sample_b)
        overlap_ratio = len(common_values) / min(len(sample_a), len(sample_b))

        # Threshold: If less than 15% overlap, it's likely a false positive
        if overlap_ratio < 0.15:
            continue

        # 3. Optimal Cardinality Detection (The Uniqueness Method)
        # We check if the columns act as keys in their respective tables
        is_unique_a = col_a.is_unique
        is_unique_b = col_b.is_unique

        if is_unique_a and not is_unique_b:
            cardinality = "one_to_many"
        elif not is_unique_a and not is_unique_b:
            cardinality = "many_to_many"
        elif is_unique_a and is_unique_b:
            cardinality = "one_to_one"
        else:
            cardinality = "many_to_one"

        # 4. Join Type Hinting (Inclusion Dependency)
        # If nearly all values in B are present in A, it's a Foreign Key relationship
        b_in_a_ratio = len(sample_b.intersection(sample_a)) / len(sample_b)
        join_hint = "inner" if b_in_a_ratio > 0.9 else "left"

        # 5. Final Confidence Scoring
        # Start with name match confidence and boost based on actual data overlap
        final_confidence = min(1.0, rel.confidence + (overlap_ratio * 0.15))

        verified.append(rel.model_copy(update={
            "confidence": final_confidence,
            "detection_method": "combined",
            "cardinality": cardinality,
            "join_type_hint": join_hint,
        }))

    return sorted(verified, key=lambda r: r.confidence, reverse=True)
    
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

    # 2. Relationship detection (Phase 3): fast candidate generation → slower verification.
    # First pass: name matching (fast).
    candidates = _detect_by_name(sheets_meta)
    
    # Second pass: value overlap verification (more accurate, still heuristic).
    verified_relationships = _verify_by_value_overlap(dfs, candidates)

    # 3. Build human-readable suggestions for the CDO prompt.
    join_suggestions = [
        f"{r.sheet_a} {r.join_type_hint.upper()} JOIN {r.sheet_b} ON {r.sheet_a}.{r.column_a} = {r.sheet_b}.{r.column_b} (confidence: {r.confidence:.0%})"
        for r in verified_relationships if r.confidence > 0.6
    ]

    # 4. Return the consolidated GlobalDiscoveryMap.
    return GlobalDiscoveryMap(
        source_path=str(file_path),
        source_type=source_type,
        sheets=sheets_meta,
        total_rows=sum(m.row_count for m in sheets_meta.values()),
        relationships=verified_relationships,
        suggested_joins=join_suggestions
    ), dfs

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


def run_sql_discovery(engine, source_path: str) -> GlobalDiscoveryMap:
    """
    Run dataset discovery for a SQL database using SQLAlchemy.
    Maps tables to 'sheets' to maintain compatibility with the multi-sheet pipeline.
    """
    inspector = inspect(engine)
    table_names = inspector.get_table_names()
    
    dfs: Dict[str, pd.DataFrame] = {}
    sheets_meta: Dict[str, SheetMetadata] = {}
    total_rows = 0

    for table in table_names:
        # Quote table name to handle reserved keywords and spaces safely
        quoted_table = engine.dialect.identifier_preparer.quote(table)
        
        # 1. Load a bounded sample for metadata and value overlap verification
        sample_query = text(f"SELECT * FROM {quoted_table} LIMIT 500")
        sample_df = read_sql_frame(engine, sample_query)
        dfs[table] = sample_df
        
        # 2. Generate column metadata using existing logic
        meta = _create_sheet_metadata(sample_df, table)
        
        # 3. Get exact row count for the metadata
        count_query = text(f"SELECT COUNT(*) FROM {quoted_table}")
        count_df = pd.read_sql(count_query, engine)
        meta.row_count = int(count_df.iloc[0, 0])
        
        meta.population = Population.loaded("sql", meta.row_count)
        sheets_meta[table] = meta
        total_rows += meta.row_count

    # Reuse Phase 3 relationship detection
    candidates = _detect_by_name(sheets_meta)
    verified_relationships = _verify_by_value_overlap(dfs, candidates)

    join_suggestions = [
        f"{r.sheet_a} {r.join_type_hint.upper()} JOIN {r.sheet_b} ON {r.sheet_a}.{r.column_a} = {r.sheet_b}.{r.column_b} (confidence: {r.confidence:.0%})"
        for r in verified_relationships if r.confidence > 0.6
    ]

    return GlobalDiscoveryMap(
        source_path=source_path,
        source_type="sql",
        sheets=sheets_meta,
        total_rows=total_rows,
        relationships=verified_relationships,
        suggested_joins=join_suggestions
    )

__all__ = [
    "run_dataset_discovery",
    "run_sql_discovery",
    "get_semantic_sample",
    "GlobalDiscoveryMap",
    "SheetMetadata",
    "ColumnMetadata",
    "ColumnRelationship",
    "ValueFamily",
]
