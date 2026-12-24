"""Compile each candidate's model citations into the publication contract."""

from base64 import b32encode
from hashlib import sha256
import re
from typing import Any, Literal

from lib.measurements import MeasurementResult, ScalarClaim, count_and_population
from lib.validation import Evidence, EvidenceLedger, RAW_EVIDENCE_TOKEN
from schema import (
    AggregateClaim, AnalyticalObligation, AnalystDraft, AnalystOutput, ChartSpec, ObligationResponse,
)

RefPresentation = Literal["typed", "legacy_count", "legacy_percent"]


class CompilationError(ValueError):
    """An evidence selection or citation cannot be resolved unambiguously."""


def evidence_ref(key: str) -> str:
    """Hash the complete issued key, including its attempt and issuance identity."""
    return "ev:" + b32encode(sha256(key.encode()).digest()[:10]).decode("ascii")


def report_ref_entries(key: str, record: Evidence) -> list[tuple[str, RefPresentation]]:
    """Return (report_ref, presentation) pairs for this exact record without suffix parsing."""
    if (record.source not in {"measurement", "profiler"} or record.status != "computed"
            or record.spec is None or record.result is None or not record.result.defined):
        return []
    ref = evidence_ref(key)
    if (not record.legacy_count and record.numerator is None and record.denominator is None
            and record.missing_column is None):
        return [(ref, "typed")]
    spec = record.spec
    if (spec.grouping is not None or spec.filters or spec.column != record.missing_column
            or spec.method != ("missing_count" if record.missing_column is not None else "row_count")):
        return []
    counts = count_and_population(record.result)
    if counts is None or counts != (record.numerator, record.denominator):
        return []
    entries: list[tuple[str, RefPresentation]] = [(ref + ":count", "legacy_count")]
    if counts[1]:
        entries.append((ref + ":percent", "legacy_percent"))
    return entries


def report_refs(key: str, record: Evidence) -> list[str]:
    """Expose only the permitted presentations of this exact record."""
    return [ref for ref, _ in report_ref_entries(key, record)]


def _compact_value(value: Any) -> Any:
    """Strip None dict entries and empty optional list containers while preserving all zeros and booleans."""
    if isinstance(value, dict):
        compacted: dict[str, Any] = {}
        for k, v in value.items():
            if v is None:
                continue
            if k in {"filters", "comparison_groups"} and isinstance(v, list) and not v:
                continue
            compacted[k] = _compact_value(v)
        return compacted
    if isinstance(value, list):
        return [_compact_value(item) for item in value]
    return value


def _is_standard_typed_profiler(key: str, record: Evidence) -> bool:
    if (record.source != "profiler" or record.origin != "profiler" or record.status != "computed"
            or record.legacy_count or record.numerator is not None or record.denominator is not None
            or record.missing_column is not None):
        return False
    spec, result = record.spec, record.result
    if (spec is None or not isinstance(result, MeasurementResult) or not result.defined
            or spec.table != record.table or spec.filters or spec.grouping is not None
            or spec.method not in {"row_count", "missing_count", "missing_percent"}):
        return False
    entries = report_ref_entries(key, record)
    return (len(entries) == 1 and entries[0][1] == "typed"
            and result.filter_unknown == 0 and result.source_rows == result.eligible)


def _compact_record(key: str, record: Evidence) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "source": record.source,
        "status": record.status,
        "origin": record.origin,
    }
    if record.source == "measurement" or not record.required:
        entry["required"] = record.required
    if record.table is not None and (record.spec is None or record.spec.table != record.table):
        entry["table"] = record.table
    if record.missing_column is not None:
        entry["missing_column"] = record.missing_column
    if record.numerator is not None:
        entry["numerator"] = record.numerator
    if record.denominator is not None:
        entry["denominator"] = record.denominator
    if record.scalar is not None:
        entry["scalar"] = record.scalar
    if record.spec is not None:
        entry["spec"] = _compact_value(record.spec.model_dump(mode="json"))
    if record.result is not None:
        entry["result"] = _compact_value(record.result.model_dump(mode="json"))
    if record.invalid_key is not None:
        entry["invalid_key"] = record.invalid_key
    if record.reason is not None:
        entry["reason"] = record.reason
    entry["report_refs"] = report_refs(key, record)
    return entry


def draft_catalog(ledger: EvidenceLedger) -> dict[str, Any]:
    """Compact Analyst-facing projection of current attempt evidence.

    Canonical audit and Critic evidence remains untouched in ledger.catalog().
    """
    profiler: dict[str, dict[str, Any]] = {}
    measurements: list[dict[str, Any]] = []
    other: list[dict[str, Any]] = []

    for key, record in ledger.records.items():
        if _is_standard_typed_profiler(key, record):
            spec, result = record.spec, record.result
            assert spec is not None and isinstance(result, MeasurementResult)
            ref = report_ref_entries(key, record)[0][0]
            table_entry = profiler.get(spec.table)
            if table_entry is None:
                table_entry = {
                    "population": spec.population,
                    "source_rows": result.source_rows,
                    "eligible": result.eligible,
                    "columns": {},
                }
                profiler[spec.table] = table_entry
            compatible_table = (
                table_entry["population"] == spec.population
                and table_entry["source_rows"] == result.source_rows
                and table_entry["eligible"] == result.eligible
            )
            if compatible_table and spec.method == "row_count" and "row_count" not in table_entry:
                table_entry["row_count"] = {
                    "report_ref": ref,
                    "value": result.value,
                    "unit": result.unit,
                    "precision": result.precision,
                    "valid": result.valid,
                    "unknown": result.unknown,
                }
                continue
            if compatible_table and spec.method in {"missing_count", "missing_percent"} and spec.column is not None:
                col_entry = table_entry["columns"].get(spec.column)
                if col_entry is None:
                    col_entry = {"valid": result.valid, "unknown": result.unknown}
                    table_entry["columns"][spec.column] = col_entry
                if (col_entry["valid"] == result.valid and col_entry["unknown"] == result.unknown
                        and spec.method not in col_entry):
                    metric_entry: dict[str, Any] = {
                        "report_ref": ref,
                        "value": result.value,
                        "unit": result.unit,
                        "precision": result.precision,
                    }
                    if result.numerator is not None:
                        metric_entry["numerator"] = result.numerator
                    if result.denominator is not None:
                        metric_entry["denominator"] = result.denominator
                    col_entry[spec.method] = metric_entry
                    continue
            other.append(_compact_record(key, record))
        elif record.source == "measurement":
            measurements.append(_compact_record(key, record))
        else:
            other.append(_compact_record(key, record))

    for table_entry in profiler.values():
        if not table_entry["columns"]:
            del table_entry["columns"]

    catalog: dict[str, Any] = {}
    if profiler:
        catalog["profiler"] = profiler
    if measurements:
        catalog["measurements"] = measurements
    if other:
        catalog["other"] = other
    return catalog


def _claim(ref: str, key: str, ledger: EvidenceLedger) -> AggregateClaim | ScalarClaim:
    record = ledger.records[key]
    spec, result = record.spec, record.result
    presentation = dict(report_ref_entries(key, record)).get(ref)
    if (record.attempt_id != ledger.attempt_id or not key.startswith(record.key_prefix())
            or spec is None or result is None or record.table != spec.table
            or record.fingerprint is None or record.fingerprint != ledger.source_fingerprints.get(spec.table)
            or presentation is None):
        raise CompilationError("Selection lacks matching current aggregate evidence or an allowed display unit.")
    if presentation == "typed":
        return ScalarClaim(spec=spec, result=result, evidence_id=key)

    count, rows = record.numerator, record.denominator
    if (count is None or rows is None or spec.grouping is not None or spec.filters
            or spec.column != record.missing_column
            or spec.method != ("missing_count" if record.missing_column is not None else "row_count")):
        raise CompilationError("Invalid whole-frame count evidence.")
    percent = presentation == "legacy_percent"
    if percent and rows == 0:
        raise CompilationError("An empty population has no defined percentage.")
    return AggregateClaim(table=spec.table, population=spec.population, missing_column=record.missing_column,
                          unit="percent" if percent else "count", numerator=count, denominator=rows,
                          value=round(100 * count / rows, 2) if percent else count, evidence_id=key)


DRAFT_MARKER = re.compile(r"(?<!\[)\[\[([^\[\]]+)\]\](?!\])")


def _diagnose_missing_ref(
    ref: str,
    field: str,
    *,
    index: dict[str, str],
    aliases: dict[str, str],
    case_index: dict[str, str],
    ledger: EvidenceLedger,
    in_selection: bool,
) -> str:
    """Return a concise, value-free CompilationError message for an unresolved citation reference."""
    if ref != ref.strip():
        return f"A reference in {field} contains surrounding whitespace; copy the exact report_ref string."
    if "[[" in ref or "]]" in ref:
        return f"A reference in {field} must be a bare report_ref without [[...]] brackets."
    if ref.isascii() and ref.isdecimal():
        return f"Positional numeric markers are not valid in {field}; cite exact current report_refs."
    if not in_selection and ref in index:
        return f"A current report_ref cited in {field} is missing from selected_evidence; add it to selected_evidence."
    if ref in ledger.records:
        rec = ledger.records[ref]
        if rec.source == "python":
            return "Exploratory Python evidence cannot be cited; cite a verified measure_table or profiler report_ref."
        if not report_refs(ref, rec):
            return "Non-publishable measurement evidence (failed, invalid, or undefined) cannot be cited."
        return f"Raw evidence_id keys are not citable in {field}; copy the issued report_ref from the current catalog."
    if ref in aliases:
        rec = ledger.records[aliases[ref]]
        if rec.source == "python":
            return "Exploratory Python evidence cannot be cited; cite a verified measure_table or profiler report_ref."
        if f"{ref}:count" in index or f"{ref}:percent" in index:
            return "Whole-frame count evidence requires an explicit :count or :percent report_ref suffix."
        return "Non-publishable measurement evidence (failed, invalid, or undefined) cannot be cited."
    if ref.endswith((":count", ":percent")) and ref.rsplit(":", 1)[0] in index:
        return "Typed measurement report_refs must be cited exactly without adding :count or :percent."
    if ref.endswith(":percent") and (ref[:-8] + ":count") in index:
        return "An empty population has no defined percentage; cite the :count report_ref."
    if ref.casefold() in case_index:
        return "Evidence reference casing differs from the exact current report_ref; copy it verbatim."
    if in_selection:
        return "Selection lacks matching current aggregate evidence."
    return f"A reference in {field} does not identify selected current evidence."


def compile_report(
    draft: AnalystDraft,
    ledger: EvidenceLedger,
    obligations: tuple[AnalyticalObligation, ...] = (),
) -> AnalystOutput:
    """Resolve only selected current references. Independent source verification follows."""
    index: dict[str, str] = {}
    aliases: dict[str, str] = {}
    for key, record in ledger.records.items():
        alias = evidence_ref(key)
        if alias in aliases:
            raise CompilationError("Ambiguous evidence reference in the current attempt.")
        aliases[alias] = key
        for ref in report_refs(key, record):
            index[ref] = key
    case_index = {ref.casefold(): ref for ref in index}

    positions: dict[str, int] = {}
    claims: list[AggregateClaim | ScalarClaim] = []
    for ref in draft.selected_evidence:
        if ref in positions:
            raise CompilationError("Selected evidence references must be distinct.")
        key = index.get(ref)
        if key is None:
            raise CompilationError(_diagnose_missing_ref(
                ref, "selected_evidence", index=index, aliases=aliases,
                case_index=case_index, ledger=ledger, in_selection=True,
            ))
        claims.append(_claim(ref, key, ledger))
        positions[ref] = len(claims)

    def position(ref: str, field: str) -> int:
        if ref not in positions:
            raise CompilationError(_diagnose_missing_ref(
                ref, field, index=index, aliases=aliases,
                case_index=case_index, ledger=ledger, in_selection=False,
            ))
        return positions[ref]

    def resolve(text: str, field: str) -> str:
        remainder = DRAFT_MARKER.sub("", text)
        if "[[" in remainder or "]]" in remainder:
            raise CompilationError(
                f"Malformed evidence marker in {field}; use balanced [[...]] without nested or adjacent outer square brackets."
            )
        if RAW_EVIDENCE_TOKEN.search(remainder):
            raise CompilationError(
                f"Unbracketed evidence reference token in {field}; enclose exact current report_refs in double brackets [[...]]."
            )
        return DRAFT_MARKER.sub(lambda match: f"[[{position(match[1], field)}]]", text)

    expected_obligations = {ob.obligation_id: ob for ob in obligations}
    compiled_by_id: dict[str, ObligationResponse] = {}
    for item in draft.obligations:
        ob = expected_obligations.get(item.obligation_id)
        if ob is None:
            raise CompilationError("An obligation response uses an unknown obligation_id.")
        if ob.obligation_id in compiled_by_id:
            raise CompilationError(f"Duplicate obligation accounting for {ob.obligation_id}.")
        if len(set(item.evidence_refs)) != len(item.evidence_refs):
            raise CompilationError(f"Evidence references for obligation {ob.obligation_id} must be distinct.")
        claim_refs = [position(ref, f"obligation {ob.obligation_id} evidence_refs") for ref in item.evidence_refs]
        summary = resolve(item.summary, f"obligation {ob.obligation_id} summary")
        declared_refs = set(item.evidence_refs)
        if any(cited not in declared_refs for cited in DRAFT_MARKER.findall(item.summary)):
            raise CompilationError(
                f"Summary for obligation {ob.obligation_id} cites evidence absent from its evidence_refs."
            )
        compiled_by_id[ob.obligation_id] = ObligationResponse(
            obligation_id=ob.obligation_id,
            kind=ob.kind,
            prompt=ob.prompt,
            status=item.status,
            claim_refs=claim_refs,
            summary=summary,
        )
    compiled_obligations = [
        compiled_by_id[ob.obligation_id]
        for ob in obligations
        if ob.obligation_id in compiled_by_id
    ]

    charts = [ChartSpec(chart_type=chart.chart_type, title="", group_series=chart.group_series,
                        claim_refs=[position(ref, "chart evidence_refs") for ref in chart.evidence_refs])
              for chart in draft.charts]
    return AnalystOutput(
        claims=claims, obligations=compiled_obligations, charts=charts,
        final_report_markdown=resolve(draft.final_report_markdown, "final_report_markdown"),
        hypothesis_validation=resolve(draft.hypothesis_validation, "hypothesis_validation"),
        material_limitations=[resolve(text, "material_limitations") for text in draft.material_limitations],
        unsupported_claims=draft.unsupported_claims, validation_notes=draft.validation_notes,
        join_limitations=ledger.join_limitations(), population_limitations=ledger.population_limitations(),
        numeric_limitations=ledger.mandatory_numeric_limitations(),
    )


def unpublished_draft(draft: AnalystDraft, ledger: EvidenceLedger) -> AnalystOutput:
    """Preserve failure diagnostics without any publishable claims or chart bindings."""
    return AnalystOutput(
        final_report_markdown=draft.final_report_markdown, hypothesis_validation=draft.hypothesis_validation,
        material_limitations=draft.material_limitations, unsupported_claims=draft.unsupported_claims,
        validation_notes=draft.validation_notes, join_limitations=ledger.join_limitations(),
        population_limitations=ledger.population_limitations(),
        numeric_limitations=ledger.mandatory_numeric_limitations(),
    )
