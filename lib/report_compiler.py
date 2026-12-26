"""Compile each candidate's model citations into the publication contract."""

from base64 import b32encode
from collections.abc import Mapping, Sequence
from hashlib import sha256
import re
from typing import Any, Literal

from lib.evidence_charts import publication_chart
from lib.measurements import GroupedResult, MeasurementResult, ScalarClaim, count_and_population
from lib.validation import (
    Evidence, EvidenceLedger, GroundedIdentifiers, RAW_EVIDENCE_TOKEN,
    disallowed_literal_digit_lines, grounded_digit_identifiers,
)
from schema import (
    AggregateClaim, AnalyticalObligation, AnalystDraft, AnalystOutput, ChartSpec,
    DraftPresentationPlan, ObligationResponse, PresentationPlan,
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

    def position(ref: str, field: str, *, mandatory_obligation: bool = False) -> int:
        if ref not in positions:
            if mandatory_obligation and ref in index:
                rec = ledger.records[index[ref]]
                if rec.source == "measurement" and not rec.required:
                    raise CompilationError(
                        f"An evidence reference in {field} is absent from selected_evidence "
                        "(optional measurements also cannot back mandatory obligations; replace with a required measurement "
                        "and include it in selected_evidence)."
                    )
            raise CompilationError(_diagnose_missing_ref(
                ref, field, index=index, aliases=aliases,
                case_index=case_index, ledger=ledger, in_selection=False,
            ))
        return positions[ref]

    def resolve(text: str, field: str, *, mandatory_obligation: bool = False) -> str:
        remainder = DRAFT_MARKER.sub("", text)
        if "[[" in remainder or "]]" in remainder:
            raise CompilationError(
                f"Malformed evidence marker in {field}; use balanced [[...]] without nested or adjacent outer square brackets."
            )
        if RAW_EVIDENCE_TOKEN.search(remainder):
            raise CompilationError(
                f"Unbracketed evidence reference token in {field}; enclose exact current report_refs in double brackets [[...]]."
            )
        return DRAFT_MARKER.sub(
            lambda match: f"[[{position(match[1], field, mandatory_obligation=mandatory_obligation)}]]",
            text,
        )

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
        claim_refs = [
            position(ref, f"obligation {ob.obligation_id} evidence_refs", mandatory_obligation=True)
            for ref in item.evidence_refs
        ]
        summary = resolve(item.summary, f"obligation {ob.obligation_id} summary", mandatory_obligation=True)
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
    presentation_plan = _compile_presentation_plan(
        draft.presentation_plan,
        compiled_obligations=compiled_by_id,
        chart_count=len(charts),
        limitation_count=len(draft.material_limitations),
        report_markdown=draft.final_report_markdown,
        position=position,
    )
    return AnalystOutput(
        claims=claims, obligations=compiled_obligations, charts=charts,
        presentation_plan=presentation_plan,
        final_report_markdown=resolve(draft.final_report_markdown, "final_report_markdown"),
        hypothesis_validation=resolve(draft.hypothesis_validation, "hypothesis_validation"),
        material_limitations=[resolve(text, "material_limitations") for text in draft.material_limitations],
        unsupported_claims=draft.unsupported_claims, validation_notes=draft.validation_notes,
        join_limitations=ledger.join_limitations(), population_limitations=ledger.population_limitations(),
        numeric_limitations=ledger.mandatory_numeric_limitations(),
    )


def _compile_presentation_plan(
    plan: DraftPresentationPlan | None,
    *,
    compiled_obligations: Mapping[str, ObligationResponse],
    chart_count: int,
    limitation_count: int,
    report_markdown: str,
    position,
) -> PresentationPlan | None:
    if plan is None:
        return None
    valid_ob_ids = set(compiled_obligations)
    if plan.lead_obligation_id is not None and plan.lead_obligation_id not in valid_ob_ids:
        raise CompilationError(f"presentation_plan.lead_obligation_id {plan.lead_obligation_id!r} is not a compiled obligation.")
    seen_supporting: set[str] = set()
    for ob_id in plan.supporting_obligation_ids:
        if ob_id not in valid_ob_ids:
            raise CompilationError(f"presentation_plan.supporting_obligation_ids contains unknown obligation {ob_id!r}.")
        if ob_id == plan.lead_obligation_id:
            raise CompilationError(f"presentation_plan.supporting_obligation_ids must not repeat lead_obligation_id {ob_id!r}.")
        if ob_id in seen_supporting:
            raise CompilationError(f"presentation_plan.supporting_obligation_ids contains duplicate obligation {ob_id!r}.")
        seen_supporting.add(ob_id)

    used_charts: set[int] = set()
    if plan.lead_chart_index is not None:
        if plan.lead_chart_index < 1 or plan.lead_chart_index > chart_count:
            raise CompilationError("presentation_plan.lead_chart_index is out of range for charts.")
        used_charts.add(plan.lead_chart_index)
    compiled_ob_charts: dict[str, int] = {}
    for ob_id, c_idx in plan.obligation_chart_indices.items():
        if ob_id not in valid_ob_ids:
            raise CompilationError(f"presentation_plan.obligation_chart_indices references unknown obligation {ob_id!r}.")
        if ob_id == plan.lead_obligation_id and plan.lead_chart_index is not None:
            raise CompilationError("presentation_plan assigns charts to the lead obligation in both lead_chart_index and obligation_chart_indices.")
        if c_idx < 1 or c_idx > chart_count:
            raise CompilationError(f"presentation_plan.obligation_chart_indices[{ob_id!r}] is out of range for charts.")
        if c_idx in used_charts:
            raise CompilationError(f"presentation_plan assigns chart {c_idx} to multiple slides.")
        used_charts.add(c_idx)
        compiled_ob_charts[ob_id] = c_idx

    if len(set(plan.lead_table_refs)) != len(plan.lead_table_refs):
        raise CompilationError("presentation_plan.lead_table_refs must be distinct.")
    lead_table_claim_refs = [position(ref, "presentation_plan.lead_table_refs") for ref in plan.lead_table_refs]

    compiled_ob_tables: dict[str, list[int]] = {}
    for ob_id, refs in plan.obligation_table_refs.items():
        if ob_id not in valid_ob_ids:
            raise CompilationError(f"presentation_plan.obligation_table_refs references unknown obligation {ob_id!r}.")
        if not refs:
            raise CompilationError(f"presentation_plan.obligation_table_refs[{ob_id!r}] cannot be empty.")
        if len(set(refs)) != len(refs):
            raise CompilationError(f"presentation_plan.obligation_table_refs[{ob_id!r}] must be distinct.")
        compiled_ob_tables[ob_id] = [position(ref, f"presentation_plan.obligation_table_refs[{ob_id}]") for ref in refs]

    if plan.next_step_line_index is not None:
        lines = report_markdown.splitlines()
        if plan.next_step_line_index < 1 or plan.next_step_line_index > len(lines):
            raise CompilationError("presentation_plan.next_step_line_index is out of range for final_report_markdown.")
        chosen = lines[plan.next_step_line_index - 1].strip()
        if not chosen or chosen.startswith("#"):
            raise CompilationError("presentation_plan.next_step_line_index must reference a non-empty, non-heading reviewed line.")

    if len(set(plan.lead_limitation_indices)) != len(plan.lead_limitation_indices):
        raise CompilationError("presentation_plan.lead_limitation_indices must be distinct.")
    for idx in plan.lead_limitation_indices:
        if idx < 1 or idx > limitation_count:
            raise CompilationError("presentation_plan.lead_limitation_indices contains an out-of-range index.")
    compiled_ob_limits: dict[str, list[int]] = {}
    for ob_id, indices in plan.obligation_limitation_indices.items():
        if ob_id not in valid_ob_ids:
            raise CompilationError(f"presentation_plan.obligation_limitation_indices references unknown obligation {ob_id!r}.")
        if len(set(indices)) != len(indices):
            raise CompilationError(f"presentation_plan.obligation_limitation_indices[{ob_id!r}] must be distinct.")
        for idx in indices:
            if idx < 1 or idx > limitation_count:
                raise CompilationError(f"presentation_plan.obligation_limitation_indices[{ob_id!r}] contains an out-of-range index.")
        compiled_ob_limits[ob_id] = list(indices)

    return PresentationPlan(
        lead_obligation_id=plan.lead_obligation_id,
        supporting_obligation_ids=list(plan.supporting_obligation_ids),
        lead_chart_index=plan.lead_chart_index,
        obligation_chart_indices=compiled_ob_charts,
        lead_table_claim_refs=lead_table_claim_refs,
        obligation_table_claim_refs=compiled_ob_tables,
        next_step_line_index=plan.next_step_line_index,
        lead_limitation_indices=list(plan.lead_limitation_indices),
        obligation_limitation_indices=compiled_ob_limits,
    )


_ROLE_CATEGORY_TOKEN = re.compile(r"\bcategory[ \t]+`[^`\r\n]+`(?!`)", re.IGNORECASE)


def _historical_ref_sets(historical_evidence: Sequence[Any], current_index: Mapping[str, str]) -> tuple[set[str], set[str]]:
    """Collect historical keys and report_refs from prior attempts that are not valid in the current attempt."""
    hist_keys: set[str] = set()
    hist_refs: set[str] = set()
    for snap in historical_evidence:
        records = getattr(snap, "records", None)
        if not isinstance(records, Mapping):
            continue
        for key, rec in records.items():
            if not isinstance(key, str) or not isinstance(rec, Evidence):
                continue
            hist_keys.add(key)
            alias = evidence_ref(key)
            if alias not in current_index:
                hist_refs.add(alias)
            for ref in report_refs(key, rec):
                if ref not in current_index:
                    hist_refs.add(ref)
    return hist_keys, hist_refs


def _diagnose_grounded_identifiers(
    ledger: EvidenceLedger,
    frames: Mapping[str, Any],
    obligations: tuple[AnalyticalObligation, ...],
) -> GroundedIdentifiers:
    """Build grounded identifiers from reconciled frames, obligations, and current computed grouped records."""
    grouped_claims: list[ScalarClaim] = []
    for key, rec in ledger.records.items():
        if rec.source in {"measurement", "profiler"} and rec.status == "computed" and isinstance(rec.result, GroupedResult):
            for ref in report_refs(key, rec):
                try:
                    cl = _claim(ref, key, ledger)
                except CompilationError:
                    continue
                if isinstance(cl, ScalarClaim):
                    grouped_claims.append(cl)
                break
    dummy = AnalystOutput(
        claims=grouped_claims,
        obligations=[],
        validation_notes=[],
        hypothesis_validation="",
        final_report_markdown="",
    )
    return grounded_digit_identifiers(dummy, frames, obligations)


def diagnose_draft(
    draft: AnalystDraft,
    ledger: EvidenceLedger,
    obligations: tuple[AnalyticalObligation, ...] = (),
    *,
    frames: Mapping[str, Any] | None = None,
    historical_evidence: Sequence[Any] = (),
    primary_error: str | None = None,
    max_issues: int = 12,
    max_total_chars: int = 2400,
) -> list[str]:
    """Collect independently identifiable draft defects fail-closed without mutating or authorizing anything.

    Diagnostics are value-free, grouped by category and safe location, deduplicated, and bounded
    round-robin across categories so repeated defects in one category never mask other categories.
    """
    categories: dict[str, list[str]] = {
        "selection": [],
        "references": [],
        "obligations": [],
        "charts": [],
        "text": [],
    }

    def add(cat: str, msg: str) -> None:
        if msg and msg not in categories[cat]:
            categories[cat].append(msg)

    index: dict[str, str] = {}
    aliases: dict[str, str] = {}
    ambiguous_aliases: set[str] = set()
    ambiguous_refs: set[str] = set()
    for key, record in ledger.records.items():
        alias = evidence_ref(key)
        if alias in aliases:
            ambiguous_aliases.add(alias)
        else:
            aliases[alias] = key
        for ref in report_refs(key, record):
            if ref in index or ref in ambiguous_refs:
                ambiguous_refs.add(ref)
                index.pop(ref, None)
            else:
                index[ref] = key
    for amb in ambiguous_aliases:
        ambiguous_refs.add(amb)
        index.pop(amb, None)
        index.pop(f"{amb}:count", None)
        index.pop(f"{amb}:percent", None)
    if ambiguous_aliases or ambiguous_refs:
        add("references", "Ambiguous evidence reference in the current attempt.")
    case_index = {ref.casefold(): ref for ref in index}
    hist_keys, hist_refs = _historical_ref_sets(historical_evidence, index)

    # Resolve eligibility of each valid current ref once so we never fabricate claims.
    claim_cache: dict[str, AggregateClaim | ScalarClaim | None] = {}
    claim_error: dict[str, str] = {}

    def resolve_claim(ref: str) -> AggregateClaim | ScalarClaim | None:
        if ref in claim_cache:
            return claim_cache[ref]
        key = index.get(ref)
        if key is None:
            claim_cache[ref] = None
            return None
        try:
            cl = _claim(ref, key, ledger)
        except CompilationError as exc:
            claim_cache[ref] = None
            claim_error[ref] = str(exc)
            return None
        claim_cache[ref] = cl
        return cl

    def ref_error(ref: str, field: str, *, in_selection: bool) -> str | None:
        if ref in ambiguous_refs or ref in ambiguous_aliases:
            return "Ambiguous evidence reference in the current attempt."
        if ref in index:
            if resolve_claim(ref) is None:
                return claim_error.get(ref) or "Selection lacks matching current aggregate evidence."
            if not in_selection and ref not in valid_selected:
                return f"A current report_ref cited in {field} is missing from selected_evidence; add it to selected_evidence."
            return None
        if ref in hist_refs or ref in hist_keys:
            return (
                f"A historical evidence reference from a prior attempt is cited in {field}; "
                "replace it with the current attempt report_ref."
            )
        return _diagnose_missing_ref(
            ref, field, index=index, aliases=aliases,
            case_index=case_index, ledger=ledger, in_selection=in_selection,
        )

    # 1. Selection defects (distinctness, validity, eligibility).
    seen_sel: set[str] = set()
    valid_selected: set[str] = set()
    dup_count = 0
    sel_error_counts: dict[str, int] = {}
    for ref in draft.selected_evidence:
        if ref in seen_sel:
            dup_count += 1
            continue
        seen_sel.add(ref)
        err = ref_error(ref, "selected_evidence", in_selection=True)
        if err is not None:
            sel_error_counts[err] = sel_error_counts.get(err, 0) + 1
        else:
            valid_selected.add(ref)
    if dup_count:
        add("selection", "Selected evidence references must be distinct.")
    for err, count in sel_error_counts.items():
        suffix = f" ({count} entries)" if count > 1 else ""
        add("selection", err + suffix)

    # 2. Text marker & reference defects across narrative, hypothesis, limitations, obligations, charts.
    expected_obligations = {ob.obligation_id: ob for ob in obligations}
    has_unresolved_citations = bool(sel_error_counts)
    missing_from_sel_fields: list[str] = []
    text_checks: list[tuple[str, str]] = [
        ("final_report_markdown", draft.final_report_markdown),
        ("hypothesis_validation", draft.hypothesis_validation),
        *[("material_limitations", text) for text in draft.material_limitations],
    ]

    def scan_text(text: str, field: str, *, mandatory_obligation: bool = False) -> list[str]:
        nonlocal has_unresolved_citations
        remainder = DRAFT_MARKER.sub("", text)
        if "[[" in remainder or "]]" in remainder:
            add(
                "references",
                f"Malformed evidence marker in {field}; use balanced [[...]] without nested or adjacent outer square brackets.",
            )
        if RAW_EVIDENCE_TOKEN.search(remainder):
            add(
                "references",
                f"Unbracketed evidence reference token in {field}; enclose exact current report_refs in double brackets [[...]].",
            )
        refs = DRAFT_MARKER.findall(text)
        for ref in refs:
            err = ref_error(ref, field, in_selection=False)
            if err is not None:
                if ref in index and ref not in valid_selected:
                    rec = ledger.records[index[ref]]
                    if mandatory_obligation and rec.source == "measurement" and not rec.required:
                        add(
                            "obligations",
                            f"Optional measurement evidence cannot back mandatory {field}; use required measurements.",
                        )
                        add(
                            "references",
                            f"An evidence reference in {field} is absent from selected_evidence "
                            "(optional measurements also cannot back mandatory obligations; replace with a required measurement "
                            "and include it in selected_evidence).",
                        )
                    elif field not in missing_from_sel_fields:
                        missing_from_sel_fields.append(field)
                else:
                    has_unresolved_citations = True
                    add("references", err)
        return refs

    for fname, txt in text_checks:
        scan_text(txt, fname)

    # 3. Obligation accounting & obligation-reference consistency.
    seen_ob_ids: set[str] = set()
    unknown_ob_count = 0
    unresolved_ob_ids: list[str] = []
    for item in draft.obligations:
        ob = expected_obligations.get(item.obligation_id)
        if ob is None:
            unknown_ob_count += 1
            safe_refs_field = "an unknown obligation evidence_refs"
            safe_summary_field = "an unknown obligation summary"
        else:
            if ob.obligation_id in seen_ob_ids:
                add("obligations", f"Duplicate obligation accounting for {ob.obligation_id}.")
            seen_ob_ids.add(ob.obligation_id)
            if item.status != "answered":
                unresolved_ob_ids.append(ob.obligation_id)
            safe_refs_field = f"obligation {ob.obligation_id} evidence_refs"
            safe_summary_field = f"obligation {ob.obligation_id} summary"
            text_checks.append((safe_summary_field, item.summary))

        if len(set(item.evidence_refs)) != len(item.evidence_refs):
            add("obligations", f"Evidence references for {safe_refs_field} must be distinct.")
        declared_refs = set(item.evidence_refs)
        for ref in item.evidence_refs:
            rec = ledger.records[index[ref]] if ref in index else None
            is_optional_meas = rec is not None and rec.source == "measurement" and not rec.required
            if is_optional_meas:
                add(
                    "obligations",
                    f"Optional measurement evidence cannot back mandatory {safe_refs_field}; use required measurements.",
                )
            err = ref_error(ref, safe_refs_field, in_selection=False)
            if err is not None:
                if ref in index and ref not in valid_selected:
                    if is_optional_meas:
                        add(
                            "references",
                            f"An evidence reference in {safe_refs_field} is absent from selected_evidence "
                            "(optional measurements also cannot back mandatory obligations; replace with a required measurement "
                            "and include it in selected_evidence).",
                        )
                    elif safe_refs_field not in missing_from_sel_fields:
                        missing_from_sel_fields.append(safe_refs_field)
                else:
                    has_unresolved_citations = True
                    add("references", err)
        summary_refs = scan_text(item.summary, safe_summary_field, mandatory_obligation=True)
        if any(cited not in declared_refs for cited in summary_refs):
            add("obligations", f"Summary for {safe_summary_field.removesuffix(' summary')} cites evidence absent from its evidence_refs.")

    if unknown_ob_count:
        add("obligations", "An obligation response uses an unknown obligation_id.")
    missing_obs = [ob.obligation_id for ob in obligations if ob.obligation_id not in seen_ob_ids]
    if missing_obs:
        add("obligations", f"Missing analytical obligation accounting for: {', '.join(missing_obs)}.")
    if unresolved_ob_ids:
        add("obligations", f"Analytical obligation(s) marked unresolved or infeasible: {', '.join(unresolved_ob_ids)}.")

    # 4. Independently verifiable chart defects (reusing publication_chart; respecting group_series="measure" default).
    for ci, ch in enumerate(draft.charts):
        chart_label = f"Chart {ci + 1} ({ch.chart_type})"
        has_dups = len(set(ch.evidence_refs)) != len(ch.evidence_refs)
        if has_dups:
            add("charts", f"{chart_label} is invalid: Chart references must be distinct valid claims without proposed data points.")
        resolved_claims: list[AggregateClaim | ScalarClaim] = []
        all_resolved = True
        for ref in ch.evidence_refs:
            err = ref_error(ref, "chart evidence_refs", in_selection=False)
            if err is not None:
                if ref in index and ref not in valid_selected:
                    if "chart evidence_refs" not in missing_from_sel_fields:
                        missing_from_sel_fields.append("chart evidence_refs")
                else:
                    has_unresolved_citations = True
                    add("references", err)
            cl = resolve_claim(ref)
            if cl is None:
                all_resolved = False
            else:
                resolved_claims.append(cl)
        if all_resolved and not has_dups and resolved_claims:
            temp_spec = ChartSpec(
                chart_type=ch.chart_type,
                title="",
                group_series=ch.group_series,
                claim_refs=list(range(1, len(resolved_claims) + 1)),
            )
            try:
                publication_chart(temp_spec, resolved_claims)
            except ValueError as exc:
                add("charts", f"{chart_label} is invalid: {exc}")
        elif resolved_claims:
            # Partial resolution: only report defects verifiable independently of unresolved refs.
            if len(ch.evidence_refs) > 1 and any(
                isinstance(cl, ScalarClaim) and isinstance(cl.result, GroupedResult) for cl in resolved_claims
            ):
                add("charts", f"{chart_label} is invalid: A grouped series must come from one common measurement.")
            if ch.chart_type == "pie" and any(
                isinstance(cl, ScalarClaim) and cl.spec.method == "ratio_of_sums" for cl in resolved_claims
            ):
                add("charts", f"{chart_label} is invalid: Ratios are not additive parts of a whole.")

    if draft.presentation_plan is not None:
        plan = draft.presentation_plan
        valid_ids = set(seen_ob_ids) & set(expected_obligations)
        if plan.lead_obligation_id is not None and plan.lead_obligation_id not in valid_ids:
            add("obligations", f"presentation_plan.lead_obligation_id {plan.lead_obligation_id!r} is not a compiled obligation.")
        for ob_id in plan.supporting_obligation_ids:
            if ob_id not in valid_ids or ob_id == plan.lead_obligation_id:
                add("obligations", f"presentation_plan.supporting_obligation_ids entry {ob_id!r} is invalid.")
        if plan.lead_chart_index is not None and not (1 <= plan.lead_chart_index <= len(draft.charts)):
            add("charts", "presentation_plan.lead_chart_index is out of range for charts.")
        for ob_id, c_idx in plan.obligation_chart_indices.items():
            if ob_id not in valid_ids or not (1 <= c_idx <= len(draft.charts)):
                add("charts", f"presentation_plan.obligation_chart_indices[{ob_id!r}] is invalid.")
        for ref in plan.lead_table_refs:
            err = ref_error(ref, "presentation_plan.lead_table_refs", in_selection=False)
            if err:
                add("references", err)
        for ob_id, refs in plan.obligation_table_refs.items():
            if ob_id not in valid_ids:
                add("obligations", f"presentation_plan.obligation_table_refs[{ob_id!r}] references an unknown obligation.")
            for ref in refs:
                err = ref_error(ref, f"presentation_plan.obligation_table_refs[{ob_id}]", in_selection=False)
                if err:
                    add("references", err)
        if plan.next_step_line_index is not None:
            lines = draft.final_report_markdown.splitlines()
            if not (1 <= plan.next_step_line_index <= len(lines)) or not lines[plan.next_step_line_index - 1].strip() or lines[plan.next_step_line_index - 1].strip().startswith("#"):
                add("text", "presentation_plan.next_step_line_index must point to a non-empty, non-heading line in final_report_markdown.")
        for idx in plan.lead_limitation_indices:
            if not (1 <= idx <= len(draft.material_limitations)):
                add("text", "presentation_plan.lead_limitation_indices contains an out-of-range index.")
        for ob_id, indices in plan.obligation_limitation_indices.items():
            if ob_id not in valid_ids or any(not (1 <= idx <= len(draft.material_limitations)) for idx in indices):
                add("text", f"presentation_plan.obligation_limitation_indices[{ob_id!r}] is invalid.")

    if missing_from_sel_fields:
        for field in missing_from_sel_fields:
            add("references", f"A current report_ref cited in {field} is missing from selected_evidence; add it to selected_evidence.")

    # 5. Literal-digit check (only when frames context is available; respects grounded digit identifiers).
    if frames is not None:
        grounded = _diagnose_grounded_identifiers(ledger, frames, obligations)
        literal_fields: list[str] = []
        for fname, txt in text_checks:
            bad_lines = disallowed_literal_digit_lines(txt, DRAFT_MARKER, grounded)
            if has_unresolved_citations:
                # Defer lines with role-bound category backticks when unresolved citations could supply categories.
                bad_lines = [(i, line) for i, line in bad_lines if not _ROLE_CATEGORY_TOKEN.search(line)]
            if bad_lines and fname not in literal_fields:
                literal_fields.append(fname)
        if literal_fields:
            add(
                "text",
                f"Unreferenced literal digits detected in {', '.join(literal_fields)}; "
                "use valid [[report_ref]] citations or grounded role-bound identifiers.",
            )

    # Category-fair round-robin assembly with explicit truncation notice.
    result: list[str] = []
    emitted: set[str] = set()
    total_chars = 0
    if primary_error:
        result.append(primary_error)
        emitted.add(primary_error)
        total_chars += len(primary_error)

    # Filter out duplicates of primary_error across all categories.
    queues: list[tuple[str, list[str]]] = [
        (cat, [m for m in msgs if m not in emitted])
        for cat, msgs in categories.items()
    ]
    queues = [(cat, q) for cat, q in queues if q]

    truncation_reserve_chars = 120
    omitted_count = 0
    omitted_cats: set[str] = set()

    # Reserve 1 slot if total remaining exceeds max_issues.
    total_remaining = sum(len(q) for _, q in queues)
    limit = max(1, max_issues)
    hard_item_cap = limit - 1 if (len(result) + total_remaining > limit) else limit

    while queues:
        next_queues: list[tuple[str, list[str]]] = []
        for idx, (cat, q) in enumerate(queues):
            msg = q.pop(0)
            if msg in emitted:
                if q:
                    next_queues.append((cat, q))
                continue
            remaining_in_pass = sum(len(oq) for _, oq in queues[idx + 1:])
            remaining_after = len(q) + sum(len(oq) for _, oq in next_queues) + remaining_in_pass
            char_budget = max_total_chars - (truncation_reserve_chars if remaining_after else 0)
            if len(result) < hard_item_cap and (total_chars + len(msg) <= char_budget or not result):
                result.append(msg)
                emitted.add(msg)
                total_chars += len(msg)
                if q:
                    next_queues.append((cat, q))
            else:
                omitted_count += 1 + len(q)
                omitted_cats.add(cat)
        queues = next_queues

    if omitted_count:
        cat_word = "category" if len(omitted_cats) == 1 else "categories"
        result.append(
            f"Additional compilation diagnostics omitted ({omitted_count} more across {len(omitted_cats)} {cat_word}); "
            "resolve reported defects first."
        )
    return result


def unpublished_draft(draft: AnalystDraft, ledger: EvidenceLedger) -> AnalystOutput:
    """Preserve failure diagnostics without any publishable claims or chart bindings."""
    return AnalystOutput(
        final_report_markdown=draft.final_report_markdown, hypothesis_validation=draft.hypothesis_validation,
        material_limitations=draft.material_limitations, unsupported_claims=draft.unsupported_claims,
        validation_notes=draft.validation_notes, join_limitations=ledger.join_limitations(),
        population_limitations=ledger.population_limitations(),
        numeric_limitations=ledger.mandatory_numeric_limitations(),
    )
