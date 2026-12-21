"""Compile each candidate's model citations into the publication contract."""

from base64 import b32encode
from hashlib import sha256
import re

from lib.measurements import ScalarClaim, count_and_population
from lib.validation import Evidence, EvidenceLedger
from schema import (
    AggregateClaim, AnalyticalObligation, AnalystDraft, AnalystOutput, ChartSpec, ObligationResponse,
)


class CompilationError(ValueError):
    """An evidence selection or citation cannot be resolved unambiguously."""


def evidence_ref(key: str) -> str:
    """Hash the complete issued key, including its attempt and issuance identity."""
    return "ev:" + b32encode(sha256(key.encode()).digest()[:10]).decode("ascii")


def report_refs(key: str, record: Evidence) -> list[str]:
    """Expose only the permitted presentations of this exact record."""
    if (record.source not in {"measurement", "profiler"} or record.status != "computed"
            or record.spec is None or record.result is None or not record.result.defined):
        return []
    ref = evidence_ref(key)
    if record.source == "measurement" and record.numerator is None and record.denominator is None:
        return [ref]
    counts = count_and_population(record.result)
    if counts is None or counts != (record.numerator, record.denominator):
        return []
    return [ref + ":count", ref + ":percent"] if counts[1] else [ref + ":count"]


def draft_catalog(ledger: EvidenceLedger) -> dict:
    catalog = ledger.catalog()
    for key, record in ledger.records.items():
        catalog[key]["report_refs"] = report_refs(key, record)
    return catalog


def _claim(ref: str, key: str, ledger: EvidenceLedger) -> AggregateClaim | ScalarClaim:
    record = ledger.records[key]
    spec, result = record.spec, record.result
    if (record.attempt_id != ledger.attempt_id or not key.startswith(record.key_prefix())
            or spec is None or result is None or record.table != spec.table
            or record.fingerprint is None or record.fingerprint != ledger.source_fingerprints.get(spec.table)
            or ref not in report_refs(key, record)):
        raise CompilationError("Selection lacks matching current aggregate evidence or an allowed display unit.")
    if record.numerator is None:
        return ScalarClaim(spec=spec, result=result, evidence_id=key)

    count, rows = record.numerator, record.denominator
    if (rows is None or spec.grouping is not None or spec.filters or spec.column != record.missing_column
            or spec.method != ("missing_count" if record.missing_column is not None else "row_count")):
        raise CompilationError("Invalid whole-frame count evidence.")
    percent = ref.endswith(":percent")
    if percent and rows == 0:
        raise CompilationError("An empty population has no defined percentage.")
    return AggregateClaim(table=spec.table, population=spec.population, missing_column=record.missing_column,
                          unit="percent" if percent else "count", numerator=count, denominator=rows,
                          value=round(100 * count / rows, 2) if percent else count, evidence_id=key)


DRAFT_MARKER = re.compile(r"(?<!\[)\[\[([^\[\]]+)\]\](?!\])")


def compile_report(
    draft: AnalystDraft,
    ledger: EvidenceLedger,
    obligations: tuple[AnalyticalObligation, ...] = (),
) -> AnalystOutput:
    """Resolve only selected current references. Independent source verification follows."""
    index: dict[str, str] = {}
    aliases: set[str] = set()
    for key, record in ledger.records.items():
        alias = evidence_ref(key)
        if alias in aliases:
            raise CompilationError("Ambiguous evidence reference in the current attempt.")
        aliases.add(alias)
        for ref in report_refs(key, record):
            index[ref] = key

    positions: dict[str, int] = {}
    claims: list[AggregateClaim | ScalarClaim] = []
    for ref in draft.selected_evidence:
        if ref in positions:
            raise CompilationError("Selected evidence references must be distinct.")
        key = index.get(ref)
        if key is None:
            raise CompilationError("Selection lacks matching current aggregate evidence.")
        claims.append(_claim(ref, key, ledger))
        positions[ref] = len(claims)

    def position(ref: str, field: str) -> int:
        if ref not in positions:
            raise CompilationError(f"A reference in {field} does not identify selected current evidence.")
        return positions[ref]

    def resolve(text: str, field: str) -> str:
        remainder = DRAFT_MARKER.sub("", text)
        if "[[" in remainder or "]]" in remainder:
            raise CompilationError(f"Malformed evidence marker in {field}.")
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
