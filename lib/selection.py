"""Deterministic, fail-closed reconciliation of an Analyst draft's evidence selection.

The Analyst owns every analytical choice. This module only repairs bookkeeping between two lists
the draft already contains: the references it cites and the references it selected. It never
invents, rewrites, repairs or authorizes a reference, never edits narrative text or obligation
accounting, and abstains entirely (returning the draft unchanged) whenever any reference in the
draft is malformed, ambiguous, historical, ineligible or otherwise not exactly resolvable.
Compilation and independent verification still run, unchanged, on whatever this returns.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json

import pandas as pd

from lib.report_compiler import CompilationError, DRAFT_MARKER, _claim, evidence_ref, report_refs
from lib.validation import RAW_EVIDENCE_TOKEN, EvidenceLedger, verified_against_source
from schema import AnalystDraft

STAGE = "selection_reconciliation"


def draft_digest(draft: AnalystDraft) -> str:
    """Same binding as the targeted-correction stage, so audit records and corrections agree."""
    return hashlib.sha256(draft.model_dump_json().encode()).hexdigest()


def _citations(draft: AnalystDraft) -> dict[str, list[str]] | None:
    """Exact references cited by the draft, each with the fields citing it. None if any is malformed."""
    cited: dict[str, list[str]] = {}

    def note(ref: str, field: str) -> None:
        fields = cited.setdefault(ref, [])
        if field not in fields:
            fields.append(field)

    def scan(text: str, field: str) -> bool:
        remainder = DRAFT_MARKER.sub("", text)
        if "[[" in remainder or "]]" in remainder or RAW_EVIDENCE_TOKEN.search(remainder):
            return False
        for ref in DRAFT_MARKER.findall(text):
            note(ref, field)
        return True

    if not scan(draft.final_report_markdown, "final_report_markdown"):
        return None
    if not scan(draft.hypothesis_validation, "hypothesis_validation"):
        return None
    for line in draft.material_limitations:
        if not scan(line, "material_limitations"):
            return None
    seen_obligations: set[str] = set()
    for item in draft.obligations:
        if item.obligation_id in seen_obligations or len(set(item.evidence_refs)) != len(item.evidence_refs):
            return None
        seen_obligations.add(item.obligation_id)
        declared = set(item.evidence_refs)
        for ref in item.evidence_refs:
            note(ref, f"obligation {item.obligation_id} evidence_refs")
        if not scan(item.summary, f"obligation {item.obligation_id} summary"):
            return None
        if any(ref not in declared for ref in DRAFT_MARKER.findall(item.summary)):
            return None
    for chart in draft.charts:
        if len(set(chart.evidence_refs)) != len(chart.evidence_refs):
            return None
        for ref in chart.evidence_refs:
            note(ref, "chart evidence_refs")
    if draft.presentation_plan is not None:
        plan = draft.presentation_plan
        if len(set(plan.lead_table_refs)) != len(plan.lead_table_refs):
            return None
        for ref in plan.lead_table_refs:
            note(ref, "presentation_plan.lead_table_refs")
        for ob_id, refs in plan.obligation_table_refs.items():
            if len(set(refs)) != len(refs):
                return None
            for ref in refs:
                note(ref, f"presentation_plan.obligation_table_refs[{ob_id}]")
    return cited


def _index(ledger: EvidenceLedger) -> dict[str, str] | None:
    """Exact report_ref to issued key, or None when any alias or reference is ambiguous."""
    index: dict[str, str] = {}
    aliases: set[str] = set()
    for key, record in ledger.records.items():
        alias = evidence_ref(key)
        if alias in aliases:
            return None
        aliases.add(alias)
        for ref in report_refs(key, record):
            if ref in index:
                return None
            index[ref] = key
    return index


def reconcile_selection(
    draft: AnalystDraft,
    ledger: EvidenceLedger,
    frames: Mapping[str, pd.DataFrame],
) -> tuple[AnalystDraft, dict | None]:
    """Return the draft with a reconciled `selected_evidence` and an audit record, or (draft, None).

    Adds only exact, current, eligible references that the draft already cites but did not select.
    Removes only profiler selections that the draft never mentions anywhere and whose evidence an
    independent recomputation from the trusted frames reproduces. Measurement evidence (required or
    optional) is never removed, and profiler records never discharge a required measurement.
    """
    index = _index(ledger)
    selection = list(draft.selected_evidence)
    cited = _citations(draft)
    if index is None or cited is None or len(set(selection)) != len(selection):
        return draft, None

    def eligible(ref: str) -> bool:
        key = index.get(ref)
        if key is None:
            return False
        try:
            _claim(ref, key, ledger)
        except CompilationError:
            return False
        return True

    if not all(eligible(ref) for ref in (*selection, *cited)):
        return draft, None
    for item in draft.obligations:
        for ref in item.evidence_refs:
            record = ledger.records[index[ref]]
            if record.source == "measurement" and not record.required:
                return draft, None

    chosen = set(selection)
    missing = [ref for ref in cited if ref not in chosen]

    text_cf = json.dumps(draft.model_dump(exclude={"selected_evidence"}), ensure_ascii=False).casefold()
    candidates = []
    for ref in selection:
        key = index[ref]
        record = ledger.records[key]
        alias_cf = evidence_ref(key).casefold()
        if (record.source == "profiler" and record.origin == "profiler" and record.spec is not None
                and ref not in cited and ref.casefold() not in text_cf and alias_cf not in text_cf):
            candidates.append(ref)
    verified = verified_against_source([ledger.records[index[ref]] for ref in candidates], ledger, frames)
    pruned = [ref for ref, ok in zip(candidates, verified, strict=True) if ok]

    reconciled = [ref for ref in selection if ref not in pruned] + missing
    if (not missing and not pruned) or not reconciled:
        return draft, None
    result = draft.model_copy(update={"selected_evidence": reconciled})
    audit = {
        "stage": STAGE,
        "before": draft_digest(draft),
        "after": draft_digest(result),
        "original_selected_evidence": selection,
        "added": [{"ref": ref, "cited_in": cited[ref]} for ref in missing],
        "pruned": [{"ref": ref, "reason": "unreferenced profiler selection; source recomputation verified"}
                   for ref in pruned],
        "status": "applied",
    }
    return result, audit
