"""Narrow, tool-free text corrections and evidence-aware changes between drafts."""

from collections import Counter
from collections.abc import Mapping
from hashlib import sha256
import json

import pandas as pd

from lib.report_compiler import DRAFT_MARKER, report_ref_entries
from lib.validation import (
    EvidenceLedger, RAW_EVIDENCE_TOKEN, REFERENCE, describe_claim,
    disallowed_literal_digit_lines, grounded_digit_identifiers,
)
from schema import AnalyticalObligation, AnalystDraft, AnalystOutput, DraftCorrection


def _digest(draft: AnalystDraft) -> str:
    return sha256(draft.model_dump_json().encode()).hexdigest()


def _blocks(draft: AnalystDraft) -> dict[str, str]:
    return {
        "report": draft.final_report_markdown,
        "hypothesis": draft.hypothesis_validation,
        **{f"limit-{i}": line for i, line in enumerate(draft.material_limitations)},
        **{f"obligation-{i}": item.summary for i, item in enumerate(draft.obligations)},
    }


def supplement_coverage(report: AnalystOutput) -> tuple[AnalystOutput, list[int]] | None:
    """Propose a text-only revision of an independently checked, compiled report."""
    cited = {int(marker) for marker in REFERENCE.findall(report.final_report_markdown)}
    missing = [i for i in range(1, len(report.claims) + 1) if i not in cited]
    bound = {i for response in report.obligations if response.status == "answered"
             for i in response.claim_refs}
    if not missing or not bound.issuperset(missing):
        return None
    # Positional markers resolve through the same verified claim renderer as the narrative.
    lines = ["Supplementary evidence", *(f"- [[{i}]]" for i in missing)]
    narrative = report.final_report_markdown + "\n\n" + "\n".join(lines)
    return report.model_copy(update={"final_report_markdown": narrative}), missing


def correction_request(
    draft: AnalystDraft,
    report: AnalystOutput,
    *,
    frames: Mapping[str, pd.DataFrame] | None = None,
    obligations: tuple[AnalyticalObligation, ...] = (),
) -> dict:
    """Only send defective lines and the measures needed to interpret those lines."""
    allowed = grounded_digit_identifiers(report, frames, obligations)
    targets: dict[str, dict] = {}
    for name, text in _blocks(draft).items():
        for i, line in disallowed_literal_digit_lines(text, DRAFT_MARKER, allowed):
            targets[f"{name}/{i}"] = {"issue": "literal_digits", "line": line,
                                     "refs": DRAFT_MARKER.findall(line)}
    cited = set(DRAFT_MARKER.findall(draft.final_report_markdown))
    for ref in draft.selected_evidence:
        if ref not in cited:
            targets[f"add/{ref}"] = {"issue": "missing_citation", "refs": [ref]}
    needed = {ref for target in targets.values() for ref in target["refs"]}
    evidence = {ref: describe_claim(claim)
                for ref, claim in zip(draft.selected_evidence, report.claims, strict=True) if ref in needed}
    payload: dict = {"base_digest": _digest(draft), "targets": targets, "evidence": evidence}
    allowed_by_role = allowed.as_dict()
    if allowed_by_role and any(t["issue"] == "literal_digits" for t in targets.values()):
        payload["allowed_identifiers"] = allowed_by_role
    return payload


def apply_correction(draft: AnalystDraft, request: dict, correction: DraftCorrection) -> AnalystDraft:
    """Apply all authorized lines atomically, retaining every existing citation and selection."""
    if correction.base_digest != request["base_digest"] or correction.base_digest != _digest(draft):
        raise ValueError("The correction belongs to a different draft.")
    targets = request["targets"]
    edits = {edit.target: edit.text for edit in correction.edits}
    if (not correction.reason.strip() or edits.keys() != targets.keys()
            or len(edits) != len(correction.edits)):
        raise ValueError("A correction must explain and address exactly the requested targets.")
    blocks = {name: text.splitlines(keepends=True) for name, text in _blocks(draft).items()}
    for target, task in targets.items():
        text = edits[target]
        remainder = DRAFT_MARKER.sub("", text)
        if (not remainder.strip() or text.splitlines() != [text]
                or "[[" in remainder or "]]" in remainder
                or RAW_EVIDENCE_TOKEN.search(remainder)
                or DRAFT_MARKER.findall(text) != task["refs"]):
            raise ValueError("A correction must preserve the requested line and its citations.")
        name, index = target.split("/", 1)
        if name == "add":
            blocks["report"].append("\n" + text)
        else:
            ending = blocks[name][int(index)][len(task["line"]):]
            blocks[name][int(index)] = text + ending
    return draft.model_copy(update={
        "final_report_markdown": "".join(blocks["report"]),
        "hypothesis_validation": "".join(blocks["hypothesis"]),
        "material_limitations": ["".join(blocks[f"limit-{i}"]) for i in range(len(draft.material_limitations))],
        "obligations": [
            item.model_copy(update={"summary": "".join(blocks[f"obligation-{i}"])})
            for i, item in enumerate(draft.obligations)
        ],
    })


def _identities(ledger: EvidenceLedger) -> dict[str, str]:
    # Equivalent fresh measurements compare equal across attempts, but cannot authorize citations.
    return {
        ref: json.dumps([record.fingerprint, record.metric(), presentation])
        for key, record in ledger.records.items()
        for ref, presentation in report_ref_entries(key, record)
    }


def revision_diff(before: AnalystDraft, after: AnalystDraft,
                  old: EvidenceLedger, new: EvidenceLedger) -> dict:
    """Count exact findings as nonempty narrative lines, preserving duplicates and ignoring moves."""
    def items(draft: AnalystDraft, ids: dict[str, str]) -> dict[str, list[str]]:
        def normalize(text: str) -> str:
            return DRAFT_MARKER.sub(lambda m: "[[" + ids.get(m[1], m[1]) + "]]", text)

        return {
            "evidence": [ids.get(ref, ref) for ref in draft.selected_evidence],
            "findings": [normalize(s) for s in draft.final_report_markdown.splitlines() if s.strip()],
            "citations": [ids.get(r, r) for r in DRAFT_MARKER.findall(draft.final_report_markdown)],
            "hypothesis": [normalize(draft.hypothesis_validation)],
            "limitations": [normalize(s) for s in draft.material_limitations],
            "obligations": [
                json.dumps([
                    o.obligation_id,
                    o.status,
                    [ids.get(r, r) for r in o.evidence_refs],
                    normalize(o.summary),
                ])
                for o in draft.obligations
            ],
            "charts": [json.dumps([c.chart_type, c.group_series, [ids.get(r, r) for r in c.evidence_refs]])
                       for c in draft.charts],
            "unsupported_claims": draft.unsupported_claims,
        }

    original, revised = items(before, {}), items(after, {})
    source, target = original, revised
    if old is not new:
        source, target = items(before, _identities(old)), items(after, _identities(new))
    changes: dict[str, str | list[str]] = {"before": _digest(before), "after": _digest(after)}
    for field, values in source.items():
        for prefix, raw, keys, other in (
            ("removed", original[field], values, target[field]),
            ("added", revised[field], target[field], values),
        ):
            remaining = Counter(other)
            delta = []
            for key, text in zip(keys, raw, strict=True):
                if remaining[key]:
                    remaining[key] -= 1
                else:
                    delta.append(text)
            if delta:
                changes[f"{prefix}_{field}"] = delta
    return changes
