"""Narrow, tool-free text corrections and evidence-aware changes between drafts."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
import json
import re
from typing import Any

import pandas as pd

from lib.evidence_checks import evidence_check_requires_analytical_recovery
from lib.report_compiler import DRAFT_MARKER, report_ref_entries
from lib.validation import (
    EvidenceLedger, RAW_EVIDENCE_TOKEN, REFERENCE, describe_claim,
    disallowed_literal_digit_lines, grounded_digit_identifiers,
)
from schema import (
    AnalyticalObligation, AnalystDraft, AnalystOutput, AssociationCheckResponse, CriticalFinding,
    CriticReport, DraftCorrection, InsightScore, RevisionRewrite,
)

_LOCALIZED_TEXT_FINDING_TYPES = frozenset({
    "correlation_causation_error",
    "weak_signal_overstatement",
    "redundancy",
    "missing_limitations",
    "unsupported_claim",
})
_DISQUALIFYING_FINDING_TYPES = frozenset({
    "id_column_misuse",
    "missing_data_inflation",
    "outlier_misinterpretation",
    "omitted_obligation",
    "inadequate_obligation_evidence",
})
_ALLOWED_REWRITE_ISSUE_TYPES = frozenset({
    "hallucination",
    "unsupported_claim",
    "correlation_causation_error",
    "weak_signal_overstatement",
    "missing_limitations",
    "redundancy",
    "wording",
    "overstatement",
    "phrasing",
    "scope",
})
_ANALYTICAL_OR_STRUCTURAL_CONCEPTS = re.compile(
    r"\b("
    r"measure_table|"
    r"calculate|compute|recalculate|recompute|remeasure|re-calculate|re-compute|re-measure|"
    r"derive|quantify|estimate|stratify|disaggregate|crosstab|cross-tabulate|aggregate|"
    r"segment\s+by|group\s+by|filter\s+by|split\s+by|break\s+down|breakdown|subset\s+to|rerun|re-run|"
    r"using\s+only\s+[a-z0-9_-]+(?:\s+[a-z0-9_-]+){0,2}\s+(?:orders?|rows?|records?|customers?|transactions?|items?|entries)|"
    r"on\s+[a-z0-9_-]+\s+(?:orders?|rows?|records?)\s+only|"
    r"for\s+each\s+[a-z0-9_-]+|"
    r"(?:by|per)\s+(?:region|segment|channel|category|product|product_family|group|customer|status|cohort|market|store|territory|month|quarter|year)|"
    r"filter(?:ed|ing)?\s+(?:to|for|on|out|by)|"
    r"(?:different|switch|change)\s+(?:the\s+)?(?:population|denominator|cohort|grain)|"
    r"join\s+(?:duplicat\w*|causes?|creates?|produces?|introduces?|inflat\w*|mismatch\w*|error|fan-?out)|"
    r"duplicat\w+\s+(?:rows?|customers?|orders?|records?|entities)|"
    r"double[- ]count\w*|over-?count\w*|under-?count\w*|"
    r"inflat\w+\s+(?:totals?|sums?|counts?|revenue|sales|profit|metrics?)|"
    r"repeated\s+(?:rows?|source)|many-to-many|fan-?out|"
    r"(?:math(?:ematical)?|arithmetic)\s+error|"
    r"(?:wrong|incorrect)\s+(?:grain|population|denominator|cohort|filter|unit|scale|number|value|sum|count|percent|percentage|ratio|margin|sign|direction|calculation|arithmetic)|"
    r"contradicts?\s+(?:the\s+)?(?:data|evidence|measured|table|figure|numbers?)|"
    r"opposite\s+direction|sign\s+error|id\s+column|identifier\s+misuse|"
    r"(?:add|fix|remove|replace|create|new|missing)\s+(?:a\s+|an\s+|the\s+)?charts?|"
    r"(?:omitted|missing|unanswered)\s+(?:obligation|question)|"
    r"(?:new|additional|separate|further)\s+(?:measurements?|analysis|analyses|metrics?|breakdowns?)|"
    r"no\s+supporting\s+evidence|lacks?\s+(?:any\s+)?(?:supporting\s+)?evidence|"
    r"unsupported\s+conclusion|cannot\s+be\s+supported\s+by\s+existing|"
    r"(?:delete|drop|omit)\s+(?:the\s+|this\s+)?(?:entire\s+)?(?:finding|sentence|line|paragraph|section|claim)"
    r")\b",
    re.IGNORECASE,
)
_STATISTICAL_METRIC_TERMS = frozenset({
    "median", "mean", "average", "percentile", "quartile", "iqr", "variance", "stddev",
    "correlation", "pearson", "regression", "ratio", "margin", "rate", "outlier", "outliers",
    "distribution", "trend", "growth",
})
_CLAUSE_SPLIT = re.compile(r"[.;]\s+|\s+\band\b\s+|\s+\balso\b\s+", re.IGNORECASE)
_POSITIVE_TEXTUAL_REPAIR_SIGNAL = re.compile(
    r"\b("
    r"rephrase|reword|wording|phrasing|tone|narrow|qualify|qualification|caveat|limitation|scope|"
    r"overstat\w*|overreach\w*|imply\w*|implication|associative|non-causal|descriptive|not\s+causal|"
    r"redundant|redundancy|concise|only\s+say|only\s+states?|state\s+only|say\s+only|"
    r"restrict|limit\w*\s+(?:the\s+|this\s+)?(?:statement|claim|wording|scope|finding)?\s*to|"
    r"beyond\s+the\s+recorded|in\s+this\s+table|complete\s+pairs|"
    r"remove\s+the\s+(?:broader|unsupported\s+broader|causal|overstated|extra)\s+(?:claim|implication|language|wording)|"
    r"remove\s+the\s+implication"
    r")\b",
    re.IGNORECASE,
)
_WORD_TOKEN = re.compile(r"[a-z0-9]+")
_EMPTY_PARENS = re.compile(r"\(\s*[,;:\s]*\)")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:])")
_CONTENT_WORD = re.compile(r"[a-z]{3,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "had", "not", "but", "only", "more", "than", "into", "over", "about", "there", "their",
    "they", "them", "these", "those", "which", "while", "where", "when", "what", "should",
    "could", "would", "must", "does", "did", "can", "may", "also", "other", "such", "some",
    "all", "any", "each", "both", "very", "just", "being", "been", "between", "within",
    "report", "finding", "sentence", "statement", "claim", "claims", "evidence", "revise",
    "revised", "keep", "make", "state", "states", "say", "says", "show", "shows",
})
_MIN_MATCH_CHARS = 20
_MIN_MATCH_WORDS = 4


@dataclass(frozen=True)
class PostCriticRevisionPlan:
    """Deterministic eligibility and targeting result for one bounded post-Critic revision."""
    eligible: bool
    reason: str
    request: dict | None = None
    metadata: dict = field(default_factory=dict)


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
    if allowed_by_role and targets:
        payload["allowed_identifiers"] = allowed_by_role
    return payload


def diagnose_ineffective_correction(
    request: Mapping[str, Any],
    correction: DraftCorrection,
    revised_draft: AnalystDraft,
    revised_report: AnalystOutput | None,
    *,
    frames: Mapping[str, pd.DataFrame] | None = None,
    obligations: tuple[AnalyticalObligation, ...] = (),
) -> dict[str, Any] | None:
    """Inspect a post-revalidation failed correction and return concise, value-free actionable diagnostics."""
    targets = request.get("targets")
    if not isinstance(targets, Mapping) or not targets:
        return None
    edits = {edit.target: edit.text for edit in correction.edits}
    unchanged_targets = sorted(
        target
        for target, task in targets.items()
        if isinstance(task, Mapping)
        and "line" in task
        and edits.get(target) == task["line"]
    )
    remaining_defects: list[dict[str, str]] = []
    if revised_report is not None:
        after_targets = correction_request(
            revised_draft, revised_report, frames=frames, obligations=obligations,
        )["targets"]
        for target, task in sorted(after_targets.items()):
            remaining_defects.append({"target": target, "issue": str(task["issue"])})
    if not unchanged_targets and not remaining_defects:
        return None
    guidance_parts: list[str] = []
    if unchanged_targets:
        guidance_parts.append(
            f"Previous targeted correction left target(s) unchanged ({', '.join(unchanged_targets)}); "
            "revise those lines directly rather than repeating rejected text."
        )
    if any(item["issue"] == "literal_digits" for item in remaining_defects):
        lit_targets = ", ".join(item["target"] for item in remaining_defects if item["issue"] == "literal_digits")
        guidance_parts.append(
            f"Disallowed literal digits remain at ({lit_targets}); remove all numeric literals from prose "
            "(including added findings for missing citations), cite exact [[ev:...]] references instead, "
            "and use exact backticked grounded column names or explicit role `identifier` formatting for "
            "digit-bearing identifiers."
        )
    if any(item["issue"] == "missing_citation" for item in remaining_defects):
        cov_targets = ", ".join(item["target"] for item in remaining_defects if item["issue"] == "missing_citation")
        guidance_parts.append(
            f"Missing narrative citations remain for ({cov_targets}); cite every selected [[ev:...]] reference "
            "in final_report_markdown without literal digits."
        )
    return {
        "ineffective_edits": bool(unchanged_targets),
        "unchanged_targets": unchanged_targets,
        "remaining_defects": remaining_defects,
        "guidance": " ".join(guidance_parts),
    }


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
            try:
                line_idx = int(index)
            except ValueError as exc:
                raise ValueError("The correction target does not exist in this draft.") from exc
            if name not in blocks or line_idx < 0 or line_idx >= len(blocks[name]):
                raise ValueError("The correction target does not exist in this draft.")
            existing = blocks[name][line_idx]
            if existing.rstrip("\r\n") != task["line"]:
                raise ValueError("The correction target line does not match the authorized draft text.")
            ending = existing[len(task["line"]):]
            blocks[name][line_idx] = text + ending
    return draft.model_copy(update={
        "final_report_markdown": "".join(blocks["report"]),
        "hypothesis_validation": "".join(blocks["hypothesis"]),
        "material_limitations": ["".join(blocks[f"limit-{i}"]) for i in range(len(draft.material_limitations))],
        "obligations": [
            item.model_copy(update={"summary": "".join(blocks[f"obligation-{i}"])})
            for i, item in enumerate(draft.obligations)
        ],
    })


def _normalize_for_match(text: str) -> str:
    """Strip draft/compiled citation markers and normalize whitespace/casing for deterministic line matching."""
    plain = DRAFT_MARKER.sub("", REFERENCE.sub("", text))
    plain = _EMPTY_PARENS.sub("", plain)
    plain = " ".join(plain.split())
    plain = _SPACE_BEFORE_PUNCT.sub(r"\1", plain)
    return plain.strip().strip(".,;:").casefold()


def _content_words(text: str) -> set[str]:
    return {w for w in _CONTENT_WORD.findall(_normalize_for_match(text)) if w not in _STOPWORDS}


def blocking_finding_key(finding_type: str, affected_insight: str, reason: str) -> tuple[str, str, str]:
    """Conservative, lossless identity key preserving case, whitespace, Unicode, and business literals."""
    return (finding_type, affected_insight, reason)


def _match_draft_line(draft: AnalystDraft, snippet: str) -> tuple[str | None, str | None, str]:
    """Resolve a Critic affected_insight snippet to a unique non-heading draft line, fail-closed."""
    needle = _normalize_for_match(snippet)
    if len(needle) < _MIN_MATCH_CHARS or len(needle.split()) < _MIN_MATCH_WORDS:
        return None, None, "target_too_short_or_id_only"
    matches: list[tuple[str, str]] = []
    for block_name, text in _blocks(draft).items():
        for idx, line in enumerate(text.splitlines()):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            haystack = _normalize_for_match(line)
            if needle in haystack:
                matches.append((f"{block_name}/{idx}", line))
    if not matches:
        return None, None, "no_draft_line_match"
    if len(matches) > 1:
        return None, None, "ambiguous_multiple_matches"
    target, line = matches[0]
    return target, line, "exact_draft_text"


def _has_analytical_work_request(texts: Sequence[str]) -> bool:
    return any(_ANALYTICAL_OR_STRUCTURAL_CONCEPTS.search(t) is not None for t in texts if t)


def _has_positive_textual_repair_signal(texts: Sequence[str]) -> bool:
    return any(_POSITIVE_TEXTUAL_REPAIR_SIGNAL.search(t) is not None for t in texts if t)


def _has_ungrounded_analytical_clause(texts: Sequence[str], target_vocab: set[str]) -> bool:
    """Detect mixed textual + analytical instructions where a clause introduces statistical metrics absent from the draft."""
    for text in texts:
        if not text:
            continue
        for clause in _CLAUSE_SPLIT.split(text):
            clause = clause.strip()
            if not clause or _has_positive_textual_repair_signal([clause]):
                continue
            words = _content_words(clause)
            if words & _STATISTICAL_METRIC_TERMS and not (words & _STATISTICAL_METRIC_TERMS).issubset(target_vocab):
                return True
    return False


def _substantive_text_signature(text: str) -> str:
    """Canonical lowercase word-token sequence ignoring citation markers, whitespace, punctuation, and styling."""
    without_markers = DRAFT_MARKER.sub(" ", text)
    return " ".join(_WORD_TOKEN.findall(without_markers.casefold()))


def _compiled_blocks(report: AnalystOutput) -> dict[str, list[str]]:
    return {
        "report": report.final_report_markdown.splitlines(),
        "hypothesis": report.hypothesis_validation.splitlines(),
        **{f"limit-{i}": line.splitlines() for i, line in enumerate(report.material_limitations)},
        **{f"obligation-{i}": item.summary.splitlines() for i, item in enumerate(report.obligations)},
    }


def _block_line(blocks: Mapping[str, list[str]], target: str) -> str:
    name, idx_str = target.split("/", 1)
    idx = int(idx_str)
    if name not in blocks or idx < 0 or idx >= len(blocks[name]):
        raise ValueError(f"Target line {target!r} is missing from compiled report.")
    return blocks[name][idx]


def _align_structural_failures(
    failures: Sequence[str],
    block_entries: Sequence[tuple[CriticalFinding, str, str]],
) -> tuple[dict[int, list[str]] | None, str | None]:
    """Every structural_failure must unambiguously map to an eligible resolved blocking finding."""
    by_block: dict[int, list[str]] = {i: [] for i in range(len(block_entries))}
    block_vocab = [
        _content_words(f"{finding.affected_insight} {finding.reason} {line}")
        for finding, _, line in block_entries
    ]
    for failure in failures:
        fail_words = _content_words(failure)
        if not fail_words:
            return None, "empty_structural_failure"
        overlaps = [len(fail_words & vocab) for vocab in block_vocab]
        best = max(overlaps, default=0)
        if best < 2 or best / len(fail_words) < 0.20:
            return None, "unaligned_structural_failure"
        winners = [i for i, score in enumerate(overlaps) if score == best]
        if len(winners) != 1:
            return None, "ambiguous_structural_failure_alignment"
        by_block[winners[0]].append(failure)
    return by_block, None


def _align_rewrites(
    rewrites: Sequence[RevisionRewrite],
    block_entries: Sequence[tuple[CriticalFinding, str, str]],
    insight_scores: Sequence[InsightScore],
) -> tuple[dict[int, list[str]] | None, list[str], str | None]:
    """Associate required_rewrites with resolved blocking findings by content overlap, never trusting insight_id alone."""
    by_block: dict[int, list[str]] = {i: [] for i in range(len(block_entries))}
    ignored_mismatched_ids: list[str] = []
    score_by_id = {item.insight_id: item.insight_summary for item in insight_scores}

    block_vocab = [
        _content_words(f"{finding.affected_insight} {finding.reason} {line}")
        for finding, _, line in block_entries
    ]
    for rewrite in rewrites:
        issue_norm = rewrite.issue_type.strip().casefold()
        if issue_norm not in _ALLOWED_REWRITE_ISSUE_TYPES:
            return None, [], f"disqualifying_rewrite_issue_type:{issue_norm}"
        fix_words = _content_words(rewrite.fix_instruction)
        if not fix_words:
            return None, [], "empty_rewrite_instruction"
        overlaps = [len(fix_words & vocab) for vocab in block_vocab]
        best = max(overlaps, default=0)
        if best < 2 or best / len(fix_words) < 0.20:
            return None, [], "rewrite_unaligned_with_blocking_findings"
        winners = [i for i, score in enumerate(overlaps) if score == best]
        if len(winners) != 1:
            return None, [], "ambiguous_rewrite_alignment"
        matched_idx = winners[0]
        by_block[matched_idx].append(rewrite.fix_instruction)

        # Record when Critic's insight_id disagrees with the text-matched target for auditability.
        rid = rewrite.insight_id.strip()
        if rid:
            summary = score_by_id.get(rid)
            if summary is None:
                ignored_mismatched_ids.append(rid)
            else:
                summary_words = _content_words(summary)
                _, _, matched_line = block_entries[matched_idx]
                target_words = _content_words(matched_line)
                denom = max(1, min(len(summary_words), len(target_words)))
                if len(summary_words & target_words) / denom < 0.35:
                    ignored_mismatched_ids.append(rid)
    return by_block, list(dict.fromkeys(ignored_mismatched_ids)), None


def plan_post_critic_revision(
    draft: AnalystDraft,
    report: AnalystOutput,
    decision: CriticReport,
    *,
    frames: Mapping[str, pd.DataFrame] | None = None,
    obligations: tuple[AnalyticalObligation, ...] = (),
    evidence_checks: Sequence[Mapping[str, object]] = (),
    max_targets: int = 5,
    start_finding_seq: int = 1,
) -> PostCriticRevisionPlan:
    """Determine fail-closed whether a Critic-rejected validated draft qualifies for localized text revision.

    Requires positive evidence of supported localized textual repair, unambiguous alignment of every
    blocking finding, structural_failure, and required_rewrite to actual draft lines (without trusting
    Critic insight IDs alone), and prefers full recovery whenever analytical work is identified or
    localized eligibility is uncertain (including mixed textual + analytical requests).
    """
    if decision.approved:
        return PostCriticRevisionPlan(False, "decision_already_approved")
    if evidence_checks:
        expected_ids = {str(c.get("check_id")) for c in evidence_checks if isinstance(c.get("check_id"), str)}
        returned_ids = {r.check_id for r in decision.evidence_check_responses}
        if returned_ids != expected_ids or len(returned_ids) != len(decision.evidence_check_responses):
            return PostCriticRevisionPlan(False, "incomplete_or_invalid_evidence_check_responses")
        if evidence_check_requires_analytical_recovery(evidence_checks, decision.evidence_check_responses):
            return PostCriticRevisionPlan(False, "missing_measurement_requires_analytical_recovery")
    elif any(
        isinstance(resp, AssociationCheckResponse) and bool(resp.missing_pairs)
        for resp in decision.evidence_check_responses
    ):
        return PostCriticRevisionPlan(False, "missing_measurement_requires_analytical_recovery")
    if not decision.findings:
        return PostCriticRevisionPlan(False, "no_structured_findings")

    for finding in decision.findings:
        if finding.finding_type in _DISQUALIFYING_FINDING_TYPES:
            return PostCriticRevisionPlan(False, f"analytical_finding_type:{finding.finding_type}")
        if _has_analytical_work_request([finding.affected_insight, finding.reason]):
            return PostCriticRevisionPlan(False, "analytical_or_structural_finding_detected")

    seen_block_keys: set[tuple[str, str, str]] = set()
    block_findings: list[CriticalFinding] = []
    for finding in decision.findings:
        if finding.severity != "block":
            continue
        key = blocking_finding_key(finding.finding_type, finding.affected_insight, finding.reason)
        if key in seen_block_keys:
            continue
        seen_block_keys.add(key)
        block_findings.append(finding)
    warn_findings = [f for f in decision.findings if f.severity == "warn"]
    if not block_findings:
        return PostCriticRevisionPlan(False, "no_blocking_findings_for_localized_revision")

    for finding in block_findings:
        if finding.finding_type not in _LOCALIZED_TEXT_FINDING_TYPES:
            return PostCriticRevisionPlan(False, f"non_localized_blocking_finding:{finding.finding_type}")

    if len(decision.structural_failures) > len(block_findings):
        return PostCriticRevisionPlan(False, "unmapped_structural_failures")
    if len(decision.required_rewrites) > len(block_findings):
        return PostCriticRevisionPlan(False, "unmapped_required_rewrites")

    review_texts = [
        *decision.structural_failures,
        *(f.reason for f in block_findings),
        *(r.fix_instruction for r in decision.required_rewrites),
        *([] if not decision.revision_instructions else [decision.revision_instructions]),
    ]
    if _has_analytical_work_request(review_texts):
        return PostCriticRevisionPlan(False, "analytical_or_measurement_work_requested")

    resolved_blocks: list[tuple[CriticalFinding, str, str]] = []
    for finding in block_findings:
        target, line, status = _match_draft_line(draft, finding.affected_insight)
        if target is None or line is None:
            return PostCriticRevisionPlan(False, f"untargetable_blocking_finding:{status}")
        if finding.finding_type == "unsupported_claim" and not DRAFT_MARKER.findall(line):
            return PostCriticRevisionPlan(False, "unsupported_claim_without_existing_citations")
        resolved_blocks.append((finding, target, line))

    aligned_failures, failure_err = _align_structural_failures(decision.structural_failures, resolved_blocks)
    if failure_err is not None or aligned_failures is None:
        return PostCriticRevisionPlan(False, failure_err or "structural_failure_alignment_failed")

    aligned_rewrites, mismatched_ids, rewrite_err = _align_rewrites(
        decision.required_rewrites, resolved_blocks, decision.insight_scores,
    )
    if rewrite_err is not None or aligned_rewrites is None:
        return PostCriticRevisionPlan(False, rewrite_err or "rewrite_alignment_failed")

    # Reject mixed requests introducing statistical metrics absent from the current draft.
    draft_vocab = _content_words(" ".join(_blocks(draft).values()))
    if _has_ungrounded_analytical_clause(review_texts, draft_vocab):
        return PostCriticRevisionPlan(False, "mixed_or_ungrounded_analytical_clause_detected")

    # Positive evidence gate: EVERY blocking finding, structural_failure, required_rewrite, and
    # revision_instructions must individually carry positive evidence of a supported localized textual repair.
    for idx, (finding, _, _) in enumerate(resolved_blocks):
        if not _has_positive_textual_repair_signal([finding.reason]):
            return PostCriticRevisionPlan(False, f"no_positive_textual_repair_evidence:{finding.finding_type}")
        for sf in aligned_failures[idx]:
            if not _has_positive_textual_repair_signal([sf]):
                return PostCriticRevisionPlan(False, "structural_failure_lacks_positive_textual_repair_evidence")
        for fix in aligned_rewrites[idx]:
            if not _has_positive_textual_repair_signal([fix]):
                return PostCriticRevisionPlan(False, "rewrite_lacks_positive_textual_repair_evidence")

    # Revision instructions, when supplied, must align with the resolved blocking findings and stay textual.
    if decision.revision_instructions and decision.revision_instructions.strip():
        if not _has_positive_textual_repair_signal([decision.revision_instructions]):
            return PostCriticRevisionPlan(False, "revision_instructions_lack_positive_textual_repair_evidence")
        instr_words = _content_words(decision.revision_instructions)
        all_block_words = set().union(*(
            _content_words(f"{finding.affected_insight} {finding.reason} {line}")
            for finding, _, line in resolved_blocks
        ))
        if len(instr_words & all_block_words) < 2:
            return PostCriticRevisionPlan(False, "unaligned_revision_instructions")

    targets: dict[str, dict] = {}
    blocking_records: list[dict] = []
    for idx, (finding, target, line) in enumerate(resolved_blocks):
        finding_id = f"BF{start_finding_seq + idx}"
        blocking_records.append({
            "finding_id": finding_id,
            "target": target,
            "finding_type": finding.finding_type,
            "severity": finding.severity,
            "affected_insight": finding.affected_insight,
            "reason": finding.reason,
            "fix_instructions": list(aligned_rewrites[idx]),
            "aligned_structural_failures": list(aligned_failures[idx]),
            "source_revision_instructions": decision.revision_instructions,
        })
        entry = targets.setdefault(target, {
            "issue": "critic_revision",
            "line": line,
            "refs": DRAFT_MARKER.findall(line),
            "severity": "block",
            "finding_ids": [],
            "finding_types": [],
            "critic_feedback": [],
        })
        entry["finding_ids"].append(finding_id)
        if finding.finding_type not in entry["finding_types"]:
            entry["finding_types"].append(finding.finding_type)
        feedback_item: dict = {
            "finding_id": finding_id,
            "finding_type": finding.finding_type,
            "severity": finding.severity,
            "reason": finding.reason,
        }
        if aligned_failures[idx]:
            feedback_item["structural_failures"] = list(aligned_failures[idx])
        if aligned_rewrites[idx]:
            feedback_item["fix_instructions"] = list(aligned_rewrites[idx])
        entry["critic_feedback"].append(feedback_item)

    untouched_warnings: list[dict[str, str]] = []
    for finding in warn_findings:
        if (finding.finding_type not in _LOCALIZED_TEXT_FINDING_TYPES
                or not _has_positive_textual_repair_signal([finding.reason])):
            untouched_warnings.append({"finding_type": finding.finding_type, "reason": "non_localized_warning"})
            continue
        target, line, status = _match_draft_line(draft, finding.affected_insight)
        if target is None or line is None:
            untouched_warnings.append({"finding_type": finding.finding_type, "reason": status})
            continue
        if finding.finding_type == "unsupported_claim" and not DRAFT_MARKER.findall(line):
            untouched_warnings.append({"finding_type": finding.finding_type, "reason": "uncited_warning_line"})
            continue
        entry = targets.setdefault(target, {
            "issue": "critic_revision",
            "line": line,
            "refs": DRAFT_MARKER.findall(line),
            "severity": "warn",
            "finding_ids": [],
            "finding_types": [],
            "critic_feedback": [],
        })
        if finding.finding_type not in entry["finding_types"]:
            entry["finding_types"].append(finding.finding_type)
        entry["critic_feedback"].append({
            "finding_type": finding.finding_type,
            "severity": finding.severity,
            "reason": finding.reason,
        })

    if not targets or len(targets) > max_targets:
        return PostCriticRevisionPlan(False, "target_count_out_of_bounds")

    needed = {ref for task in targets.values() for ref in task["refs"]}
    evidence = {
        ref: describe_claim(claim)
        for ref, claim in zip(draft.selected_evidence, report.claims, strict=True)
        if ref in needed
    }
    request: dict = {
        "mode": "post_critic_revision",
        "base_digest": _digest(draft),
        "targets": targets,
        "evidence": evidence,
    }
    if decision.revision_instructions and decision.revision_instructions.strip():
        request["revision_instructions"] = decision.revision_instructions
    allowed = grounded_digit_identifiers(report, frames, obligations).as_dict()
    if allowed:
        request["allowed_identifiers"] = allowed

    metadata = {
        "targeting_method": "exact_draft_text",
        "blocking_finding_ids": [item["finding_id"] for item in blocking_records],
        "blocking_finding_types": sorted({f.finding_type for f in block_findings}),
        "blocking_findings": blocking_records,
        "source_revision_instructions": decision.revision_instructions,
        "ignored_mismatched_insight_ids": mismatched_ids,
        "untouched_warnings": untouched_warnings,
    }
    return PostCriticRevisionPlan(True, "eligible", request=request, metadata=metadata)


def build_outstanding_blockers(
    source_report: AnalystOutput,
    plan_metadata: Mapping[str, object],
    *,
    source_attempt: int,
    source_draft_digest: str,
    source_review_digest: str,
) -> list[dict]:
    """Snapshot application-owned blocking findings with compiled original text for mission-wide tracking."""
    orig_blocks = _compiled_blocks(source_report)
    raw_findings = plan_metadata.get("blocking_findings")
    if not isinstance(raw_findings, list) or not raw_findings:
        raise ValueError("Missing blocking findings for mission blocker tracking.")
    blockers: list[dict] = []
    for entry in raw_findings:
        target = str(entry["target"])
        original_text = _block_line(orig_blocks, target)
        blockers.append({
            "finding_id": entry["finding_id"],
            "source_attempt": source_attempt,
            "source_draft_digest": source_draft_digest,
            "source_review_digest": source_review_digest,
            "target": target,
            "finding_type": entry["finding_type"],
            "severity": entry["severity"],
            "affected_insight": entry["affected_insight"],
            "reason": entry["reason"],
            "aligned_structural_failures": list(entry.get("aligned_structural_failures") or []),
            "fix_instructions": list(entry.get("fix_instructions") or []),
            "source_revision_instructions": entry.get("source_revision_instructions"),
            "original_text": original_text,
        })
    return blockers


def build_revision_resolution_request(
    source_report: AnalystOutput,
    revised_report: AnalystOutput,
    plan_metadata: Mapping[str, object],
    *,
    revision_attempt: int,
    source_attempt: int,
    source_draft_digest: str,
    source_review_digest: str,
    revised_draft_digest: str,
) -> dict:
    """Build the application-owned resolution checklist bound to the original and revised compiled text."""
    orig_blocks = _compiled_blocks(source_report)
    rev_blocks = _compiled_blocks(revised_report)
    items: list[dict] = []
    raw_findings = plan_metadata.get("blocking_findings")
    if not isinstance(raw_findings, list) or not raw_findings:
        raise ValueError("Missing blocking findings for Critic resolution request.")
    for entry in raw_findings:
        target = str(entry["target"])
        original_text = _block_line(orig_blocks, target)
        revised_text = _block_line(rev_blocks, target)
        items.append({
            "finding_id": entry["finding_id"],
            "source_attempt": source_attempt,
            "source_review_digest": source_review_digest,
            "target": target,
            "finding_type": entry["finding_type"],
            "severity": entry["severity"],
            "affected_insight": entry["affected_insight"],
            "reason": entry["reason"],
            "aligned_structural_failures": list(entry.get("aligned_structural_failures") or []),
            "fix_instructions": list(entry.get("fix_instructions") or []),
            "original_text": original_text,
            "revised_text": revised_text,
        })
    payload: dict = {
        "mode": "targeted_revision",
        "revision_attempt": revision_attempt,
        "source_attempt": source_attempt,
        "source_draft_digest": source_draft_digest,
        "source_review_digest": source_review_digest,
        "revised_draft_digest": revised_draft_digest,
        "blocking_findings": items,
    }
    src_instr = plan_metadata.get("source_revision_instructions")
    if isinstance(src_instr, str) and src_instr.strip():
        payload["source_revision_instructions"] = src_instr
    return payload


def attribute_review_requirements(
    new_findings: Sequence[CriticalFinding],
    structural_failures: Sequence[str],
    required_rewrites: Sequence[RevisionRewrite],
    existing_blockers: Sequence[Mapping[str, object]] = (),
) -> tuple[list[list[str]], list[list[str]], list[str], list[dict[str, str]]]:
    """Attribute structural failures and rewrites directly only when unambiguous; preserve ambiguous ones as shared.

    Never invents attribution and never discards requirements.
    """
    n = len(new_findings)
    per_sf: list[list[str]] = [[] for _ in range(n)]
    per_rw: list[list[str]] = [[] for _ in range(n)]
    shared_sf: list[str] = []
    shared_rw: list[dict[str, str]] = []

    already_tracked_sf = {
        s
        for b in existing_blockers
        for s in (b.get("aligned_structural_failures") or ())
        if isinstance(s, str)
    }
    already_tracked_rw = {
        r
        for b in existing_blockers
        for r in (b.get("fix_instructions") or ())
        if isinstance(r, str)
    }

    if n == 0:
        shared_sf = [sf for sf in structural_failures if sf.strip() and sf not in already_tracked_sf]
        shared_rw = [
            {"issue_type": rw.issue_type, "fix_instruction": rw.fix_instruction}
            for rw in required_rewrites if rw.fix_instruction.strip() and rw.fix_instruction not in already_tracked_rw
        ]
        return per_sf, per_rw, shared_sf, shared_rw

    new_vocabs = [_content_words(f"{f.affected_insight} {f.reason}") for f in new_findings]
    existing_vocabs = [
        _content_words(f"{b.get('affected_insight', '')} {b.get('reason', '')}")
        for b in existing_blockers
    ]
    all_vocabs = [*new_vocabs, *existing_vocabs]

    def _unique_new_owner(text: str) -> int | None:
        words = _content_words(text)
        if not words:
            return None
        overlaps = [len(words & vocab) for vocab in all_vocabs]
        best = max(overlaps, default=0)
        if best < 2 or best / len(words) < 0.20:
            return None
        winners = [i for i, score in enumerate(overlaps) if score == best]
        if len(winners) == 1 and winners[0] < n:
            return winners[0]
        return None

    for sf in structural_failures:
        if not sf.strip() or sf in already_tracked_sf:
            continue
        owner = _unique_new_owner(sf)
        if owner is not None:
            per_sf[owner].append(sf)
        elif n == 1 and not existing_blockers:
            per_sf[0].append(sf)
        else:
            shared_sf.append(sf)

    for rw in required_rewrites:
        if not rw.fix_instruction.strip() or rw.fix_instruction in already_tracked_rw:
            continue
        owner = _unique_new_owner(rw.fix_instruction)
        if owner is not None:
            per_rw[owner].append(rw.fix_instruction)
        elif n == 1 and not existing_blockers:
            per_rw[0].append(rw.fix_instruction)
        else:
            shared_rw.append({"issue_type": rw.issue_type, "fix_instruction": rw.fix_instruction})

    return per_sf, per_rw, shared_sf, shared_rw


def build_full_recovery_resolution_request(
    outstanding_blockers: Sequence[Mapping[str, object]],
    *,
    review_attempt: int,
    current_draft_digest: str,
    shared_requirements: Sequence[Mapping[str, object]] = (),
) -> dict:
    """Build the application-owned resolution checklist for subsequent full recovery attempts.

    Adjudicates unresolved blockers against the current validated report and current evidence without
    requiring identical wording, line positions, or historical evidence IDs.
    """
    if not outstanding_blockers:
        raise ValueError("Full recovery resolution request requires at least one outstanding blocker.")
    items: list[dict] = []
    for entry in outstanding_blockers:
        item: dict = {
            "finding_id": entry["finding_id"],
            "source_attempt": entry["source_attempt"],
            "source_review_digest": entry["source_review_digest"],
            "finding_type": entry["finding_type"],
            "severity": entry["severity"],
            "affected_insight": entry["affected_insight"],
            "reason": entry["reason"],
            "aligned_structural_failures": list(entry.get("aligned_structural_failures") or []),
            "fix_instructions": list(entry.get("fix_instructions") or []),
            "original_text": entry.get("original_text"),
        }
        src_instr = entry.get("source_revision_instructions")
        if isinstance(src_instr, str) and src_instr.strip():
            item["source_revision_instructions"] = src_instr
        items.append(item)
    payload: dict = {
        "mode": "full_recovery",
        "review_attempt": review_attempt,
        "current_draft_digest": current_draft_digest,
        "blocking_findings": items,
    }
    if shared_requirements:
        payload["shared_requirements"] = [json.loads(json.dumps(req)) for req in shared_requirements]
    return payload


def apply_post_critic_revision(
    draft: AnalystDraft,
    request: dict,
    correction: DraftCorrection,
) -> AnalystDraft:
    """Atomically apply authorized localized post-Critic text edits, requiring substantive changes on every blocking target."""
    if request.get("mode") != "post_critic_revision":
        raise ValueError("Invalid post-Critic revision request envelope.")
    targets = request.get("targets")
    if not isinstance(targets, dict) or not targets:
        raise ValueError("A post-Critic revision requires at least one authorized target.")
    blocking_targets: list[str] = []
    for target, task in targets.items():
        if not isinstance(target, str) or "/" not in target or target.startswith("add/"):
            raise ValueError("Post-Critic revision only permits edits to existing draft lines.")
        if not isinstance(task, dict) or task.get("issue") != "critic_revision" or "line" not in task:
            raise ValueError("Invalid post-Critic revision target specification.")
        if task.get("severity") == "block":
            blocking_targets.append(target)
    if not blocking_targets:
        raise ValueError("Post-Critic revision requires at least one blocking target.")

    edits_by_target = {edit.target: edit.text for edit in correction.edits}
    for target, task in targets.items():
        text = edits_by_target.get(target)
        if isinstance(text, str) and text.lstrip().startswith("#") and not task["line"].lstrip().startswith("#"):
            raise ValueError("A post-Critic revision may not convert prose into a heading.")

    revised = apply_correction(draft, request, correction)

    # Require a substantive (non-whitespace, non-punctuation, non-formatting) textual change on EVERY blocking target.
    for target in blocking_targets:
        before_sig = _substantive_text_signature(targets[target]["line"])
        after_sig = _substantive_text_signature(edits_by_target[target])
        if after_sig == before_sig:
            raise ValueError(
                f"A post-Critic revision must make a substantive textual change to every blocking target ({target})."
            )

    # Belt-and-suspenders structural immutability check: only authorized text lines may change.
    if (
        revised.selected_evidence != draft.selected_evidence
        or revised.charts != draft.charts
        or revised.unsupported_claims != draft.unsupported_claims
        or revised.validation_notes != draft.validation_notes
        or [(o.obligation_id, o.status, o.evidence_refs) for o in revised.obligations]
        != [(o.obligation_id, o.status, o.evidence_refs) for o in draft.obligations]
    ):
        raise ValueError("A post-Critic revision must preserve selections, obligations, charts, and provenance.")
    return revised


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
