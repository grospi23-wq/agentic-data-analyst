"""Compact Critic-facing projection of canonical review data and ranking comparison cues.

Canonical Attempt.review_payload(), Attempt.digest(), retry_review_context(), and
analyst_retry_context() remain untouched. This module builds a non-redundant view for
critic_agent bound to the exact canonical attempt digest, surfaces clear grouped-ranking
summaries once per claim alongside prose, preserves uncited and failed measurements, and
emits deterministic cues when co-cited comparable ranked claims have conflicting extrema.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from typing import Any

from pydantic import ValidationError

from lib.evidence_checks import classify_evidence_check_responses
from lib.measurements import GroupedResult, GroupRow, MeasurementResult, MeasurementSpec, ScalarClaim
from lib.validation import Attempt, Evidence, REFERENCE
from schema import AggregateClaim, AnalystOutput, CriticReport

_REDUNDANT_INTERACTION_FIELDS = frozenset({
    "observed_group_keys",
    "observed_group_values",
    "filters_canonical",
    "distinct_values_by_dimension",
})


def _compact_ratio_details(result: MeasurementResult) -> str:
    support = result.ratio
    if support is None:
        return "ratio support unavailable"
    if support.numerator_sum is None or support.denominator_sum is None:
        parts = ["paired sums unavailable"]
    else:
        x, y = support.numerator_sum, support.denominator_sum
        x_txt = x.value if x.precision == "exact" else f"{x.value} ({x.precision})"
        y_txt = y.value if y.precision == "exact" else f"{y.value} ({y.precision})"
        parts = [f"sums={x_txt}/{y_txt}"]
    if result.unknown or support.missing_numerator or support.missing_denominator or support.missing_both:
        parts.append(
            f"incomplete={result.unknown} "
            f"(num_miss={support.missing_numerator}, den_miss={support.missing_denominator}, both={support.missing_both})"
        )
    if support.zero_denominators:
        parts.append(f"zero_den={support.zero_denominators}")
    if support.negative_denominators:
        parts.append(f"neg_den={support.negative_denominators}")
    return ", ".join(parts)


def _format_group_key(columns: Sequence[str], row_key: Sequence[Any]) -> str:
    """Format a typed group key clearly while distinguishing missing keys from text 'missing'."""
    parts: list[str] = []
    for column, part in zip(columns, row_key, strict=True):
        if part is None:
            parts.append(f"{column}=missing")
        elif part.kind == "text":
            parts.append(f"{column}={json.dumps(part.value, ensure_ascii=False)}")
        else:
            parts.append(f"{column}={part.kind}({part.value})")
    return ", ".join(parts)


def _canonical_group_identity(columns: Sequence[str], row_key: Sequence[Any]) -> tuple[tuple[str, str], ...]:
    """Column-name-bound canonical group key identity independent of grouping column ordering."""
    return tuple(sorted(
        (column, "__MISSING__" if part is None else part.model_dump_json())
        for column, part in zip(columns, row_key, strict=True)
    ))


def _short_measure_name(spec: MeasurementSpec) -> str:
    if spec.method == "ratio_of_sums":
        return f"ratio_of_sums({spec.numerator_column}/{spec.denominator_column}, {spec.ratio_scale})"
    if spec.method == "pearson" and spec.column is not None and spec.second_column is not None:
        return f"pearson({spec.column}, {spec.second_column})"
    if spec.event is not None:
        return f"{spec.method}({spec.event.describe()})"
    if spec.column is not None:
        return f"{spec.method}({spec.column})"
    return spec.method


def _compact_spec_fields(spec: MeasurementSpec) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "table": spec.table,
        "population": spec.population,
        "method": spec.method,
    }
    if spec.column is not None:
        fields["column"] = spec.column
    if spec.second_column is not None:
        fields["second_column"] = spec.second_column
    if spec.method == "ratio_of_sums":
        fields["numerator_column"] = spec.numerator_column
        fields["denominator_column"] = spec.denominator_column
        fields["missing_policy"] = spec.missing_policy
        fields["ratio_scale"] = spec.ratio_scale
    if spec.filters:
        fields["filters"] = [pred.describe() for pred in spec.filters]
    if spec.event is not None:
        fields["event"] = spec.event.describe()
    if spec.denominator_policy is not None:
        fields["denominator_policy"] = spec.denominator_policy
    return fields


@dataclass(frozen=True)
class _DerivedRanking:
    ranking_available: bool
    all_groups_shown: bool
    leaders_complete: bool
    leader_keys: frozenset[tuple[tuple[str, str], ...]]
    laggard_keys: frozenset[tuple[tuple[str, str], ...]] | None
    summary: dict[str, Any]


def _derive_ranking(spec: MeasurementSpec, result: GroupedResult) -> _DerivedRanking:
    """Derive ranking availability, coverage, canonical extrema keys, and summary once."""
    assert spec.grouping is not None
    cols = spec.grouping.columns
    groups = result.groups
    all_groups_shown = result.omitted_groups == 0 and len(groups) == result.group_count
    ranking_available = bool(result.defined and groups)
    summary: dict[str, Any] = {
        "ranking_available": ranking_available,
        "all_groups_shown": all_groups_shown,
        "group_count": result.group_count,
        "shown_groups": len(groups),
        "omitted_groups": result.omitted_groups,
    }
    if not ranking_available:
        return _DerivedRanking(
            ranking_available=False,
            all_groups_shown=all_groups_shown,
            leaders_complete=False,
            leader_keys=frozenset(),
            laggard_keys=None,
            summary=summary,
        )

    top_rank = groups[0].rank
    leaders = [row for row in groups if row.rank == top_rank]
    leaders_complete = result.omitted_groups == 0 or groups[-1].rank > top_rank
    leader_keys = frozenset(_canonical_group_identity(cols, row.key) for row in leaders)
    leader_entry: dict[str, Any] = {
        "rank": top_rank,
        "value": leaders[0].measure.value,
        "tied": len(leaders) > 1,
        "groups": [_format_group_key(cols, row.key) for row in leaders],
    }
    if not leaders_complete:
        leader_entry["may_be_truncated"] = True
    summary["leaders"] = leader_entry

    bot_rank = groups[-1].rank
    bottom = [row for row in groups if row.rank == bot_rank]
    bottom_entry: dict[str, Any] = {
        "rank": bot_rank,
        "value": bottom[0].measure.value,
        "tied": len(bottom) > 1,
        "groups": [_format_group_key(cols, row.key) for row in bottom],
    }
    laggard_keys: frozenset[tuple[tuple[str, str], ...]] | None = None
    if all_groups_shown:
        laggard_keys = frozenset(_canonical_group_identity(cols, row.key) for row in bottom)
        summary["laggards"] = bottom_entry
        if top_rank == bot_rank and len(groups) > 1:
            summary["all_groups_tied"] = True
    else:
        summary["global_minimum_known"] = False
        summary["lowest_shown"] = bottom_entry
        summary["truncation_note"] = (
            f"{result.omitted_groups} group(s) omitted beyond display limit; "
            "omitted groups may tie the cutoff rank or rank lower, and global minimum is not observed."
        )
    return _DerivedRanking(
        ranking_available=True,
        all_groups_shown=all_groups_shown,
        leaders_complete=leaders_complete,
        leader_keys=leader_keys,
        laggard_keys=laggard_keys,
        summary=summary,
    )


def _format_group_row(
    spec: MeasurementSpec,
    row: GroupRow,
    *,
    shared_unit: str | None,
    shared_precision: str | None,
    ranked: bool = True,
) -> str:
    assert spec.grouping is not None
    m = row.measure
    key_text = _format_group_key(spec.grouping.columns, row.key)
    value_text = m.value if m.value is not None else "undefined"
    if shared_unit is None:
        value_text = f"{value_text} {m.unit}"
    details = [f"n={m.valid}/{m.eligible}"]
    if m.unknown:
        details.append(f"unknown={m.unknown}")
    if m.denominator is not None:
        details.append(f"{m.numerator}/{m.denominator}")
    if spec.method == "ratio_of_sums":
        details.append(_compact_ratio_details(m))
    if shared_precision is None:
        details.append(m.precision)
    if row.share is not None:
        details.append(f"share={row.share.value}% ({row.share.precision})")
    if row.cumulative is not None:
        details.append(f"cumulative={row.cumulative.value}% ({row.cumulative.precision})")
    if m.limitation:
        details.append(f"limitation={m.limitation}")
    body = f"{key_text} | {value_text} ({'; '.join(details)})"
    return f"Rank {row.rank} | {body}" if ranked else body


def _compact_grouping_info(spec: MeasurementSpec, *, include_limit: bool) -> dict[str, Any]:
    assert spec.grouping is not None
    info: dict[str, Any] = {
        "columns": list(spec.grouping.columns),
        "missing": spec.grouping.missing,
        "view": spec.grouping.view,
    }
    if include_limit:
        info["limit"] = spec.grouping.limit
    return info


def _project_comparison(
    spec: MeasurementSpec,
    result: GroupedResult | None,
    *,
    status: str | None = None,
    reason: str | None = None,
    ranked: bool = True,
) -> dict[str, Any]:
    """Preserve requested comparison operation, typed keys, available operands, and failure reason."""
    assert spec.grouping is not None and spec.grouping.comparison is not None
    comp_spec = spec.grouping.comparison
    cols = spec.grouping.columns
    computed = result is not None and result.comparison is not None
    comp: dict[str, Any] = {
        "operation": comp_spec.operation,
        "status": "computed" if computed else (status or "undefined"),
        "baseline_key": _format_group_key(cols, comp_spec.baseline),
        "target_key": _format_group_key(cols, comp_spec.target),
    }

    if result is not None:
        operands_by_key = {row.key: row for row in result.groups}
        for row in result.comparison_groups:
            operands_by_key[row.key] = row
        left = operands_by_key.get(comp_spec.baseline)
        right = operands_by_key.get(comp_spec.target)
        if left is not None:
            comp["baseline_value"] = left.measure.value
        if right is not None:
            comp["target_value"] = right.measure.value
        shown_keys = {row.key for row in result.groups}
        off_screen = [
            _format_group_row(spec, operand, shared_unit=None, shared_precision=None, ranked=ranked)
            for operand in (left, right)
            if operand is not None and operand.key not in shown_keys
        ]
        if off_screen:
            comp["off_screen_groups"] = off_screen

    if computed:
        assert result is not None and result.comparison is not None
        comp["value"] = result.comparison.value
        comp["unit"] = result.comparison_unit
        comp["precision"] = result.comparison.precision
    else:
        comp_reason = (result.limitation if result is not None else None) or reason
        if comp_reason:
            comp["reason"] = comp_reason
    return comp


def _project_grouped_result(spec: MeasurementSpec, result: GroupedResult) -> dict[str, Any]:
    assert spec.grouping is not None
    derived = _derive_ranking(spec, result)
    scope_parts = [
        f"{result.eligible} eligible of {result.source_rows} rows",
        f"{result.valid} valid",
        f"{result.unknown} unknown",
    ]
    if result.filter_unknown:
        scope_parts.append(f"{result.filter_unknown} filter_unknown")
    if result.missing_key_rows:
        scope_parts.append(f"{result.missing_key_rows} missing_key_rows")
    scope_parts.append(f"{len(result.groups)} of {result.group_count} groups shown")
    if result.omitted_groups:
        scope_parts.append(f"{result.omitted_groups} omitted")

    units = {row.measure.unit for row in result.groups}
    precisions = {row.measure.precision for row in result.groups}
    shared_unit = next(iter(units)) if len(units) == 1 else None
    shared_precision = next(iter(precisions)) if len(precisions) == 1 else None

    out: dict[str, Any] = {
        "grouping": _compact_grouping_info(spec, include_limit=bool(result.omitted_groups)),
        "scope": ", ".join(scope_parts),
    }
    if shared_unit is not None:
        out["unit"] = shared_unit
    if shared_precision is not None:
        out["precision"] = shared_precision
    out["ranking_summary"] = derived.summary
    group_lines = [
        _format_group_row(
            spec,
            row,
            shared_unit=shared_unit,
            shared_precision=shared_precision,
            ranked=derived.ranking_available,
        )
        for row in result.groups
    ]
    out["rows" if derived.ranking_available else "groups"] = group_lines
    if result.total is not None:
        out["total"] = f"{result.total.value} ({result.total.precision})"
    if spec.grouping.comparison is not None:
        out["comparison"] = _project_comparison(spec, result, ranked=derived.ranking_available)
    if result.limitation is not None:
        out["limitation"] = result.limitation
    return out


def _project_scalar_result(spec: MeasurementSpec, result: MeasurementResult) -> dict[str, Any]:
    count_parts = [
        f"{result.eligible} eligible of {result.source_rows} rows",
        f"{result.valid} valid",
        f"{result.unknown} unknown",
    ]
    if result.filter_unknown:
        count_parts.append(f"{result.filter_unknown} filter_unknown")
    out: dict[str, Any] = {
        "value": result.value,
        "unit": result.unit,
        "precision": result.precision,
        "counts": ", ".join(count_parts),
    }
    if result.denominator is not None:
        out["numerator"] = result.numerator
        out["denominator"] = result.denominator
    if spec.method == "ratio_of_sums":
        out["ratio_support"] = _compact_ratio_details(result)
    if result.limitation is not None:
        out["limitation"] = result.limitation
    return out


def _project_claim(
    claim_ref: int,
    claim: AggregateClaim | ScalarClaim,
    record: Evidence | None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "claim_ref": claim_ref,
        "evidence_id": claim.evidence_id,
    }
    if record is not None:
        entry["source"] = record.source
        if record.origin is not None:
            entry["origin"] = record.origin
    entry["label"] = claim.label
    if isinstance(claim, ScalarClaim):
        entry.update(_compact_spec_fields(claim.spec))
        if isinstance(claim.result, GroupedResult):
            entry.update(_project_grouped_result(claim.spec, claim.result))
        else:
            entry.update(_project_scalar_result(claim.spec, claim.result))
        return entry
    entry.update({
        "table": claim.table,
        "population": claim.population,
        "method": "missing_count" if claim.missing_column is not None else "row_count",
        "value": claim.value,
        "unit": claim.unit,
        "numerator": claim.numerator,
        "denominator": claim.denominator,
    })
    if claim.missing_column is not None:
        entry["column"] = claim.missing_column
    return entry


def _project_uncited_record(key: str, record: Evidence) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "evidence_id": key,
        "source": record.source,
        "status": record.status,
    }
    if record.origin is not None:
        entry["origin"] = record.origin
    if record.spec is not None:
        entry["label"] = record.spec.label()
        entry.update(_compact_spec_fields(record.spec))
        if record.result is not None:
            if isinstance(record.result, GroupedResult):
                entry.update(_project_grouped_result(record.spec, record.result))
            else:
                entry.update(_project_scalar_result(record.spec, record.result))
        elif record.spec.grouping is not None:
            entry["grouping"] = _compact_grouping_info(record.spec, include_limit=False)
            if record.spec.grouping.comparison is not None:
                entry["comparison"] = _project_comparison(
                    record.spec,
                    None,
                    status=record.status,
                    reason=record.reason,
                    ranked=False,
                )
    elif record.table is not None:
        entry["table"] = record.table
    if record.invalid_key is not None:
        entry["invalid_key"] = record.invalid_key
    if record.reason is not None and entry.get("limitation") != record.reason:
        entry["reason"] = record.reason
    return entry


def _is_redundant_profiler_record(record: Evidence, profiles: Mapping[str, Any]) -> bool:
    """True when an uncited computed profiler record is already covered by profiler + populations/join_audits."""
    return (
        record.source == "profiler"
        and record.status == "computed"
        and record.table is not None
        and record.table in profiles
        and record.spec is not None
        and not record.spec.filters
        and record.spec.grouping is None
        and record.spec.method in {"row_count", "missing_count", "missing_percent"}
    )


def _compact_evidence_checks(checks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Strip duplicate per-row group key/value arrays already present in cited_claims."""
    compacted: list[dict[str, Any]] = []
    for check in checks:
        item = dict(check)
        candidates = item.get("candidate_interaction_claims")
        if isinstance(candidates, list) and candidates:
            item["candidate_interaction_claims"] = [
                {k: v for k, v in rec.items() if k not in _REDUNDANT_INTERACTION_FIELDS}
                if isinstance(rec, Mapping)
                else rec
                for rec in candidates
            ]
        ratios = item.get("verified_ratios")
        if isinstance(ratios, list) and ratios:
            item["verified_ratios"] = [
                {k: v for k, v in rec.items() if k != "filters_canonical"}
                if isinstance(rec, Mapping)
                else rec
                for rec in ratios
            ]
        compacted.append(item)
    return compacted


@dataclass(frozen=True)
class _RankedClaimInfo:
    claim_ref: int
    scope_key: tuple[str, str, tuple[str, ...], tuple[str, ...], str]
    table: str
    population: str
    filters: tuple[str, ...]
    grouping_columns: tuple[str, ...]
    grouping_missing: str
    measure: str
    ranking: _DerivedRanking


def _extract_ranked_claims(report: AnalystOutput) -> dict[int, _RankedClaimInfo]:
    ranked: dict[int, _RankedClaimInfo] = {}
    for idx, claim in enumerate(report.claims, 1):
        if (
            not isinstance(claim, ScalarClaim)
            or not isinstance(claim.result, GroupedResult)
            or claim.spec.grouping is None
        ):
            continue
        spec = claim.spec
        derived = _derive_ranking(spec, claim.result)
        if not derived.ranking_available:
            continue
        grouping = spec.grouping
        filters_canonical = tuple(pred.model_dump_json() for pred in spec.filters)
        scope_key = (
            spec.table,
            spec.population,
            filters_canonical,
            tuple(sorted(grouping.columns)),
            grouping.missing,
        )
        ranked[idx] = _RankedClaimInfo(
            claim_ref=idx,
            scope_key=scope_key,
            table=spec.table,
            population=spec.population,
            filters=tuple(pred.describe() for pred in spec.filters),
            grouping_columns=grouping.columns,
            grouping_missing=grouping.missing,
            measure=_short_measure_name(spec),
            ranking=derived,
        )
    return ranked


def _leaders_definitely_differ(items: Sequence[_RankedClaimInfo]) -> bool:
    for i, left in enumerate(items):
        lr = left.ranking
        for right in items[i + 1:]:
            rr = right.ranking
            if lr.leaders_complete and rr.leaders_complete:
                if lr.leader_keys != rr.leader_keys:
                    return True
            elif lr.leaders_complete and not rr.leaders_complete:
                if not rr.leader_keys.issubset(lr.leader_keys):
                    return True
            elif rr.leaders_complete and not lr.leaders_complete:
                if not lr.leader_keys.issubset(rr.leader_keys):
                    return True
    return False


def _citation_surfaces(report: AnalystOutput) -> list[tuple[str, set[int]]]:
    """Collect cited claim sets per report line, hypothesis, limitation, and obligation."""
    surfaces: list[tuple[str, set[int]]] = []
    for idx, line in enumerate(report.final_report_markdown.splitlines(), 1):
        refs = {int(m) for m in REFERENCE.findall(line)}
        if len(refs) >= 2:
            surfaces.append((f"final_report_markdown:line {idx}", refs))
    hyp_refs = {int(m) for m in REFERENCE.findall(report.hypothesis_validation)}
    if len(hyp_refs) >= 2:
        surfaces.append(("hypothesis_validation", hyp_refs))
    for idx, line in enumerate(report.material_limitations):
        refs = {int(m) for m in REFERENCE.findall(line)}
        if len(refs) >= 2:
            surfaces.append((f"material_limitations[{idx}]", refs))
    for ob in report.obligations:
        refs = set(ob.claim_refs) | {int(m) for m in REFERENCE.findall(ob.summary)}
        if len(refs) >= 2:
            surfaces.append((f"obligation:{ob.obligation_id}", refs))
    return surfaces


def build_ranking_comparison_cues(report: AnalystOutput | None) -> list[dict[str, Any]]:
    """Emit deterministic Critic cues when co-cited comparable ranked claims have conflicting extrema.

    Comparable claims must match on table, population, filters, grouping column set, and
    grouping missing-key policy. Ties are compared as full rank-tied key sets. Truncated
    rankings (omitted_groups > 0) never have a global minimum inferred.
    """
    if report is None or len(report.claims) < 2:
        return []
    ranked = _extract_ranked_claims(report)
    if len(ranked) < 2:
        return []

    locations_by_group: dict[
        tuple[tuple[str, str, tuple[str, ...], tuple[str, ...], str], tuple[int, ...]],
        list[str],
    ] = {}
    for location, refs in _citation_surfaces(report):
        by_scope: dict[tuple[str, str, tuple[str, ...], tuple[str, ...], str], list[int]] = {}
        for ref in sorted(refs):
            info = ranked.get(ref)
            if info is not None:
                by_scope.setdefault(info.scope_key, []).append(ref)
        for scope_key, comparable_refs in by_scope.items():
            if len(comparable_refs) < 2:
                continue
            group_key = (scope_key, tuple(comparable_refs))
            locs = locations_by_group.setdefault(group_key, [])
            if location not in locs:
                locs.append(location)

    cues: list[dict[str, Any]] = []
    for (_, claim_refs), locations in sorted(locations_by_group.items(), key=lambda kv: kv[0][1]):
        items = [ranked[ref] for ref in claim_refs]
        leaders_differ = _leaders_definitely_differ(items)
        complete_items = [item for item in items if item.ranking.all_groups_shown]
        has_truncated = len(complete_items) < len(items)
        laggards_differ: bool | None
        if len(complete_items) < 2:
            laggards_differ = None
        else:
            laggards_differ = len({item.ranking.laggard_keys for item in complete_items}) > 1
        if not leaders_differ and laggards_differ is not True:
            continue

        first = items[0]
        cue_summary_keys = (
            "all_groups_shown",
            "omitted_groups",
            "leaders",
            "laggards",
            "all_groups_tied",
            "global_minimum_known",
            "lowest_shown",
        )
        claim_entries = [
            {
                "claim_ref": item.claim_ref,
                "measure": item.measure,
                **{k: item.ranking.summary[k] for k in cue_summary_keys if k in item.ranking.summary},
            }
            for item in items
        ]

        cue: dict[str, Any] = {
            "cue_id": f"RC{len(cues) + 1}",
            "claim_refs": list(claim_refs),
            "table": first.table,
            "population": first.population,
            "grouping": {
                "columns": list(first.grouping_columns),
                "missing": first.grouping_missing,
            },
            "filters": list(first.filters),
            "text_locations": locations,
            "leaders_differ": leaders_differ,
            "laggards_differ": laggards_differ,
            "claims": claim_entries,
            "review_note": (
                "Co-cited ranked claims have differing observed extrema. Differing rankings are valid "
                "on their own, but verify that prose at the listed locations attributes leaders, "
                "laggards, ties, and any truncation accurately to each cited claim."
            ),
        }
        if has_truncated:
            cue["has_truncated_rankings"] = True
        cues.append(cue)
    return cues


_SAFE_INVALID_CONTEXT_FIELDS = (
    "method",
    "column",
    "second_column",
    "numerator_column",
    "denominator_column",
    "event_column",
    "filter_columns",
    "grouping_columns",
)


def _compact_invalid_context(rec: Evidence) -> tuple[dict[str, Any], tuple[tuple[str, Any], ...]]:
    """Project only bounded safe structural context (recognized method, trusted column/grouping names)."""
    raw_ctx = rec.invalid_context
    if not raw_ctx:
        return {}, ()
    projected: dict[str, Any] = {}
    key_parts: list[tuple[str, Any]] = []
    for field_name in _SAFE_INVALID_CONTEXT_FIELDS:
        val = raw_ctx.get(field_name)
        if val is None:
            continue
        if isinstance(val, (tuple, list)):
            cols = tuple(val)
            if cols:
                projected[field_name] = list(cols)
                key_parts.append((field_name, cols))
        else:
            projected[field_name] = val
            key_parts.append((field_name, val))
    return projected, tuple(key_parts)


def _sanitize_invalid_table_and_reason(
    rec: Evidence,
    trusted_tables: set[str],
) -> tuple[str | None, str | None]:
    """Never echo an unknown/untrusted table name in measurement_audit.invalid_attempts or its reason."""
    raw_table = rec.table
    reason = rec.reason
    if raw_table is None:
        return None, reason
    if raw_table in trusted_tables:
        return raw_table, reason
    if reason is not None and raw_table:
        reason = reason.replace(f"Table {raw_table!r}", "Requested table")
        reason = reason.replace(repr(raw_table), "<unknown_table>")
        reason = reason.replace(raw_table, "<unknown_table>")
    return None, reason


def _build_measurement_audit(
    attempt: Attempt,
    cited_ids: set[str],
    cited_specs: set[tuple[str, str | None]],
    profiles: Mapping[str, Any],
) -> tuple[dict[str, Any], Counter[str]]:
    """Build a compact, mission-wide non-blocking audit of uncited, failed/undefined, and invalid measurements."""
    current_attempt_num = len(attempt.evidence_history) + 1
    current_records = attempt.evidence.records
    python_statuses: Counter[str] = Counter()
    trusted_tables: set[str] = (
        set(attempt.evidence.source_fingerprints)
        | set(attempt.evidence.populations)
        | set(profiles)
    )
    for snap in attempt.evidence_history:
        trusted_tables.update(snap.source_fingerprints)

    # Map each canonical evidence identity to its earliest attempt number so cloned ledgers
    # (e.g., targeted prose revisions) never double-count measurements or misattribute attempts.
    origin_attempt_by_ident: dict[tuple[str | None, str], int] = {}
    for snap in attempt.evidence_history:
        for key, rec in snap.records.items():
            ident = (rec.attempt_id or snap.attempt_id, key)
            origin_attempt_by_ident.setdefault(ident, snap.attempt_number)

    seen_idents: set[tuple[str | None, str]] = set()
    uncited_computed: list[dict[str, Any]] = []
    uncited_computed_by_spec: dict[tuple[str, str | None], dict[str, Any]] = {}
    failed_or_undefined_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    invalid_by_key: dict[tuple[str | None, tuple[tuple[str, Any], ...], str | None], dict[str, Any]] = {}

    expected_current_uncited_meas = 0
    accounted_current_meas = 0

    def record_attempt_num(entry: dict[str, Any], num: int, *, field: str = "attempts") -> None:
        attempts = entry.setdefault(field, [])
        if num not in attempts:
            attempts.append(num)

    # 1. Scan current attempt records first so current evidence_ids take precedence.
    for key, rec in current_records.items():
        ident = (rec.attempt_id or attempt.evidence.attempt_id, key)
        seen_idents.add(ident)
        if key in cited_ids:
            continue
        if rec.source == "python":
            python_statuses[rec.status] += 1
            continue
        if _is_redundant_profiler_record(rec, profiles):
            continue
        if rec.source == "measurement":
            expected_current_uncited_meas += 1
        rec_attempt = origin_attempt_by_ident.get(ident, current_attempt_num)
        if rec.status == "computed":
            spec_fp = (rec.spec.model_dump_json(), rec.fingerprint) if rec.spec is not None else None
            if spec_fp is not None and spec_fp in uncited_computed_by_spec:
                existing = uncited_computed_by_spec[spec_fp]
                existing["_count"] += 1
                record_attempt_num(existing, rec_attempt, field="_attempts")
            else:
                entry = _project_uncited_record(key, rec)
                entry["_count"] = 1
                entry["_attempts"] = [rec_attempt]
                uncited_computed.append(entry)
                if spec_fp is not None:
                    uncited_computed_by_spec[spec_fp] = entry
            if rec.source == "measurement":
                accounted_current_meas += 1
        elif rec.status in {"failed", "undefined"}:
            spec_json = rec.spec.model_dump_json() if rec.spec is not None else None
            dedup = (rec.source, rec.status, spec_json, rec.table, rec.reason, rec.fingerprint)
            existing = failed_or_undefined_by_key.get(dedup)
            if existing is None:
                entry = _project_uncited_record(key, rec)
                entry["attempts"] = [rec_attempt]
                entry["_count"] = 1
                entry["_in_current"] = True
                if spec_json is not None and (spec_json, rec.fingerprint) in cited_specs:
                    entry["also_computed_and_cited"] = True
                failed_or_undefined_by_key[dedup] = entry
            else:
                existing["_count"] += 1
                record_attempt_num(existing, rec_attempt)
            if rec.source == "measurement":
                accounted_current_meas += 1
        elif rec.status == "invalid":
            ctx_fields, ctx_key = _compact_invalid_context(rec)
            audit_table, audit_reason = _sanitize_invalid_table_and_reason(rec, trusted_tables)
            inv_key = (audit_table, ctx_key, audit_reason)
            existing = invalid_by_key.get(inv_key)
            if existing is None:
                invalid_by_key[inv_key] = {
                    "table": audit_table,
                    **ctx_fields,
                    "reason": audit_reason,
                    "count": 1,
                    "attempts": [rec_attempt],
                    "_in_current": True,
                }
            else:
                existing["count"] += 1
                record_attempt_num(existing, rec_attempt)
            if rec.source == "measurement":
                accounted_current_meas += 1

    if accounted_current_meas != expected_current_uncited_meas:
        raise ValueError("Uncited measurement audit disagrees with the canonical evidence ledger.")

    # 2. Fold in prior attempts from immutable evidence_history, skipping already-seen evidence
    #    identities (from cloned ledgers in targeted revisions) while preserving genuinely repeated calls.
    prior_uncited_by_spec: dict[tuple[str, str | None], dict[str, Any]] = {}
    for snap in attempt.evidence_history:
        for key, rec in snap.records.items():
            ident = (rec.attempt_id or snap.attempt_id, key)
            if ident in seen_idents:
                continue
            seen_idents.add(ident)
            if rec.source != "measurement":
                continue
            rec_attempt = origin_attempt_by_ident.get(ident, snap.attempt_number)
            if rec.status == "computed" and rec.spec is not None:
                spec_fp = (rec.spec.model_dump_json(), rec.fingerprint)
                if spec_fp in cited_specs:
                    continue
                if spec_fp in uncited_computed_by_spec:
                    existing = uncited_computed_by_spec[spec_fp]
                    existing["_count"] += 1
                    record_attempt_num(existing, rec_attempt, field="_attempts")
                    continue
                existing = prior_uncited_by_spec.get(spec_fp)
                if existing is None:
                    entry = _project_uncited_record(key, rec)
                    entry["prior_only"] = True
                    entry["_count"] = 1
                    entry["_attempts"] = [rec_attempt]
                    prior_uncited_by_spec[spec_fp] = entry
                else:
                    existing["_count"] += 1
                    record_attempt_num(existing, rec_attempt, field="_attempts")
            elif rec.status in {"failed", "undefined"}:
                spec_json = rec.spec.model_dump_json() if rec.spec is not None else None
                dedup = (rec.source, rec.status, spec_json, rec.table, rec.reason, rec.fingerprint)
                existing = failed_or_undefined_by_key.get(dedup)
                if existing is None:
                    entry = _project_uncited_record(key, rec)
                    entry["attempts"] = [rec_attempt]
                    entry["_count"] = 1
                    entry["_in_current"] = False
                    if spec_json is not None and (spec_json, rec.fingerprint) in cited_specs:
                        entry["also_computed_and_cited"] = True
                    failed_or_undefined_by_key[dedup] = entry
                else:
                    existing["_count"] += 1
                    record_attempt_num(existing, rec_attempt)
            elif rec.status == "invalid":
                ctx_fields, ctx_key = _compact_invalid_context(rec)
                audit_table, audit_reason = _sanitize_invalid_table_and_reason(rec, trusted_tables)
                inv_key = (audit_table, ctx_key, audit_reason)
                existing = invalid_by_key.get(inv_key)
                if existing is None:
                    invalid_by_key[inv_key] = {
                        "table": audit_table,
                        **ctx_fields,
                        "reason": audit_reason,
                        "count": 1,
                        "attempts": [rec_attempt],
                        "_in_current": False,
                    }
                else:
                    existing["count"] += 1
                    record_attempt_num(existing, rec_attempt)

    for entry in uncited_computed:
        count = entry.pop("_count")
        attempts = sorted(entry.pop("_attempts"))
        if count > 1:
            entry["count"] = count
        if count > 1 or len(attempts) > 1 or attempts != [current_attempt_num]:
            entry["attempts"] = attempts
    for entry in prior_uncited_by_spec.values():
        entry.pop("evidence_id", None)
        count = entry.pop("_count")
        entry["attempts"] = sorted(entry.pop("_attempts"))
        if count > 1:
            entry["count"] = count
        uncited_computed.append(entry)

    failed_or_undefined: list[dict[str, Any]] = []
    for entry in failed_or_undefined_by_key.values():
        count = entry.pop("_count")
        in_current = entry.pop("_in_current")
        entry["attempts"] = sorted(entry["attempts"])
        if count > 1:
            entry["count"] = count
        if not in_current:
            entry.pop("evidence_id", None)
            entry["prior_only"] = True
        failed_or_undefined.append(entry)

    invalid_attempts: list[dict[str, Any]] = []
    for entry in invalid_by_key.values():
        in_current = entry.pop("_in_current")
        entry["attempts"] = sorted(entry["attempts"])
        if not in_current:
            entry["prior_only"] = True
        invalid_attempts.append(entry)

    audit: dict[str, Any] = {}
    if uncited_computed:
        audit["uncited_computed"] = uncited_computed
    if failed_or_undefined:
        audit["failed_or_undefined"] = failed_or_undefined
    if invalid_attempts:
        audit["invalid_attempts"] = invalid_attempts
    return audit, python_statuses


def critic_review_payload(
    attempt: Attempt,
    profiles: Mapping[str, Any],
    *,
    review_digest: str | None = None,
) -> dict[str, Any]:
    """Build and verify the compact Critic-facing projection bound to the canonical Attempt."""
    expected_digest = attempt.digest()
    if review_digest is not None and review_digest != expected_digest:
        raise ValueError("Critic review projection digest disagrees with the canonical attempt candidate.")

    canonical = attempt.review_payload()
    records = attempt.evidence.records
    report = attempt.report

    cited_claims: list[dict[str, Any]] = []
    cited_ids: set[str] = set()
    cited_specs: set[tuple[str, str | None]] = set()
    compact_report: dict[str, Any] | None = None
    if report is not None:
        raw_report = canonical["report"]
        assert isinstance(raw_report, dict)
        compact_report = {k: v for k, v in raw_report.items() if k != "claims"}
        for idx, claim in enumerate(report.claims, 1):
            rec = records.get(claim.evidence_id)
            if rec is not None and rec.status != "computed":
                raise ValueError(f"Cited claim {idx} does not correspond to computed current evidence.")
            cited_claims.append(_project_claim(idx, claim, rec))
            cited_ids.add(claim.evidence_id)
            if rec is not None and rec.spec is not None:
                cited_specs.add((rec.spec.model_dump_json(), rec.fingerprint))
        if len(cited_claims) != len(report.claims):
            raise ValueError("Projected cited_claims count disagrees with compiled report claims.")

    measurement_audit, python_statuses = _build_measurement_audit(
        attempt, cited_ids, cited_specs, profiles,
    )

    payload: dict[str, Any] = {
        "attempt": canonical["attempt"],
        "review_digest": expected_digest,
        "primary_questions": canonical["primary_questions"],
        "business_hypothesis": canonical["business_hypothesis"],
        "cross_sheet_hypothesis": canonical["cross_sheet_hypothesis"],
        "obligations": canonical["obligations"],
    }
    if "planning_mode" in canonical:
        payload["planning_mode"] = canonical["planning_mode"]
    if "exploration" in canonical:
        payload["exploration"] = canonical["exploration"]
    if "discovery_hints" in canonical:
        payload["discovery_hints"] = canonical["discovery_hints"]
    if "planning_summary" in canonical:
        payload["planning_summary"] = canonical["planning_summary"]

    payload["report"] = compact_report
    payload["cited_claims"] = cited_claims

    ranking_cues = build_ranking_comparison_cues(report)
    if ranking_cues:
        payload["ranking_comparison_cues"] = ranking_cues

    if measurement_audit:
        payload["measurement_audit"] = measurement_audit
    if python_statuses:
        payload["exploratory_python_calls"] = dict(sorted(python_statuses.items()))

    payload["selected_evidence"] = canonical["selected_evidence"]
    payload["revisions"] = canonical["revisions"]
    payload["join_audits"] = canonical["join_audits"]
    payload["populations"] = canonical["populations"]
    payload["profiler"] = dict(profiles)
    payload["publication_charts"] = canonical["publication_charts"]
    payload["check_failures"] = canonical["check_failures"]
    payload["validation_scope"] = canonical["validation_scope"]

    if "proposed_presentation" in canonical:
        payload["proposed_presentation"] = canonical["proposed_presentation"]
    if "presentation_preview_error" in canonical:
        payload["presentation_preview_error"] = canonical["presentation_preview_error"]
    if "revision_resolution_request" in canonical:
        payload["revision_resolution_request"] = canonical["revision_resolution_request"]
    if "evidence_checks" in canonical:
        payload["evidence_checks"] = _compact_evidence_checks(canonical["evidence_checks"])

    return payload


_EVIDENCE_CHECK_FIELD_GUIDE: dict[str, dict[str, Any]] = {
    "comparable_sums": {
        "required_fields": [
            "check_id",
            "kind",
            "paired_claim_refs",
            "separate_claim_refs",
            "incomparable_claim_refs",
            "recommendation_respects_scope",
            "asserts_margin",
            "asserted_ratios",
            "asserts_interaction",
            "asserted_interactions",
            "rationale",
        ],
        "forbidden_fields": ["asserted_associations", "missing_pairs"],
    },
    "association": {
        "required_fields": [
            "check_id",
            "kind",
            "asserted_associations",
            "missing_pairs",
            "asserts_interaction",
            "asserted_interactions",
            "rationale",
        ],
        "forbidden_fields": [
            "recommendation_respects_scope",
            "paired_claim_refs",
            "separate_claim_refs",
            "incomparable_claim_refs",
            "asserts_margin",
            "asserted_ratios",
        ],
        "note": (
            "absent_adjacent_pairs in the input only lists unmeasured adjacent column pairs; "
            "it is NOT a defect by itself. Leave missing_pairs=[] unless the prose actually "
            "asserts an association for an unmeasured pair (if prose disclaims or omits it, do not add it to missing_pairs). "
            "Reserve direction='zero' strictly for mathematically exact zero (measured sign='zero'); "
            "use direction='unspecified' for negligible or near-zero prose on a nonzero coefficient."
        ),
    },
}


def safe_critic_exception_summary(exc: Exception) -> str:
    """Return a fixed, application-owned summary without leaking raw exception text, keys, inputs, or provider bodies."""
    if isinstance(exc, ValidationError):
        return "Critic output failed schema validation."
    return "Critic output failed structured output validation."


def _blocking_resolution_protocol_error(attempt: Attempt, decision: CriticReport) -> str | None:
    """Positively identify pure protocol faults in blocking_resolutions using only trusted identifiers."""
    expected_ids, envelope_error = attempt._validate_resolution_request_envelope()
    if envelope_error is not None:
        return None  # Envelope integrity error is not a Critic protocol retry fault.
    if expected_ids is None:
        if decision.blocking_resolutions:
            return "Critic review returned unexpected blocking_resolutions when no revision_resolution_request is present."
        return None

    expected_set = set(expected_ids)
    by_id: dict[str, Any] = {}
    for entry in decision.blocking_resolutions:
        if entry.finding_id in by_id:
            if entry.finding_id in expected_set:
                return f"Duplicate blocking finding resolution ID: {entry.finding_id}."
            return "Duplicate blocking finding resolution ID."
        by_id[entry.finding_id] = entry

    missing = [fid for fid in expected_ids if fid not in by_id]
    if missing:
        return f"Critic review is missing required blocking finding resolution(s): {', '.join(missing)}."
    if any(fid not in expected_set for fid in by_id):
        return "Critic review returned unknown blocking_resolutions finding_id(s) not present in revision_resolution_request."
    blank_rationales = [fid for fid in expected_ids if not by_id[fid].rationale.strip()]
    if blank_rationales:
        return f"Blocking finding resolution(s) missing non-empty rationale: {', '.join(blank_rationales)}."
    return None


def critic_protocol_error(attempt: Attempt, decision: CriticReport) -> str | None:
    """Return a safe application-owned Critic protocol fault eligible for one Critic-only retry, or None.

    Only positively identified pure protocol faults qualify. Any substantive rejection,
    blocking finding, unresolved blocker, or substantive evidence-check contradiction
    (including within the same response) takes precedence and returns None.
    """
    if (
        not decision.approved
        or decision.presentation_approved is False
        or decision.structural_failures
        or any(f.severity == "block" for f in decision.findings)
        or any(not item.resolved for item in decision.blocking_resolutions)
    ):
        return None

    ev_status, ev_err = classify_evidence_check_responses(
        attempt.active_evidence_checks(),
        decision.evidence_check_responses,
    )
    if ev_status == "substantive":
        return None

    res_err = _blocking_resolution_protocol_error(attempt, decision)
    if res_err is not None:
        return res_err

    if ev_status == "protocol":
        return ev_err

    return None


def build_critic_protocol_retry_payload(
    base_payload: Mapping[str, Any],
    attempt: Attempt,
    *,
    error: str,
    attempt_number: int,
) -> dict[str, Any]:
    """Attach targeted Critic-only protocol repair guidance to the exact unchanged candidate payload."""
    correction: dict[str, Any] = {
        "attempt": attempt_number,
        "review_digest": base_payload["review_digest"],
        "protocol_error": error,
        "instructions": (
            "Your previous CriticReport failed protocol validation on this exact unchanged candidate. "
            "Repair only the incomplete or malformed protocol fields below without altering your "
            "substantive analytical judgment unless evidence requires blocking."
        ),
    }
    res_req = attempt.revision_resolution_request
    if isinstance(res_req, Mapping):
        req_ids = [
            item["finding_id"]
            for item in res_req.get("blocking_findings", ())
            if isinstance(item, Mapping) and isinstance(item.get("finding_id"), str)
        ]
        if req_ids:
            correction["required_blocking_resolutions"] = req_ids
    active_checks = attempt.active_evidence_checks()
    if active_checks:
        required_checks: list[dict[str, Any]] = []
        for check in active_checks:
            kind = check.get("kind")
            guide = _EVIDENCE_CHECK_FIELD_GUIDE.get(str(kind), {})
            entry: dict[str, Any] = {
                "check_id": check.get("check_id"),
                "kind": kind,
                **guide,
            }
            if kind == "comparable_sums" and "claim_refs" in check:
                entry["claim_refs_to_partition"] = list(check["claim_refs"])
            elif kind == "association" and "measured_pairs" in check:
                entry["measured_claim_refs_to_account_for"] = [
                    int(m["claim_ref"]) for m in check["measured_pairs"]
                ]
                if check.get("absent_adjacent_pairs"):
                    entry["absent_adjacent_pairs_input_only"] = check["absent_adjacent_pairs"]
            required_checks.append(entry)
        correction["required_evidence_checks"] = required_checks

    return {
        **base_payload,
        "critic_protocol_correction": correction,
    }


__all__ = [
    "build_critic_protocol_retry_payload",
    "build_ranking_comparison_cues",
    "critic_protocol_error",
    "critic_review_payload",
    "safe_critic_exception_summary",
]
