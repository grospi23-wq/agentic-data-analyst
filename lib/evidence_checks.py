"""Application-owned Critic review checks for comparable sums and Pearson associations.

Generates compact, digest-bound checks from current compiled claims, obligation references,
and trusted source frames. Row identities and validity masks stay strictly local; only
aggregate support facts, exact verified contracts, claim numbers, scopes, and text locations
enter the Critic payload.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from decimal import Decimal
from itertools import combinations
import json
import re
from typing import Any, Literal, get_args

import pandas as pd

from lib.frame_integrity import frame_digest
from lib.grouped_measurements import _key_part
from lib.measurements import (
    GroupedResult, MeasurementError, MeasurementResult, MeasurementSpec,
    Predicate, ScalarClaim, native, outcomes,
)
from schema import (
    AggregateClaim, AnalystOutput, AssertedInteraction, AssertedRatio,
    AssociationCheckResponse, ComparableSumsCheckResponse, EvidenceCheckResponse,
    InteractionMethod,
)

_CLAIM_REF = re.compile(r"(?<!\[)\[\[([1-9][0-9]{0,5})\]\](?!\])")
_MAX_DIFFERING_GROUPS_REPORTED = 10
_VALID_INTERACTION_METHODS = frozenset(get_args(InteractionMethod))

SupportStatus = Literal["identical", "different", "unverified"]
SignLabel = Literal["positive", "negative", "zero"]


def _group_key_label(columns: tuple[str, ...], key: tuple[Any, ...]) -> str:
    return ", ".join(
        f"{column} = {part.kind} {part.value!r}" if part is not None else f"{column} = missing"
        for column, part in zip(columns, key, strict=True)
    )


def _serialize_group_key(key: Sequence[Any]) -> list[dict[str, str] | None]:
    return [part.model_dump(mode="json") if part is not None else None for part in key]


def _canonical_group_key_token(serialized_key: Sequence[Mapping[str, Any] | None]) -> str:
    return json.dumps(list(serialized_key), sort_keys=True, separators=(",", ":"))


def _canonical_filters_json(filters: Sequence[Predicate]) -> list[str]:
    return sorted({pred.model_dump_json() for pred in filters})


def _exact_decimal(value: str | None) -> Decimal | None:
    if value is None:
        return None
    try:
        dec = Decimal(value)
    except Exception:
        return None
    return dec if dec.is_finite() else None


def _sign_of(value: str | None) -> SignLabel | None:
    dec = _exact_decimal(value)
    if dec is None:
        return None
    if dec > 0:
        return "positive"
    if dec < 0:
        return "negative"
    return "zero"


def _claim_text_locations(report: AnalystOutput, target_refs: set[int]) -> list[str]:
    """Identify report surfaces referencing any target claim number (narrative, hypothesis, limitations, obligations)."""
    locations: list[str] = []

    def add(loc: str) -> None:
        if loc not in locations:
            locations.append(loc)

    def refs_in(text: str) -> set[int]:
        return {int(m) for m in _CLAIM_REF.findall(text)}

    for idx, line in enumerate(report.final_report_markdown.splitlines()):
        if refs_in(line) & target_refs:
            add(f"final_report_markdown:line {idx + 1}")
    if refs_in(report.hypothesis_validation) & target_refs:
        add("hypothesis_validation")
    for idx, line in enumerate(report.material_limitations):
        if refs_in(line) & target_refs:
            add(f"material_limitations[{idx}]")
    for ob in report.obligations:
        if (set(ob.claim_refs) & target_refs) or (refs_in(ob.summary) & target_refs):
            add(f"obligation:{ob.obligation_id}")
    return locations


def _reduced_sum_filters(spec: MeasurementSpec) -> tuple[Predicate, ...]:
    """Drop only a redundant self-column not_missing predicate, preserving all cohort filters."""
    return tuple(
        pred for pred in spec.filters
        if not (pred.column == spec.column and pred.op == "not_missing")
    )


def _filters_key(filters: tuple[Predicate, ...]) -> tuple[str, ...]:
    return tuple(p.model_dump_json() for p in filters)


def _grouping_key(spec: MeasurementSpec) -> tuple[tuple[str, ...], str] | None:
    if spec.grouping is None:
        return None
    return (spec.grouping.columns, spec.grouping.missing)


def _claim_outcome_columns(spec: MeasurementSpec) -> list[str]:
    if spec.method == "pearson" and spec.column is not None and spec.second_column is not None:
        return sorted((spec.column, spec.second_column))
    if spec.method == "ratio_of_sums" and spec.numerator_column is not None and spec.denominator_column is not None:
        return [spec.numerator_column, spec.denominator_column]
    if spec.method == "event_rate" and spec.event is not None:
        return [spec.event.column]
    if spec.column is not None:
        return [spec.column]
    return []


def _interaction_claim_record(idx: int, claim: ScalarClaim) -> dict[str, Any] | None:
    """Summarize a defined substantive claim for strict interaction verification (never row_count or missingness)."""
    spec = claim.spec
    if not claim.result.defined or spec.method not in _VALID_INTERACTION_METHODS:
        return None
    outcome_cols = _claim_outcome_columns(spec)
    if not outcome_cols:
        return None
    record: dict[str, Any] = {
        "claim_ref": idx,
        "table": spec.table,
        "population": spec.population,
        "method": spec.method,
        "outcome_columns": outcome_cols,
        "filters": [p.model_dump(mode="json") for p in spec.filters],
        "filters_canonical": _canonical_filters_json(spec.filters),
        "grouping": (
            {"columns": list(spec.grouping.columns), "missing": spec.grouping.missing}
            if spec.grouping is not None
            else None
        ),
    }
    if spec.method == "ratio_of_sums":
        record["ratio_scale"] = spec.ratio_scale
        record["missing_policy"] = spec.missing_policy
    elif spec.method == "event_rate":
        record["event_canonical"] = spec.event.model_dump_json() if spec.event is not None else None
        record["denominator_policy"] = spec.denominator_policy

    if isinstance(claim.result, GroupedResult) and spec.grouping is not None:
        observed_keys = [_serialize_group_key(row.key) for row in claim.result.groups]
        observed_values = [row.measure.value for row in claim.result.groups]
        distinct_per_dim: dict[str, int] = {}
        for col_idx, col_name in enumerate(spec.grouping.columns):
            distinct_vals = {
                json.dumps(k[col_idx], sort_keys=True, separators=(",", ":"))
                for k in observed_keys
            }
            distinct_per_dim[col_name] = len(distinct_vals)
        record["observed_group_count"] = len(observed_keys)
        record["observed_group_keys"] = observed_keys
        record["observed_group_values"] = observed_values
        record["measured_value"] = None
        record["group_count"] = claim.result.group_count
        record["omitted_groups"] = claim.result.omitted_groups
        record["distinct_values_by_dimension"] = distinct_per_dim
    else:
        record["observed_group_count"] = 1
        record["observed_group_keys"] = []
        record["observed_group_values"] = []
        record["measured_value"] = claim.result.value if isinstance(claim.result, MeasurementResult) else None
        record["group_count"] = 1
        record["omitted_groups"] = 0
        record["distinct_values_by_dimension"] = {}
    return record


def _verified_frame(
    table: str,
    claim_indices: Sequence[int],
    report: AnalystOutput,
    ledger: Any,
    frames: Mapping[str, pd.DataFrame] | None,
) -> pd.DataFrame | None:
    """Return the trusted DataFrame only when present and matching current source fingerprints."""
    if frames is None or table not in frames:
        return None
    frame = frames[table]
    expected_fp = ledger.source_fingerprints.get(table)
    if not expected_fp or frame_digest(frame) != expected_fp:
        return None
    for idx in claim_indices:
        claim = report.claims[idx - 1]
        record = ledger.records.get(claim.evidence_id)
        if (
            record is None
            or record.attempt_id != ledger.attempt_id
            or record.fingerprint != expected_fp
            or record.table != table
        ):
            return None
    return frame


def _contributing_positions(
    spec: MeasurementSpec,
    claim: ScalarClaim,
    frame: pd.DataFrame,
) -> frozenset[int] | dict[tuple[Any, ...], frozenset[int]] | None:
    """Compute exact positional contributing rows using the measurement engine's filter, key, and null semantics."""
    if spec.column is None or spec.column not in frame.columns:
        return None
    try:
        selected_positions = list(range(len(frame)))
        if spec.filters:
            selection = None
            for pred in spec.filters:
                matches = pd.array(outcomes(frame, pred), dtype="boolean")
                selection = matches if selection is None else selection & matches
            assert selection is not None
            selection = selection.fillna(False)
            selected_positions = [pos for pos, keep in enumerate(selection.tolist()) if keep]

        col_series = frame[spec.column]
        if spec.grouping is None:
            valid_rows: set[int] = set()
            for pos in selected_positions:
                kind, _ = native(col_series.iloc[pos])
                if kind is not None:
                    valid_rows.add(pos)
            if isinstance(claim.result, MeasurementResult) and len(valid_rows) != claim.result.valid:
                return None
            return frozenset(valid_rows)

        group_cols = list(spec.grouping.columns)
        if any(col not in frame.columns for col in group_cols):
            return None
        group_rows: dict[tuple[Any, ...], set[int]] = defaultdict(set)
        all_keys: set[tuple[Any, ...]] = set()
        for pos in selected_positions:
            raw_vals = tuple(frame[col].iloc[pos] for col in group_cols)
            typed_key = tuple(_key_part(v) for v in raw_vals)
            if None in typed_key and spec.grouping.missing == "exclude":
                continue
            all_keys.add(typed_key)
            kind, _ = native(col_series.iloc[pos])
            if kind is not None:
                group_rows[typed_key].add(pos)
        for key in all_keys:
            group_rows.setdefault(key, set())
        if isinstance(claim.result, GroupedResult):
            total_valid = sum(len(rows) for rows in group_rows.values())
            if total_valid != claim.result.valid:
                return None
        return {key: frozenset(rows) for key, rows in group_rows.items()}
    except (MeasurementError, KeyError, TypeError, ValueError):
        return None


def _visible_group_keys(claim: ScalarClaim) -> set[tuple[Any, ...]]:
    if not isinstance(claim.result, GroupedResult):
        return set()
    return {row.key for row in (*claim.result.groups, *claim.result.comparison_groups)}


def _build_comparable_sums_checks(
    report: AnalystOutput,
    ledger: Any,
    frames: Mapping[str, pd.DataFrame] | None,
) -> list[dict[str, Any]]:
    """Group comparable sum claims and compute local row-membership comparisons."""
    sum_claims: list[tuple[int, ScalarClaim]] = [
        (idx, claim)
        for idx, claim in enumerate(report.claims, 1)
        if isinstance(claim, ScalarClaim)
        and claim.spec.method == "sum"
        and claim.spec.column is not None
        and claim.result.defined
    ]
    if len(sum_claims) < 2:
        return []

    buckets: dict[tuple[str, str, tuple[tuple[str, ...], str] | None], list[tuple[int, ScalarClaim]]] = defaultdict(list)
    for idx, claim in sum_claims:
        key = (claim.spec.table, claim.spec.population, _grouping_key(claim.spec))
        buckets[key].append((idx, claim))

    ratio_claims_by_table: dict[str, list[dict[str, Any]]] = defaultdict(list)
    interaction_candidates_by_table: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, claim in enumerate(report.claims, 1):
        if not isinstance(claim, ScalarClaim) or not claim.result.defined:
            continue
        spec = claim.spec
        if spec.method == "ratio_of_sums":
            ratio_claims_by_table[spec.table].append({
                "claim_ref": idx,
                "table": spec.table,
                "numerator_column": spec.numerator_column,
                "denominator_column": spec.denominator_column,
                "ratio_scale": spec.ratio_scale,
                "population": spec.population,
                "filters": [p.model_dump(mode="json") for p in spec.filters],
                "filters_canonical": _canonical_filters_json(spec.filters),
                "grouping": (
                    {"columns": list(spec.grouping.columns), "missing": spec.grouping.missing}
                    if spec.grouping is not None
                    else None
                ),
                "missing_policy": spec.missing_policy,
            })
        rec = _interaction_claim_record(idx, claim)
        if rec is not None and (spec.grouping is not None or spec.filters):
            interaction_candidates_by_table[spec.table].append(rec)

    missingness_by_table_col: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for idx, claim in enumerate(report.claims, 1):
        if isinstance(claim, ScalarClaim) and claim.spec.method in {"missing_count", "missing_percent", "nonmissing_count"}:
            if claim.spec.column is not None:
                missingness_by_table_col[(claim.spec.table, claim.spec.population, claim.spec.column)].append(idx)
        elif isinstance(claim, AggregateClaim) and claim.missing_column is not None:
            missingness_by_table_col[(claim.table, claim.population, claim.missing_column)].append(idx)

    raw_checks: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    for (table, population, grp_key), items in sorted(buckets.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or ((), ""))):
        if len(items) < 2:
            continue

        parent = list(range(len(items)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        exact_f = [_filters_key(c.spec.filters) for _, c in items]
        reduced_f = [_filters_key(_reduced_sum_filters(c.spec)) for _, c in items]
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if exact_f[i] == exact_f[j] or reduced_f[i] == reduced_f[j]:
                    union(i, j)

        components: dict[int, list[tuple[int, ScalarClaim]]] = defaultdict(list)
        for i, item in enumerate(items):
            components[find(i)].append(item)

        for comp in components.values():
            distinct_cols = {c.spec.column for _, c in comp if c.spec.column is not None}
            if len(distinct_cols) < 2:
                continue
            comp.sort(key=lambda pair: pair[0])
            claim_refs = [idx for idx, _ in comp]
            frame = _verified_frame(table, claim_refs, report, ledger, frames)

            positions_by_claim: dict[int, frozenset[int] | dict[tuple[Any, ...], frozenset[int]] | None] = {}
            if frame is not None:
                for idx, claim in comp:
                    positions_by_claim[idx] = _contributing_positions(claim.spec, claim, frame)
            else:
                for idx, _ in comp:
                    positions_by_claim[idx] = None

            pair_support: list[dict[str, Any]] = []
            overall_statuses: set[SupportStatus] = set()

            for (idx_a, claim_a), (idx_b, claim_b) in combinations(comp, 2):
                if claim_a.spec.column == claim_b.spec.column:
                    continue
                pos_a = positions_by_claim[idx_a]
                pos_b = positions_by_claim[idx_b]
                entry: dict[str, Any] = {
                    "claims": [idx_a, idx_b],
                    "columns": [claim_a.spec.column, claim_b.spec.column],
                }
                if pos_a is None or pos_b is None:
                    status: SupportStatus = "unverified"
                    entry["support"] = status
                elif grp_key is None:
                    assert isinstance(pos_a, frozenset) and isinstance(pos_b, frozenset)
                    shared = len(pos_a & pos_b)
                    only_a = len(pos_a - pos_b)
                    only_b = len(pos_b - pos_a)
                    status = "identical" if (only_a == 0 and only_b == 0) else "different"
                    entry.update({
                        "support": status,
                        "valid_counts": [len(pos_a), len(pos_b)],
                        "shared_valid_rows": shared,
                        "only_in_first": only_a,
                        "only_in_second": only_b,
                    })
                else:
                    assert isinstance(pos_a, dict) and isinstance(pos_b, dict)
                    all_keys = sorted(
                        set(pos_a.keys()) | set(pos_b.keys()),
                        key=lambda k: tuple(p.model_dump_json() if p else "" for p in k),
                    )
                    visible_keys = _visible_group_keys(claim_a) | _visible_group_keys(claim_b)
                    valid_a = valid_b = shared = only_a = only_b = 0
                    diff_groups: list[dict[str, Any]] = []
                    omitted_diff = 0
                    for gkey in all_keys:
                        sa = pos_a.get(gkey, frozenset())
                        sb = pos_b.get(gkey, frozenset())
                        valid_a += len(sa)
                        valid_b += len(sb)
                        sh = len(sa & sb)
                        oa = len(sa - sb)
                        ob = len(sb - sa)
                        shared += sh
                        only_a += oa
                        only_b += ob
                        if oa > 0 or ob > 0:
                            if gkey in visible_keys and len(diff_groups) < _MAX_DIFFERING_GROUPS_REPORTED:
                                diff_groups.append({
                                    "group": _group_key_label(grp_key[0], gkey),
                                    "valid_counts": [len(sa), len(sb)],
                                    "shared_valid_rows": sh,
                                    "only_in_first": oa,
                                    "only_in_second": ob,
                                })
                            else:
                                omitted_diff += 1
                    status = "identical" if (only_a == 0 and only_b == 0) else "different"
                    entry.update({
                        "support": status,
                        "valid_counts": [valid_a, valid_b],
                        "shared_valid_rows": shared,
                        "only_in_first": only_a,
                        "only_in_second": only_b,
                    })
                    if diff_groups:
                        entry["differing_groups"] = diff_groups
                    if omitted_diff:
                        entry["omitted_differing_groups"] = omitted_diff

                overall_statuses.add(status)
                pair_support.append(entry)

            if "unverified" in overall_statuses:
                overall_support: SupportStatus = "unverified"
            elif "different" in overall_statuses:
                overall_support = "different"
            else:
                overall_support = "identical"

            # Record full contracts of all defined ratio_of_sums claims on this table.
            verified_ratios = list(ratio_claims_by_table.get(table, ()))
            # Only substantive claims measuring outcome columns related to these sums can back a sum interaction.
            candidate_interactions = [
                rec for rec in interaction_candidates_by_table.get(table, ())
                if set(rec["outcome_columns"]).issubset(distinct_cols)
            ]

            related_missing = sorted({
                m_idx
                for col in distinct_cols
                for m_idx in missingness_by_table_col.get((table, population, col), ())
            })
            locations = _claim_text_locations(report, set(claim_refs) | set(related_missing))

            canonical_filters = sorted(
                {p.describe() for _, c in comp for p in c.spec.filters}
            )
            check_body: dict[str, Any] = {
                "kind": "comparable_sums",
                "table": table,
                "population": population,
                "filters": canonical_filters,
                "grouping": (
                    {"columns": list(grp_key[0]), "missing": grp_key[1]}
                    if grp_key is not None
                    else None
                ),
                "claim_refs": claim_refs,
                "columns_by_claim": {str(idx): c.spec.column for idx, c in comp},
                "overall_support": overall_support,
                "pair_support": pair_support,
                "verified_ratios": verified_ratios,
                "candidate_interaction_claims": candidate_interactions,
                "related_missingness_claim_refs": related_missing,
                "text_locations": locations,
                "scope_note": (
                    "Inspect narrative, hypothesis_validation, material_limitations, and obligation summaries, "
                    "including scope statements that cite only missing counts or refer back to the comparison. "
                    "Every asserted ratio/margin must match an exact verified ratio_of_sums contract."
                ),
            }
            sort_key = (table, population, tuple(canonical_filters), grp_key or ((), ""), tuple(claim_refs))
            raw_checks.append((sort_key, check_body))

    raw_checks.sort(key=lambda item: item[0])
    return [body for _, body in raw_checks]


def _build_association_checks(report: AnalystOutput) -> list[dict[str, Any]]:
    """Group defined Pearson claims by scope and summarize measured pairs, typed group signs, and interaction candidates."""
    pearson_claims: list[tuple[int, ScalarClaim]] = [
        (idx, claim)
        for idx, claim in enumerate(report.claims, 1)
        if isinstance(claim, ScalarClaim)
        and claim.spec.method == "pearson"
        and claim.spec.column is not None
        and claim.spec.second_column is not None
        and claim.result.defined
    ]
    if not pearson_claims:
        return []

    # Candidate interaction claims for Pearson associations: ONLY defined grouped or filtered Pearson claims
    # (never row_count or unrelated grouped sums!).
    pearson_interaction_candidates_by_table: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, claim in pearson_claims:
        if claim.spec.grouping is not None or claim.spec.filters:
            rec = _interaction_claim_record(idx, claim)
            if rec is not None:
                pearson_interaction_candidates_by_table[claim.spec.table].append(rec)

    buckets: dict[
        tuple[str, str, tuple[str, ...], tuple[tuple[str, ...], str] | None],
        list[tuple[int, ScalarClaim]],
    ] = defaultdict(list)
    for idx, claim in pearson_claims:
        key = (
            claim.spec.table,
            claim.spec.population,
            _filters_key(claim.spec.filters),
            _grouping_key(claim.spec),
        )
        buckets[key].append((idx, claim))

    checks: list[dict[str, Any]] = []
    for (table, population, _fk, grp_key), items in sorted(
        buckets.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3] or ((), ""))
    ):
        items.sort(key=lambda pair: pair[0])
        claim_refs = [idx for idx, _ in items]
        measured_pairs: list[dict[str, Any]] = []
        measured_unordered: set[tuple[str, str]] = set()
        adjacency: dict[str, set[str]] = defaultdict(set)

        for idx, claim in items:
            assert claim.spec.column is not None and claim.spec.second_column is not None
            left, right = sorted((claim.spec.column, claim.spec.second_column))
            measured_unordered.add((left, right))
            adjacency[left].add(right)
            adjacency[right].add(left)

            pair_info: dict[str, Any] = {
                "claim_ref": idx,
                "columns": [left, right],
            }
            if isinstance(claim.result, MeasurementResult):
                pair_info["sign"] = _sign_of(claim.result.value)
                pair_info["paired_observations"] = claim.result.valid
            elif isinstance(claim.result, GroupedResult) and claim.spec.grouping is not None:
                g_signs: list[dict[str, Any]] = []
                for row in claim.result.groups:
                    s = _sign_of(row.measure.value)
                    g_signs.append({
                        "group_key": _serialize_group_key(row.key),
                        "group_label": _group_key_label(claim.spec.grouping.columns, row.key),
                        "sign": s,
                        "paired_observations": row.measure.valid,
                    })
                pair_info["group_count"] = claim.result.group_count
                pair_info["omitted_groups"] = claim.result.omitted_groups
                pair_info["missing_key_rows"] = claim.result.missing_key_rows
                pair_info["group_signs"] = g_signs
            measured_pairs.append(pair_info)

        absent_adjacent: set[tuple[str, str]] = set()
        for mid, neighbors in adjacency.items():
            for a, b in combinations(sorted(neighbors), 2):
                if (a, b) not in measured_unordered:
                    absent_adjacent.add((a, b))

        # Only Pearson interaction candidates measuring one of this check's pairs on this table.
        candidate_interactions = [
            rec for rec in pearson_interaction_candidates_by_table.get(table, ())
            if tuple(rec["outcome_columns"]) in measured_unordered
        ]

        first_filters = [p.describe() for p in items[0][1].spec.filters]
        checks.append({
            "kind": "association",
            "table": table,
            "population": population,
            "filters": first_filters,
            "grouping": (
                {"columns": list(grp_key[0]), "missing": grp_key[1]}
                if grp_key is not None
                else None
            ),
            "claim_refs": claim_refs,
            "measured_pairs": measured_pairs,
            "absent_adjacent_pairs": [[a, b] for a, b in sorted(absent_adjacent)],
            "candidate_interaction_claims": candidate_interactions,
            "text_locations": _claim_text_locations(report, set(claim_refs)),
            "scope_note": (
                "Inspect narrative, hypothesis_validation, material_limitations, and obligation summaries. "
                "Two adjacent correlations never establish the unmeasured third pair. "
                "Use direction='zero' ONLY when prose asserts a mathematically exact zero correlation "
                "(measured sign='zero'); use direction='unspecified' for negligible, near-zero, or "
                "non-directional wording on a nonzero coefficient. "
                "For grouped Pearson claims, bind each asserted direction to exact typed group_keys "
                "(group_scope='specific_groups') or 'all_groups' only when every group shares that sign."
            ),
        })

    return checks


def build_evidence_checks(
    report: AnalystOutput | None,
    ledger: Any,
    frames: Mapping[str, pd.DataFrame] | None = None,
) -> list[dict[str, Any]]:
    """Generate ordered, application-owned review checks with stable EC1..ECn IDs."""
    if report is None or not report.claims:
        return []
    checks = [
        *_build_comparable_sums_checks(report, ledger, frames),
        *_build_association_checks(report),
    ]
    return [
        {"check_id": f"EC{idx}", **check}
        for idx, check in enumerate(checks, 1)
    ]


def _verify_asserted_ratio(
    cid: str,
    ar: AssertedRatio,
    check: Mapping[str, Any],
) -> str | None:
    """Verify an asserted ratio/margin against the exact verified ratio_of_sums contract."""
    if ar.claim_ref is None:
        return (
            f"Evidence check {cid} failed: asserted ratio ({ar.numerator_column}/{ar.denominator_column}, "
            f"{ar.ratio_scale}) lacks a supporting verified ratio_of_sums claim. "
            "Measure it with measure_table(method='ratio_of_sums')."
        )
    by_ref: dict[int, Mapping[str, Any]] = {
        int(item["claim_ref"]): item for item in check.get("verified_ratios", ())
    }
    actual = by_ref.get(ar.claim_ref)
    if actual is None:
        return (
            f"Evidence check {cid} failed: claim {ar.claim_ref} is not a verified defined ratio_of_sums "
            f"claim on table {check['table']!r}."
        )
    mismatches: list[str] = []
    if actual["numerator_column"] != ar.numerator_column:
        mismatches.append(
            f"numerator_column (asserted {ar.numerator_column!r} vs measured {actual['numerator_column']!r})"
        )
    if actual["denominator_column"] != ar.denominator_column:
        mismatches.append(
            f"denominator_column (asserted {ar.denominator_column!r} vs measured {actual['denominator_column']!r})"
        )
    if actual["ratio_scale"] != ar.ratio_scale:
        mismatches.append(f"ratio_scale (asserted {ar.ratio_scale!r} vs measured {actual['ratio_scale']!r})")
    if actual["population"] != ar.population:
        mismatches.append(f"population (asserted {ar.population!r} vs measured {actual['population']!r})")
    expected_filters = _canonical_filters_json(ar.filters)
    if actual["filters_canonical"] != expected_filters:
        mismatches.append("filters")
    expected_grouping = (
        {"columns": list(ar.grouping_columns), "missing": ar.grouping_missing}
        if ar.grouping_columns
        else None
    )
    if actual["grouping"] != expected_grouping:
        mismatches.append("grouping")
    if actual["missing_policy"] != ar.missing_policy:
        mismatches.append(
            f"missing_policy (asserted {ar.missing_policy!r} vs measured {actual['missing_policy']!r})"
        )
    if mismatches:
        return (
            f"Evidence check {cid} failed: asserted ratio ({ar.numerator_column}/{ar.denominator_column}) "
            f"does not match verified ratio_of_sums claim {ar.claim_ref} on {', '.join(mismatches)}. "
            "Measure the exact asserted ratio with measure_table(method='ratio_of_sums') or remove the assertion."
        )
    return None


def _verify_asserted_interaction(
    cid: str,
    inter: AssertedInteraction,
    check: Mapping[str, Any],
    *,
    allowed_outcome_pairs: set[tuple[str, str]] | None = None,
    allowed_sum_columns: set[str] | None = None,
) -> str | None:
    """Verify an asserted interaction against actual substantive measurements across dimensions & comparable populations."""
    if not inter.claim_refs:
        return (
            f"Evidence check {cid} failed: asserted {inter.method} interaction on "
            f"{inter.outcome_columns} across {inter.dimensions} has no supporting measurement claim."
        )

    # Scope-bind the asserted interaction to this check's measured domain.
    if allowed_outcome_pairs is not None:
        if inter.method != "pearson" or tuple(sorted(inter.outcome_columns)) not in allowed_outcome_pairs:
            return (
                f"Evidence check {cid} failed: association check interaction must measure a checked Pearson "
                f"pair (got {inter.method} on {inter.outcome_columns})."
            )
    if allowed_sum_columns is not None:
        if not set(inter.outcome_columns).issubset(allowed_sum_columns):
            return (
                f"Evidence check {cid} failed: interaction outcome columns {inter.outcome_columns} "
                "are outside this check's compared sum columns."
            )

    candidates_by_ref: dict[int, Mapping[str, Any]] = {
        int(item["claim_ref"]): item for item in check.get("candidate_interaction_claims", ())
    }
    cited: list[Mapping[str, Any]] = []
    for ref in inter.claim_refs:
        rec = candidates_by_ref.get(ref)
        if rec is None:
            return (
                f"Evidence check {cid} failed: claim {ref} is not a valid stratified/grouped substantive "
                f"measurement for an interaction on table {check['table']!r} "
                "(row_count, missingness, ungrouped claims, and unrelated measures cannot establish an interaction)."
            )
        cited.append(rec)

    expected_outcomes = (
        sorted(inter.outcome_columns) if inter.method == "pearson" else list(inter.outcome_columns)
    )
    for rec in cited:
        ref = rec["claim_ref"]
        if rec["method"] != inter.method:
            return (
                f"Evidence check {cid} failed: claim {ref} measures {rec['method']!r}, "
                f"not asserted interaction method {inter.method!r}."
            )
        if rec["population"] != inter.population:
            return (
                f"Evidence check {cid} failed: claim {ref} uses population {rec['population']!r}, "
                f"not asserted population {inter.population!r}."
            )
        if rec["outcome_columns"] != expected_outcomes:
            return (
                f"Evidence check {cid} failed: claim {ref} measures {rec['outcome_columns']}, "
                f"not asserted outcome {expected_outcomes}."
            )

    # All cited claims must share identical scale/policy/event/grouping comparability contracts.
    first = cited[0]
    for rec in cited[1:]:
        for field in ("ratio_scale", "missing_policy", "event_canonical", "denominator_policy", "grouping"):
            if rec.get(field) != first.get(field):
                return (
                    f"Evidence check {cid} failed: interaction claims {first['claim_ref']} and {rec['claim_ref']} "
                    f"do not share comparable {field}."
                )

    grouping = first.get("grouping")
    grouped_cols = list(grouping["columns"]) if grouping is not None else []
    grouped_col_set = set(grouped_cols)
    dim_set = set(inter.dimensions)

    def _check_cross_dimension_coverage(observed_tuples: set[tuple[str, ...]]) -> str | None:
        if len(inter.dimensions) < 2:
            return None
        for i, d1 in enumerate(inter.dimensions):
            for j, d2 in enumerate(inter.dimensions):
                if i == j:
                    continue
                by_d1: dict[str, set[str]] = defaultdict(set)
                for tup in observed_tuples:
                    by_d1[tup[i]].add(tup[j])
                strata_with_variation = sum(1 for vals in by_d1.values() if len(vals) >= 2)
                if strata_with_variation < 2:
                    return (
                        f"Evidence check {cid} failed: interaction dimensions ({d1!r}, {d2!r}) are not "
                        f"jointly observed across comparable strata (need at least two strata of {d1!r} "
                        f"each observing at least two values of {d2!r})."
                    )
        return None

    def _check_verified_value_variation(
        comparable_strata_values: Mapping[tuple[str, ...], list[str | None]],
    ) -> str | None:
        observed_labels: list[str] = []
        for values in comparable_strata_values.values():
            distinct: set[Decimal] = set()
            for val in values:
                dec = _exact_decimal(val)
                if dec is not None:
                    distinct.add(dec)
                    if val is not None and val not in observed_labels:
                        observed_labels.append(val)
            if len(distinct) >= 2:
                return None
        summary = ", ".join(repr(v) for v in observed_labels) if observed_labels else "unavailable"
        return (
            f"Evidence check {cid} failed: asserted {inter.method} interaction on {inter.outcome_columns} "
            f"across {inter.dimensions} asserts variation, but comparable verified values in claim(s) "
            f"{list(inter.claim_refs)} are identical ({summary}). Remove the unsupported difference "
            "assertion or describe the equal values truthfully without asserting an interaction."
        )

    non_dim_indices = [idx for idx, col in enumerate(grouped_cols) if col not in dim_set]

    if len(cited) == 1:
        if grouping is None:
            return (
                f"Evidence check {cid} failed: single ungrouped claim {first['claim_ref']} cannot establish "
                f"an interaction across {inter.dimensions}."
            )
        missing_dims = [d for d in inter.dimensions if d not in grouped_col_set]
        if missing_dims:
            return (
                f"Evidence check {cid} failed: claim {first['claim_ref']} is not grouped by asserted "
                f"interaction dimension(s): {', '.join(missing_dims)}."
            )
        if first.get("observed_group_count", 0) < 2:
            return (
                f"Evidence check {cid} failed: claim {first['claim_ref']} observes fewer than two groups "
                "and cannot establish an interaction."
            )
        distinct_by_dim = first.get("distinct_values_by_dimension", {})
        for d in inter.dimensions:
            if distinct_by_dim.get(d, 0) < 2:
                return (
                    f"Evidence check {cid} failed: claim {first['claim_ref']} observes fewer than two distinct "
                    f"values along interaction dimension {d!r}."
                )
        keys = first.get("observed_group_keys", ())
        vals = first.get("observed_group_values", ())
        if len(vals) != len(keys):
            return (
                f"Evidence check {cid} failed: claim {first['claim_ref']} is missing verified group values "
                "required to verify an asserted interaction."
            )
        if len(inter.dimensions) >= 2:
            col_pos = {col: idx for idx, col in enumerate(grouped_cols)}
            observed_tuples = {
                tuple(
                    json.dumps(gkey[col_pos[d]], sort_keys=True, separators=(",", ":"))
                    for d in inter.dimensions
                )
                for gkey in keys
            }
            cross_err = _check_cross_dimension_coverage(observed_tuples)
            if cross_err is not None:
                return cross_err
        comparable_values: dict[tuple[str, ...], list[str | None]] = defaultdict(list)
        for gkey, val in zip(keys, vals, strict=True):
            non_dim_key = tuple(
                json.dumps(gkey[i], sort_keys=True, separators=(",", ":"))
                for i in non_dim_indices
            )
            comparable_values[non_dim_key].append(val)
        return _check_verified_value_variation(comparable_values)

    # Multiple cohort claims: must share identical base filters (outside asserted dimensions) and
    # cover every non-grouped asserted dimension via >= 2 distinct equality strata.
    base_filter_sets: list[list[str]] = []
    dim_strata: dict[str, set[str]] = {d: set() for d in inter.dimensions if d not in grouped_col_set}
    cohort_signatures: set[str] = set()
    observed_tuples: set[tuple[str, ...]] = set()
    comparable_values_multi: dict[tuple[str, ...], list[str | None]] = defaultdict(list)
    col_pos = {col: idx for idx, col in enumerate(grouped_cols)}

    for rec in cited:
        base_f: list[str] = []
        dim_preds_this_claim: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for pred_dict in rec.get("filters", ()):
            col = pred_dict.get("column")
            if col in dim_set and col not in grouped_col_set:
                dim_preds_this_claim[str(col)].append(pred_dict)
            else:
                base_f.append(json.dumps(pred_dict, sort_keys=True, separators=(",", ":")))
        base_f.sort()
        base_filter_sets.append(base_f)

        sig_parts: list[tuple[str, str]] = []
        filtered_val_by_dim: dict[str, str] = {}
        for d in sorted(dim_strata):
            preds = dim_preds_this_claim.get(d, ())
            if len(preds) != 1 or preds[0].get("op") != "eq" or len(preds[0].get("operands", ())) != 1:
                return (
                    f"Evidence check {cid} failed: claim {rec['claim_ref']} must isolate a single equality stratum "
                    f"on interaction dimension {d!r} to compare comparable cohorts."
                )
            operand_token = json.dumps(preds[0]["operands"][0], sort_keys=True, separators=(",", ":"))
            dim_strata[d].add(operand_token)
            filtered_val_by_dim[d] = operand_token
            sig_parts.append((d, operand_token))
        cohort_signatures.add(json.dumps(sig_parts, sort_keys=True, separators=(",", ":")))
        if grouping is None:
            observed_tuples.add(tuple(filtered_val_by_dim[d] for d in inter.dimensions))
            comparable_values_multi[()].append(rec.get("measured_value"))
        else:
            rec_keys = rec.get("observed_group_keys", ())
            rec_vals = rec.get("observed_group_values", ())
            if len(rec_vals) != len(rec_keys):
                return (
                    f"Evidence check {cid} failed: claim {rec['claim_ref']} is missing verified group values "
                    "required to verify an asserted interaction."
                )
            for gkey, val in zip(rec_keys, rec_vals, strict=True):
                observed_tuples.add(tuple(
                    json.dumps(gkey[col_pos[d]], sort_keys=True, separators=(",", ":"))
                    if d in grouped_col_set
                    else filtered_val_by_dim[d]
                    for d in inter.dimensions
                ))
                non_dim_key = tuple(
                    json.dumps(gkey[i], sort_keys=True, separators=(",", ":"))
                    for i in non_dim_indices
                )
                comparable_values_multi[non_dim_key].append(val)

    if any(bf != base_filter_sets[0] for bf in base_filter_sets[1:]):
        return (
            f"Evidence check {cid} failed: interaction claims do not share identical base population filters."
        )
    if len(cohort_signatures) < 2:
        return (
            f"Evidence check {cid} failed: interaction claims must compare at least two distinct strata."
        )
    for d in inter.dimensions:
        if d in grouped_col_set:
            if any(rec.get("distinct_values_by_dimension", {}).get(d, 0) < 2 for rec in cited):
                return (
                    f"Evidence check {cid} failed: grouped interaction dimension {d!r} has fewer than two "
                    "distinct observed values in a cited cohort."
                )
        elif len(dim_strata[d]) < 2:
            return (
                f"Evidence check {cid} failed: interaction claims observe fewer than two distinct strata "
                f"along dimension {d!r}."
            )
    cross_err = _check_cross_dimension_coverage(observed_tuples)
    if cross_err is not None:
        return cross_err
    return _check_verified_value_variation(comparable_values_multi)


def _check_comparable_sums_substantive(
    cid: str,
    check: Mapping[str, Any],
    resp: ComparableSumsCheckResponse,
) -> str | None:
    """Validate substantive comparable_sums claims against measured row support, ratios, and interactions."""
    pair_map: dict[tuple[int, int], Mapping[str, Any]] = {
        (min(int(p["claims"][0]), int(p["claims"][1])), max(int(p["claims"][0]), int(p["claims"][1]))): p
        for p in check["pair_support"]
    }
    col_by_claim = check.get("columns_by_claim", {})
    for a, b in combinations(sorted(resp.paired_claim_refs), 2):
        if col_by_claim.get(str(a)) == col_by_claim.get(str(b)):
            continue
        pair_fact = pair_map.get((a, b))
        if pair_fact is None or pair_fact.get("support") != "identical":
            support = pair_fact.get("support") if pair_fact is not None else "unverified"
            detail = ""
            if pair_fact is not None and "valid_counts" in pair_fact:
                va, vb = pair_fact["valid_counts"]
                shared = pair_fact["shared_valid_rows"]
                detail = f" (valid counts {va} vs {vb}, shared rows {shared})"
            return (
                f"Evidence check {cid} failed: claims {a} and {b} are described as paired/same-row, "
                f"but measured row support is {support}{detail}. Measure both amounts on verified "
                "identical rows (ratio_of_sums or matching not_missing filters) or revise text to state "
                "separate coverage explicitly."
            )

    if resp.asserts_margin and not resp.asserted_ratios:
        return (
            f"Evidence check {cid} failed: asserts_margin=True requires explicit asserted_ratios entries "
            "bound to exact verified ratio_of_sums contracts (numerator, denominator, scale, population, "
            "filters, grouping, missing_policy, claim_ref)."
        )
    for ar in resp.asserted_ratios:
        ratio_err = _verify_asserted_ratio(cid, ar, check)
        if ratio_err is not None:
            return ratio_err

    if resp.asserts_interaction and not resp.asserted_interactions:
        return (
            f"Evidence check {cid} failed: asserts_interaction=True requires explicit "
            "asserted_interactions entries bound to actual stratified/grouped measurements."
        )
    sum_cols = set(col_by_claim.values())
    for inter in resp.asserted_interactions:
        inter_err = _verify_asserted_interaction(cid, inter, check, allowed_sum_columns=sum_cols)
        if inter_err is not None:
            return inter_err

    if not resp.recommendation_respects_scope:
        return (
            f"Evidence check {cid} failed: report interpretation or recommendation does not respect "
            "the verified row-support scope of the comparable sums."
        )
    return None


def _check_association_substantive(
    cid: str,
    check: Mapping[str, Any],
    resp: AssociationCheckResponse,
) -> tuple[str | None, set[int]]:
    """Validate substantive association verdicts and return (error_or_None, covered_claim_refs)."""
    if resp.missing_pairs:
        formatted = ", ".join(f"({a}, {b})" for a, b in resp.missing_pairs)
        return (
            f"Evidence check {cid} failed: report asserts association(s) without a matching defined "
            f"Pearson claim at the stated scope: {formatted}. Measure each missing pair with "
            "measure_table(method='pearson') or remove the unsupported association."
        ), set()

    is_grouped = check.get("grouping") is not None
    grouping_cols = tuple(check["grouping"]["columns"]) if is_grouped else ()
    measured_by_ref: dict[int, Mapping[str, Any]] = {
        int(item["claim_ref"]): item for item in check["measured_pairs"]
    }
    allowed_pairs: set[tuple[str, str]] = {
        tuple(item["columns"]) for item in check["measured_pairs"]
    }
    covered_refs: set[int] = set()

    for assoc in resp.asserted_associations:
        pair = tuple(sorted(assoc.columns))
        if not assoc.claim_refs:
            return (
                f"Evidence check {cid} failed: asserted association ({pair[0]}, {pair[1]}) "
                "lacks a supporting Pearson claim reference at the stated scope."
            ), covered_refs
        if not is_grouped and assoc.group_scope != "ungrouped":
            return (
                f"Evidence check {cid} failed: ungrouped Pearson check requires group_scope='ungrouped' "
                f"(got {assoc.group_scope!r})."
            ), covered_refs
        if is_grouped and assoc.group_scope == "ungrouped":
            return (
                f"Evidence check {cid} failed: grouped Pearson check for ({pair[0]}, {pair[1]}) requires "
                "group_scope='specific_groups' with exact typed group_keys or group_scope='all_groups'."
            ), covered_refs
        for ref in assoc.claim_refs:
            measured = measured_by_ref.get(ref)
            if measured is None:
                return (
                    f"Evidence check {cid} failed: claim {ref} is not a defined Pearson claim "
                    "at this check's scope."
                ), covered_refs
            measured_pair = tuple(measured["columns"])
            if measured_pair != pair:
                return (
                    f"Evidence check {cid} failed: asserted association ({pair[0]}, {pair[1]}) "
                    f"is not established by claim {ref}, which measures ({measured_pair[0]}, {measured_pair[1]}). "
                    "Measure the asserted pair directly with measure_table(method='pearson') or remove the claim."
                ), covered_refs
            if not is_grouped:
                if assoc.direction != "unspecified":
                    actual_sign = measured["sign"]
                    if assoc.direction != actual_sign:
                        hint = (
                            " Use direction='zero' only for mathematically exact zero (sign='zero'); "
                            "use 'unspecified' for negligible or near-zero prose on a nonzero coefficient."
                            if assoc.direction == "zero" and actual_sign in {"positive", "negative"}
                            else ""
                        )
                        return (
                            f"Evidence check {cid} failed: asserted direction {assoc.direction!r} for "
                            f"({pair[0]}, {pair[1]}) contradicts measured Pearson sign {actual_sign!r} in claim {ref}.{hint}"
                        ), covered_refs
            else:
                group_entries = measured.get("group_signs", ())
                by_key_token: dict[str, Mapping[str, Any]] = {
                    _canonical_group_key_token(entry["group_key"]): entry
                    for entry in group_entries
                }
                if assoc.group_scope == "specific_groups":
                    seen_tokens: set[str] = set()
                    for raw_key in assoc.group_keys:
                        if len(raw_key) != len(grouping_cols):
                            return (
                                f"Evidence check {cid} failed: asserted group key length ({len(raw_key)}) "
                                f"does not match grouping columns {list(grouping_cols)}."
                            ), covered_refs
                        serialized = _serialize_group_key(raw_key)
                        token = _canonical_group_key_token(serialized)
                        if token in seen_tokens:
                            return (
                                f"Evidence check {cid} failed: duplicate typed group key in group_keys "
                                f"for ({pair[0]}, {pair[1]})."
                            ), covered_refs
                        seen_tokens.add(token)
                        g_entry = by_key_token.get(token)
                        if g_entry is None:
                            label = _group_key_label(grouping_cols, tuple(raw_key))
                            return (
                                f"Evidence check {cid} failed: asserted group ({label}) for "
                                f"({pair[0]}, {pair[1]}) is absent from measured grouped Pearson claim {ref}."
                            ), covered_refs
                        if assoc.direction != "unspecified" and g_entry["sign"] != assoc.direction:
                            actual_sign = g_entry["sign"] or "undefined"
                            return (
                                f"Evidence check {cid} failed: asserted direction {assoc.direction!r} for "
                                f"({pair[0]}, {pair[1]}) in group ({g_entry['group_label']}) contradicts "
                                f"measured Pearson sign {actual_sign!r} in claim {ref}."
                            ), covered_refs
                else:  # assoc.group_scope == "all_groups"
                    if not group_entries:
                        return (
                            f"Evidence check {cid} failed: grouped Pearson claim {ref} has no measured groups "
                            "to support an all_groups assertion."
                        ), covered_refs
                    omitted = int(measured.get("omitted_groups", 0))
                    if assoc.direction != "unspecified" and omitted > 0:
                        return (
                            f"Evidence check {cid} failed: cannot verify an all_groups direction "
                            f"{assoc.direction!r} for ({pair[0]}, {pair[1]}) because claim {ref} omits "
                            f"{omitted} group(s)."
                        ), covered_refs
                    if assoc.direction != "unspecified":
                        for g_entry in group_entries:
                            if g_entry["sign"] != assoc.direction:
                                actual_sign = g_entry["sign"] or "undefined"
                                return (
                                    f"Evidence check {cid} failed: asserted all_groups direction "
                                    f"{assoc.direction!r} for ({pair[0]}, {pair[1]}) is contradicted by "
                                    f"group ({g_entry['group_label']}) with measured sign "
                                    f"{actual_sign!r} in claim {ref}."
                                ), covered_refs
            covered_refs.add(ref)

    if resp.asserts_interaction and not resp.asserted_interactions:
        return (
            f"Evidence check {cid} failed: asserts_interaction=True requires explicit "
            "asserted_interactions entries bound to actual stratified/grouped Pearson measurements."
        ), covered_refs
    for inter in resp.asserted_interactions:
        inter_err = _verify_asserted_interaction(cid, inter, check, allowed_outcome_pairs=allowed_pairs)
        if inter_err is not None:
            return inter_err, covered_refs
    return None, covered_refs


def classify_evidence_check_responses(
    checks: Sequence[Mapping[str, Any]],
    responses: Sequence[EvidenceCheckResponse],
) -> tuple[Literal["ok", "protocol", "substantive"], str | None]:
    """Classify Critic evidence-check responses without string matching.

    Substantive contradictions ALWAYS take precedence over pure protocol faults, even within
    the same response (e.g. falsely paired sums plus an unclassified claim). Pure protocol
    messages include only trusted application-owned identifiers.
    """
    if not checks:
        if responses:
            return (
                "protocol",
                "Critic review returned unexpected evidence_check_responses when no evidence checks apply.",
            )
        return "ok", None

    expected_ids: list[str] = []
    checks_by_id: dict[str, Mapping[str, Any]] = {}
    for check in checks:
        cid = check.get("check_id")
        if not isinstance(cid, str) or not cid.strip() or cid in checks_by_id:
            return "substantive", "Application evidence checks contain invalid or duplicate check IDs."
        expected_ids.append(cid)
        checks_by_id[cid] = check

    # Pass 1: check substantive contradictions across EVERY matching response first.
    covered_by_id: dict[str, set[int]] = {}
    for resp in responses:
        check = checks_by_id.get(resp.check_id)
        if check is None or resp.kind != check.get("kind"):
            continue
        if isinstance(resp, ComparableSumsCheckResponse):
            sub_err = _check_comparable_sums_substantive(resp.check_id, check, resp)
            if sub_err is not None:
                return "substantive", sub_err
        elif isinstance(resp, AssociationCheckResponse):
            sub_err, covered_refs = _check_association_substantive(resp.check_id, check, resp)
            if sub_err is not None:
                return "substantive", sub_err
            covered_by_id[resp.check_id] = covered_refs

    # Pass 2: positively identify pure protocol faults using only trusted identifiers.
    seen_ids: list[str] = []
    by_id: dict[str, EvidenceCheckResponse] = {}
    for resp in responses:
        if resp.check_id in by_id:
            if resp.check_id in checks_by_id:
                return "protocol", f"Duplicate evidence check response ID: {resp.check_id}."
            return "protocol", "Duplicate evidence check response ID."
        seen_ids.append(resp.check_id)
        by_id[resp.check_id] = resp

    missing = [cid for cid in expected_ids if cid not in by_id]
    if missing:
        return "protocol", f"Critic review is missing required evidence check response(s): {', '.join(missing)}."
    if any(cid not in checks_by_id for cid in seen_ids):
        return (
            "protocol",
            "Critic review returned unknown evidence_check_responses check_id(s) not present in evidence_checks.",
        )

    for cid in expected_ids:
        check = checks_by_id[cid]
        resp = by_id[cid]
        expected_kind = check.get("kind")
        if resp.kind != expected_kind:
            return "protocol", f"Evidence check {cid} response kind does not match expected kind {expected_kind!r}."
        if not resp.rationale.strip():
            return "protocol", f"Evidence check {cid} is missing a non-empty rationale."
        if isinstance(resp, ComparableSumsCheckResponse):
            expected_claims = set(check["claim_refs"])
            covered_claims = (
                set(resp.paired_claim_refs)
                | set(resp.separate_claim_refs)
                | set(resp.incomparable_claim_refs)
            )
            if covered_claims != expected_claims:
                return (
                    "protocol",
                    f"Evidence check {cid} does not partition all required claim_refs {sorted(expected_claims)}.",
                )
        elif isinstance(resp, AssociationCheckResponse):
            measured_refs = {int(item["claim_ref"]) for item in check["measured_pairs"]}
            uncovered = sorted(measured_refs - covered_by_id.get(cid, set()))
            if uncovered:
                return (
                    "protocol",
                    f"Evidence check {cid} did not account for cited Pearson claim(s) in asserted_associations: "
                    f"{', '.join(str(r) for r in uncovered)}.",
                )

    return "ok", None


def verify_evidence_check_responses(
    checks: Sequence[Mapping[str, Any]],
    responses: Sequence[EvidenceCheckResponse],
) -> str | None:
    """Validate complete, unique coverage and cross-check Critic attestations against measured facts."""
    if not checks:
        if responses:
            return "Critic review returned unexpected evidence check response(s) when no checks apply."
        return None

    expected_ids: list[str] = []
    checks_by_id: dict[str, Mapping[str, Any]] = {}
    for check in checks:
        cid = check.get("check_id")
        if not isinstance(cid, str) or not cid.strip() or cid in checks_by_id:
            return "Application evidence checks contain invalid or duplicate check IDs."
        expected_ids.append(cid)
        checks_by_id[cid] = check

    seen_ids: list[str] = []
    by_id: dict[str, EvidenceCheckResponse] = {}
    for resp in responses:
        if resp.check_id in by_id:
            if resp.check_id in checks_by_id:
                return f"Duplicate evidence check response ID: {resp.check_id}."
            return "Duplicate evidence check response ID."
        seen_ids.append(resp.check_id)
        by_id[resp.check_id] = resp

    missing = [cid for cid in expected_ids if cid not in by_id]
    if missing:
        return f"Critic review is missing required evidence check response(s): {', '.join(missing)}."
    if any(cid not in checks_by_id for cid in seen_ids):
        return "Critic review returned unknown evidence check response(s)."

    for cid in expected_ids:
        check = checks_by_id[cid]
        resp = by_id[cid]
        expected_kind = check.get("kind")
        if resp.kind != expected_kind:
            return f"Evidence check {cid} response kind {resp.kind!r} does not match expected kind {expected_kind!r}."
        if not resp.rationale.strip():
            return f"Evidence check {cid} is missing a rationale."

        if isinstance(resp, ComparableSumsCheckResponse):
            expected_claims = set(check["claim_refs"])
            covered_claims = (
                set(resp.paired_claim_refs)
                | set(resp.separate_claim_refs)
                | set(resp.incomparable_claim_refs)
            )
            if covered_claims != expected_claims:
                missing_c = sorted(expected_claims - covered_claims)
                extra_c = sorted(covered_claims - expected_claims)
                parts: list[str] = []
                if missing_c:
                    parts.append(f"unclassified claims {missing_c}")
                if extra_c:
                    parts.append(f"unknown claims {extra_c}")
                return f"Evidence check {cid} does not account cleanly for checked sum claims ({'; '.join(parts)})."

            sub_err = _check_comparable_sums_substantive(cid, check, resp)
            if sub_err is not None:
                return sub_err

        elif isinstance(resp, AssociationCheckResponse):
            sub_err, covered_refs = _check_association_substantive(cid, check, resp)
            if sub_err is not None:
                return sub_err
            measured_refs = {int(item["claim_ref"]) for item in check["measured_pairs"]}
            uncovered = sorted(measured_refs - covered_refs)
            if uncovered:
                return (
                    f"Evidence check {cid} did not account for cited Pearson claim(s) in asserted_associations: "
                    f"{', '.join(str(r) for r in uncovered)}."
                )

    return None


def evidence_check_requires_analytical_recovery(
    checks: Sequence[Mapping[str, Any]],
    responses: Sequence[EvidenceCheckResponse],
) -> bool:
    """Return True when a failing evidence check indicates a missing measurement (never wording-only edit)."""
    by_id = {c["check_id"]: c for c in checks if isinstance(c.get("check_id"), str)}
    for resp in responses:
        check = by_id.get(resp.check_id)
        if check is None:
            continue
        if isinstance(resp, AssociationCheckResponse):
            if resp.missing_pairs:
                return True
            if resp.asserts_interaction and not resp.asserted_interactions:
                return True
            allowed_pairs: set[tuple[str, str]] = {
                tuple(item["columns"]) for item in check.get("measured_pairs", ())
            }
            for inter in resp.asserted_interactions:
                if _verify_asserted_interaction(resp.check_id, inter, check, allowed_outcome_pairs=allowed_pairs) is not None:
                    return True
            measured_by_ref = {int(item["claim_ref"]): item for item in check.get("measured_pairs", ())}
            is_grouped = check.get("grouping") is not None
            grouping_cols = tuple(check["grouping"]["columns"]) if is_grouped else ()
            for assoc in resp.asserted_associations:
                pair = tuple(sorted(assoc.columns))
                if not assoc.claim_refs:
                    return True
                for ref in assoc.claim_refs:
                    measured = measured_by_ref.get(ref)
                    if measured is None or tuple(measured["columns"]) != pair:
                        return True
                    if is_grouped:
                        if assoc.group_scope == "specific_groups":
                            measured_tokens = {
                                _canonical_group_key_token(e["group_key"])
                                for e in measured.get("group_signs", ())
                            }
                            for raw_key in assoc.group_keys:
                                if (
                                    len(raw_key) != len(grouping_cols)
                                    or _canonical_group_key_token(_serialize_group_key(raw_key)) not in measured_tokens
                                ):
                                    return True
                        elif assoc.group_scope == "all_groups" and int(measured.get("omitted_groups", 0)) > 0:
                            return True
        elif isinstance(resp, ComparableSumsCheckResponse):
            if resp.asserts_margin and not resp.asserted_ratios:
                return True
            for ar in resp.asserted_ratios:
                if _verify_asserted_ratio(resp.check_id, ar, check) is not None:
                    return True
            if resp.asserts_interaction and not resp.asserted_interactions:
                return True
            sum_cols = set(check.get("columns_by_claim", {}).values())
            for inter in resp.asserted_interactions:
                if _verify_asserted_interaction(resp.check_id, inter, check, allowed_sum_columns=sum_cols) is not None:
                    return True
    return False


__all__ = [
    "SignLabel",
    "SupportStatus",
    "build_evidence_checks",
    "classify_evidence_check_responses",
    "evidence_check_requires_analytical_recovery",
    "verify_evidence_check_responses",
]
