"""Attempt-local aggregate evidence and the shared publication decision."""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from enum import StrEnum
from fractions import Fraction
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any, Literal, get_args
from uuid import uuid4

import pandas as pd

from lib.evidence_charts import publication_chart
from lib.joins import JoinAudit
from lib.measurements import (
    GroupedResult, GroupRow, MeasurementError, MeasurementResult, MeasurementSpec, ScalarClaim,
    absent_or_ambiguous_columns, calculate, count_and_population, numeric_text, plain,
)
from lib.population import Population, ROW_SCOPE, frame_digest
from generated_modules.data_profiler import ProfilerReport
from schema import (
    AggregateClaim, AnalyticalObligation, AnalystDraft, AnalystOutput, ChartSpec, CriticalFinding,
    CriticReport, DraftChart, DraftObligation, StrategyExploration,
)

Metric = str
REFERENCE = re.compile(r"(?<!\[)\[\[([1-9][0-9]{0,5})\]\](?!\])")
RAW_EVIDENCE_TOKEN = re.compile(r"(?<![A-Za-z0-9_])ev:[A-Za-z0-9]{8,}(?::[A-Za-z]+)?", re.IGNORECASE)
_ROLE_BOUND_ID = re.compile(r"\b(table|column|obligation|category)[ \t]+`([^`\r\n]+)`(?!`)", re.IGNORECASE)
_FENCE_LINE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
_DISALLOWED_ID_CHARS = re.compile(r"[%$€£¥<>=+:]|\d[.,/]\d|\s-\d|\[\[|\]\]")
_NOT_APPLICABLE = {"", "n/a", "na", "none", "not applicable"}


@dataclass(frozen=True)
class GroundedIdentifiers:
    """Role-partitioned grounded non-numeric identifiers containing digits."""
    tables: frozenset[str] = frozenset()
    columns: frozenset[str] = frozenset()
    obligations: frozenset[str] = frozenset()
    categories: frozenset[str] = frozenset()

    def by_role(self, role: str) -> frozenset[str]:
        return {
            "table": self.tables,
            "column": self.columns,
            "obligation": self.obligations,
            "category": self.categories,
        }.get(role.lower(), frozenset())

    def as_dict(self) -> dict[str, list[str]]:
        return {
            name: sorted(values)
            for name, values in (
                ("table", self.tables),
                ("column", self.columns),
                ("obligation", self.obligations),
                ("category", self.categories),
            )
            if values
        }

    def __bool__(self) -> bool:
        return bool(self.tables or self.columns or self.obligations or self.categories)


def _is_safe_digit_identifier(token: str) -> bool:
    """Conservatively permit only non-numeric identifier shapes with no standalone digit words."""
    if (
        not token
        or len(token) > 64
        or token != token.strip()
        or token.splitlines() != [token]
        or not token[0].isalpha()
        or re.search(r"\d", token) is None
        or _DISALLOWED_ID_CHARS.search(token) is not None
        or RAW_EVIDENCE_TOKEN.search(token) is not None
    ):
        return False
    words = token.split()
    if len(words) > 3:
        return False
    # Every digit-bearing word must begin with a letter (rejects standalone numbers such as "Revenue was 500").
    return all(word[0].isalpha() for word in words if re.search(r"\d", word))


def grounded_digit_identifiers(
    report: AnalystOutput | None = None,
    frames: Mapping[str, pd.DataFrame] | None = None,
    obligations: tuple[AnalyticalObligation, ...] | list[AnalyticalObligation] = (),
) -> GroundedIdentifiers:
    """Collect role-bound, grounded non-numeric identifiers from obligations, schema, and observed groups."""
    ob_ids: set[str] = set()
    tables: set[str] = set()
    columns: set[str] = set()
    categories: set[str] = set()

    for ob in obligations:
        if _is_safe_digit_identifier(ob.obligation_id):
            ob_ids.add(ob.obligation_id)

    if frames is not None:
        for table_name, frame in frames.items():
            t = str(table_name)
            if _is_safe_digit_identifier(t):
                tables.add(t)
            for col in frame.columns:
                c = str(col)
                if _is_safe_digit_identifier(c):
                    columns.add(c)
    elif report is not None:
        for claim in report.claims:
            if isinstance(claim, ScalarClaim):
                t_name = claim.spec.table
                col_names = [
                    claim.spec.column, claim.spec.second_column,
                    claim.spec.numerator_column, claim.spec.denominator_column,
                    *(p.column for p in claim.spec.filters),
                    *([] if claim.spec.event is None else [claim.spec.event.column]),
                    *(claim.spec.grouping.columns if claim.spec.grouping else ()),
                ]
            else:
                t_name = claim.table
                col_names = [claim.missing_column]
            if _is_safe_digit_identifier(t_name):
                tables.add(t_name)
            for col_name in col_names:
                if col_name is not None and _is_safe_digit_identifier(col_name):
                    columns.add(col_name)

    # Authorize ONLY observed text group keys from verified, defined grouped results —
    # never analyst-supplied filter, event, or comparison operands.
    if report is not None:
        for claim in report.claims:
            if not (isinstance(claim, ScalarClaim) and isinstance(claim.result, GroupedResult) and claim.result.defined):
                continue
            for row in (*claim.result.groups, *claim.result.comparison_groups):
                if row.measure.eligible <= 0:
                    continue
                for part in row.key:
                    if part is not None and part.kind == "text" and _is_safe_digit_identifier(part.value):
                        categories.add(part.value)

    return GroundedIdentifiers(
        tables=frozenset(tables),
        columns=frozenset(columns),
        obligations=frozenset(ob_ids),
        categories=frozenset(categories),
    )


def strip_grounded_identifiers(text: str, grounded: GroundedIdentifiers) -> str:
    """Remove only explicit role-bound single-backtick identifiers matching their exact grounded role."""
    if not grounded or "`" not in text:
        return text
    return _ROLE_BOUND_ID.sub(
        lambda match: " " if match[2] in grounded.by_role(match[1]) else match[0],
        text,
    )


def _iter_fenced_lines(text: str) -> Iterator[tuple[int, str, bool]]:
    """Yield (line_index, line, in_fence) tracking CommonMark ``` / ~~~ fenced code blocks."""
    fence_char: str | None = None
    fence_len = 0
    for idx, line in enumerate(text.splitlines()):
        match = _FENCE_LINE.match(line)
        if fence_char is None:
            if match:
                marker = match.group(1)
                if marker[0] == "~" or "`" not in line[match.end():]:
                    fence_char, fence_len = marker[0], len(marker)
                    yield idx, line, True
                    continue
            yield idx, line, False
        else:
            yield idx, line, True
            if (
                match
                and match.group(1)[0] == fence_char
                and len(match.group(1)) >= fence_len
                and not line[match.end():].strip()
            ):
                fence_char, fence_len = None, 0


def disallowed_literal_digit_lines(
    text: str,
    marker_pattern: re.Pattern[str],
    grounded: GroundedIdentifiers = GroundedIdentifiers(),
) -> list[tuple[int, str]]:
    """Shared line-aware literal-digit detector for check_claims and correction_request."""
    bad: list[tuple[int, str]] = []
    for idx, line, in_fence in _iter_fenced_lines(text):
        # Recognize intact grounded identifiers BEFORE stripping citations so marker removal
        # can never splice fragments into a manufactured role-bound identifier match.
        without_ids = line if (in_fence or "```" in line or "~~~" in line) else strip_grounded_identifiers(line, grounded)
        checked = marker_pattern.sub("", without_ids)
        if re.search(r"\d", checked) is not None:
            bad.append((idx, line))
    return bad


def obligations_for(
    primary_questions: tuple[str, ...] | list[str],
    business_hypothesis: str = "",
    cross_sheet_hypothesis: str = "",
    analysis_mode: str = "",
) -> tuple[AnalyticalObligation, ...]:
    """Derive deterministic, stable analytical obligations from the original CDO strategy."""
    items: list[AnalyticalObligation] = []
    if business_hypothesis.strip():
        items.append(AnalyticalObligation(
            obligation_id="H_business",
            kind="business_hypothesis",
            prompt=business_hypothesis.strip(),
        ))
    cross = cross_sheet_hypothesis.strip()
    if analysis_mode != "separate" and cross.casefold() not in _NOT_APPLICABLE:
        items.append(AnalyticalObligation(
            obligation_id="H_cross_sheet",
            kind="cross_sheet_hypothesis",
            prompt=cross,
        ))
    q_index = 1
    for question in primary_questions:
        text = question.strip()
        if text:
            items.append(AnalyticalObligation(
                obligation_id=f"Q{q_index}",
                kind="primary_question",
                prompt=text,
            ))
            q_index += 1
    return tuple(items)


class TextIssue(StrEnum):
    """The only validation failures eligible for a tool-free correction."""
    COVERAGE = "Narrative references must cover exactly the reported claims."
    LITERALS = "Numeric literals and markers in report text must use valid claim references."


def _group_key(columns: tuple[str, ...], row: GroupRow) -> str:
    return ", ".join(f"{column} = {key.kind} {json.dumps(key.value, ensure_ascii=False)}"
                     if key else f"{column} = missing"
                     for column, key in zip(columns, row.key, strict=True))


ReplayFailureKind = Literal["malformed_spec", "source_incompatible", "calculation_failed"]


@dataclass(frozen=True)
class ReplayTarget:
    """Canonical specification, presentation mode, historical source fingerprint, and source evidence IDs."""
    spec_json: Metric
    legacy: bool = False
    source_fingerprint: str | None = None
    historical_evidence_ids: tuple[str, ...] = ()

    def identity_key(self) -> tuple[Metric, bool, str | None]:
        return (self.spec_json, self.legacy, self.source_fingerprint)


@dataclass(frozen=True)
class HistoricalAttemptEvidence:
    """Immutable application-owned snapshot of one prior attempt's complete evidence and review audit state."""
    attempt_number: int
    attempt_id: str
    records: Mapping[str, "Evidence"]
    invalid_requests: Mapping[str, "InvalidRequest"]
    source_fingerprints: Mapping[str, str]
    replay_linkage: Mapping[str, str] = field(default_factory=dict)
    original_draft_json: str | None = None
    review_digest: str | None = None
    review_decision_json: str | None = None
    revision_resolution_request: Mapping[str, Any] | None = None
    evidence_checks: tuple[Mapping[str, Any], ...] = ()

    def digest_payload(self) -> dict:
        """Complete deterministic JSON-serializable representation for attempt digest binding."""
        return {
            "attempt_number": self.attempt_number,
            "attempt_id": self.attempt_id,
            "records": {key: rec.digest_payload() for key, rec in sorted(self.records.items())},
            "invalid_requests": {key: req.digest_payload() for key, req in sorted(self.invalid_requests.items())},
            "source_fingerprints": dict(sorted(self.source_fingerprints.items())),
            "replay_linkage": dict(sorted(self.replay_linkage.items())),
            "original_draft_json": self.original_draft_json,
            "review_digest": self.review_digest,
            "review_decision_json": self.review_decision_json,
            "revision_resolution_request": (
                json.loads(json.dumps(self.revision_resolution_request))
                if self.revision_resolution_request is not None
                else None
            ),
            "evidence_checks": json.loads(json.dumps(list(self.evidence_checks))),
        }


def _same_measurement_outcome(left: "Evidence", right: "Evidence") -> bool:
    return (
        left.status == right.status
        and left.table == right.table
        and left.spec == right.spec
        and left.result == right.result
        and left.fingerprint == right.fingerprint
        and left.reason == right.reason
    )


@dataclass(frozen=True)
class Evidence:
    source: Literal["profiler", "measurement", "python"]
    status: Literal["computed", "failed", "unusable", "undefined", "invalid"]
    table: str | None = None
    missing_column: str | None = None
    numerator: int | None = None
    denominator: int | None = None
    scalar: float | None = None
    spec: MeasurementSpec | None = None
    result: MeasurementResult | GroupedResult | None = None
    fingerprint: str | None = None
    required: bool = True
    invalid_key: str | None = None
    reason: str | None = None
    attempt_id: str | None = None
    repair_options: tuple[MeasurementSpec, ...] = ()
    origin: Literal["profiler", "tool", "replay"] | None = None
    legacy_count: bool = False
    replay_failure_kind: ReplayFailureKind | None = None

    def is_legacy_count(self) -> bool:
        return self.legacy_count or (self.source == "measurement" and self.numerator is not None)

    def is_typed_profiler(self) -> bool:
        return (
            self.source == "profiler"
            and not self.legacy_count
            and self.numerator is None
            and self.denominator is None
            and self.missing_column is None
        )

    def digest_payload(self) -> dict:
        """Complete deterministic JSON-serializable representation for internal integrity hashing."""
        return {
            "source": self.source,
            "status": self.status,
            "table": self.table,
            "missing_column": self.missing_column,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "scalar": self.scalar,
            "spec": self.spec.model_dump(mode="json") if self.spec is not None else None,
            "result": self.result.model_dump(mode="json") if self.result is not None else None,
            "fingerprint": self.fingerprint,
            "required": self.required,
            "invalid_key": self.invalid_key,
            "reason": self.reason,
            "attempt_id": self.attempt_id,
            "repair_options": [opt.model_dump(mode="json") for opt in self.repair_options],
            "origin": self.origin,
            "legacy_count": self.legacy_count,
            "replay_failure_kind": self.replay_failure_kind,
        }

    def metric(self) -> Metric:
        if self.spec is not None:
            return self.spec.model_dump_json()
        if self.invalid_key is not None:
            return self.invalid_key
        raise ValueError("A measurement requires a canonical specification or an invalid-request identity.")

    def key_prefix(self) -> str:
        # Bind the cited ID to its issued request, independently of the scalar recomputation.
        request = self.spec.model_dump_json() if self.spec else self.invalid_key
        parts: list[object] = [self.attempt_id, self.source, request, self.fingerprint, self.required]
        if self.is_typed_profiler():
            parts.append("profiler_v2")
        identity = json.dumps(parts)
        digest = hashlib.sha256(identity.encode()).hexdigest()
        return f"{self.attempt_id}/{digest}/"

    def ratio_limitation(self) -> str | None:
        """Candidate disclosure only. The full result still requires independent recomputation."""
        spec, result = self.spec, self.result
        if (self.source != "measurement" or not self.required or self.status != "undefined"
                or spec is None or spec.method != "ratio_of_sums" or spec.filters
                or spec.missing_policy != "complete_pairs" or spec.grouping is None
                or spec.grouping.view != "rank" or spec.grouping.comparison is not None
                or not isinstance(result, GroupedResult) or result.defined
                or result.omitted_groups or result.missing_key_rows
                or len(result.groups) != result.group_count):
            return None
        affected = []
        for row in result.groups:
            measure = row.measure
            if measure.defined:
                continue
            support = measure.ratio
            # Exact observation counts distinguish zero from rounding, cancellation and no pairs.
            if (support is None or support.denominator_sum is None or support.numerator_sum is None
                    or not measure.valid or support.negative_denominators
                    or support.zero_denominators != measure.valid):
                return None
            affected.append(_group_key(spec.grouping.columns, row))
        if not affected or len(affected) == result.group_count:
            return None
        return (f"{spec.label()}. The ratio is undefined for {' and '.join(affected)} because "
                "every denominator on complete pairs is zero. Incomplete pairs are excluded. "
                "The full group ranking is unavailable.")


@dataclass(frozen=True)
class InvalidRequest:
    original: Evidence
    corrected_by: str | None = None
    corrected_spec: MeasurementSpec | None = None

    def review_payload(self) -> dict:
        return {
            "request_key": self.original.invalid_key, "table": self.original.table,
            "required": self.original.required, "reason": self.original.reason,
            "allowed_corrections": [s.model_dump(mode="json") for s in self.original.repair_options],
            "corrected_by": self.corrected_by,
            "corrected_spec": self.corrected_spec.model_dump(mode="json") if self.corrected_spec else None,
        }

    def digest_payload(self) -> dict:
        """Complete deterministic JSON-serializable representation for internal integrity hashing."""
        return {
            "original": self.original.digest_payload(),
            "corrected_by": self.corrected_by,
            "corrected_spec": self.corrected_spec.model_dump(mode="json") if self.corrected_spec is not None else None,
        }


@dataclass
class EvidenceLedger:
    attempt_id: str = field(default_factory=lambda: uuid4().hex)
    source_fingerprints: dict[str, str] = field(default_factory=dict)
    join_audits: dict[str, JoinAudit] = field(default_factory=dict)
    populations: dict[str, Population] = field(default_factory=dict)
    records: Mapping[str, Evidence] = field(default_factory=dict)
    numeric_limitations: list[str] = field(default_factory=list)
    invalid_requests: dict[str, InvalidRequest] = field(default_factory=dict)

    def join_limitations(self) -> list[str]:
        return [line for audit in self.join_audits.values() for line in audit.limitations()]

    def population_limitations(self) -> list[str]:
        if not self.populations:
            return []
        limits = [ROW_SCOPE]
        for name, pop in self.populations.items():
            if pop.limitation:
                limits.append(f"{name}: {pop.limitation}")
            if pop.header_row and pop.header_row > 1:
                limits.append(f"{name}: {pop.header_method} header at row {pop.header_row}; "
                              f"{pop.header_row - 1} preamble rows.")
            if pop.exclusions:
                limits.append(f"{name}: {pop.loaded_count} loaded, {pop.included_count} included, "
                              f"{pop.excluded_count} excluded.")
                reasons = Counter()
                for item in pop.exclusions:
                    reasons[item.reason] += item.rows[1] - item.rows[0] + 1
                limits.extend(f"{reason}: {count}" for reason, count in reasons.items())
        return limits

    def add(self, record: Evidence) -> str:
        if not isinstance(self.records, dict):
            raise RuntimeError("Only the attempt's evidence writer can issue records.")
        origin = record.origin or ("profiler" if record.source == "profiler" else "tool")
        # Never backfill a failed replay record with the current source fingerprint; preserve provenance mismatch/absence.
        fingerprint = (
            record.fingerprint
            if origin == "replay" and record.status == "failed"
            else (record.fingerprint or self.source_fingerprints.get(record.table))
        )
        record = replace(record, attempt_id=self.attempt_id, origin=origin, fingerprint=fingerprint)
        key = f"{record.key_prefix()}{len(self.records) + 1}"
        self.records[key] = record
        if record.source == "measurement":
            if record.status == "invalid":
                self.invalid_requests[key] = InvalidRequest(record)
            elif record.spec is not None and record.origin != "replay":
                for original_id, request in self.invalid_requests.items():
                    if (request.corrected_by is None and (record.required or not request.original.required)
                            and record.spec in request.original.repair_options):
                        self.invalid_requests[original_id] = replace(request, corrected_by=key, corrected_spec=record.spec)
        return key

    def requested_measurements(self) -> set[Metric]:
        contracts = {r.metric() for r in self.records.values()
                     if r.source == "measurement" and r.required and r.spec is not None}
        contracts.update(request.corrected_spec.model_dump_json() for request in self.invalid_requests.values()
                         if request.original.required and request.corrected_spec is not None)
        return contracts

    def required_replay_targets(self) -> tuple[tuple[ReplayTarget, ...], int]:
        """Collect deduplicated required measurement replay targets bound to historical source fingerprints."""
        grouped: dict[tuple[Metric, bool, str | None], list[str]] = {}
        duplicates = 0
        for key, record in self.records.items():
            if record.source != "measurement" or not record.required or record.spec is None:
                continue
            fp = record.fingerprint or self.source_fingerprints.get(record.table)
            identity = (record.metric(), record.is_legacy_count(), fp)
            if identity in grouped:
                duplicates += 1
                if key not in grouped[identity]:
                    grouped[identity].append(key)
            else:
                grouped[identity] = [key]
        for request in self.invalid_requests.values():
            if (request.original.required and request.corrected_by is not None
                    and request.corrected_spec is not None
                    and request.corrected_spec in request.original.repair_options):
                corr_rec = self.records.get(request.corrected_by)
                fp = (
                    corr_rec.fingerprint
                    if corr_rec is not None and corr_rec.fingerprint is not None
                    else request.original.fingerprint or self.source_fingerprints.get(request.corrected_spec.table)
                )
                identity = (request.corrected_spec.model_dump_json(), False, fp)
                ids = grouped.setdefault(identity, [])
                if request.corrected_by not in ids:
                    ids.append(request.corrected_by)
        targets = tuple(
            ReplayTarget(
                spec_json=spec_json,
                legacy=legacy,
                source_fingerprint=fp,
                historical_evidence_ids=tuple(ids),
            )
            for (spec_json, legacy, fp), ids in sorted(
                grouped.items(),
                key=lambda item: (item[0][0], item[0][1], item[0][2] or ""),
            )
        )
        return targets, duplicates

    def required_records(self) -> dict[Metric, Evidence]:
        measured: dict[Metric, Evidence] = {}
        conflicting = set()
        for key, record in self.records.items():
            if (record.source != "measurement" or not record.required or record.spec is None
                    or record.attempt_id != self.attempt_id or not key.startswith(record.key_prefix())):
                continue
            metric = record.metric()
            if metric in measured and not _same_measurement_outcome(measured[metric], record):
                conflicting.add(metric)
            measured[metric] = record
        # A limitation cannot discharge contradictory results for the same obligation.
        return {m: r for m, r in measured.items() if r.status != "undefined" or m not in conflicting}

    def ratio_limitations(self) -> list[str]:
        """Derive disclosures afresh in canonical specification order on every pass."""
        return list(dict.fromkeys(note for _, record in sorted(self.required_records().items())
                                  if (note := record.ratio_limitation())))

    def mandatory_numeric_limitations(self) -> list[str]:
        return [*self.numeric_limitations, *self.ratio_limitations()]

    def catalog(self) -> dict:
        catalog = {}
        for key, item in self.records.items():
            public = vars(item).copy()
            del public["fingerprint"]
            del public["repair_options"]  # Reviewed separately with the original request and its correction.
            del public["legacy_count"]
            del public["replay_failure_kind"]
            for name in ("spec", "result"):
                model = getattr(item, name)
                public[name] = model.model_dump(mode="json") if model else None
            catalog[key] = public
        return catalog

    def add_profiles(self, profiles: dict[str, ProfilerReport], frames: dict[str, pd.DataFrame]) -> None:
        for name, profile in profiles.items():
            if name not in frames:
                continue
            rows = len(frames[name])
            population = "joined_rows" if name in self.join_audits else "analytical_rows"
            self.numeric_limitations.extend(f"{name}.{note}" for note in profile.numeric_limitations)
            row_spec = MeasurementSpec(table=name, method="row_count", population=population)
            # Retain what the profiler reported. Verification reads the trusted frame independently.
            row_result = MeasurementResult(
                source_rows=rows, eligible=rows, filter_unknown=0, valid=rows, unknown=0,
                numerator=None, denominator=None, value=str(rows), unit="rows", precision="exact",
            )
            self.add(Evidence("profiler", "computed", name, spec=row_spec, result=row_result))
            for column, stats in profile.missing_data.column_stats.items():
                count = stats.get("count")
                if (count is None or isinstance(count, bool) or not math.isfinite(count)
                        or int(count) != count or not 0 <= count <= rows):
                    continue
                missing = int(count)
                count_spec = MeasurementSpec(
                    table=name, method="missing_count", column=column, population=population,
                )
                count_result = MeasurementResult(
                    source_rows=rows, eligible=rows, filter_unknown=0, valid=rows - missing, unknown=missing,
                    numerator=None, denominator=None, value=str(missing), unit="rows", precision="exact",
                )
                self.add(Evidence("profiler", "computed", name, spec=count_spec, result=count_result))
                if rows > 0:
                    pct_spec = MeasurementSpec(
                        table=name, method="missing_percent", column=column, population=population,
                    )
                    pct_value, pct_precision = numeric_text(Fraction(100 * missing, rows), False)
                    pct_result = MeasurementResult(
                        source_rows=rows, eligible=rows, filter_unknown=0, valid=rows - missing, unknown=missing,
                        numerator=missing, denominator=rows, value=pct_value, unit="percent", precision=pct_precision,
                    )
                    self.add(Evidence("profiler", "computed", name, spec=pct_spec, result=pct_result))


def _claim_matches_record(claim: dict, old_key: str, record: Evidence) -> str | None:
    """Return the exact historical report_ref if claim faithfully matches record, else None."""
    from lib.report_compiler import report_ref_entries

    entries = report_ref_entries(old_key, record)
    if not entries or record.spec is None or record.result is None:
        return None
    if "spec" in claim and "result" in claim:
        if (len(entries) == 1 and entries[0][1] == "typed"
                and claim.get("spec") == record.spec.model_dump(mode="json")
                and claim.get("result") == record.result.model_dump(mode="json")):
            return entries[0][0]
        return None
    unit = claim.get("unit")
    if (unit in {"count", "percent"}
            and claim.get("table") == record.table
            and claim.get("population") == record.spec.population
            and claim.get("missing_column") == record.missing_column
            and claim.get("numerator") == record.numerator
            and claim.get("denominator") == record.denominator
            and record.numerator is not None
            and record.denominator is not None):
        if unit == "percent" and record.denominator == 0:
            return None
        expected_value = record.numerator if unit == "count" else round(100 * record.numerator / record.denominator, 2)
        if claim.get("value") != expected_value:
            return None
        wanted = "legacy_percent" if unit == "percent" else "legacy_count"
        for ref, presentation in entries:
            if presentation == wanted:
                return ref
    return None


def retry_review_context(previous: "Attempt", current: "Attempt") -> dict:
    """Project the previous review for the retry prompt; Attempt.review_payload() itself is unchanged.

    Historical populations and join audits are omitted only when identical to the current ones.
    Historical computed profiler and measurement records whose payload (ignoring ID, attempt binding
    and execution origin) and source fingerprint unambiguously match exactly one current computed
    record with identical report_ref presentation are replaced by explicit historical-to-current ID
    and report_ref mappings. Compiled report.claims entries backed by unambiguously mapped records
    are compacted to current-evidence pointers. Every unmatched, ambiguous, failed, invalid,
    undefined, optional, or changed-fingerprint record is retained. Historical IDs are context only,
    never citable.
    """
    from lib.report_compiler import report_ref_entries, report_refs

    old, new = previous.review_payload(), current.review_payload()
    context = dict(old)
    context.pop("proposed_presentation", None)
    context.pop("presentation_preview_error", None)
    omitted = [key for key in ("populations", "join_audits") if old[key] == new[key]]
    for key in omitted:
        del context[key]

    def canon(item: dict) -> str:
        return json.dumps(
            {k: v for k, v in item.items() if k not in {"attempt_id", "origin"}},
            sort_keys=True,
        )

    old_ledger = getattr(previous, "evidence", None)
    new_ledger = getattr(current, "evidence", None)
    old_records = getattr(old_ledger, "records", None)
    new_records = getattr(new_ledger, "records", None)
    has_ledgers = old_records is not None and new_records is not None

    index: dict[tuple[str, str | None], list[str]] = {}
    for key, item in new["evidence"].items():
        if item.get("source") not in {"profiler", "measurement"} or item.get("status") != "computed":
            continue
        fingerprint = None
        if has_ledgers:
            rec = new_records.get(key)
            if (rec is None or rec.attempt_id != new_ledger.attempt_id
                    or not key.startswith(rec.key_prefix())
                    or rec.fingerprint is None
                    or rec.fingerprint != new_ledger.source_fingerprints.get(rec.table)
                    or not report_refs(key, rec)):
                continue
            fingerprint = rec.fingerprint
        index.setdefault((canon(item), fingerprint), []).append(key)

    profiler_mapping: dict[str, str] = {}
    profiler_ref_mapping: dict[str, str] = {}
    measurement_mapping: dict[str, str] = {}
    measurement_ref_mapping: dict[str, str] = {}
    kept: dict[str, dict] = {}

    for key, item in old["evidence"].items():
        source = item.get("source")
        eligible = source in {"profiler", "measurement"} and item.get("status") == "computed"
        matched_target: str | None = None
        matched_ref_pairs: list[tuple[str, str]] = []
        if eligible:
            if has_ledgers:
                old_rec = old_records.get(key)
                old_entries = report_ref_entries(key, old_rec) if old_rec is not None else []
                if old_rec is not None and old_rec.fingerprint is not None and old_entries:
                    matches = index.get((canon(item), old_rec.fingerprint), [])
                    if len(matches) == 1:
                        candidate = matches[0]
                        new_rec = new_records.get(candidate)
                        new_entries = report_ref_entries(candidate, new_rec) if new_rec is not None else []
                        if [p for _, p in old_entries] == [p for _, p in new_entries]:
                            matched_target = candidate
                            matched_ref_pairs = [
                                (old_ref, new_ref)
                                for (old_ref, _), (new_ref, _) in zip(old_entries, new_entries, strict=True)
                            ]
            else:
                matches = index.get((canon(item), None), [])
                if len(matches) == 1:
                    matched_target = matches[0]

        if matched_target is not None:
            if source == "profiler":
                profiler_mapping[key] = matched_target
                profiler_ref_mapping.update(matched_ref_pairs)
            else:
                measurement_mapping[key] = matched_target
                measurement_ref_mapping.update(matched_ref_pairs)
        else:
            if old_records is not None and key in old_records:
                refs = report_refs(key, old_records[key])
                kept[key] = {**item, "historical_report_refs": refs} if refs else item
            else:
                kept[key] = item

    all_id_mapping = {**profiler_mapping, **measurement_mapping}
    all_ref_mapping = {**profiler_ref_mapping, **measurement_ref_mapping}
    report = context.get("report")
    if has_ledgers and isinstance(report, dict) and isinstance(report.get("claims"), list) and report["claims"]:
        compacted_claims = []
        for idx, claim in enumerate(report["claims"], 1):
            replaced = None
            if isinstance(claim, dict):
                old_key = claim.get("evidence_id")
                new_key = all_id_mapping.get(old_key) if isinstance(old_key, str) else None
                old_rec = old_records.get(old_key) if isinstance(old_key, str) else None
                if new_key is not None and old_rec is not None:
                    old_ref = _claim_matches_record(claim, old_key, old_rec)
                    new_ref = all_ref_mapping.get(old_ref) if old_ref is not None else None
                    if old_ref is not None and new_ref is not None:
                        replaced = {
                            "claim_index": idx,
                            "historical_report_ref": old_ref,
                            "current_report_ref": new_ref,
                        }
            compacted_claims.append(replaced if replaced is not None else claim)
        context["report"] = {**report, "claims": compacted_claims}

    del context["evidence"]
    if isinstance(context.get("measurement_replay"), dict):
        prev_replay = context["measurement_replay"]
        compact_prev = {
            k: prev_replay[k]
            for k in (
                "attempt", "replayed", "computed", "undefined", "failed",
                "duplicates_deduplicated", "unrepaired_invalid_skipped",
                "source_incompatible", "malformed_specs", "calculation_failed",
            )
            if k in prev_replay
        }
        non_computed = [e for e in prev_replay.get("entries", []) if e.get("status") != "computed"]
        if non_computed:
            compact_prev["non_computed_entries"] = non_computed
        context["measurement_replay"] = compact_prev
    context["historical_evidence"] = kept
    context["historical_profiler_evidence_to_current_id"] = profiler_mapping
    if profiler_ref_mapping:
        context["historical_profiler_report_ref_to_current_ref"] = profiler_ref_mapping
    context["historical_measurement_evidence_to_current_id"] = measurement_mapping
    if measurement_ref_mapping:
        context["historical_measurement_report_ref_to_current_ref"] = measurement_ref_mapping
    prior_draft_obligations = getattr(previous, "draft_obligations", ())
    if prior_draft_obligations and (previous.report is None or not previous.report.obligations):
        context["historical_draft_obligations"] = [ob.model_dump() for ob in prior_draft_obligations]
    context["omitted_identical_to_current"] = omitted
    context["historical_context_notice"] = (
        "Historical IDs, historical_report_refs, historical_draft_obligations refs and mapping keys are not valid for citation. "
        "Mapping values give current profiler or replayed measurement IDs and report_refs already in Current evidence. "
        "Cite current report_refs directly; do not repeat satisfied measurements.")
    return context


_ALLOWED_CHART_TYPES = frozenset(get_args(DraftChart.model_fields["chart_type"].annotation))
_ALLOWED_GROUP_SERIES = frozenset(get_args(DraftChart.model_fields["group_series"].annotation))
_ALLOWED_STATIC_CITED_FIELDS = frozenset({
    "final_report_markdown",
    "hypothesis_validation",
    "material_limitations",
    "chart evidence_refs",
})
_AMBIGUOUS_SENTINEL = object()


def _sanitize_cited_location(field: Any, trusted_obligation_ids: frozenset[str]) -> str:
    """Restrict selection_reconciliation cited_in locations to allowlisted structural names and trusted obligation IDs."""
    if not isinstance(field, str):
        return "other_location"
    if field in _ALLOWED_STATIC_CITED_FIELDS:
        return field
    for suffix in (" evidence_refs", " summary"):
        if field.startswith("obligation ") and field.endswith(suffix):
            oid = field[len("obligation "):-len(suffix)]
            if oid in trusted_obligation_ids:
                return field
            return f"unknown obligation{suffix}"
    return "other_location"


def _extract_obligation_ids(entries: Any, trusted_obligation_ids: frozenset[str]) -> tuple[list[str], int]:
    """Extract only trusted application-owned obligation IDs from revision_diff entries; count unknown ones."""
    if not isinstance(entries, list):
        return [], 0
    ids: list[str] = []
    unknown_count = 0
    for raw in entries:
        if not isinstance(raw, str):
            unknown_count += 1
            continue
        try:
            parsed = json.loads(raw)
        except ValueError:
            unknown_count += 1
            continue
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], str):
            oid = parsed[0]
            if oid in trusted_obligation_ids:
                if oid not in ids:
                    ids.append(oid)
            else:
                unknown_count += 1
        else:
            unknown_count += 1
    return ids, unknown_count


def _canon_evidence_record(record: Evidence) -> str:
    """Canonical payload digest key matching retry_review_context (ignoring attempt_id and origin)."""
    public = {
        k: v
        for k, v in vars(record).items()
        if k not in {"fingerprint", "repair_options", "legacy_count", "replay_failure_kind", "attempt_id", "origin"}
    }
    for name in ("spec", "result"):
        model = getattr(record, name)
        public[name] = model.model_dump(mode="json") if model else None
    return json.dumps(public, sort_keys=True)


def _evidence_scope_summary(record: Evidence, presentation: str, current_ref: str | None) -> dict[str, Any]:
    """Build a strictly value-free, schema-bound structural summary preserving presentation, unit and scope."""
    summary: dict[str, Any] = {}
    if current_ref is not None:
        summary["current_report_ref"] = current_ref
    else:
        summary["status"] = "not_in_current_evidence"
    spec = record.spec
    if spec is not None:
        summary["source"] = record.source
        summary["table"] = spec.table
        summary["population"] = spec.population
        summary["method"] = spec.method
        if spec.column is not None:
            summary["column"] = spec.column
        if spec.second_column is not None:
            summary["second_column"] = spec.second_column
        if spec.numerator_column is not None:
            summary["numerator_column"] = spec.numerator_column
        if spec.denominator_column is not None:
            summary["denominator_column"] = spec.denominator_column
        if spec.event is not None:
            summary["event_column"] = spec.event.column
        if spec.grouping is not None and spec.grouping.columns:
            summary["grouping"] = list(spec.grouping.columns)
            if spec.grouping.comparison is not None:
                summary["comparison_operation"] = spec.grouping.comparison.operation
        if spec.filters:
            summary["filter_columns"] = sorted({f.column for f in spec.filters})
    if presentation == "legacy_percent":
        unit: str | None = "percent"
    elif presentation == "legacy_count":
        unit = "count"
    elif isinstance(record.result, MeasurementResult):
        unit = record.result.unit
    elif isinstance(record.result, GroupedResult):
        if record.result.comparison_unit is not None:
            unit = record.result.comparison_unit
        elif record.result.groups:
            unit = record.result.groups[0].measure.unit
        elif record.result.comparison_groups:
            unit = record.result.comparison_groups[0].measure.unit
        elif spec is not None and spec.method == "ratio_of_sums":
            unit = spec.ratio_scale
        else:
            unit = None
    else:
        unit = None
    if unit is not None:
        summary["unit"] = unit
    summary["presentation"] = presentation
    return summary


def _build_historical_ref_resolver(
    previous: "Attempt",
    current: "Attempt",
) -> dict[str, tuple[Evidence, str, str | None]]:
    """Map historical report_refs across prior snapshots to verified (record, presentation, current_report_ref).

    Uses the exact same canonical-payload, source-fingerprint, presentation-equality and uniqueness checks
    as retry_review_context. Never fabricates mappings and drops any ambiguous ref fail-closed.
    """
    from lib.report_compiler import report_ref_entries

    new_ledger = getattr(current, "evidence", None)
    new_records = getattr(new_ledger, "records", None)
    has_new = isinstance(new_records, Mapping)

    # Index eligible computed current records by (canonical_payload, fingerprint, presentation_tuple).
    current_index: dict[tuple[str, str, tuple[str, ...]], list[list[tuple[str, str]]]] = {}
    if has_new:
        for key, rec in new_records.items():
            if (
                not isinstance(rec, Evidence)
                or rec.source not in {"profiler", "measurement"}
                or rec.status != "computed"
                or rec.attempt_id != new_ledger.attempt_id
                or not key.startswith(rec.key_prefix())
                or rec.fingerprint is None
                or rec.fingerprint != new_ledger.source_fingerprints.get(rec.table)
            ):
                continue
            entries = report_ref_entries(key, rec)
            if not entries:
                continue
            pres_tuple = tuple(p for _, p in entries)
            current_index.setdefault((_canon_evidence_record(rec), rec.fingerprint, pres_tuple), []).append(entries)

    # Gather historical record mappings from prior snapshots and previous.evidence (deduplicated by attempt_id).
    record_sources: list[Mapping[str, Any]] = []
    seen_attempt_ids: set[str] = set()
    for snap in (*getattr(current, "evidence_history", ()), *getattr(previous, "evidence_history", ())):
        recs = getattr(snap, "records", None)
        aid = getattr(snap, "attempt_id", None)
        if isinstance(recs, Mapping) and (aid is None or aid not in seen_attempt_ids):
            record_sources.append(recs)
            if isinstance(aid, str):
                seen_attempt_ids.add(aid)
    prev_ledger = getattr(previous, "evidence", None)
    prev_records = getattr(prev_ledger, "records", None)
    prev_aid = getattr(prev_ledger, "attempt_id", None)
    if isinstance(prev_records, Mapping) and (prev_aid is None or prev_aid not in seen_attempt_ids):
        record_sources.append(prev_records)

    raw_lookup: dict[str, Any] = {}
    for recs in record_sources:
        for key, rec in recs.items():
            if not isinstance(key, str) or not isinstance(rec, Evidence):
                continue
            entries = report_ref_entries(key, rec)
            if not entries:
                continue
            pres_tuple = tuple(p for _, p in entries)
            canon_key = _canon_evidence_record(rec)
            matched_new_entries: list[tuple[str, str]] | None = None
            if (
                has_new
                and rec.source in {"profiler", "measurement"}
                and rec.status == "computed"
                and rec.fingerprint is not None
            ):
                matches = current_index.get((canon_key, rec.fingerprint, pres_tuple), [])
                if len(matches) == 1:
                    matched_new_entries = matches[0]
            for idx, (hist_ref, pres) in enumerate(entries):
                cur_ref = matched_new_entries[idx][0] if matched_new_entries is not None else None
                signature = (canon_key, rec.fingerprint, pres, cur_ref)
                existing = raw_lookup.get(hist_ref)
                if existing is None:
                    raw_lookup[hist_ref] = (signature, rec, pres, cur_ref)
                elif existing is not _AMBIGUOUS_SENTINEL and existing[0] != signature:
                    raw_lookup[hist_ref] = _AMBIGUOUS_SENTINEL

    return {
        ref: (val[1], val[2], val[3])
        for ref, val in raw_lookup.items()
        if val is not _AMBIGUOUS_SENTINEL
    }


def _compact_lost_refs(
    raw_refs: Sequence[Any],
    resolver: Mapping[str, tuple[Evidence, str, str | None]],
    *,
    max_items: int = 8,
) -> tuple[list[dict[str, Any]], int, int]:
    """Resolve raw historical refs into bounded, deduplicated, strictly trusted scope summaries."""
    items: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    unresolvable = 0
    for ref in raw_refs:
        if not isinstance(ref, str):
            unresolvable += 1
            continue
        resolved = resolver.get(ref)
        if resolved is None:
            unresolvable += 1
            continue
        rec, pres, cur_ref = resolved
        summary = _evidence_scope_summary(rec, pres, cur_ref)
        dedup_key = json.dumps(summary, sort_keys=True)
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            items.append(summary)
    omitted = max(0, len(items) - max_items)
    if omitted:
        items = items[:max_items]
    return items, omitted, unresolvable


def _compact_chart_proposal(
    chart_type: Any,
    group_series: Any,
    raw_refs: Sequence[Any],
    resolver: Mapping[str, tuple[Evidence, str, str | None]],
) -> dict[str, Any]:
    """Project a chart proposal into strictly allowlisted enums and verified current report_refs/scopes."""
    safe_type = chart_type if isinstance(chart_type, str) and chart_type in _ALLOWED_CHART_TYPES else "unknown"
    safe_series = group_series if isinstance(group_series, str) and group_series in _ALLOWED_GROUP_SERIES else "unknown"
    current_refs: list[str] = []
    scopes: list[dict[str, Any]] = []
    unmapped = 0
    for ref in raw_refs:
        if not isinstance(ref, str):
            unmapped += 1
            continue
        resolved = resolver.get(ref)
        if resolved is None:
            unmapped += 1
            continue
        rec, pres, cur_ref = resolved
        if cur_ref is not None:
            current_refs.append(cur_ref)
        else:
            unmapped += 1
        scopes.append(_evidence_scope_summary(rec, pres, cur_ref))
    out: dict[str, Any] = {
        "chart_type": safe_type,
        "group_series": safe_series,
        "current_evidence_refs": current_refs,
        "scopes": scopes,
    }
    if unmapped:
        out["unmapped_evidence_count"] = unmapped
    return out


def _compact_revision_entry(
    entry: dict,
    *,
    trusted_obligation_ids: frozenset[str] = frozenset(),
    resolver: Mapping[str, tuple[Evidence, str, str | None]] = MappingProxyType({}),
    max_lost_items: int = 8,
    max_lost_charts: int = 6,
) -> dict:
    """Summarize one revision entry structurally for Analyst retry prompts without raw diff prose or untrusted IDs."""
    from lib.report_compiler import DRAFT_MARKER

    stage = entry.get("stage")
    compact: dict[str, Any] = {"stage": stage}
    if "attempt" in entry:
        compact["attempt"] = entry["attempt"]
    if "status" in entry:
        compact["status"] = entry["status"]
    if "issues" in entry and entry["issues"]:
        compact["issues"] = [str(x) for x in entry["issues"]]
    if "remaining_issues" in entry and entry["remaining_issues"]:
        compact["remaining_issues"] = [str(x) for x in entry["remaining_issues"]]
    if stage == "selection_reconciliation":
        added = entry.get("added") or []
        pruned = entry.get("pruned") or []
        compact["added_count"] = len(added)
        if added:
            sanitized_locs: list[Any] = []
            for item in added:
                if not isinstance(item, dict) or not item.get("cited_in"):
                    continue
                raw_cited = item["cited_in"]
                if isinstance(raw_cited, list):
                    cleaned = list(dict.fromkeys(
                        _sanitize_cited_location(loc, trusted_obligation_ids) for loc in raw_cited
                    ))
                    if cleaned:
                        sanitized_locs.append(cleaned)
                else:
                    sanitized_locs.append(_sanitize_cited_location(raw_cited, trusted_obligation_ids))
            if sanitized_locs:
                compact["added_cited_in"] = sanitized_locs
        compact["pruned_count"] = len(pruned)
        return compact
    if stage == "narrative_coverage":
        if "appended_claim_refs" in entry:
            compact["appended_claim_refs"] = list(entry["appended_claim_refs"])
        return compact
    if stage == "post_critic_revision":
        if "source_attempt" in entry:
            compact["source_attempt"] = entry["source_attempt"]
        if isinstance(entry.get("targets"), list):
            compact["target_count"] = len(entry["targets"])
        if isinstance(entry.get("source_blocking_finding_ids"), list):
            compact["blocking_finding_ids"] = list(entry["source_blocking_finding_ids"])
        if isinstance(entry.get("rejection_reason"), str) and entry["rejection_reason"]:
            compact["rejection_reason"] = entry["rejection_reason"]
    if stage == "post_critic_review":
        if "approved" in entry:
            compact["approved"] = entry["approved"]
        if "score" in entry:
            compact["score"] = entry["score"]
        if isinstance(entry.get("resolution_blocker"), str) and entry["resolution_blocker"]:
            compact["resolution_blocker"] = entry["resolution_blocker"]
        if isinstance(entry.get("evidence_check_blocker"), str) and entry["evidence_check_blocker"]:
            compact["evidence_check_blocker"] = entry["evidence_check_blocker"]
        if isinstance(entry.get("unresolved_finding_ids"), list) and entry["unresolved_finding_ids"]:
            compact["unresolved_finding_ids"] = list(entry["unresolved_finding_ids"])
        return compact

    # Retry and correction entries carry revision_diff lists; project to bounded actionable structural metadata.
    changes: dict[str, Any] = {}
    described_current_refs: set[str] = set()

    # 1. Lost selected evidence (resolved to exact verified current report_refs & scopes).
    rem_ev = entry.get("removed_evidence")
    add_ev = entry.get("added_evidence")
    if rem_ev or add_ev:
        ev_change: dict[str, Any] = {
            "removed": len(rem_ev) if isinstance(rem_ev, list) else 0,
            "added": len(add_ev) if isinstance(add_ev, list) else 0,
        }
        if isinstance(rem_ev, list) and rem_ev:
            lost_items, omitted, unres = _compact_lost_refs(rem_ev, resolver, max_items=max_lost_items)
            if lost_items:
                ev_change["lost_items"] = lost_items
                for it in lost_items:
                    if isinstance(it.get("current_report_ref"), str):
                        described_current_refs.add(it["current_report_ref"])
            if omitted:
                ev_change["omitted_lost_items"] = omitted
            if unres:
                ev_change["unresolvable_lost_count"] = unres
        changes["evidence"] = ev_change

    # 2. Lost findings & narrative citations (zero prose; excludes refs still cited in added_findings).
    rem_cit = entry.get("removed_citations")
    add_cit = entry.get("added_citations")
    if rem_cit or add_cit:
        cit_change: dict[str, Any] = {
            "removed": len(rem_cit) if isinstance(rem_cit, list) else 0,
            "added": len(add_cit) if isinstance(add_cit, list) else 0,
        }
        if isinstance(rem_cit, list) and rem_cit:
            lost_items, omitted, unres = _compact_lost_refs(rem_cit, resolver, max_items=max_lost_items)
            compact_refs: list[str] = []
            extra_items: list[dict[str, Any]] = []
            for it in lost_items:
                cref = it.get("current_report_ref")
                if isinstance(cref, str) and cref in described_current_refs:
                    compact_refs.append(cref)
                else:
                    extra_items.append(it)
                    if isinstance(cref, str):
                        described_current_refs.add(cref)
            if extra_items:
                cit_change["lost_items"] = extra_items
            if compact_refs:
                cit_change["lost_current_refs"] = compact_refs
            if omitted:
                cit_change["omitted_lost_items"] = omitted
            if unres:
                cit_change["unresolvable_lost_count"] = unres
        changes["citations"] = cit_change

    rem_find = entry.get("removed_findings")
    add_find = entry.get("added_findings")
    if rem_find or add_find:
        find_change: dict[str, Any] = {
            "removed": len(rem_find) if isinstance(rem_find, list) else 0,
            "added": len(add_find) if isinstance(add_find, list) else 0,
        }
        if isinstance(rem_find, list) and rem_find:
            added_marker_refs = {
                r for line in (add_find if isinstance(add_find, list) else ())
                if isinstance(line, str) for r in DRAFT_MARKER.findall(line)
            }
            added_current_refs = {
                resolver[r][2] for r in added_marker_refs
                if r in resolver and resolver[r][2] is not None
            }
            removed_marker_refs = [
                r for line in rem_find if isinstance(line, str) for r in DRAFT_MARKER.findall(line)
            ]
            # Exclude refs merely rephrased into added_findings; keep genuinely dropped finding citations.
            truly_lost_raw = [
                r for r in removed_marker_refs
                if r not in added_marker_refs
                and not (r in resolver and resolver[r][2] is not None and resolver[r][2] in added_current_refs)
            ]
            if truly_lost_raw:
                lost_items, omitted, unres = _compact_lost_refs(truly_lost_raw, resolver, max_items=max_lost_items)
                compact_refs = []
                extra_items = []
                for it in lost_items:
                    cref = it.get("current_report_ref")
                    if isinstance(cref, str) and cref in described_current_refs:
                        compact_refs.append(cref)
                    else:
                        extra_items.append(it)
                        if isinstance(cref, str):
                            described_current_refs.add(cref)
                if extra_items:
                    find_change["lost_items"] = extra_items
                if compact_refs:
                    find_change["lost_current_refs"] = compact_refs
                if omitted:
                    find_change["omitted_lost_items"] = omitted
                if unres:
                    find_change["unresolvable_lost_count"] = unres
        changes["findings"] = find_change

    # 3. Lost chart proposals (resolved to allowlisted enums + verified current report_refs & scopes).
    rem_ch = entry.get("removed_charts")
    add_ch = entry.get("added_charts")
    if rem_ch or add_ch:
        ch_change: dict[str, Any] = {
            "removed": len(rem_ch) if isinstance(rem_ch, list) else 0,
            "added": len(add_ch) if isinstance(add_ch, list) else 0,
        }
        if isinstance(rem_ch, list) and rem_ch:
            lost_charts: list[dict[str, Any]] = []
            malformed_charts = 0
            for raw_ch in rem_ch:
                if not isinstance(raw_ch, str):
                    malformed_charts += 1
                    continue
                try:
                    parsed = json.loads(raw_ch)
                except ValueError:
                    malformed_charts += 1
                    continue
                if isinstance(parsed, list) and len(parsed) == 3 and isinstance(parsed[2], list):
                    lost_charts.append(_compact_chart_proposal(parsed[0], parsed[1], parsed[2], resolver))
                else:
                    malformed_charts += 1
            omitted_ch = max(0, len(lost_charts) - max_lost_charts)
            if omitted_ch:
                lost_charts = lost_charts[:max_lost_charts]
            if lost_charts:
                ch_change["lost_charts"] = lost_charts
            if omitted_ch:
                ch_change["omitted_lost_charts"] = omitted_ch
            if malformed_charts:
                ch_change["unresolvable_chart_count"] = malformed_charts
        changes["charts"] = ch_change

    for field in ("limitations", "unsupported_claims"):
        rem = entry.get(f"removed_{field}")
        add = entry.get(f"added_{field}")
        if rem or add:
            changes[field] = {
                "removed": len(rem) if isinstance(rem, list) else 0,
                "added": len(add) if isinstance(add, list) else 0,
            }

    rem_obs = entry.get("removed_obligations")
    add_obs = entry.get("added_obligations")
    if rem_obs or add_obs:
        affected, unk_rem = _extract_obligation_ids(rem_obs, trusted_obligation_ids)
        add_ids, unk_add = _extract_obligation_ids(add_obs, trusted_obligation_ids)
        for oid in add_ids:
            if oid not in affected:
                affected.append(oid)
        ob_change: dict[str, Any] = {
            "removed": len(rem_obs) if isinstance(rem_obs, list) else 0,
            "added": len(add_obs) if isinstance(add_obs, list) else 0,
            "affected_ids": affected,
        }
        unknown_total = unk_rem + unk_add
        if unknown_total:
            ob_change["unknown_obligation_id_count"] = unknown_total
        changes["obligations"] = ob_change

    if entry.get("removed_hypothesis") or entry.get("added_hypothesis"):
        changes["hypothesis_changed"] = True
    if changes:
        compact["changes"] = changes
    return compact


def analyst_retry_context(
    previous: "Attempt",
    current: "Attempt",
    *,
    max_revisions: int = 8,
    max_lost_items: int = 8,
    max_lost_charts: int = 6,
) -> dict:
    """Build the compact Analyst-facing retry projection without altering canonical audit records.

    Omits raw historical-to-current internal evidence_id maps only after verifying that every
    mapped record has complete historical-to-current report_ref coverage, compacts cumulative
    raw revision diffs into bounded actionable structural summaries (with verified current
    report_refs, unit/presentation identity, scope, and trusted obligation IDs only), and
    preserves prior chart proposals from failed compilation without authorizing historical refs.
    """
    from lib.report_compiler import report_ref_entries

    context = retry_review_context(previous, current)
    # Strip raw Critic checklists from Analyst retry prompts to avoid duplicating historical text.
    context.pop("revision_resolution_request", None)
    context.pop("evidence_checks", None)
    old_ledger = getattr(previous, "evidence", None)
    new_ledger = getattr(current, "evidence", None)
    old_records = getattr(old_ledger, "records", None)
    new_records = getattr(new_ledger, "records", None)
    has_ledgers = isinstance(old_records, Mapping) and isinstance(new_records, Mapping)

    if has_ledgers:
        for id_key, ref_key in (
            ("historical_profiler_evidence_to_current_id", "historical_profiler_report_ref_to_current_ref"),
            ("historical_measurement_evidence_to_current_id", "historical_measurement_report_ref_to_current_ref"),
        ):
            id_map = context.get(id_key)
            ref_map = context.get(ref_key) or {}
            if not isinstance(id_map, dict):
                continue
            if not id_map:
                del context[id_key]
                continue
            # Verify complete report_ref resolution for every mapped record before dropping internal IDs.
            complete = True
            for old_id, new_id in id_map.items():
                old_rec = old_records.get(old_id)
                new_rec = new_records.get(new_id)
                if old_rec is None or new_rec is None:
                    complete = False
                    break
                old_entries = report_ref_entries(old_id, old_rec)
                new_entries = report_ref_entries(new_id, new_rec)
                if not old_entries or len(old_entries) != len(new_entries):
                    complete = False
                    break
                if any(ref_map.get(old_ref) != new_ref for (old_ref, _), (new_ref, _) in zip(old_entries, new_entries, strict=True)):
                    complete = False
                    break
            if complete:
                del context[id_key]

    trusted_obligation_ids = frozenset(
        ob.obligation_id
        for ob in (*getattr(previous, "obligations", ()), *getattr(current, "obligations", ()))
        if isinstance(getattr(ob, "obligation_id", None), str)
    )
    resolver = _build_historical_ref_resolver(previous, current)

    revisions = context.get("revisions")
    if isinstance(revisions, list):
        compacted = [
            _compact_revision_entry(
                r,
                trusted_obligation_ids=trusted_obligation_ids,
                resolver=resolver,
                max_lost_items=max_lost_items,
                max_lost_charts=max_lost_charts,
            )
            for r in revisions
            if isinstance(r, dict)
        ]
        if len(compacted) > max_revisions:
            omitted_n = len(compacted) - max_revisions
            compacted = compacted[-max_revisions:]
            context["omitted_earlier_revisions"] = omitted_n
        context["revisions"] = compacted

    prior_draft_charts = getattr(previous, "draft_charts", ())
    prev_report = getattr(previous, "report", None)
    if prior_draft_charts and (prev_report is None or not prev_report.charts):
        proposals = [
            _compact_chart_proposal(ch.chart_type, ch.group_series, ch.evidence_refs, resolver)
            for ch in prior_draft_charts
        ]
        omitted_props = max(0, len(proposals) - max_lost_charts)
        if omitted_props:
            proposals = proposals[:max_lost_charts]
            context["omitted_prior_chart_proposals"] = omitted_props
        context["prior_chart_proposals"] = proposals

    context["historical_context_notice"] = (
        "Historical IDs, historical_report_refs, historical_draft_obligations refs and mapping keys are not valid for citation. "
        "Mapping values and current_report_ref/current_evidence_refs fields in revisions or prior_chart_proposals give verified "
        "current report_refs already in Current evidence. Use lost-item and chart-proposal summaries as informational context "
        "to retain relevant valid findings and charts without forcing irrelevant or invalid items back; do not repeat satisfied measurements."
    )
    return context


VALIDATION_SCOPE = (
    "Cited aggregates, group comparisons, dispersion, quartiles, outliers and Pearson association are recomputed on the stated population. "
    "Prose, including quantities in words, receives Critic review."
)


def _ratio_details(result: MeasurementResult) -> str:
    support = result.ratio
    if support is None or support.numerator_sum is None or support.denominator_sum is None:
        # The mission also renders rejected drafts. Recalculation prevents their publication.
        return "paired sums unavailable"
    x, y = support.numerator_sum, support.denominator_sum
    return (f"{result.valid} complete pairs, sums {x.value} ({x.precision}) / {y.value} ({y.precision}), "
            f"{result.unknown} incomplete pairs (numerator missing {support.missing_numerator}, "
            f"denominator missing {support.missing_denominator}, both missing {support.missing_both}), "
            f"{support.zero_denominators} paired zero denominators")


def _display_percent(value: str, stored_precision: str) -> tuple[str, str]:
    """Render a missing percentage readably while separating display precision from stored precision.

    All Decimal operations are isolated from the ambient Decimal context.
    Never labels a display-rounded value as exact.
    """
    work_prec = max(64, len(value) + 16)
    with localcontext(Context(prec=work_prec, rounding=ROUND_HALF_EVEN)):
        dec = Decimal(value)
        if dec == 0:
            display_dec = Decimal(0)
            display_text = "0%"
        elif dec == 100:
            display_dec = Decimal(100)
            display_text = "100%"
        elif dec < Decimal("0.1"):
            # Preserve at least 2 significant digits for small nonzero percentages (< 0.1%).
            places = max(2, -dec.adjusted() + 1)
            quant = Decimal(1).scaleb(-places)
            display_dec = dec.quantize(quant, rounding=ROUND_HALF_EVEN)
            display_text = f"{plain(display_dec)}%"
        elif dec > Decimal("99.9"):
            # Symmetrically preserve at least 2 significant digits of distance from 100% (> 99.9%).
            gap = Decimal(100) - dec
            places = max(2, -gap.adjusted() + 1)
            quant = Decimal(1).scaleb(-places)
            display_dec = dec.quantize(quant, rounding=ROUND_HALF_EVEN)
            if display_dec >= 100:
                places += 1
                display_dec = dec.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN)
            display_text = f"{plain(display_dec)}%"
        else:
            display_dec = dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
            display_text = f"{plain(display_dec)}%" if display_dec == dec else f"{display_dec}%"

        display_rounded = display_dec != dec

    if not display_rounded:
        return display_text, stored_precision
    if stored_precision == "exact":
        return display_text, "display rounded; stored exact"
    return display_text, f"display rounded; stored {stored_precision}"


def describe_claim(claim: AggregateClaim | ScalarClaim) -> str:
    if isinstance(claim, ScalarClaim):
        r = claim.result
        if isinstance(r, GroupedResult):
            grouping = claim.spec.grouping
            if grouping is None:
                raise ValueError("Grouped results require a grouping contract.")
            def key_text(row):
                return _group_key(grouping.columns, row)
            lines = [f"{claim.label}: {r.eligible} eligible of {r.source_rows} rows; "
                     f"{r.valid} valid and {r.unknown} unknown across included groups; {r.filter_unknown} unknown filter outcomes; {r.missing_key_rows} rows with missing keys; "
                     f"{r.omitted_groups} of {r.group_count} groups omitted."]
            for row in r.groups:
                m = row.measure
                line = (f"Rank {row.rank}, {key_text(row)}: {m.value} {m.unit} ({m.precision}; "
                        f"{m.eligible} eligible, {m.valid} valid, {m.unknown} unknown)")
                if m.denominator is not None:
                    line += f" ({m.numerator}/{m.denominator})"
                if claim.spec.method == "ratio_of_sums":
                    line += f" ({_ratio_details(m)})"
                if row.share:
                    line += f", share {row.share.value}% ({row.share.precision})"
                if row.cumulative:
                    line += f", cumulative {row.cumulative.value}% ({row.cumulative.precision})"
                lines.append(line)
            if r.total:
                lines.append(f"Total across all included groups: {r.total.value} ({r.total.precision}).")
            if r.comparison:
                if grouping.comparison is None:
                    raise ValueError("Missing group comparison contract.")
                left, right = r.comparison_groups
                if claim.spec.method == "ratio_of_sums":
                    for operand in (left, right):
                        if operand not in r.groups:
                            m = operand.measure
                            lines.append(f"{key_text(operand)} outside displayed ranks, {m.value} {m.unit} "
                                         f"({m.precision}), {_ratio_details(m)}.")
                lines.append(f"{grouping.comparison.operation} from {key_text(left)} "
                             f"({left.measure.value}) to {key_text(right)} ({right.measure.value}): "
                             f"{r.comparison.value} {r.comparison_unit} ({r.comparison.precision}).")
            return "\n".join(lines)
        details = [f"{r.eligible} eligible of {r.source_rows} rows", f"{r.valid} valid", f"{r.unknown} unknown"]
        if r.filter_unknown:
            details.append(f"{r.filter_unknown} rows excluded with unknown filter status")
        if r.denominator is not None:
            details.append(f"{r.numerator}/{r.denominator}")
        if claim.spec.method == "ratio_of_sums":
            details.append(_ratio_details(r))
        if claim.spec.method == "event_count":
            details.append("observed positive outcomes")
        if claim.spec.method == "pearson":
            details.append(f"{r.valid} paired observations; descriptive association")
        if claim.spec.method.startswith(("variance_", "std_")):
            details.append("sample divisor n-1" if claim.spec.method.endswith("_sample") else "population divisor n")
        if claim.spec.method in {"q1", "q3", "iqr", "outlier_count", "outlier_rate"}:
            details.append("linear quartiles at (n-1)p")
        if claim.spec.method in {"outlier_count", "outlier_rate"}:
            details.append("strictly outside the 1.5 IQR fences")
        if claim.spec.method == "missing_percent" and r.value is not None:
            display_value, display_precision = _display_percent(r.value, r.precision)
            details.append(display_precision)
            return f"{claim.label}: {display_value} ({', '.join(details)})"
        details.append(r.precision)
        return f"{claim.label}: {r.value} {r.unit} ({', '.join(details)})"
    value = str(claim.numerator) if claim.unit == "count" else f"{claim.value:.2f}%"
    return f"{claim.label}: {value} ({claim.numerator}/{claim.denominator})"


def render_claims(text: str, report: AnalystOutput) -> str:
    def replace(match: re.Match) -> str:
        index = int(match[1]) - 1
        if index >= len(report.claims):
            return "[unresolved claim]"
        return describe_claim(report.claims[index])

    return REFERENCE.sub(replace, text)


def _reconciled_frame_issues(ledger: EvidenceLedger, frames: dict[str, pd.DataFrame]) -> list[str]:
    issues: list[str] = []
    if set(ledger.source_fingerprints) != ledger.populations.keys() | ledger.join_audits.keys():
        issues.append("A source population or join audit is missing from the reconciled frame set.")
    for name, pop in ledger.populations.items():
        frame = frames.get(name)
        if (frame is None or len(frame) != pop.included_count
                or frame_digest(frame) != ledger.source_fingerprints.get(name)):
            issues.append("The analytical rows differ from the reconciled source population.")
            break
    for name, audit in ledger.join_audits.items():
        frame = frames.get(name)
        if (frame is None or len(frame) != audit.actual_rows or audit.expected_rows != audit.actual_rows
                or frame_digest(frame) != ledger.source_fingerprints.get(name)):
            issues.append("The derived table differs from its audited join output.")
            break
    return issues


def _matches_recomputation(
    record: Evidence,
    ledger: EvidenceLedger,
    frames: dict[str, pd.DataFrame],
    recomputed: dict[MeasurementSpec, MeasurementResult | GroupedResult | None],
) -> bool:
    spec = record.spec
    if (spec is None or record.table != spec.table or spec.table not in frames
            or record.fingerprint is None or record.fingerprint != ledger.source_fingerprints.get(spec.table)):
        return False
    if spec not in recomputed:
        try:
            checked = MeasurementSpec.model_validate(spec.model_dump())
            recomputed[spec] = calculate(checked, frames[spec.table], ledger.join_audits.get(spec.table))
        except (MeasurementError, ArithmeticError, TypeError, ValueError):
            recomputed[spec] = None
    result = recomputed[spec]
    if result is None or record.result != result or record.status != ("computed" if result.defined else "undefined"):
        return False
    if record.numerator is not None or record.denominator is not None:
        return (spec.grouping is None and spec.method in {"row_count", "missing_count"}
                and count_and_population(result) == (record.numerator, record.denominator))
    return True


def verified_against_source(
    records: Sequence[Evidence], ledger: EvidenceLedger, frames: dict[str, pd.DataFrame],
) -> list[bool]:
    """Per record: the source frames are intact and a fresh recomputation reproduces it exactly."""
    if not records or _reconciled_frame_issues(ledger, frames):
        return [False] * len(records)
    recomputed: dict[MeasurementSpec, MeasurementResult | GroupedResult | None] = {}
    return [_matches_recomputation(record, ledger, frames, recomputed) for record in records]


def _safe_spec_label(spec: MeasurementSpec) -> str:
    """Identify a measurement contract structurally without exposing predicate or comparison operand values."""
    grain = "joined rows" if spec.population == "joined_rows" else "analytical rows"
    label = f"{spec.table} [{grain}]: {spec.method.replace('_', ' ')}"
    if spec.column is not None:
        label += f"({spec.column}, {spec.second_column})" if spec.second_column is not None else f"({spec.column})"
    if spec.method == "ratio_of_sums":
        coverage = "complete pairs" if spec.missing_policy == "complete_pairs" else "all eligible pairs required"
        label += f" (sum({spec.numerator_column}) / sum({spec.denominator_column}), {spec.ratio_scale}, {coverage})"
    if spec.filters:
        label += " filtered on " + ", ".join(f"{p.column} {p.op}" for p in spec.filters)
    if spec.event:
        label += f" event {spec.event.column} {spec.event.op}"
    if spec.denominator_policy:
        label += " / known event outcomes" if spec.denominator_policy == "known" else " / all eligible rows"
    if spec.grouping:
        label += f" grouped by {', '.join(spec.grouping.columns)} ({spec.grouping.missing} missing keys)"
        if spec.grouping.comparison is not None:
            label += f" [{spec.grouping.comparison.operation}]"
    return label


def _metric_label(metric: Metric) -> str:
    try:
        return _safe_spec_label(MeasurementSpec.model_validate_json(metric))
    except ValueError:
        return "required measurement"


def _obligation_issue(metric: Metric, item: Evidence | None) -> str:
    if item is None:
        return f"Missing required measurement ({_metric_label(metric)}): repeat it in the current attempt."
    label = _safe_spec_label(item.spec) if item.spec is not None else _metric_label(metric)
    detail = f": {item.reason}" if item.reason else "."
    if item.status == "failed":
        return f"Required measurement failed ({label}){detail}"
    if item.status == "undefined":
        return f"Required measurement is undefined ({label}){detail}"
    return f"Required measurement did not complete ({label}){detail}"


UNREPAIRABLE_INVALID_ISSUE = (
    "A required measurement request is invalid and has no matching correction; "
    "no automatic recovery contract is available under current rules "
    "(this does not establish analytical infeasibility)."
)


def _unrepairable_invalid_request(ledger: EvidenceLedger) -> bool:
    return any(
        request.original.required and not request.original.repair_options
        for request in ledger.invalid_requests.values()
    )


def _is_immutable_absent_column_failure(
    record: Evidence,
    ledger: EvidenceLedger,
    frames: dict[str, pd.DataFrame],
) -> bool:
    """True only when a failed mandatory measurement references absent/ambiguous columns on an intact verified frame."""
    spec = record.spec
    if (
        record.status != "failed"
        or spec is None
        or record.table != spec.table
        or spec.table not in frames
        or record.fingerprint is None
        or record.fingerprint != ledger.source_fingerprints.get(spec.table)
    ):
        return False
    expected_population = "joined_rows" if spec.table in ledger.join_audits else "analytical_rows"
    if spec.population != expected_population:
        return False
    try:
        checked = MeasurementSpec.model_validate(spec.model_dump())
    except ValueError:
        return False
    return bool(absent_or_ambiguous_columns(checked, frames[spec.table]))


def immutable_blocker(
    ledger: EvidenceLedger,
    frames: dict[str, pd.DataFrame],
    required_measurements: set[Metric],
    missing_profile: bool = False,
) -> str | None:
    """Return a terminal reason when no subsequent attempt under current contracts can succeed.

    Transient failed measurements remain retryable; failed mandatory measurements referencing
    absent or ambiguous columns on an intact reconciled frame are classified as immutable.
    Required invalid requests without repair options terminate due to a recovery-contract limitation,
    without implying substantive infeasibility of the business question.
    """
    if missing_profile:
        return "A requested table profile is unavailable."
    frame_issues = _reconciled_frame_issues(ledger, frames)
    if frame_issues:
        return frame_issues[0]
    for record in ledger.records.values():
        if (record.source == "measurement" and record.origin == "replay"
                and record.required and record.status == "failed"):
            if record.replay_failure_kind == "malformed_spec":
                return record.reason or "Invalid measurement specification for replay."
            if record.replay_failure_kind == "source_incompatible":
                return record.reason or "Source fingerprint differs from the historical measurement provenance."
            if (record.replay_failure_kind != "calculation_failed"
                    or record.spec is None
                    or record.fingerprint is None
                    or record.fingerprint != ledger.source_fingerprints.get(record.spec.table)):
                return record.reason or "Source fingerprint differs from the historical measurement provenance."
    measured = ledger.required_records()
    recomputed: dict[MeasurementSpec, MeasurementResult | GroupedResult | None] = {}
    metrics = sorted(required_measurements | ledger.requested_measurements())
    for metric in metrics:
        item = measured.get(metric)
        if (item is not None and item.status == "undefined" and item.ratio_limitation() is None
                and _matches_recomputation(item, ledger, frames, recomputed)):
            return _obligation_issue(metric, item)
    if _unrepairable_invalid_request(ledger):
        return UNREPAIRABLE_INVALID_ISSUE
    for metric in metrics:
        item = measured.get(metric)
        if item is not None and _is_immutable_absent_column_failure(item, ledger, frames):
            return _obligation_issue(metric, item)
    return None


def check_claims(report: AnalystOutput, ledger: EvidenceLedger, frames: dict[str, pd.DataFrame],
                 required_measurements: set[Metric], *, compiled: bool = True,
                 obligations: tuple[AnalyticalObligation, ...] = ()) -> list[str]:
    """Recompute against the source frames, never against the analyst's mutable namespace."""
    issues = _reconciled_frame_issues(ledger, frames)
    if compiled and not report.claims:
        issues.append("Report contains no verified claims.")
    if report.unsupported_claims:
        issues.append(
            f"Unresolved analytical obligations remain in unsupported_claims ({len(report.unsupported_claims)} item(s))."
        )
    if not report.final_report_markdown.strip() or not report.hypothesis_validation.strip():
        issues.append("Report narrative or hypothesis assessment is missing.")
    if compiled:
        narrative_refs = {int(i) for i in REFERENCE.findall(report.final_report_markdown)}
        if narrative_refs != set(range(1, len(report.claims) + 1)):
            issues.append(TextIssue.COVERAGE)
        allowed_identifiers = grounded_digit_identifiers(report, frames, obligations)
        checked_texts = (
            report.final_report_markdown,
            report.hypothesis_validation,
            *report.material_limitations,
            *(item.summary for item in report.obligations),
        )
        raw_token_leak = False
        literal_issue = False
        for text in checked_texts:
            remainder = REFERENCE.sub("", text)
            if RAW_EVIDENCE_TOKEN.search(remainder):
                raw_token_leak = True
            if (
                re.search(r"\[\[|\]\]", remainder)
                or any(int(i) > len(report.claims) for i in REFERENCE.findall(text))
                or disallowed_literal_digit_lines(text, REFERENCE, allowed_identifiers)
            ):
                literal_issue = True
        if raw_token_leak:
            issues.append("Unresolved raw evidence reference token in report text.")
        if literal_issue:
            issues.append(TextIssue.LITERALS)

        expected_by_id = {ob.obligation_id: ob for ob in obligations}
        if obligations:
            seen_ids: set[str] = set()
            contract_mismatch = False
            for item in report.obligations:
                ob = expected_by_id.get(item.obligation_id)
                if ob is None or item.obligation_id in seen_ids or item.kind != ob.kind or item.prompt != ob.prompt:
                    contract_mismatch = True
                seen_ids.add(item.obligation_id)
            missing_ids = [ob.obligation_id for ob in obligations if ob.obligation_id not in seen_ids]
            if missing_ids:
                issues.append(f"Missing analytical obligation accounting for: {', '.join(missing_ids)}.")
            if contract_mismatch:
                issues.append("Analytical obligation accounting does not match the original CDO obligations.")
        elif report.obligations:
            issues.append("Analytical obligation accounting does not match the original CDO obligations.")

        for item in report.obligations:
            if item.obligation_id not in expected_by_id:
                continue
            label_id = expected_by_id[item.obligation_id].obligation_id
            if not item.summary.strip():
                issues.append(f"Analytical obligation {label_id} is missing a summary.")
            if (len(set(item.claim_refs)) != len(item.claim_refs)
                    or any(ref < 1 or ref > len(report.claims) for ref in item.claim_refs)):
                issues.append(f"Analytical obligation {label_id} references invalid or duplicate claims.")
            else:
                summary_refs = {int(i) for i in REFERENCE.findall(item.summary)}
                if not summary_refs.issubset(item.claim_refs):
                    issues.append(
                        f"Analytical obligation {label_id} summary cites claims absent from its claim_refs."
                    )
                if any(
                    (rec := ledger.records.get(report.claims[ref - 1].evidence_id)) is not None
                    and rec.source == "measurement"
                    and not rec.required
                    for ref in item.claim_refs
                ):
                    issues.append(
                        f"Analytical obligation {label_id} cites an optional measurement (required=false); "
                        "measure obligation evidence with required=true."
                    )
            if item.status == "unresolved":
                issues.append(f"Analytical obligation {label_id} is unresolved.")
            elif item.status == "infeasible":
                issues.append(
                    f"Analytical obligation {label_id} is reported infeasible; "
                    "all original CDO obligations must be resolved for publication."
                )

    measured = ledger.required_records()
    recomputed: dict[MeasurementSpec, MeasurementResult | GroupedResult | None] = {}

    for metric in sorted(required_measurements | ledger.requested_measurements()):
        item = measured.get(metric)
        if item is None:
            issues.append(_obligation_issue(metric, None))
            continue
        if item.status == "failed":
            issues.append(_obligation_issue(metric, item))
            continue
        if item.status != "computed" and item.ratio_limitation() is None:
            issues.append(_obligation_issue(metric, item))
            if item.status == "undefined" and not _matches_recomputation(item, ledger, frames, recomputed):
                issues.append("A required scalar measurement differs from its specification or source.")
            continue
        if not _matches_recomputation(item, ledger, frames, recomputed):
            issues.append("A required scalar measurement differs from its specification or source.")

    if compiled and report.numeric_limitations != ledger.mandatory_numeric_limitations():
        issues.append("Mandatory numeric limitations differ from the profile or required measurements.")

    if _unrepairable_invalid_request(ledger):
        issues.append(UNREPAIRABLE_INVALID_ISSUE)
    if any(
        request.original.required
        and request.original.repair_options
        and (
            request.corrected_by is None
            or request.corrected_spec is None
            or request.corrected_spec not in request.original.repair_options
        )
        for request in ledger.invalid_requests.values()
    ):
        issues.append("A required measurement request is invalid and has no matching correction.")

    if not compiled:
        return issues

    for i, claim in enumerate(report.claims, 1):
        record = ledger.records.get(claim.evidence_id)
        if (record is None or record.attempt_id != ledger.attempt_id
                or not claim.evidence_id.startswith(record.key_prefix()) or record.status != "computed"
                or record.source not in {"measurement", "profiler"}):
            issues.append(f"Claim {i} lacks matching current aggregate evidence.")
            continue
        if isinstance(claim, ScalarClaim):
            if (record.legacy_count or record.numerator is not None or record.denominator is not None
                    or record.missing_column is not None
                    or record.spec != claim.spec or record.result != claim.result
                    or not _matches_recomputation(record, ledger, frames, recomputed)):
                issues.append(f"Claim {i} differs from the current verified scalar measurement.")
            continue
        expected_population = "joined_rows" if claim.table in ledger.join_audits else "analytical_rows"
        if claim.population != expected_population:
            issues.append(f"Claim {i} uses an unsupported business or entity population.")
            continue
        col = claim.missing_column
        if (record.numerator is None or record.denominator is None
                or record.spec is None or record.spec.grouping is not None
                or record.spec.method != ("missing_count" if col is not None else "row_count")
                or record.spec.population != claim.population or record.spec.filters or record.spec.column != col
                or record.table != claim.table or not _matches_recomputation(record, ledger, frames, recomputed)):
            issues.append(f"Claim {i} lacks matching current aggregate evidence.")
            continue
        counts = count_and_population(record.result)
        if counts is None:
            issues.append(f"Claim {i} lacks a defined scalar count.")
            continue
        count, rows = counts
        if (count, rows) != (claim.numerator, claim.denominator):
            issues.append(f"Claim {i} has an incorrect numerator or denominator.")
            continue
        if claim.unit == "percent" and rows == 0:
            issues.append(f"Claim {i} has an undefined percentage.")
            continue
        expected = count if claim.unit == "count" else round(100 * count / rows, 2)
        if claim.value != expected:
            issues.append(f"Claim {i} has incorrect arithmetic.")
    for chart in report.charts:
        try:
            publication_chart(chart, report.claims)
        except ValueError as exc:
            issues.append(str(exc))
    if report.presentation_plan is not None:
        issues.extend(_check_presentation_plan(report))
    return issues


def _check_presentation_plan(report: AnalystOutput) -> list[str]:
    """Validate compiled presentation_plan selectors against the compiled report."""
    plan = report.presentation_plan
    if plan is None:
        return []
    issues: list[str] = []
    valid_ids = {ob.obligation_id for ob in report.obligations}
    claim_count = len(report.claims)
    chart_count = len(report.charts)
    limit_count = len(report.material_limitations)
    if plan.lead_obligation_id is not None and plan.lead_obligation_id not in valid_ids:
        issues.append("presentation_plan.lead_obligation_id references an unknown obligation.")
    seen_sup: set[str] = set()
    for ob_id in plan.supporting_obligation_ids:
        if ob_id not in valid_ids or ob_id == plan.lead_obligation_id or ob_id in seen_sup:
            issues.append(f"presentation_plan.supporting_obligation_ids entry {ob_id!r} is invalid.")
        seen_sup.add(ob_id)
    used_charts: set[int] = set()
    if plan.lead_chart_index is not None:
        if not (1 <= plan.lead_chart_index <= chart_count):
            issues.append("presentation_plan.lead_chart_index is out of range for charts.")
        used_charts.add(plan.lead_chart_index)
    for ob_id, c_idx in plan.obligation_chart_indices.items():
        if ob_id not in valid_ids or (ob_id == plan.lead_obligation_id and plan.lead_chart_index is not None):
            issues.append(f"presentation_plan.obligation_chart_indices[{ob_id!r}] is invalid.")
        elif not (1 <= c_idx <= chart_count) or c_idx in used_charts:
            issues.append(f"presentation_plan.obligation_chart_indices[{ob_id!r}] assigns an invalid or duplicate chart.")
        else:
            used_charts.add(c_idx)
    if len(set(plan.lead_table_claim_refs)) != len(plan.lead_table_claim_refs) or any(
        not (1 <= ref <= claim_count) for ref in plan.lead_table_claim_refs
    ):
        issues.append("presentation_plan.lead_table_claim_refs contains invalid or duplicate claim references.")
    for ob_id, refs in plan.obligation_table_claim_refs.items():
        if ob_id not in valid_ids or not refs or len(set(refs)) != len(refs) or any(
            not (1 <= ref <= claim_count) for ref in refs
        ):
            issues.append(f"presentation_plan.obligation_table_claim_refs[{ob_id!r}] is invalid.")
    if plan.next_step_line_index is not None:
        lines = report.final_report_markdown.splitlines()
        if not (1 <= plan.next_step_line_index <= len(lines)):
            issues.append("presentation_plan.next_step_line_index is out of range.")
        else:
            chosen = lines[plan.next_step_line_index - 1].strip()
            if not chosen or chosen.startswith("#"):
                issues.append("presentation_plan.next_step_line_index must point to a non-empty, non-heading line.")
    if len(set(plan.lead_limitation_indices)) != len(plan.lead_limitation_indices) or any(
        not (1 <= idx <= limit_count) for idx in plan.lead_limitation_indices
    ):
        issues.append("presentation_plan.lead_limitation_indices contains invalid or duplicate indices.")
    for ob_id, indices in plan.obligation_limitation_indices.items():
        if ob_id not in valid_ids or len(set(indices)) != len(indices) or any(
            not (1 <= idx <= limit_count) for idx in indices
        ):
            issues.append(f"presentation_plan.obligation_limitation_indices[{ob_id!r}] is invalid.")
    return issues


@dataclass(frozen=True)
class Review:
    digest: str
    decision_json: str


def _report_binding_digest(report: AnalystOutput | None, ledger: EvidenceLedger) -> str | None:
    if report is None:
        return None
    data = json.dumps(
        [report.model_dump(mode="json"), ledger.attempt_id, ledger.source_fingerprints],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(data.encode()).hexdigest()


_ALLOWED_FINDING_TYPES = frozenset(get_args(CriticalFinding.model_fields["finding_type"].annotation))
_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _norm_optional_instructions(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def blocker_binding_digest(
    entry: Mapping[str, Any],
    *,
    fallback_revision_instructions: Any = None,
) -> str:
    """Deterministic SHA-256 provenance binding over one substantive blocking finding."""
    src_instr = _norm_optional_instructions(entry.get("source_revision_instructions"))
    if src_instr is None:
        src_instr = _norm_optional_instructions(fallback_revision_instructions)
    payload = {
        "finding_id": entry.get("finding_id"),
        "source_attempt": entry.get("source_attempt"),
        "source_review_digest": entry.get("source_review_digest"),
        "finding_type": entry.get("finding_type"),
        "severity": entry.get("severity"),
        "affected_insight": entry.get("affected_insight"),
        "reason": entry.get("reason"),
        "aligned_structural_failures": list(entry.get("aligned_structural_failures") or ()),
        "fix_instructions": list(entry.get("fix_instructions") or ()),
        "source_revision_instructions": src_instr,
        "original_text": entry.get("original_text"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def shared_requirements_binding_digest(shared_requirements: Sequence[Mapping[str, Any]]) -> str | None:
    """Deterministic SHA-256 binding over active review-level shared requirements."""
    if not shared_requirements:
        return None
    canonical = [
        {
            "source_attempt": req.get("source_attempt"),
            "source_review_digest": req.get("source_review_digest"),
            "linked_finding_ids": list(req.get("linked_finding_ids") or ()),
            "structural_failures": list(req.get("structural_failures") or ()),
            "required_rewrites": [
                {
                    "issue_type": rw.get("issue_type"),
                    "fix_instruction": rw.get("fix_instruction"),
                }
                for rw in (req.get("required_rewrites") or ())
                if isinstance(rw, Mapping)
            ],
            "revision_instructions": _norm_optional_instructions(req.get("revision_instructions")),
        }
        for req in shared_requirements
    ]
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def build_blocker_bindings(
    outstanding_blockers: Sequence[Mapping[str, Any]],
    shared_requirements: Sequence[Mapping[str, Any]] = (),
) -> tuple[tuple[tuple[str, str], ...], str | None]:
    """Derive compact immutable provenance bindings from authoritative active mission blockers."""
    bindings = tuple(
        (str(entry["finding_id"]), blocker_binding_digest(entry))
        for entry in outstanding_blockers
    )
    return bindings, shared_requirements_binding_digest(shared_requirements)


@dataclass
class Attempt:
    evidence: EvidenceLedger = field(default_factory=EvidenceLedger)
    report: AnalystOutput | None = None
    review: Review | None = None
    issues: tuple[str, ...] | None = None
    error: str | None = None
    selected_evidence: tuple[str, ...] = ()
    original_draft: AnalystDraft | None = None  # Analyst submission preserved when its selection was reconciled.
    coverage_source_json: str | None = None  # Private draft before a compiled narrative supplement.
    draft_obligations: tuple[DraftObligation, ...] = ()
    draft_charts: tuple[DraftChart, ...] = ()
    revisions: list[dict] = field(default_factory=list)
    outstanding_blocker_ids: tuple[str, ...] = ()
    outstanding_blocker_bindings: tuple[tuple[str, str], ...] = ()
    shared_requirements_digest: str | None = None
    revision_resolution_request: dict | None = None
    evidence_checks: list[dict] = field(default_factory=list)
    _evidence_checks_report_digest: str | None = field(default=None, repr=False, compare=False)
    replay_summary: dict | None = None
    replay_history: list[dict] = field(default_factory=list)
    evidence_history: tuple[HistoricalAttemptEvidence, ...] = ()
    primary_questions: tuple[str, ...] = ()
    business_hypothesis: str = ""
    cross_sheet_hypothesis: str = ""
    analysis_mode: str = ""
    exploration: StrategyExploration | None = None

    def bind_evidence_checks(self, frames: Mapping[str, pd.DataFrame] | None) -> list[dict]:
        """Compute and bind application-owned evidence checks against trusted frames for the current report."""
        from lib.evidence_checks import build_evidence_checks

        self.evidence_checks = build_evidence_checks(self.report, self.evidence, frames)
        self._evidence_checks_report_digest = _report_binding_digest(self.report, self.evidence)
        return self.evidence_checks

    def active_evidence_checks(self) -> list[dict]:
        """Return current report-bound evidence checks, recomputing fail-closed if unbound or stale."""
        from lib.evidence_checks import build_evidence_checks

        if self.report is None:
            return []
        current_digest = _report_binding_digest(self.report, self.evidence)
        if self._evidence_checks_report_digest is not None and self._evidence_checks_report_digest == current_digest:
            return self.evidence_checks
        return build_evidence_checks(self.report, self.evidence, None)

    def historical_record(self, evidence_id: str) -> Evidence | None:
        """Look up an underlying historical evidence record across all prior attempts."""
        for snapshot in self.evidence_history:
            if evidence_id in snapshot.records:
                return snapshot.records[evidence_id]
        return None

    def snapshot_evidence(self, attempt_number: int) -> HistoricalAttemptEvidence:
        """Capture an immutable snapshot of this attempt's complete evidence and review audit state."""
        linkage = (
            dict(self.replay_summary.get("replay_linkage", {}))
            if self.replay_summary is not None
            else {}
        )
        original_draft_json = (
            self.original_draft.model_dump_json()
            if self.original_draft is not None
            else self.coverage_source_json
        )
        res_req = (
            json.loads(json.dumps(self.revision_resolution_request))
            if self.revision_resolution_request is not None
            else None
        )
        active_checks = self.active_evidence_checks()
        saved_checks = tuple(json.loads(json.dumps(active_checks))) if active_checks else ()
        return HistoricalAttemptEvidence(
            attempt_number=attempt_number,
            attempt_id=self.evidence.attempt_id,
            records=MappingProxyType(dict(self.evidence.records)),
            invalid_requests=MappingProxyType(dict(self.evidence.invalid_requests)),
            source_fingerprints=MappingProxyType(dict(self.evidence.source_fingerprints)),
            replay_linkage=MappingProxyType(linkage),
            original_draft_json=original_draft_json,
            review_digest=self.review.digest if self.review is not None else None,
            review_decision_json=self.review.decision_json if self.review is not None else None,
            revision_resolution_request=res_req,
            evidence_checks=saved_checks,
        )

    @property
    def obligations(self) -> tuple[AnalyticalObligation, ...]:
        return obligations_for(
            self.primary_questions,
            self.business_hypothesis,
            self.cross_sheet_hypothesis,
            self.analysis_mode,
        )

    def review_payload(self) -> dict:
        charts = []
        if self.report:
            for chart in self.report.charts:
                try:
                    charts.append(publication_chart(chart, self.report.claims).model_dump())
                except ValueError:
                    continue  # The rejected proposal and deterministic failure are both included below.
        payload = {
            "attempt": self.evidence.attempt_id,
            "primary_questions": self.primary_questions,
            "business_hypothesis": self.business_hypothesis,
            "cross_sheet_hypothesis": self.cross_sheet_hypothesis,
            "obligations": [ob.model_dump() for ob in self.obligations],
            "selected_evidence": self.selected_evidence,
            "revisions": self.revisions,
            "report": self.report.model_dump(mode="json") if self.report else None,
            "evidence": self.evidence.catalog(),
            "invalid_measurement_requests": {key: request.review_payload()
                                             for key, request in self.evidence.invalid_requests.items()},
            "join_audits": {name: a.model_dump() for name, a in self.evidence.join_audits.items()},
            "populations": {name: pop.model_dump() for name, pop in self.evidence.populations.items()},
            "validation_scope": VALIDATION_SCOPE,
            "publication_charts": charts,
            "check_failures": self.issues,
        }
        if self.report is not None:
            from lib.presentation import build_presentation_preview

            try:
                payload["proposed_presentation"] = build_presentation_preview(self.report)
            except ValueError as exc:
                payload["presentation_preview_error"] = str(exc)
        if self.exploration is not None:
            payload["exploration"] = self.exploration.model_dump()
        if self.replay_summary is not None:
            payload["measurement_replay"] = self.replay_summary
        if self.revision_resolution_request is not None:
            payload["revision_resolution_request"] = self.revision_resolution_request
        active_checks = self.active_evidence_checks()
        if active_checks:
            payload["evidence_checks"] = active_checks
        return payload

    def digest(self) -> str:
        bindings = {key: r.fingerprint for key, r in self.evidence.records.items() if r.fingerprint}
        history_digest = [snap.digest_payload() for snap in self.evidence_history]
        original = self.original_draft.model_dump_json() if self.original_draft is not None else None
        parts = [self.review_payload(), self.evidence.source_fingerprints, bindings, history_digest, original]
        if self.coverage_source_json is not None:
            parts.append(self.coverage_source_json)
        if self.outstanding_blocker_ids:
            parts.append(list(self.outstanding_blocker_ids))
        if self.outstanding_blocker_bindings:
            parts.append({"outstanding_blocker_bindings": [list(pair) for pair in self.outstanding_blocker_bindings]})
        if self.shared_requirements_digest is not None:
            parts.append({"shared_requirements_digest": self.shared_requirements_digest})
        data = json.dumps(
            parts,
            sort_keys=True, separators=(",", ":"),
        )
        return hashlib.sha256(data.encode()).hexdigest()

    def paired_decision(self) -> CriticReport | None:
        if self.report is None or self.review is None or self.review.digest != self.digest():
            return None
        return CriticReport.model_validate_json(self.review.decision_json)

    def structural_blocker(self) -> str | None:
        if self.error:
            return self.error
        if self.issues:
            return self.issues[0]
        if self.report is None or self.issues is None:
            return "Required aggregate checks were not performed."
        if self.report.join_limitations != self.evidence.join_limitations():
            return "Mandatory join limitations differ from the reviewed audits."
        if self.report.numeric_limitations != self.evidence.mandatory_numeric_limitations():
            return "Mandatory numeric limitations differ from the profile or required measurements."
        if self.report.population_limitations != self.evidence.population_limitations():
            return "Mandatory population limitations differ from the current source population."
        expected_obligations = [(ob.obligation_id, ob.kind, ob.prompt) for ob in self.obligations]
        actual_obligations = [(item.obligation_id, item.kind, item.prompt) for item in self.report.obligations]
        if actual_obligations != expected_obligations:
            return "Analytical obligation accounting differs from the original CDO obligations."
        if any(item.status != "answered" for item in self.report.obligations):
            return "All original CDO obligations must be answered for publication."
        return None

    def _validate_resolution_request_envelope(self) -> tuple[list[str] | None, str | None]:
        """Validate revision_resolution_request structure, draft/attempt binding, provenance, and active blocker coverage."""
        raw_active_ids = list(self.outstanding_blocker_ids)
        if raw_active_ids and (
            any(not isinstance(fid, str) or not fid.strip() or fid != fid.strip() for fid in raw_active_ids)
            or len(set(raw_active_ids)) != len(raw_active_ids)
        ):
            return None, "Active mission blocking finding IDs are invalid or duplicated."

        binding_map: dict[str, str] = {}
        binding_ids: list[str] = []
        for pair in self.outstanding_blocker_bindings:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                return None, "Active mission blocker provenance bindings are malformed."
            fid, digest = pair
            if (
                not isinstance(fid, str) or not fid.strip() or fid != fid.strip()
                or fid in binding_map
                or not isinstance(digest, str) or _HEX_SHA256.match(digest) is None
            ):
                return None, "Active mission blocker provenance bindings are invalid or duplicated."
            binding_map[fid] = digest
            binding_ids.append(fid)

        if raw_active_ids and binding_ids and raw_active_ids != binding_ids:
            return None, "Active mission blocking finding IDs disagree with blocker provenance bindings."

        if self.shared_requirements_digest is not None:
            if not isinstance(self.shared_requirements_digest, str) or _HEX_SHA256.match(self.shared_requirements_digest) is None:
                return None, "Active mission shared requirements binding digest is invalid."
            if not (binding_ids or raw_active_ids):
                return None, "Active mission shared requirements require active mission blockers."

        active_ids = binding_ids or raw_active_ids

        if self.revision_resolution_request is None:
            if active_ids:
                return None, (
                    "Active mission blocking finding(s) require an explicit resolution request "
                    f"and Critic resolution before publication: {', '.join(active_ids)}."
                )
            return None, None

        req = self.revision_resolution_request
        if not isinstance(req, dict):
            return None, "Post-Critic revision resolution request is malformed."
        raw_items = req.get("blocking_findings")
        if not isinstance(raw_items, list) or not raw_items:
            return None, "Post-Critic revision resolution request is missing expected blocking findings."

        mode = req.get("mode", "targeted_revision")
        if mode not in {"targeted_revision", "full_recovery"}:
            return None, "Unknown resolution request mode."
        attempt_num = req.get("revision_attempt") if mode == "targeted_revision" else req.get("review_attempt")
        if not isinstance(attempt_num, int) or isinstance(attempt_num, bool) or attempt_num < 1:
            label = "revision_attempt" if mode == "targeted_revision" else "review_attempt"
            prefix = "Post-Critic revision" if mode == "targeted_revision" else "Full recovery"
            return None, f"{prefix} resolution request is missing a valid {label}."
        if self.evidence_history and attempt_num != len(self.evidence_history) + 1:
            label = "revision_attempt" if mode == "targeted_revision" else "review_attempt"
            prefix = "Post-Critic revision" if mode == "targeted_revision" else "Full recovery"
            return None, f"{prefix} resolution request {label} is stale."

        history_by_attempt = {snap.attempt_number: snap for snap in self.evidence_history}
        fallback_instr = req.get("source_revision_instructions") if mode == "targeted_revision" else None

        expected_ids: list[str] = []
        item_digests: dict[str, str] = {}
        for item in raw_items:
            if not isinstance(item, dict):
                return None, "Post-Critic revision resolution request contains a malformed blocking finding."
            fid = item.get("finding_id")
            if not isinstance(fid, str) or not fid.strip() or fid != fid.strip() or fid in expected_ids:
                return None, "Post-Critic revision resolution request has invalid or duplicate finding IDs."
            src_attempt = item.get("source_attempt")
            if (
                not isinstance(src_attempt, int)
                or isinstance(src_attempt, bool)
                or src_attempt < 1
                or src_attempt >= attempt_num
            ):
                return None, "Post-Critic revision resolution request has an invalid or stale source_attempt."
            src_review_digest = item.get("source_review_digest")
            if not isinstance(src_review_digest, str) or not src_review_digest.strip() or src_review_digest != src_review_digest.strip():
                return None, "Post-Critic revision resolution request is missing a valid source_review_digest."
            ftype = item.get("finding_type")
            if not isinstance(ftype, str) or ftype not in _ALLOWED_FINDING_TYPES:
                return None, "Post-Critic revision resolution request has a missing or invalid finding_type."
            if item.get("severity") != "block":
                return None, "Post-Critic revision resolution request blocking finding must have severity='block'."
            affected = item.get("affected_insight")
            if not isinstance(affected, str) or not affected.strip():
                return None, "Post-Critic revision resolution request is missing affected_insight."
            reason = item.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                return None, "Post-Critic revision resolution request is missing reason."
            aligned_sf = item.get("aligned_structural_failures")
            if not isinstance(aligned_sf, list) or any(not isinstance(s, str) for s in aligned_sf):
                return None, "Post-Critic revision resolution request has invalid aligned_structural_failures."
            fix_instrs = item.get("fix_instructions")
            if not isinstance(fix_instrs, list) or any(not isinstance(s, str) for s in fix_instrs):
                return None, "Post-Critic revision resolution request has invalid fix_instructions."
            orig_text = item.get("original_text")
            if not isinstance(orig_text, str) or not orig_text.strip():
                return None, "Post-Critic revision resolution request is missing original_text."
            if "source_revision_instructions" in item and item["source_revision_instructions"] is not None:
                if not isinstance(item["source_revision_instructions"], str):
                    return None, "Post-Critic revision resolution request has invalid source_revision_instructions."
            if mode == "targeted_revision":
                target = item.get("target")
                rev_text = item.get("revised_text")
                if not isinstance(target, str) or "/" not in target or not target.strip():
                    return None, "Post-Critic revision resolution request is missing a valid target."
                if not isinstance(rev_text, str) or not rev_text.strip():
                    return None, "Post-Critic revision resolution request is missing revised_text."
                if (
                    item.get("source_attempt") != req.get("source_attempt")
                    or item.get("source_review_digest") != req.get("source_review_digest")
                ):
                    return None, "Post-Critic revision resolution request item provenance disagrees with request header."
            if history_by_attempt:
                snap = history_by_attempt.get(src_attempt)
                if snap is None or snap.review_digest is None or snap.review_decision_json is None:
                    return None, "Resolution request references an unrecorded source_attempt."
                if snap.review_digest != src_review_digest:
                    return None, "Resolution request source_review_digest does not match recorded review history."
            expected_ids.append(fid)
            item_digests[fid] = blocker_binding_digest(item, fallback_revision_instructions=fallback_instr)

        raw_shared = req.get("shared_requirements")
        shared_list: list[Mapping[str, Any]] = []
        if raw_shared is not None:
            if mode != "full_recovery" or not isinstance(raw_shared, list):
                return None, "Resolution request shared_requirements is malformed."
            for sr in raw_shared:
                if not isinstance(sr, dict):
                    return None, "Resolution request shared_requirements entry is malformed."
                sr_attempt = sr.get("source_attempt")
                sr_digest = sr.get("source_review_digest")
                linked = sr.get("linked_finding_ids")
                sr_sf = sr.get("structural_failures")
                sr_rw = sr.get("required_rewrites")
                if (
                    not isinstance(sr_attempt, int) or isinstance(sr_attempt, bool)
                    or sr_attempt < 1 or sr_attempt >= attempt_num
                    or not isinstance(sr_digest, str) or not sr_digest.strip() or sr_digest != sr_digest.strip()
                    or not isinstance(linked, list) or not linked
                    or any(not isinstance(fid, str) or not fid.strip() or fid != fid.strip() for fid in linked)
                    or not isinstance(sr_sf, list) or any(not isinstance(s, str) for s in sr_sf)
                    or not isinstance(sr_rw, list)
                    or any(
                        not isinstance(rw, dict)
                        or not isinstance(rw.get("issue_type"), str)
                        or not isinstance(rw.get("fix_instruction"), str)
                        for rw in sr_rw
                    )
                ):
                    return None, "Resolution request shared_requirements entry has invalid provenance or fields."
                if history_by_attempt:
                    snap = history_by_attempt.get(sr_attempt)
                    if snap is None or snap.review_digest is None or snap.review_decision_json is None:
                        return None, "Resolution request shared_requirements references an unrecorded source_attempt."
                    if snap.review_digest != sr_digest:
                        return None, "Resolution request shared_requirements source_review_digest does not match recorded history."
                shared_list.append(sr)

        if active_ids and set(expected_ids) != set(active_ids):
            missing_from_req = [fid for fid in active_ids if fid not in set(expected_ids)]
            if missing_from_req:
                return None, (
                    "Resolution request is missing active mission blocking finding(s): "
                    f"{', '.join(missing_from_req)}."
                )
            extra_in_req = [fid for fid in expected_ids if fid not in set(active_ids)]
            return None, (
                "Resolution request contains unexpected blocking finding(s): "
                f"{', '.join(extra_in_req)}."
            )

        if binding_map:
            mismatched = [fid for fid in binding_ids if item_digests.get(fid) != binding_map[fid]]
            if mismatched:
                return None, (
                    "Resolution request blocker provenance or content does not match active mission blocker(s): "
                    f"{', '.join(mismatched)}."
                )

        actual_shared_digest = shared_requirements_binding_digest(shared_list)
        if self.shared_requirements_digest is not None:
            if mode != "full_recovery" or actual_shared_digest != self.shared_requirements_digest:
                return None, "Resolution request shared requirements do not match active mission shared requirements."
        elif binding_map and actual_shared_digest is not None:
            return None, "Resolution request contains unexpected shared requirements."

        # Bind the resolution requirement to the reviewed draft for both targeted revision and full recovery.
        if mode == "targeted_revision":
            req_src_attempt = req.get("source_attempt")
            req_src_draft = req.get("source_draft_digest")
            if (
                not isinstance(req_src_attempt, int) or isinstance(req_src_attempt, bool)
                or req_src_attempt < 1 or req_src_attempt >= attempt_num
                or not isinstance(req_src_draft, str) or not req_src_draft.strip()
            ):
                return None, "Post-Critic revision resolution request header provenance is invalid."
            rev_entries = [r for r in self.revisions if isinstance(r, dict) and r.get("stage") == "post_critic_revision"]
            if not rev_entries:
                return None, "Post-Critic revision audit record is missing for resolution verification."
            latest_rev = rev_entries[-1]
            if (latest_rev.get("status") != "validated"
                    or not isinstance(req.get("revised_draft_digest"), str)
                    or latest_rev.get("after") != req.get("revised_draft_digest")
                    or latest_rev.get("source_review_digest") != req.get("source_review_digest")):
                return None, "Post-Critic revision resolution request does not match the reviewed revised draft."
        else:
            current_digest = req.get("current_draft_digest")
            if not isinstance(current_digest, str) or not current_digest.strip():
                return None, "Full recovery resolution request is missing current_draft_digest."
            attempt_after = [
                r.get("after") for r in self.revisions
                if isinstance(r, dict) and r.get("attempt") == attempt_num and isinstance(r.get("after"), str)
            ]
            if attempt_after and attempt_after[-1] != current_digest:
                return None, "Full recovery resolution request does not match the reviewed current draft."

        return expected_ids, None

    def resolution_blocker(self, critic: CriticReport) -> str | None:
        """Enforce explicit, complete, non-contradictory Critic resolution of original blocking findings."""
        expected_ids, envelope_error = self._validate_resolution_request_envelope()
        if envelope_error is not None:
            return envelope_error
        if expected_ids is None:
            unresolved = [item.finding_id for item in critic.blocking_resolutions if not item.resolved]
            if unresolved:
                return f"Unresolved blocking finding resolution(s): {', '.join(unresolved)}."
            if critic.blocking_resolutions:
                unexpected = [item.finding_id for item in critic.blocking_resolutions]
                return f"Critic review returned unexpected blocking finding resolution(s): {', '.join(unexpected)}."
            return None

        seen_ids: list[str] = []
        by_id: dict[str, Any] = {}
        for entry in critic.blocking_resolutions:
            if entry.finding_id in by_id:
                return f"Duplicate blocking finding resolution ID: {entry.finding_id}."
            seen_ids.append(entry.finding_id)
            by_id[entry.finding_id] = entry

        expected_set = set(expected_ids)
        seen_set = set(seen_ids)
        missing = [fid for fid in expected_ids if fid not in seen_set]
        if missing:
            return f"Critic review is missing required blocking finding resolution(s): {', '.join(missing)}."
        unknown = [fid for fid in seen_ids if fid not in expected_set]
        if unknown:
            return f"Critic review returned unknown blocking finding resolution(s): {', '.join(unknown)}."

        unresolved = [fid for fid in expected_ids if not by_id[fid].resolved or not by_id[fid].rationale.strip()]
        if unresolved:
            return f"Original blocking finding(s) remain unresolved: {', '.join(unresolved)}."
        return None

    def evidence_check_blocker(self, critic: CriticReport) -> str | None:
        """Enforce complete, unique, evidence-consistent Critic attestations for all applicable checks."""
        from lib.evidence_checks import verify_evidence_check_responses

        return verify_evidence_check_responses(
            self.active_evidence_checks(),
            critic.evidence_check_responses,
        )

    def publication_blocker(self) -> str | None:
        blocker = self.structural_blocker()
        if blocker:
            return blocker
        critic = self.paired_decision()
        if critic is None:
            return "No Critic decision is bound to the current report and evidence."
        resolution_issue = self.resolution_blocker(critic)
        if resolution_issue:
            return resolution_issue
        evidence_issue = self.evidence_check_blocker(critic)
        if evidence_issue and (critic.approved or critic.evidence_check_responses):
            return evidence_issue
        if (not critic.approved or critic.structural_failures or any(f.severity == "block" for f in critic.findings)
                or not 0 <= critic.score <= 1):
            return "The Critic decision does not authorize publication."
        return None
