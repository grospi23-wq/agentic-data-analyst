"""Build, preview, and verify concise executive presentations from Critic-reviewed reports."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from decimal import Decimal, ROUND_HALF_EVEN
import re
from typing import Any

from lib.evidence_charts import (
    KeyId,
    disambiguate_key_labels,
    display_grouped_title,
    display_scalar_label,
    publication_chart,
    typed_key_id,
)
from lib.measurements import GroupedResult, MeasurementResult, ScalarClaim
from lib.population import ROW_SCOPE
from lib.validation import RAW_EVIDENCE_TOKEN, REFERENCE, VALIDATION_SCOPE, describe_claim
from schema import (
    AggregateClaim,
    AnalystOutput,
    ChartSpec,
    CriticReport,
    FormatterLayout,
    ObligationResponse,
    PresentationSpec,
    SlideContent,
    TableSpec,
)

SHORT_REF = re.compile(r"\[C([1-9][0-9]{0,5})\]")
_INTERNAL_OBLIGATION_ID = re.compile(r"\b(?:H_business|H_cross_sheet|Q[1-9][0-9]*)\b")
_NEXT_STEP_PREFIX = re.compile(
    r"^(?:[-*•]\s*)?(?:\*\*)?(?:next\s+step|recommended\s+next\s+step|recommended\s+action)(?:\*\*)?\s*:\s*",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")
_ABBREV_END = re.compile(r"(?:\b(?:vs|e\.g|i\.e|dr|mr|ms|no|fig|approx|est)\.)\s*$", re.IGNORECASE)
_MD_BULLET = re.compile(r"^(?:[-*•]\s+)")
_MD_HEADING = re.compile(r"^#{1,6}\s+")

_MAX_GROUP_TABLE_ROWS = 12
_MAX_SCALAR_TABLE_ROWS = 10


# ---------------------------------------------------------------------------
# Precision-safe formatting (never guesses units/currency; numerically distinct)
# ---------------------------------------------------------------------------

def _round_decimal(value: Decimal, decimals: int) -> str:
    if decimals <= 0:
        quant = Decimal("1")
        rounded = value.quantize(quant, rounding=ROUND_HALF_EVEN)
        return f"{rounded:,f}" if abs(rounded) >= 1000 else format(rounded, "f")
    quant = Decimal("1").scaleb(-decimals)
    rounded = value.quantize(quant, rounding=ROUND_HALF_EVEN)
    if rounded == 0:
        rounded = Decimal("0").quantize(quant)
    text = format(rounded, "f")
    if "." in text:
        int_part, frac_part = text.split(".", 1)
        if abs(rounded) >= 1000:
            sign = "-" if int_part.startswith("-") else ""
            digits = int_part.lstrip("-")
            int_part = f"{sign}{int(digits):,}"
        if value == rounded:
            frac_part = frac_part.rstrip("0")
        return f"{int_part}.{frac_part}" if frac_part else int_part
    return text


def format_decimal_set(values: Sequence[Decimal], *, base_decimals: int = 2, max_decimals: int = 12) -> dict[Decimal, str]:
    """Format exact Decimals so distinct values stay numerically distinguishable and ties stay equal."""
    distinct = list(dict.fromkeys(values))
    if not distinct:
        return {}
    if all(v == v.to_integral_value() for v in distinct):
        return {v: _round_decimal(v, 0) for v in distinct}
    decimals = base_decimals
    while decimals <= max_decimals:
        quant = Decimal("1").scaleb(-decimals)
        # Check numeric equality after rounding (prevents 0 vs 0.00001 collapsing to "0" and "0.00").
        numeric_rounded = {v.quantize(quant, rounding=ROUND_HALF_EVEN) for v in distinct}
        if len(numeric_rounded) == len(distinct):
            return {v: _round_decimal(v, decimals) for v in distinct}
        decimals += 1
    return {v: format(v.normalize(), "f") for v in distinct}


def _collect_claim_decimals(report: AnalystOutput) -> dict[Decimal, str]:
    values: list[Decimal] = []
    for claim in report.claims:
        if isinstance(claim, AggregateClaim):
            values.append(Decimal(str(claim.value)))
        elif isinstance(claim.result, MeasurementResult):
            if claim.result.value is not None:
                values.append(Decimal(claim.result.value))
        else:
            if claim.result.comparison is not None and claim.result.comparison.value is not None:
                values.append(Decimal(claim.result.comparison.value))
            if claim.result.total is not None and claim.result.total.value is not None:
                values.append(Decimal(claim.result.total.value))
            for row in claim.result.groups:
                if row.measure.value is not None:
                    values.append(Decimal(row.measure.value))
                if row.share is not None and row.share.value is not None:
                    values.append(Decimal(row.share.value))
    return format_decimal_set(values)


def _format_scalar_value(claim: AggregateClaim | ScalarClaim, value_map: dict[Decimal, str]) -> str:
    if isinstance(claim, AggregateClaim):
        if claim.unit == "count":
            return f"{claim.numerator:,}"
        num = Decimal(str(claim.value))
        return f"{value_map.get(num, _round_decimal(num, 2))}%"
    res = claim.result
    if isinstance(res, GroupedResult):
        if res.comparison is not None and res.comparison.value is not None:
            num = Decimal(res.comparison.value)
            unit = f" {res.comparison_unit}" if res.comparison_unit else ""
            return f"{value_map.get(num, _round_decimal(num, 2))}{unit}"
        return ""
    if res.value is None:
        return "undefined"
    num = Decimal(res.value)
    text = value_map.get(num, _round_decimal(num, 2))
    if res.unit == "percent":
        return f"{text}%"
    if res.unit == "rows":
        return f"{text} rows"
    if res.unit == "correlation coefficient":
        return f"r = {text}"
    return text


def render_short_refs(text: str, report: AnalystOutput) -> str:
    """Replace every compiled [[k]] marker with stable short reference [Ck]."""
    def replace(match: re.Match) -> str:
        index = int(match[1])
        if index < 1 or index > len(report.claims):
            raise ValueError(f"Unresolved claim reference [[{index}]] in reviewed text.")
        return f"[C{index}]"

    return REFERENCE.sub(replace, text)


def render_visible_text(text: str, report: AnalystOutput, value_map: dict[Decimal, str]) -> str:
    """Replace [[k]] with concise precision-safe values plus short reference [Ck] without paraphrasing."""
    def replace(match: re.Match) -> str:
        index = int(match[1])
        if index < 1 or index > len(report.claims):
            raise ValueError(f"Unresolved claim reference [[{index}]] in reviewed text.")
        claim = report.claims[index - 1]
        val = _format_scalar_value(claim, value_map)
        return f"{val} [C{index}]" if val else f"[C{index}]"

    return REFERENCE.sub(replace, text)


def _split_sentences(text: str) -> list[str]:
    """Split text into complete sentences at semantic boundaries without mid-sentence truncation."""
    collapsed = " ".join(part.strip() for part in text.splitlines() if part.strip())
    if not collapsed:
        return []
    parts = _SENTENCE_BOUNDARY.split(collapsed)
    merged: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if merged and _ABBREV_END.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _headline_and_detail(text: str) -> tuple[str, str, list[str]]:
    """Split standalone reviewed prose into complete headline, optional subtitle, and remaining sentences."""
    sentences = _split_sentences(text)
    if not sentences:
        return "", "", []
    if len(sentences) == 1:
        return sentences[0], "", []
    return sentences[0], sentences[1], sentences[2:]


def _clean_markdown_line(line: str) -> str:
    return _MD_BULLET.sub("", line.strip()).strip()


def _extract_next_step(report: AnalystOutput, value_map: dict[Decimal, str]) -> tuple[str | None, int | None]:
    """Return (formatted_next_step, 1-based line_index) only from an explicitly selected or labeled reviewed line."""
    lines = report.final_report_markdown.splitlines()
    plan = report.presentation_plan
    if plan is not None and plan.next_step_line_index is not None:
        idx = plan.next_step_line_index
        if not (1 <= idx <= len(lines)):
            raise ValueError("presentation_plan.next_step_line_index is out of range.")
        raw = lines[idx - 1].strip()
        if not raw or raw.startswith("#"):
            raise ValueError("presentation_plan.next_step_line_index must point to a non-empty, non-heading line.")
        cleaned = _NEXT_STEP_PREFIX.sub("", raw).strip() or raw
        return render_visible_text(cleaned, report, value_map), idx
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and _NEXT_STEP_PREFIX.match(stripped):
            cleaned = _NEXT_STEP_PREFIX.sub("", stripped).strip()
            if cleaned:
                return render_visible_text(cleaned, report, value_map), idx
    return None, None


# ---------------------------------------------------------------------------
# Deterministic compact evidence table builder (typed keys, no truncation)
# ---------------------------------------------------------------------------

def _format_cell_support(res: MeasurementResult) -> str:
    if res.ratio is not None:
        return f"{res.ratio.numerator_sum.value} / {res.ratio.denominator_sum.value}"
    if res.denominator is not None and res.numerator is not None:
        return f"{res.numerator} / {res.denominator}"
    return f"n={res.valid}"


def _format_table_measure(res: MeasurementResult, local_map: dict[Decimal, str]) -> str:
    if res.value is None:
        return "undefined"
    num = Decimal(res.value)
    text = local_map.get(num, _round_decimal(num, 2))
    if res.unit == "percent":
        return f"{text}%"
    if res.unit == "correlation coefficient":
        return f"r = {text}"
    return text


def _same_metric_contract(left: ScalarClaim, right: ScalarClaim) -> bool:
    return (
        left.spec.table == right.spec.table
        and left.spec.method == right.spec.method
        and left.spec.column == right.spec.column
        and left.spec.second_column == right.spec.second_column
        and left.spec.numerator_column == right.spec.numerator_column
        and left.spec.denominator_column == right.spec.denominator_column
        and left.spec.population == right.spec.population
        and left.spec.missing_policy == right.spec.missing_policy
        and left.spec.ratio_scale == right.spec.ratio_scale
        and left.spec.denominator_policy == right.spec.denominator_policy
        and left.spec.event == right.spec.event
        and left.spec.filters == right.spec.filters
    )


def _try_build_crosstab_table(claim_refs: list[int], report: AnalystOutput, *, strict: bool = False) -> TableSpec | None:
    """Build a domain-agnostic 2D stratified table using typed key identities and explicit omission handling."""
    strat_pair = next(
        (
            (ref, report.claims[ref - 1])
            for ref in claim_refs
            if isinstance(report.claims[ref - 1], ScalarClaim)
            and isinstance(report.claims[ref - 1].result, GroupedResult)
            and report.claims[ref - 1].spec.grouping is not None
            and len(report.claims[ref - 1].spec.grouping.columns) == 2
            and len(report.claims[ref - 1].result.groups) >= 1
        ),
        None,
    )
    if strat_pair is None:
        return None
    strat_ref, strat_claim = strat_pair
    assert isinstance(strat_claim, ScalarClaim) and isinstance(strat_claim.result, GroupedResult)
    assert strat_claim.spec.grouping is not None
    if len(strat_claim.result.groups) > _MAX_GROUP_TABLE_ROWS:
        if strict:
            raise ValueError("Stratified evidence table exceeds compact display capacity without truncation.")
        return None

    col0, col1 = strat_claim.spec.grouping.columns
    ids0: list[KeyId] = list(dict.fromkeys(typed_key_id(g.key[0]) for g in strat_claim.result.groups))
    ids1: list[KeyId] = list(dict.fromkeys(typed_key_id(g.key[1]) for g in strat_claim.result.groups))

    # Choose the smaller dimension (<= 4 distinct values) as table columns; tie-break deterministically.
    if len(ids1) <= 4 and (len(ids1) <= len(ids0) or len(ids0) > 4):
        row_idx, col_idx = 0, 1
        row_col, col_col = col0, col1
        row_ids, col_ids = ids0, ids1
    elif len(ids0) <= 4:
        row_idx, col_idx = 1, 0
        row_col, col_col = col1, col0
        row_ids, col_ids = ids1, ids0
    else:
        return None
    if len(col_ids) < 2:
        return None

    # Look for a verified overall 1-column grouped claim on col_col matching the exact same metric contract.
    overall_pair = next(
        (
            (ref, report.claims[ref - 1])
            for ref in claim_refs
            if ref != strat_ref
            and isinstance(report.claims[ref - 1], ScalarClaim)
            and isinstance(report.claims[ref - 1].result, GroupedResult)
            and report.claims[ref - 1].spec.grouping is not None
            and report.claims[ref - 1].spec.grouping.columns == (col_col,)
            and _same_metric_contract(strat_claim, report.claims[ref - 1])
        ),
        None,
    )

    # Preserve typed key identities across every lookup (prevents None vs "missing" or 1 vs "1" collisions).
    cell_lookup: dict[tuple[KeyId, KeyId], MeasurementResult] = {}
    all_decimals: list[Decimal] = []
    for g in strat_claim.result.groups:
        rk = typed_key_id(g.key[row_idx])
        ck = typed_key_id(g.key[col_idx])
        cell_lookup[(rk, ck)] = g.measure
        if g.measure.value is not None:
            all_decimals.append(Decimal(g.measure.value))

    overall_lookup: dict[KeyId, MeasurementResult] = {}
    overall_omitted = 0
    overall_group_count = 0
    used_refs = [strat_ref]
    if overall_pair is not None:
        ov_ref, ov_claim = overall_pair
        assert isinstance(ov_claim, ScalarClaim) and isinstance(ov_claim.result, GroupedResult)
        used_refs.append(ov_ref)
        overall_omitted = ov_claim.result.omitted_groups
        overall_group_count = len(ov_claim.result.groups)
        for g in ov_claim.result.groups:
            ck = typed_key_id(g.key[0])
            overall_lookup[ck] = g.measure
            if g.measure.value is not None:
                all_decimals.append(Decimal(g.measure.value))

    row_labels = disambiguate_key_labels(row_ids)
    col_labels = disambiguate_key_labels(col_ids)
    local_map = format_decimal_set(all_decimals)
    include_higher = len(col_ids) == 2
    headers = [row_col, *(col_labels[ck] for ck in col_ids)]
    if include_higher:
        headers.append("Higher value")

    strat_omitted = strat_claim.result.omitted_groups
    absent_cell = "Omitted" if strat_omitted > 0 else "No rows"

    def _higher_label(measures: list[MeasurementResult | None]) -> str:
        if len(measures) != 2 or measures[0] is None or measures[1] is None:
            return "N/A"
        if measures[0].value is None or measures[1].value is None:
            return "N/A"
        left_val, right_val = Decimal(measures[0].value), Decimal(measures[1].value)
        if left_val == right_val:
            return "Tie"
        return col_labels[col_ids[0]] if left_val > right_val else col_labels[col_ids[1]]

    rows: list[list[str]] = []
    for rk in row_ids:
        measures = [cell_lookup.get((rk, ck)) for ck in col_ids]
        cells = [
            absent_cell if m is None else f"{_format_table_measure(m, local_map)} ({_format_cell_support(m)})"
            for m in measures
        ]
        row = [row_labels[rk], *cells]
        if include_higher:
            row.append(_higher_label(measures))
        rows.append(row)

    highlight_rows: list[int] = []
    if overall_lookup:
        ov_absent = "Omitted" if overall_omitted > 0 else "No rows"
        ov_measures = [overall_lookup.get(ck) for ck in col_ids]
        ov_cells = [
            ov_absent if m is None else f"{_format_table_measure(m, local_map)} ({_format_cell_support(m)})"
            for m in ov_measures
        ]
        ov_row = ["Overall", *ov_cells]
        if include_higher:
            ov_row.append(_higher_label(ov_measures))
        highlight_rows.append(len(rows))
        rows.append(ov_row)

    footnote_parts: list[str] = []
    if strat_omitted > 0:
        footnote_parts.append(
            f"{strat_omitted} additional group(s) omitted beyond top-{len(strat_claim.result.groups)} limit; "
            "'Omitted' cells may contain observations."
        )
    if overall_omitted > 0:
        footnote_parts.append(
            f"{overall_omitted} overall group(s) omitted beyond top-{overall_group_count} limit."
        )
    footnote = " ".join(footnote_parts)

    ref_tags = ", ".join(f"[C{r}]" for r in used_refs)
    caption = f"{display_grouped_title(strat_claim, 'measure')} ({ref_tags})"
    return TableSpec(
        caption=caption,
        headers=headers,
        rows=rows,
        claim_refs=used_refs,
        highlight_rows=highlight_rows,
        footnote=footnote,
    )


def build_table_spec(claim_refs: list[int], report: AnalystOutput, *, strict: bool = False) -> TableSpec | None:
    """Build a compact verified evidence table from compiled claims without silent truncation."""
    valid_refs = [r for r in dict.fromkeys(claim_refs) if 1 <= r <= len(report.claims)]
    if not valid_refs:
        if strict:
            raise ValueError("Table requires at least one valid claim reference.")
        return None
    if strict and len(valid_refs) != len(claim_refs):
        raise ValueError("Table claim_refs must be distinct and within compiled claims.")

    crosstab = _try_build_crosstab_table(valid_refs, report, strict=strict)
    if crosstab is not None:
        if strict and set(crosstab.claim_refs) != set(valid_refs):
            raise ValueError("Table claim_refs do not match the verified cross-tabulation sources.")
        return crosstab

    # Single grouped claim table
    grouped_refs = [
        r for r in valid_refs
        if isinstance(report.claims[r - 1], ScalarClaim) and isinstance(report.claims[r - 1].result, GroupedResult)
    ]
    if len(grouped_refs) == 1 and len(valid_refs) == 1:
        ref = grouped_refs[0]
        claim = report.claims[ref - 1]
        assert isinstance(claim, ScalarClaim) and isinstance(claim.result, GroupedResult)
        assert claim.spec.grouping is not None
        groups = claim.result.groups
        if not groups:
            if strict:
                raise ValueError("Grouped table has no rows.")
            return None
        if len(groups) > _MAX_GROUP_TABLE_ROWS:
            if strict:
                raise ValueError("Grouped evidence table exceeds compact display capacity without truncation.")
            return None

        n_cols = len(claim.spec.grouping.columns)
        col_maps = [
            disambiguate_key_labels([typed_key_id(g.key[col_i]) for g in groups])
            for col_i in range(n_cols)
        ]
        decimals = [Decimal(g.measure.value) for g in groups if g.measure.value is not None]
        share_decimals = [Decimal(g.share.value) for g in groups if g.share is not None and g.share.value is not None]
        local_map = format_decimal_set(decimals)
        share_map = format_decimal_set(share_decimals)
        has_share = any(g.share is not None and g.share.value is not None for g in groups)
        cols = list(claim.spec.grouping.columns)
        headers = [*cols, "Support", "Value"]
        if has_share:
            headers.append("Share")
        rows: list[list[str]] = []
        for g in groups:
            key_vals = [col_maps[col_i][typed_key_id(g.key[col_i])] for col_i in range(n_cols)]
            row = [*key_vals, _format_cell_support(g.measure), _format_table_measure(g.measure, local_map)]
            if has_share:
                if g.share is not None and g.share.value is not None:
                    s_dec = Decimal(g.share.value)
                    row.append(f"{share_map.get(s_dec, _round_decimal(s_dec, 2))}%")
                else:
                    row.append("—")
            rows.append(row)
        footnote = (
            f"{claim.result.omitted_groups} additional group(s) omitted beyond top-{len(groups)} limit."
            if claim.result.omitted_groups > 0
            else ""
        )
        return TableSpec(
            caption=f"{display_grouped_title(claim, 'measure')} ([C{ref}])",
            headers=headers,
            rows=rows,
            claim_refs=[ref],
            footnote=footnote,
        )

    # Scalar / aggregate claims table (never silently truncated)
    scalar_refs = [
        r for r in valid_refs
        if not (isinstance(report.claims[r - 1], ScalarClaim) and isinstance(report.claims[r - 1].result, GroupedResult))
    ]
    if not scalar_refs:
        if strict:
            raise ValueError("Requested table claims cannot be rendered as a compact table.")
        return None
    if strict and len(scalar_refs) != len(valid_refs):
        raise ValueError("Table cannot silently drop grouped claims.")
    if len(scalar_refs) > _MAX_SCALAR_TABLE_ROWS:
        if strict:
            raise ValueError("Scalar evidence table exceeds compact display capacity without truncation.")
        return None

    decimals: list[Decimal] = []
    tables_used: set[str] = set()
    for ref in scalar_refs:
        c = report.claims[ref - 1]
        tables_used.add(c.spec.table if isinstance(c, ScalarClaim) else c.table)
        if isinstance(c, AggregateClaim):
            decimals.append(Decimal(str(c.value)))
        elif isinstance(c.result, MeasurementResult) and c.result.value is not None:
            decimals.append(Decimal(c.result.value))

    include_table = len(tables_used) > 1
    row_names = [display_scalar_label(report.claims[ref - 1], include_table=include_table) for ref in scalar_refs]
    if len(set(row_names)) != len(row_names):
        row_names = [display_scalar_label(report.claims[ref - 1], include_table=True) for ref in scalar_refs]
    if len(set(row_names)) != len(row_names):
        row_names = [report.claims[ref - 1].label for ref in scalar_refs]

    local_map = format_decimal_set(decimals)
    rows = []
    for ref, label in zip(scalar_refs, row_names, strict=True):
        c = report.claims[ref - 1]
        if isinstance(c, AggregateClaim):
            support = f"{c.numerator} / {c.denominator}"
            val = _format_scalar_value(c, local_map)
        else:
            assert isinstance(c.result, MeasurementResult)
            support = _format_cell_support(c.result)
            val = _format_table_measure(c.result, local_map)
        rows.append([label, support, val, f"[C{ref}]"])
    ref_tags = ", ".join(f"[C{r}]" for r in scalar_refs)
    return TableSpec(
        caption=f"Verified measurements ({ref_tags})",
        headers=["Measurement", "Support", "Value", "Ref"],
        rows=rows,
        claim_refs=scalar_refs,
    )


# ---------------------------------------------------------------------------
# Slide text extraction, reference collection, and speaker notes builder
# ---------------------------------------------------------------------------

def _slide_visible_strings(slide: SlideContent) -> list[str]:
    parts: list[str] = [slide.title]
    if slide.kicker:
        parts.append(slide.kicker)
    if slide.subtitle:
        parts.append(slide.subtitle)
    if slide.callout_heading:
        parts.append(slide.callout_heading)
    parts.extend(slide.callout_bullets)
    parts.extend(slide.body_bullets)
    if slide.next_step:
        parts.append(slide.next_step)
    parts.extend(slide.caveats)
    if slide.metric_callout:
        parts.append(slide.metric_callout)
    if slide.table is not None:
        parts.append(slide.table.caption)
        parts.extend(slide.table.headers)
        for row in slide.table.rows:
            parts.extend(row)
        if slide.table.footnote:
            parts.append(slide.table.footnote)
    return parts


def _refs_in_text(text: str) -> list[int]:
    return [int(m) for m in SHORT_REF.findall(text)]


def _refs_on_slide(slide: SlideContent, chart_claim_refs: Sequence[int] = ()) -> list[int]:
    refs: list[int] = []
    for part in _slide_visible_strings(slide):
        refs.extend(_refs_in_text(part))
    if slide.table is not None:
        refs.extend(slide.table.claim_refs)
    refs.extend(chart_claim_refs)
    return list(dict.fromkeys(refs))


def _attach_audit_notes(
    sections: dict[str, list[SlideContent]],
    report: AnalystOutput,
    critic: CriticReport | None,
    *,
    slide_meta: list[dict[str, Any]],
) -> None:
    """Populate validated speaker notes once per canonical claim with cross-references and full audit record."""
    slides = [slide for group in sections.values() for slide in group]
    total = len(slides)
    if total == 0:
        return

    home_slide: dict[int, int] = {}
    slide_refs: list[list[int]] = []
    for idx, (slide, meta) in enumerate(zip(slides, slide_meta, strict=True), 1):
        refs = _refs_on_slide(slide, meta.get("chart_claim_refs", ()))
        for ob in meta.get("obligations", ()):
            refs.extend(ob.claim_refs)
        refs = list(dict.fromkeys(refs))
        slide_refs.append(refs)
        for r in refs:
            home_slide.setdefault(r, idx)
    for claim_idx in range(1, len(report.claims) + 1):
        home_slide.setdefault(claim_idx, total)

    canonical_by_claim = {
        idx: f"[C{idx}] {describe_claim(claim)}"
        for idx, claim in enumerate(report.claims, 1)
    }

    for idx, (slide, meta, refs) in enumerate(zip(slides, slide_meta, slide_refs, strict=True), 1):
        lines: list[str] = []
        if idx == 1:
            lines.append(f"Hypothesis assessment: {render_short_refs(report.hypothesis_validation, report)}")
            lines.append(f"Validation scope: {VALIDATION_SCOPE}")

        for ob in meta.get("obligations", ()):
            lines.append(f"Obligation {ob.obligation_id} ({ob.status}): {ob.prompt}")
            lines.append(f"Answer: {render_short_refs(ob.summary, report)}")

        if slide.chart is not None:
            c_refs = meta.get("chart_claim_refs", ())
            c_tags = ", ".join(f"[C{r}]" for r in c_refs) if c_refs else "verified"
            lines.append(f"Chart mapping: {slide.chart.title} ({slide.chart.chart_type}; claims: {c_tags})")
            lines.append("Graphical values use up to 15 significant digits; canonical precision is in the referenced [Ck] entries.")

        if slide.table is not None:
            t_tags = ", ".join(f"[C{r}]" for r in slide.table.claim_refs)
            lines.append(f"Table mapping: {slide.table.caption} (claims: {t_tags})")

        defined_here = [r for r in range(1, len(report.claims) + 1) if home_slide[r] == idx]
        cross_refs = [r for r in refs if home_slide[r] != idx]
        if defined_here:
            lines.append("Canonical evidence:")
            for r in defined_here:
                lines.append(canonical_by_claim[r])
        if cross_refs:
            lines.append("Evidence cross-references:")
            for r in cross_refs:
                lines.append(f"[C{r}] See Slide {home_slide[r]} notes.")

        if idx == total:
            lines.append("Reviewed narrative (short references):")
            lines.append(render_short_refs(report.final_report_markdown, report))
            all_limits = _all_limitations_and_warnings(report, critic)
            if all_limits:
                lines.append("Limitations and cautions:")
                lines.extend(all_limits)

        slide.speaker_notes = "\n".join(lines)


def _all_limitations_and_warnings(report: AnalystOutput, critic: CriticReport | None) -> list[str]:
    items: list[str] = [
        *report.population_limitations,
        *report.join_limitations,
        *report.numeric_limitations,
        *(render_short_refs(item, report) for item in report.material_limitations),
    ]
    if critic is not None:
        items.extend(
            f"Critic caution ({finding.affected_insight}): {finding.reason}"
            for finding in critic.findings
            if finding.severity == "warn"
        )
    return items


# ---------------------------------------------------------------------------
# Core executive deck construction
# ---------------------------------------------------------------------------

def _validate_checked_charts(report: AnalystOutput) -> list[tuple[int, ChartSpec, list[int]]]:
    checked: list[tuple[int, ChartSpec, list[int]]] = []
    for idx, chart in enumerate(report.charts, 1):
        pub = publication_chart(chart, report.claims)
        refs = list(chart.claim_refs)
        if not refs:
            for dp in chart.data_points:
                for c_idx, claim in enumerate(report.claims, 1):
                    if claim.label == dp.label and c_idx not in refs:
                        refs.append(c_idx)
        checked.append((idx, pub, refs))
    return checked


def _build_executive_sections(
    report: AnalystOutput,
    critic: CriticReport | None,
) -> tuple[dict[str, list[SlideContent]], list[dict[str, Any]]]:
    if not report.claims:
        raise ValueError("Cannot build an executive presentation without verified claims.")
    if not report.hypothesis_validation.strip() or not report.final_report_markdown.strip():
        raise ValueError("Cannot build an executive presentation without reviewed hypothesis and narrative.")

    checked_charts = _validate_checked_charts(report)
    chart_by_index = {idx: (pub, refs) for idx, pub, refs in checked_charts}
    value_map = _collect_claim_decimals(report)
    next_step, next_step_line_idx = _extract_next_step(report, value_map)

    plan = report.presentation_plan
    sections: dict[str, list[SlideContent]] = {}
    slide_meta: list[dict[str, Any]] = []
    surfaced_material_indices: set[int] = set()
    assigned_charts: set[int] = set()

    def _material_caveats_for(indices: Iterable[int]) -> list[str]:
        out: list[str] = []
        for m_idx in indices:
            if not (1 <= m_idx <= len(report.material_limitations)):
                raise ValueError(f"Material limitation index {m_idx} is out of range.")
            out.append(render_visible_text(report.material_limitations[m_idx - 1], report, value_map))
            surfaced_material_indices.add(m_idx)
        return out

    if report.obligations:
        ob_by_id = {ob.obligation_id: ob for ob in report.obligations}
        if plan is not None and plan.lead_obligation_id is not None:
            if plan.lead_obligation_id not in ob_by_id:
                raise ValueError(f"Unknown lead_obligation_id {plan.lead_obligation_id!r}.")
            lead_id = plan.lead_obligation_id
        elif "H_business" in ob_by_id:
            lead_id = "H_business"
        elif "H_cross_sheet" in ob_by_id:
            lead_id = "H_cross_sheet"
        else:
            lead_id = report.obligations[0].obligation_id
        lead_ob = ob_by_id[lead_id]

        supporting_ids: list[str] = []
        if plan is not None and plan.supporting_obligation_ids:
            for ob_id in plan.supporting_obligation_ids:
                if ob_id not in ob_by_id or ob_id == lead_id:
                    raise ValueError(f"Invalid supporting_obligation_id {ob_id!r}.")
                if ob_id not in supporting_ids:
                    supporting_ids.append(ob_id)
        for ob in report.obligations:
            if ob.obligation_id != lead_id and ob.obligation_id not in supporting_ids:
                supporting_ids.append(ob.obligation_id)

        lead_chart_idx: int | None = None
        ob_chart_map: dict[str, int] = {}
        if plan is not None:
            if plan.lead_chart_index is not None:
                if plan.lead_chart_index not in chart_by_index:
                    raise ValueError("lead_chart_index is out of range.")
                lead_chart_idx = plan.lead_chart_index
                assigned_charts.add(lead_chart_idx)
            for ob_id, c_idx in plan.obligation_chart_indices.items():
                if ob_id not in ob_by_id or c_idx not in chart_by_index or c_idx in assigned_charts:
                    raise ValueError(f"Invalid chart assignment for obligation {ob_id!r}.")
                if ob_id == lead_id:
                    lead_chart_idx = c_idx
                else:
                    ob_chart_map[ob_id] = c_idx
                assigned_charts.add(c_idx)

        for c_idx, _, c_refs in checked_charts:
            if c_idx in assigned_charts:
                continue
            ref_set = set(c_refs)
            if lead_chart_idx is None and (ref_set & set(lead_ob.claim_refs)):
                lead_chart_idx = c_idx
                assigned_charts.add(c_idx)
                continue
            matched = next(
                (oid for oid in supporting_ids if oid not in ob_chart_map and (ref_set & set(ob_by_id[oid].claim_refs))),
                None,
            )
            if matched is not None:
                ob_chart_map[matched] = c_idx
                assigned_charts.add(c_idx)

        explicit_limit_claims = set(plan.lead_limitation_indices) if plan else set()
        if plan:
            for idxs in plan.obligation_limitation_indices.values():
                explicit_limit_claims.update(idxs)

        auto_limits_by_slot: dict[str, list[int]] = {}
        for m_idx, lim_text in enumerate(report.material_limitations, 1):
            if m_idx in explicit_limit_claims:
                continue
            lim_refs = {int(r) for r in REFERENCE.findall(lim_text)}
            if not lim_refs:
                continue
            matching_slots = [oid for oid in supporting_ids if lim_refs & set(ob_by_id[oid].claim_refs)]
            if len(matching_slots) == 1 and len(auto_limits_by_slot.get(matching_slots[0], ())) < 2:
                auto_limits_by_slot.setdefault(matching_slots[0], []).append(m_idx)
            elif not matching_slots and (lim_refs & set(lead_ob.claim_refs)) and len(auto_limits_by_slot.get(lead_id, ())) < 2:
                auto_limits_by_slot.setdefault(lead_id, []).append(m_idx)

        # Opening slide (clean executive kicker, no internal IDs)
        lead_text = render_visible_text(lead_ob.summary, report, value_map)
        headline, subtitle, extra_lead = _headline_and_detail(lead_text)
        hyp_text = render_visible_text(report.hypothesis_validation, report, value_map)
        callout_bullets = list(extra_lead)
        if hyp_text.strip() and hyp_text.strip().casefold() != lead_text.strip().casefold():
            if not subtitle:
                subtitle = _split_sentences(hyp_text)[0]
                callout_bullets.extend(_split_sentences(hyp_text)[1:3])
            else:
                hyp_sents = _split_sentences(hyp_text)
                if hyp_sents and hyp_sents[0].casefold() not in lead_text.casefold():
                    callout_bullets.extend(hyp_sents[:2])

        lead_chart: ChartSpec | None = None
        lead_chart_refs: list[int] = []
        if lead_chart_idx is not None:
            lead_chart, lead_chart_refs = chart_by_index[lead_chart_idx]

        lead_table: TableSpec | None = None
        if lead_chart is None and plan is not None and plan.lead_table_claim_refs:
            lead_table = build_table_spec(plan.lead_table_claim_refs, report, strict=True)

        lead_lim_indices = list(plan.lead_limitation_indices) if plan else []
        for m_idx in auto_limits_by_slot.get(lead_id, ()):
            if m_idx not in lead_lim_indices:
                lead_lim_indices.append(m_idx)
        lead_caveats = _material_caveats_for(lead_lim_indices)

        if lead_chart is not None and not callout_bullets:
            if lead_caveats:
                callout_bullets = list(lead_caveats)
                lead_caveats = []
            elif supporting_ids:
                first_sup = ob_by_id[supporting_ids[0]]
                first_sent = _split_sentences(render_visible_text(first_sup.summary, report, value_map))
                if first_sent:
                    callout_bullets = [first_sent[0]]

        if not any([subtitle, callout_bullets, lead_chart, lead_table, next_step, lead_caveats]):
            fallback_lines = [
                render_visible_text(_clean_markdown_line(line), report, value_map)
                for i, line in enumerate(report.final_report_markdown.splitlines(), 1)
                if line.strip() and not _MD_HEADING.match(line.strip()) and i != next_step_line_idx
            ]
            callout_bullets = [line for line in fallback_lines if line][:2]

        opening_slide = SlideContent(
            slide_type="opening",
            kicker="EXECUTIVE SUMMARY",
            title=headline,
            subtitle=subtitle,
            callout_heading="Key context" if (lead_chart is not None and callout_bullets) else "",
            callout_bullets=callout_bullets if lead_chart is not None else [],
            body_bullets=[] if lead_chart is not None else callout_bullets,
            next_step=next_step,
            caveats=lead_caveats,
            chart=lead_chart,
            table=lead_table,
        )
        sections["opening"] = [opening_slide]
        slide_meta.append({"obligations": [lead_ob], "chart_claim_refs": lead_chart_refs})

        sup_entries: list[tuple[ObligationResponse, ChartSpec | None, list[int], TableSpec | None, list[str]]] = []
        for oid in supporting_ids:
            ob = ob_by_id[oid]
            ob_chart: ChartSpec | None = None
            ob_chart_refs: list[int] = []
            if oid in ob_chart_map:
                ob_chart, ob_chart_refs = chart_by_index[ob_chart_map[oid]]

            ob_table: TableSpec | None = None
            if ob_chart is None:
                if plan is not None and oid in plan.obligation_table_claim_refs:
                    ob_table = build_table_spec(plan.obligation_table_claim_refs[oid], report, strict=True)
                elif ob.claim_refs:
                    ob_table = build_table_spec(ob.claim_refs, report, strict=False)

            ob_lim_indices = list(plan.obligation_limitation_indices.get(oid, ())) if plan else []
            for m_idx in auto_limits_by_slot.get(oid, ()):
                if m_idx not in ob_lim_indices:
                    ob_lim_indices.append(m_idx)
            ob_caveats = _material_caveats_for(ob_lim_indices)
            sup_entries.append((ob, ob_chart, ob_chart_refs, ob_table, ob_caveats))

        idx_cursor = 0
        group_budget = len(sup_entries) > 5
        while idx_cursor < len(sup_entries):
            ob, ob_chart, ob_chart_refs, ob_table, ob_caveats = sup_entries[idx_cursor]
            if (
                group_budget
                and ob_chart is None
                and ob_table is None
                and idx_cursor + 1 < len(sup_entries)
                and sup_entries[idx_cursor + 1][1] is None
                and sup_entries[idx_cursor + 1][3] is None
            ):
                ob2, _, _, _, ob2_caveats = sup_entries[idx_cursor + 1]
                t1 = render_visible_text(ob.summary, report, value_map)
                t2 = render_visible_text(ob2.summary, report, value_map)
                slide = SlideContent(
                    slide_type="evidence",
                    kicker="SUPPORTING EVIDENCE",
                    title="Supporting findings",
                    body_bullets=[t1, t2],
                    caveats=list(dict.fromkeys([*ob_caveats, *ob2_caveats])),
                )
                sections[f"finding-{ob.obligation_id}-{ob2.obligation_id}"] = [slide]
                slide_meta.append({"obligations": [ob, ob2], "chart_claim_refs": []})
                idx_cursor += 2
                continue

            ob_text = render_visible_text(ob.summary, report, value_map)
            ob_head, ob_sub, ob_rest = _headline_and_detail(ob_text)
            if ob_chart is not None:
                callout = [*([ob_sub] if ob_sub else []), *ob_rest]
                slide = SlideContent(
                    slide_type="evidence",
                    kicker="EVIDENCE",
                    title=ob_head,
                    subtitle="",
                    callout_heading="Finding summary" if callout else "",
                    callout_bullets=callout,
                    caveats=ob_caveats,
                    chart=ob_chart,
                )
            elif ob_table is not None:
                slide = SlideContent(
                    slide_type="evidence",
                    kicker="EVIDENCE",
                    title=ob_head,
                    subtitle=ob_sub,
                    body_bullets=ob_rest,
                    caveats=ob_caveats,
                    table=ob_table,
                )
            else:
                slide = SlideContent(
                    slide_type="evidence",
                    kicker="EVIDENCE",
                    title=ob_head,
                    subtitle=ob_sub,
                    body_bullets=ob_rest,
                    caveats=ob_caveats,
                )
            sections[f"finding-{ob.obligation_id}"] = [slide]
            slide_meta.append({"obligations": [ob], "chart_claim_refs": ob_chart_refs})
            idx_cursor += 1

        for c_idx, checked, c_refs in checked_charts:
            if c_idx in assigned_charts:
                continue
            slide = SlideContent(
                slide_type="evidence",
                kicker="EVIDENCE",
                title=checked.title,
                callout_heading="Verified visual",
                callout_bullets=[
                    f"Backed by {', '.join(f'[C{r}]' for r in c_refs)}." if c_refs else "Backed by verified evidence."
                ],
                chart=checked,
            )
            sections[f"chart-{c_idx}"] = [slide]
            slide_meta.append({"obligations": [], "chart_claim_refs": c_refs})
    else:
        hyp_text = render_visible_text(report.hypothesis_validation, report, value_map)
        headline, subtitle, hyp_rest = _headline_and_detail(hyp_text)
        raw_lines = [
            (i, _clean_markdown_line(line))
            for i, line in enumerate(report.final_report_markdown.splitlines(), 1)
            if line.strip() and not _MD_HEADING.match(line.strip())
        ]
        narrative_bullets = [
            render_visible_text(text, report, value_map)
            for i, text in raw_lines
            if i != next_step_line_idx and text
        ]
        lead_chart: ChartSpec | None = None
        lead_chart_refs: list[int] = []
        if checked_charts:
            c_idx, lead_chart, lead_chart_refs = checked_charts[0]
            assigned_charts.add(c_idx)

        lead_bullets = [*hyp_rest, *narrative_bullets[:3]]
        overflow_bullets = narrative_bullets[3:]
        opening_slide = SlideContent(
            slide_type="opening",
            kicker="EXECUTIVE SUMMARY",
            title=headline,
            subtitle=subtitle,
            callout_heading="Key findings" if (lead_chart is not None and lead_bullets) else "",
            callout_bullets=lead_bullets if lead_chart is not None else [],
            body_bullets=[] if lead_chart is not None else lead_bullets,
            next_step=next_step,
            chart=lead_chart,
        )
        sections["opening"] = [opening_slide]
        slide_meta.append({"obligations": [], "chart_claim_refs": lead_chart_refs})

        if overflow_bullets:
            sections["finding-summary"] = [
                SlideContent(
                    slide_type="evidence",
                    kicker="EVIDENCE",
                    title="Supporting findings",
                    body_bullets=overflow_bullets[:6],
                )
            ]
            slide_meta.append({"obligations": [], "chart_claim_refs": []})

        for c_idx, checked, c_refs in checked_charts:
            if c_idx in assigned_charts:
                continue
            sections[f"chart-{c_idx}"] = [
                SlideContent(
                    slide_type="evidence",
                    kicker="EVIDENCE",
                    title=checked.title,
                    callout_heading="Verified visual",
                    callout_bullets=[
                        f"Backed by {', '.join(f'[C{r}]' for r in c_refs)}." if c_refs else "Backed by verified evidence."
                    ],
                    chart=checked,
                )
            ]
            slide_meta.append({"obligations": [], "chart_claim_refs": c_refs})

    # Remaining decision-relevant constraints -> Scope slide only when substantive constraints remain.
    # Internal validation boilerplate (VALIDATION_SCOPE) lives in validated speaker notes, never on visible slides.
    data_specific_pop_limits = [l for l in report.population_limitations if l != ROW_SCOPE]
    unsurfaced_material = [
        render_visible_text(lim, report, value_map)
        for m_idx, lim in enumerate(report.material_limitations, 1)
        if m_idx not in surfaced_material_indices
    ]
    critic_warnings = [
        f"Critic caution ({finding.affected_insight}): {finding.reason}"
        for finding in (critic.findings if critic is not None else ())
        if finding.severity == "warn"
    ]
    has_substantive_scope = bool(
        data_specific_pop_limits
        or report.join_limitations
        or report.numeric_limitations
        or unsurfaced_material
        or critic_warnings
    )

    if has_substantive_scope:
        remaining_limits: list[str] = [
            *report.population_limitations,
            *report.join_limitations,
            *report.numeric_limitations,
            *unsurfaced_material,
            *critic_warnings,
        ]
        chunks: list[list[str]] = []
        current: list[str] = []
        char_count = 0
        for item in remaining_limits:
            if current and (len(current) >= 6 or char_count + len(item) > 780):
                chunks.append(current)
                current = []
                char_count = 0
            current.append(item)
            char_count += len(item)
        if current:
            chunks.append(current)

        scope_slides: list[SlideContent] = []
        for idx, chunk in enumerate(chunks, 1):
            title = "Scope, limitations, and cautions" if idx == 1 else "Additional scope and limitations"
            scope_slides.append(
                SlideContent(
                    slide_type="scope",
                    kicker="SCOPE & LIMITATIONS",
                    title=title,
                    subtitle="",
                    body_bullets=chunk,
                )
            )
            slide_meta.append({"obligations": [], "chart_claim_refs": []})
        sections["scope"] = scope_slides

    _attach_audit_notes(sections, report, critic, slide_meta=slide_meta)
    return sections, slide_meta


def reviewed_sections(report: AnalystOutput, critic: CriticReport) -> dict[str, list[SlideContent]]:
    """Build deterministic, Critic-bound executive presentation sections with complete audit notes."""
    sections, _ = _build_executive_sections(report, critic)
    return sections


def build_presentation_preview(report: AnalystOutput) -> dict[str, Any]:
    """Build a compact, digest-bound summary of proposed visible slides for Critic review."""
    sections, slide_meta = _build_executive_sections(report, critic=None)
    layout = default_layout(sections)
    slides = resolve_layout(layout, sections)
    projected: list[dict[str, Any]] = []
    for idx, (slide, meta) in enumerate(zip(slides, slide_meta, strict=True), 1):
        entry: dict[str, Any] = {
            "slide_index": idx,
            "slide_type": slide.slide_type,
            "kicker": slide.kicker,
            "title": slide.title,
            "evidence_refs": [f"C{r}" for r in _refs_on_slide(slide, meta.get("chart_claim_refs", ()))],
        }
        if slide.subtitle:
            entry["subtitle"] = slide.subtitle
        if slide.body_bullets:
            entry["body_bullets"] = list(slide.body_bullets)
        if slide.callout_bullets:
            entry["callout_bullets"] = list(slide.callout_bullets)
        if slide.next_step:
            entry["next_step"] = slide.next_step
        if slide.caveats:
            entry["scoped_caveats"] = list(slide.caveats)
        if slide.chart is not None:
            entry["chart"] = {
                "chart_type": slide.chart.chart_type,
                "title": slide.chart.title,
                "value_format": slide.chart.value_format,
                "claim_refs": list(meta.get("chart_claim_refs", ())),
                "data_points": [dp.model_dump() for dp in slide.chart.data_points],
            }
        if slide.table is not None:
            entry["table"] = slide.table.model_dump()
        projected.append(entry)
    return {
        "slide_count": len(projected),
        "slides": projected,
    }


def default_layout(sections: dict[str, list[SlideContent]]) -> FormatterLayout:
    """Deterministic section order: opening first, supporting evidence/charts in order, scope last."""
    first_candidates = ("opening", "title")
    last_candidates = ("scope", "limitations")
    first = [name for name in first_candidates if name in sections]
    last = [name for name in last_candidates if name in sections]
    middle = [name for name in sections if name not in first and name not in last]
    return FormatterLayout(section_order=[*first, *middle, *last])


def resolve_layout(layout: FormatterLayout, sections: dict[str, list[SlideContent]]) -> list[SlideContent]:
    """Validate that every reviewed section is included exactly once with the opening slide first."""
    order = layout.section_order
    expected_first = "opening" if "opening" in sections else "title"
    if not order or order[0] != expected_first or len(order) != len(sections) or set(order) != sections.keys():
        raise ValueError("The layout must include each reviewed section exactly once, with the opening slide first.")
    return [slide for section in order for slide in sections[section]]


# ---------------------------------------------------------------------------
# Deterministic coverage check across visible slides and speaker notes
# ---------------------------------------------------------------------------

def verify_presentation_coverage(
    spec: PresentationSpec,
    report: AnalystOutput,
    critic: CriticReport,
) -> None:
    """Fail closed if any reviewed claim, chart, table, obligation, narrative, limitation, or warning is missing or altered."""
    if not spec.slides:
        raise ValueError("Presentation contains no slides.")
    first = spec.slides[0]
    if first.slide_type == "title" or not first.title.strip():
        raise ValueError("Opening slide must be substantive with a non-empty headline.")
    if not any([first.subtitle, first.body_bullets, first.callout_bullets, first.chart, first.table, first.next_step, first.caveats]):
        raise ValueError("Opening slide cannot be a cover-only page.")

    claim_count = len(report.claims)
    visible_all: list[str] = []
    notes_all: list[str] = []
    for slide in spec.slides:
        if slide.kicker and _INTERNAL_OBLIGATION_ID.search(slide.kicker):
            raise ValueError(f"Internal obligation identifier leaked into slide kicker: {slide.kicker!r}.")
        vis = _slide_visible_strings(slide)
        visible_all.extend(vis)
        notes_all.append(slide.speaker_notes)
        for text in (*vis, slide.speaker_notes):
            if RAW_EVIDENCE_TOKEN.search(text) or REFERENCE.search(text):
                raise ValueError("Unresolved raw or positional evidence marker leaked into presentation.")
            for ref in _refs_in_text(text):
                if ref < 1 or ref > claim_count:
                    raise ValueError(f"Presentation references unknown claim [C{ref}].")
        if slide.table is not None:
            expected_table = build_table_spec(slide.table.claim_refs, report, strict=True)
            if expected_table is None or slide.table != expected_table:
                raise ValueError("Rendered table differs from the verified source measurements.")

    joined_visible = "\n".join(visible_all)
    if "STRATEGIC ANALYSIS | CONFIDENTIAL" in joined_visible:
        raise ValueError("Forbidden boilerplate label detected on visible slide.")
    if VALIDATION_SCOPE in joined_visible:
        raise ValueError("Internal validation scope boilerplate must live in speaker notes, not visible slides.")

    # Verify each canonical claim appears EXACTLY ONCE in speaker notes and cross-references resolve.
    home_by_claim: dict[int, int] = {}
    for c_idx, claim in enumerate(report.claims, 1):
        canonical = f"[C{c_idx}] {describe_claim(claim)}"
        matches = [s_idx for s_idx, notes in enumerate(notes_all, 1) if canonical in notes]
        if len(matches) != 1:
            raise ValueError(
                f"Canonical evidence entry [C{c_idx}] must appear exactly once in speaker notes (found {len(matches)})."
            )
        home_by_claim[c_idx] = matches[0]

    for s_idx, (slide, notes) in enumerate(zip(spec.slides, notes_all, strict=True), 1):
        referenced = _refs_on_slide(slide)
        for r in referenced:
            home = home_by_claim[r]
            if home != s_idx and f"[C{r}] See Slide {home} notes." not in notes:
                raise ValueError(f"Slide {s_idx} references [C{r}] without a valid cross-reference to Slide {home} notes.")

    # Verify approved chart coverage (exact chart_type, title, value_format, and data_points).
    expected_charts = [publication_chart(chart, report.claims) for chart in report.charts]
    actual_charts = [slide.chart for slide in spec.slides if slide.chart is not None]
    if len(actual_charts) != len(expected_charts):
        raise ValueError("Rendered chart count differs from approved report charts.")
    remaining_expected = list(expected_charts)
    for actual in actual_charts:
        match_idx = next(
            (
                i for i, exp in enumerate(remaining_expected)
                if exp.chart_type == actual.chart_type
                and exp.title == actual.title
                and exp.value_format == actual.value_format
                and exp.data_points == actual.data_points
            ),
            None,
        )
        if match_idx is None:
            raise ValueError("Rendered chart does not match an approved publication chart.")
        remaining_expected.pop(match_idx)

    # Verify full reviewed narrative, hypothesis, obligations, validation scope, limitations, and Critic warnings.
    combined_notes = "\n".join(notes_all)
    combined_all = f"{joined_visible}\n{combined_notes}"
    if VALIDATION_SCOPE not in combined_notes:
        raise ValueError("Validation scope is missing from speaker notes.")
    if render_short_refs(report.hypothesis_validation, report) not in combined_notes:
        raise ValueError("Reviewed hypothesis assessment is missing from speaker notes.")
    if render_short_refs(report.final_report_markdown, report) not in combined_notes:
        raise ValueError("Full reviewed narrative is missing from speaker notes.")
    for ob in report.obligations:
        ob_header = f"Obligation {ob.obligation_id} ({ob.status}): {ob.prompt}"
        ob_answer = f"Answer: {render_short_refs(ob.summary, report)}"
        if ob_header not in combined_notes or ob_answer not in combined_notes:
            raise ValueError(f"Obligation {ob.obligation_id} is missing from speaker notes.")

    value_map = _collect_claim_decimals(report)
    data_specific_pop = [l for l in report.population_limitations if l != ROW_SCOPE]
    for limit in report.population_limitations:
        if limit not in combined_notes:
            raise ValueError("Mandatory population limitation is missing from speaker notes.")
        if (limit != ROW_SCOPE or data_specific_pop) and limit not in joined_visible:
            raise ValueError("Mandatory population limitation is missing from visible slides.")
    for limit in (*report.join_limitations, *report.numeric_limitations):
        if limit not in joined_visible or limit not in combined_notes:
            raise ValueError("Mandatory join or numeric limitation is missing from slides or notes.")
    for lim in report.material_limitations:
        vis_lim = render_visible_text(lim, report, value_map)
        short_lim = render_short_refs(lim, report)
        if vis_lim not in joined_visible or short_lim not in combined_notes:
            raise ValueError("Material limitation is missing from visible slides or speaker notes.")
    for finding in critic.findings:
        if finding.severity == "warn":
            caution = f"Critic caution ({finding.affected_insight}): {finding.reason}"
            if caution not in joined_visible or caution not in combined_notes:
                raise ValueError("Critic warning is missing from visible slides or speaker notes.")
    if not combined_all.strip():
        raise ValueError("Presentation content is empty.")
