"""WP05B adversarial regression tests: role-bound grounded digit-containing identifiers,
unified validation/correction detection, raw evidence-token blocking (case-insensitive),
fenced code block protection, symmetric marker parsing, and value-free diagnostics."""

from datetime import date
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import agents
import missions
from lib.report_compiler import CompilationError, compile_report, evidence_ref
from lib.revision import apply_correction, correction_request
from lib.validation import (
    Evidence, TextIssue, check_claims, grounded_digit_identifiers,
    obligations_for, render_claims,
)
from schema import AnalystDraft, DraftCorrection, DraftObligation
from test_mission_reliability import draft_for, run_route, runtime, sources  # noqa: F401
from test_scalar_measurements import context, measure, pred, report_for


# ---------------------------------------------------------------------------
# 1. Explicit role-bound, grounded digit-containing identifiers (positive)
# ---------------------------------------------------------------------------

async def test_role_bound_grounded_identifiers_pass_validation_and_correction_equally():
    frame = pd.DataFrame({
        "q1_sales": [10, 20, 30],
        "address2": ["A", "B", None],
        "sku": ["SKU-1042", "Tier-1", "B2B"],
    })
    ctx = context(frame, "Sheet1")
    grouped = await measure(ctx, "sum", table="Sheet1", column="q1_sales",
                            grouping={"columns": ["sku"], "missing": "exclude"})
    ref = grouped["report_refs"][0]
    obs = obligations_for(["How does q1_sales vary by sku in Sheet1?"], "q1_sales varies across tiers.")

    draft = AnalystDraft(
        selected_evidence=[ref],
        obligations=[
            DraftObligation(
                obligation_id="H_business", status="answered", evidence_refs=[ref],
                summary=(
                    f"Column `q1_sales` in table `Sheet1` varies across "
                    f"category `SKU-1042`, category `Tier-1`, and category `B2B` [[{ref}]]."
                ),
            ),
            DraftObligation(
                obligation_id="Q1", status="answered", evidence_refs=[ref],
                summary=f"Obligation `Q1` is answered for column `q1_sales` by [[{ref}]].",
            ),
        ],
        unsupported_claims=[],
        material_limitations=["Column `address2` in table `Sheet1` was excluded from this sum."],
        validation_notes=["Verified grouped totals."],
        hypothesis_validation=(
            f"Confirmed for column `q1_sales` in table `Sheet1` comparing "
            f"category `Tier-1` and category `B2B` [[{ref}]]."
        ),
        final_report_markdown=(
            f"Addressing obligation `Q1`: column `q1_sales` in table `Sheet1` across "
            f"category `SKU-1042`, category `Tier-1`, and category `B2B` [[{ref}]]."
        ),
        charts=[],
    )
    compiled = compile_report(draft, ctx.deps.evidence, obs)
    assert not check_claims(compiled, ctx.deps.evidence, ctx.frames, obligations=obs)
    req = correction_request(draft, compiled, frames=ctx.frames, obligations=obs)
    assert req["targets"] == {}


# ---------------------------------------------------------------------------
# 2. Adversarial numerical smuggling, role mismatches, self-authorization & fences
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("snippet", [
    # Bare (unbackticked) identifiers even when grounded
    "Addressing Q1 for q1_sales in Sheet1 [[REF]].",
    "Column address2 has missing rows [[REF]].",
    "Segment SKU-1042 leads Tier-1 [[REF]].",
    # Bare backticks WITHOUT explicit role prefix (must be rejected!)
    "Addressing `Q1` [[REF]].",
    "In `Sheet1`, `q1_sales` leads [[REF]].",
    "Observed `SKU-1042` and `Tier-1` [[REF]].",
    # Wrong role prefix for grounded identifiers!
    "table `q1_sales` leads [[REF]].",
    "column `Sheet1` leads [[REF]].",
    "category `Q1` leads [[REF]].",
    "obligation `SKU-1042` leads [[REF]].",
    "column `SKU-1042` leads [[REF]].",
    "category `q1_sales` leads [[REF]].",
    # Prose-like column/table names with standalone numbers — rejected BOTH bare and role-bound!
    "Summary: `Revenue was 500` and `Profit is 999` [[REF]].",
    "Summary: column `Revenue was 500` [[REF]].",
    "Summary: column `Profit is 999` [[REF]].",
    "Summary: column `Revenue 500` [[REF]].",
    "Summary: category `Tier 1` [[REF]].",
    # Citation removal must NEVER splice fragments into a manufactured identifier match!
    "See column `q[[REF]]1_sales`.",
    "See `q[[REF]]1_sales`.",
    "See tab[[REF]]le `Sheet1`.",
    # Double backticks and fenced code blocks (even with valid role-bound syntax!)
    "column ``q1_sales`` leads [[REF]].",
    "```column `q1_sales` ``` leads [[REF]].",
    "Result [[REF]].\n```\n`q1_sales`\n```",
    "Result [[REF]].\n```\ncolumn `q1_sales`\n```",
    "Result [[REF]].\n~~~markdown\ncolumn `q1_sales`\n~~~",
    # Ungrounded backticked identifiers even with role prefix
    "obligation `Q99` [[REF]].",
    "column `fake_col2` leads [[REF]].",
    "category `Tier-9` leads [[REF]].",
    "category `SKU-9999` leads [[REF]].",
    # Mixing valid role-bound identifier with a bare numeric quantity
    "column `q1_sales` rose 15 percent [[REF]].",
    "obligation `Q1` across 3 segments [[REF]].",
    # Numeric / quantity-shaped tokens even when grounded with role prefix!
    "column `2024` [[REF]].",
    "column `100` [[REF]].",
    "column `15%` [[REF]].",
    "column `$500` [[REF]].",
    "category `100k` [[REF]].",
    "category `2x` [[REF]].",
    "category `1st` [[REF]].",
    "category `80/20` [[REF]].",
    "category `2024-01-15` [[REF]].",
    "category `Margin 15%` [[REF]].",
    "category `Fee $50` [[REF]].",
    "category `Score 0.95` [[REF]].",
    "category `Drop -5` [[REF]].",
    "category `Count 1,000` [[REF]].",
    "category `Total: 500` [[REF]].",
    "category `Revenue doubled to 500` [[REF]].",
    # Integer filter operand is NOT grounded as a category
    "category `1` [[REF]].",
    # Raw ev:... column name is never allowlisted
    "column `ev:ABCDEFGH12345678` [[REF]].",
])
async def test_adversarial_numeric_smuggling_role_mismatch_and_fences_are_rejected(snippet):
    frame = pd.DataFrame({
        "q1_sales": [10, 20],
        "address2": ["A", "B"],
        "Revenue was 500": [1, 2],
        "Profit is 999": [1, 2],
        "Revenue 500": [1, 2],
        "2024": [1, 2],
        "100": [1, 2],
        "15%": [1, 2],
        "$500": [1, 2],
        "ev:ABCDEFGH12345678": [1, 2],
        "tier_num": [1, 2],
        "d": pd.Series([date(2024, 1, 15), date(2024, 6, 1)], dtype=object),
        "uncited_col": ["SKU-9999", "Other"],
        "label": ["SKU-1042", "Tier-1"],
        "spaced": ["Tier 1", "Tier 2"],
        "tricky": ["100k", "2x"],
        "tricky2": ["1st", "80/20"],
        "tricky3": ["Margin 15%", "Fee $50"],
        "tricky4": ["Score 0.95", "Drop -5"],
        "tricky5": ["Count 1,000", "Total: 500"],
        "tricky6": ["Revenue doubled to 500", "2024-01-15"],
    })
    ctx = context(frame, "Sheet1")
    refs = []
    for col in ("label", "spaced", "tricky", "tricky2", "tricky3", "tricky4", "tricky5", "tricky6"):
        r = await measure(ctx, "sum", table="Sheet1", column="q1_sales",
                          grouping={"columns": [col], "missing": "exclude"})
        refs.append(r["report_refs"][0])
    f_int = await measure(ctx, "filtered_count", table="Sheet1",
                          filters=[pred("tier_num", "eq", "integer", "1")])
    f_date = await measure(ctx, "filtered_count", table="Sheet1",
                           filters=[pred("d", "eq", "date", "2024-01-15")])
    refs.extend([f_int["report_refs"][0], f_date["report_refs"][0]])

    obs = obligations_for(["Primary question?"], "Hypothesis.")
    tail = " ".join(f"[[{r}]]" for r in refs[1:])
    md = snippet.replace("REF", refs[0]) + " " + tail
    draft = AnalystDraft(
        selected_evidence=refs,
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[refs[0]], summary=f"Ok [[{refs[0]}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[refs[0]], summary=f"Ok [[{refs[0]}]]."),
        ],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=["Checked."],
        hypothesis_validation=f"Ok [[{refs[0]}]].",
        final_report_markdown=md,
        charts=[],
    )
    if "ev:ABCDEFGH12345678" in snippet:
        with pytest.raises(CompilationError, match="Unbracketed evidence reference token"):
            compile_report(draft, ctx.deps.evidence, obs)
        return
    compiled = compile_report(draft, ctx.deps.evidence, obs)
    issues = check_claims(compiled, ctx.deps.evidence, ctx.frames, obligations=obs)
    assert TextIssue.LITERALS in issues, f"Expected TextIssue.LITERALS for: {snippet!r}"
    req = correction_request(draft, compiled, frames=ctx.frames, obligations=obs)
    assert req["targets"], f"correction_request missed defective line(s) for: {snippet!r}"


@pytest.mark.parametrize("attack,measurement_kwargs", [
    ("ne_filter_unobserved", {
        "method": "filtered_count",
        "filters": [pred("region", "ne", "text", "SKU-9999")],
    }),
    ("ne_filter_prose_claim", {
        "method": "filtered_count",
        "filters": [pred("region", "ne", "text", "Sales hit 500")],
    }),
    ("eq_filter_zero_matches", {
        "method": "filtered_count",
        "filters": [pred("region", "eq", "text", "B2B")],
    }),
    ("event_operand_unobserved", {
        "method": "event_count",
        "event": pred("region", "eq", "text", "SKU-8888"),
    }),
])
async def test_filter_and_event_operands_cannot_self_authorize_categories(attack, measurement_kwargs):
    """Arbitrary analyst-supplied filter/event operands MUST NOT authorize category identifiers."""
    frame = pd.DataFrame({"region": ["North", "South"], "amount": [10, 20]})
    ctx = context(frame, "Sales")
    res = await measure(ctx, table="Sales", **measurement_kwargs)
    ref = res["report_refs"][0]
    token = (
        measurement_kwargs["filters"][0]["operands"][0]["value"]
        if "filters" in measurement_kwargs
        else measurement_kwargs["event"]["operands"][0]["value"]
    )
    draft = draft_for(ref, f"Finding: category `{token}`")
    compiled = compile_report(draft, ctx.deps.evidence)
    grounded = grounded_digit_identifiers(compiled, ctx.frames, ())
    assert token not in grounded.categories
    issues = check_claims(compiled, ctx.deps.evidence, ctx.frames)
    assert TextIssue.LITERALS in issues
    req = correction_request(draft, compiled, frames=ctx.frames)
    assert "report/0" in req["targets"]


# ---------------------------------------------------------------------------
# 3. Unified validation & targeted-correction workflow (end-to-end)
# ---------------------------------------------------------------------------

async def test_targeted_correction_uses_role_bound_grounded_identifiers(tmp_path, runtime):
    wb = tmp_path / "Sheet1.xlsx"
    with pd.ExcelWriter(wb) as writer:
        pd.DataFrame({"q1_sales": [10, 20], "segment": ["Tier-1", "Tier-2"]}).to_excel(writer, sheet_name="Sheet1", index=False)
        pd.DataFrame({"note_id": [1, 2]}).to_excel(writer, sheet_name="Notes", index=False)
    multi = runtime.multi.return_value.output
    multi.analysis_mode = "separate"
    multi.joins_to_execute = []
    multi.primary_questions = ["How does q1_sales differ across segments?"]
    multi.per_sheet_plans = [
        multi.per_sheet_plans[0].model_copy(update={"sheet_name": "Sheet1", "id_like_columns": [], "excluded_from_profiling": []}),
    ]
    runtime.auto_obligations = False

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        res = await measure(ctx, "sum", table="Sheet1", column="q1_sales",
                            grouping={"columns": ["segment"], "missing": "exclude"})
        ref = res["report_refs"][0]
        obs = [
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref],
                            summary=f"In table `Sheet1`, column `q1_sales` varies [[{ref}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref],
                            summary=f"Q1: q1_sales compares Tier-1 and Tier-2 [[{ref}]]."),
        ]
        draft = AnalystDraft(
            selected_evidence=[ref],
            obligations=obs,
            unsupported_claims=[],
            material_limitations=[],
            validation_notes=["Checked."],
            hypothesis_validation=f"Confirmed for column `q1_sales` [[{ref}]].",
            final_report_markdown=(
                f"In table `Sheet1`, column `q1_sales` differs between category `Tier-1` and category `Tier-2` [[{ref}]].\n"
                f"Bare `Sheet1` table lacks role prefix [[{ref}]]."
            ),
            charts=[],
        )
        return SimpleNamespace(output=draft)

    def correct(prompt, *, usage_limits):
        req = json.loads(prompt)
        # Line 0 of report and H_business already use role-bound syntax -> NOT targeted!
        assert set(req["targets"]) == {"report/1", "obligation-1/0"}
        allowed = req["allowed_identifiers"]
        assert allowed["table"] == ["Sheet1"]
        assert allowed["column"] == ["q1_sales"]
        assert allowed["obligation"] == ["Q1"]
        assert allowed["category"] == ["Tier-1", "Tier-2"]
        ref = req["targets"]["report/1"]["refs"][0]
        return SimpleNamespace(output=DraftCorrection(
            base_digest=req["base_digest"],
            reason="Use explicit role-bound references for grounded identifiers.",
            edits=[
                {"target": "report/1", "text": f"Role-bound table `Sheet1` line [[{ref}]]."},
                {"target": "obligation-1/0", "text": f"Obligation `Q1`: column `q1_sales` compares category `Tier-1` and category `Tier-2` [[{ref}]]."},
            ],
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = correct
    result = await missions.execute_multi_sheet_mission(str(wb))
    assert runtime.correction.await_count == 1
    assert result["validation_status"] == "scoped_checks_passed", result["reason"]
    assert result["presentation_status"] == "generated", result["reason"]
    assert "column `q1_sales`" in result["narrative"]


@pytest.mark.parametrize("bad_edit", [
    "- Fixed [[REF]] [[broken",
    "- Fixed [[REF]] broken]]",
    "- Fixed [[[REF]]]",
    "- Fixed [[REF]] and ev:ABCDEFGHJKLMNPQR",
    "- Fixed [[REF]] and EV:ABCDEFGHJKLMNPQR",
    "- Fixed [[REF]] and [ev:7KM4T3NW2H6QX5RP:count]",
])
async def test_apply_correction_rejects_malformed_markers_and_raw_tokens(bad_edit):
    ctx = context(pd.DataFrame({"amount": [4, 5]}))
    row = await measure(ctx, "sum", column="amount")
    ref = row["report_refs"][0]
    draft = draft_for(ref, "1. Sales")
    compiled = compile_report(draft, ctx.deps.evidence)
    req = correction_request(draft, compiled, frames=ctx.frames)
    correction = DraftCorrection(
        base_digest=req["base_digest"],
        reason="Attempted fix.",
        edits=[{"target": "report/0", "text": bad_edit.replace("REF", ref)}],
    )
    with pytest.raises(ValueError, match="preserve the requested line and its citations"):
        apply_correction(draft, req, correction)


# ---------------------------------------------------------------------------
# 4. Raw evidence-token leakage blocking (compile_report + check_claims, case-insensitive)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["narrative", "hypothesis", "limitation", "obligation"])
@pytest.mark.parametrize("leaked_token", [
    "ev:ABCDEFGHJKLMNPQR",          # alpha-only lowercase prefix
    "EV:ABCDEFGHJKLMNPQR",          # alpha-only UPPERCASE prefix
    "Ev:ABCDEFGHJKLMNPQR",          # alpha-only mixed-case prefix
    "[EV:ABCDEFGHJKLMNPQR]",        # single-bracketed uppercase alpha-only
    "`EV:ABCDEFGHJKLMNPQR`",        # backticked uppercase alpha-only
    "ev:7KM4T3NW2H6QX5RP:count",    # digit-containing with suffix
    "EV:7KM4T3NW2H6QX5RP:PERCENT",  # uppercase with suffix
    "ev:abcdefghjklmnpqr",          # lowercase token
])
async def test_raw_evidence_tokens_blocked_in_every_compiled_field(field, leaked_token):
    ctx = context(pd.DataFrame({"amount": [10, 20]}))
    ref = (await measure(ctx, "sum", column="amount"))["report_refs"][0]
    obs = obligations_for(["Total?"], "Hypothesis.")
    md = f"Sales [[{ref}]]."
    hyp = f"Hyp [[{ref}]]."
    lims = ["Scope applies."]
    ob_sum = f"Answered [[{ref}]]."
    if field == "narrative":
        md += f" Also see {leaked_token}."
    elif field == "hypothesis":
        hyp += f" Also see {leaked_token}."
    elif field == "limitation":
        lims = [f"See {leaked_token}."]
    else:
        ob_sum += f" Also see {leaked_token}."
    draft = AnalystDraft(
        selected_evidence=[ref],
        obligations=[
            DraftObligation(obligation_id="H_business", status="answered", evidence_refs=[ref], summary=f"Ok [[{ref}]]."),
            DraftObligation(obligation_id="Q1", status="answered", evidence_refs=[ref], summary=ob_sum),
        ],
        unsupported_claims=[], material_limitations=lims,
        validation_notes=["Ok."], hypothesis_validation=hyp, final_report_markdown=md, charts=[],
    )
    with pytest.raises(CompilationError, match="Unbracketed evidence reference token"):
        compile_report(draft, ctx.deps.evidence, obs)


@pytest.mark.parametrize("raw_token", ["ev:ABCDEFGHJKLMNPQR", "EV:ABCDEFGHJKLMNPQR", "Ev:ABCDEFGHJKLMNPQR"])
async def test_check_claims_blocks_alpha_only_raw_token_as_non_text_issue(raw_token):
    """Defense-in-depth: tampered/direct AnalystOutput with alpha-only ev:/EV: never publishes or triggers correction."""
    ctx = context(pd.DataFrame({"amount": [10, 20]}))
    row = await measure(ctx, "sum", column="amount")
    report = report_for(row["claim"])
    report.final_report_markdown = f"Sales [[1]] and raw {raw_token}."
    issues = check_claims(report, ctx.deps.evidence, ctx.frames)
    assert "Unresolved raw evidence reference token in report text." in issues
    assert not all(isinstance(i, TextIssue) for i in issues)


# ---------------------------------------------------------------------------
# 5. Symmetric marker parsing (DRAFT_MARKER vs REFERENCE)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("malformed", [
    "Total [[[1]]].",
    "Total [[1]]].",
    "Total [[[1]].",
    "Total [see [[1]]].",
])
async def test_reference_rejects_nested_and_adjacent_brackets_symmetrically(malformed):
    ctx = context(pd.DataFrame({"amount": [10, 20]}))
    row = await measure(ctx, "sum", column="amount")
    report = report_for(row["claim"])
    report.final_report_markdown = malformed
    issues = check_claims(report, ctx.deps.evidence, ctx.frames)
    assert TextIssue.LITERALS in issues
    assert render_claims(malformed, report) == malformed


async def test_adjacent_double_bracket_citations_compile_and_render_cleanly():
    ctx = context(pd.DataFrame({"amount": [10, 20]}))
    r1 = (await measure(ctx, "sum", column="amount"))["report_refs"][0]
    r2 = (await measure(ctx, "mean", column="amount"))["report_refs"][0]
    draft = AnalystDraft(
        selected_evidence=[r1, r2], obligations=[], unsupported_claims=[], material_limitations=[],
        validation_notes=["Ok."], hypothesis_validation=f"Confirmed ([[{r1}]]).",
        final_report_markdown=f"Results **[[{r1}]]**[[{r2}]].", charts=[],
    )
    compiled = compile_report(draft, ctx.deps.evidence)
    assert not check_claims(compiled, ctx.deps.evidence, ctx.frames)
    rendered = render_claims(compiled.final_report_markdown, compiled)
    assert "30 source column units" in rendered and "15 source column units" in rendered


# ---------------------------------------------------------------------------
# 6. Value-free, actionable CompilationError diagnostics
# ---------------------------------------------------------------------------

async def test_compilation_error_diagnostics_are_specific_and_value_free():
    ctx = context(pd.DataFrame({"amount": [10, 20]}))
    ledger = ctx.deps.evidence
    legacy = json.loads(await agents.measure_table(ctx, "Records"))
    typed_sum = await measure(ctx, "sum", column="amount")
    typed_mean = await measure(ctx, "mean", column="amount")
    failed = await measure(ctx, "sum", column="absent", required=False)
    py_key = ledger.add(Evidence("python", "computed", scalar=1.0))

    sum_ref = typed_sum["report_refs"][0]
    mean_ref = typed_mean["report_refs"][0]
    count_ref = legacy["report_refs"][0]
    bare_legacy = evidence_ref(legacy["evidence_id"])
    secret = "SECRET_USER_VALUE_999"

    cases = [
        ([f"[[{sum_ref}]]"], f"[[{sum_ref}]]", "without [[...]] brackets"),
        ([f" {sum_ref}"], f"[[{sum_ref}]]", "surrounding whitespace"),
        ([sum_ref], "Total [[1]].", "Positional numeric markers"),
        ([sum_ref], f"Total [[{sum_ref}]] and [[{mean_ref}]].", "missing from selected_evidence"),
        ([typed_sum["evidence_id"]], f"[[{typed_sum['evidence_id']}]]", "Raw evidence_id keys"),
        ([bare_legacy], f"[[{bare_legacy}]]", "explicit :count or :percent"),
        ([f"{sum_ref}:count"], f"[[{sum_ref}:count]]", "without adding :count or :percent"),
        ([sum_ref.lower()], f"[[{sum_ref.lower()}]]", "casing differs"),
        ([evidence_ref(py_key)], f"[[{evidence_ref(py_key)}]]", "Exploratory Python evidence"),
        ([py_key], f"[[{py_key}]]", "Exploratory Python evidence"),
        ([evidence_ref(failed["evidence_id"])], f"[[{evidence_ref(failed['evidence_id'])}]]", "Non-publishable measurement evidence"),
        ([failed["evidence_id"]], f"[[{failed['evidence_id']}]]", "Non-publishable measurement evidence"),
        ([secret], f"[[{secret}]]", "Selection lacks matching current aggregate evidence"),
        ([sum_ref], f"[[{sum_ref}]] and [[{secret}]].", "does not identify selected current evidence"),
        ([sum_ref], f"[[{sum_ref}]] and [see [[{sum_ref}]]].", "Malformed evidence marker"),
        ([sum_ref], f"[[{sum_ref}]] and {count_ref}.", "Unbracketed evidence reference token"),
    ]
    for sel, md, expected in cases:
        draft = AnalystDraft(
            selected_evidence=sel, obligations=[], unsupported_claims=[], material_limitations=[],
            validation_notes=["Ok."], hypothesis_validation="Ok.", final_report_markdown=md, charts=[],
        )
        with pytest.raises(CompilationError) as exc_info:
            compile_report(draft, ledger)
        msg = str(exc_info.value)
        assert expected in msg, f"Expected {expected!r} in {msg!r}"
        assert secret not in msg

    empty_ctx = context(pd.DataFrame({"v": []}))
    empty_row = json.loads(await agents.measure_table(empty_ctx, "Records"))
    bad_pct = empty_row["report_refs"][0].replace(":count", ":percent")
    with pytest.raises(CompilationError, match="empty population has no defined percentage"):
        compile_report(draft_for(bad_pct), empty_ctx.deps.evidence)


async def test_unbracketed_raw_token_blocks_without_correction_and_recovers_on_retry(sources, runtime):
    prompts = []

    async def analyst(prompt, *, deps):
        prompts.append(prompt)
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        ref = row["report_refs"][0]
        if len(prompts) == 1:
            draft = draft_for(ref, "Sales total")
            draft.final_report_markdown += " See EV:ABCDEFGHJKLMNPQR."
            return SimpleNamespace(output=draft)
        return SimpleNamespace(output=draft_for(ref, "Sales total"))

    runtime.analyst.side_effect = analyst
    result = await run_route("csv", sources)
    assert runtime.analyst.await_count == 2
    runtime.correction.assert_not_called()
    assert result["validation_status"] == "scoped_checks_passed", result["reason"]
    assert result["presentation_status"] == "generated", result["reason"]
    diag = json.loads(prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    assert any("Unbracketed evidence reference token" in f for f in diag["check_failures"])
