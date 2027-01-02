"""Focused offline regressions for the four K8 reliability fixes against master @ 100bf5d2:
1. Critic association contract: exact mathematical zero vs negligible/near-zero correlation (no tolerance).
2. Exact, unambiguous backtick-enclosed grounded column identifiers containing digits (positive + adversarial).
3. Ineffective correction detection and actionable retry feedback without extra inference calls.
4. Consistent numeric-literal and citation rules across all correction types including missing_citation.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

import agents
from lib.critic_review import _EVIDENCE_CHECK_FIELD_GUIDE, critic_review_payload
from lib.evidence_checks import (
    build_evidence_checks,
    classify_evidence_check_responses,
    verify_evidence_check_responses,
)
from lib.report_compiler import compile_report
from lib.revision import apply_correction, correction_request, diagnose_ineffective_correction
from lib.validation import Attempt, TextIssue, check_claims, grounded_digit_identifiers, obligations_for
from schema import (
    AnalystDraft,
    AssertedAssociation,
    AssociationCheckResponse,
    CorrectedLine,
    CriticReport,
    DraftCorrection,
)
from service_layer import run_analysis_pipeline
from test_mission_reliability import draft_for, run_route, runtime, sources  # noqa: F401
from test_scalar_measurements import context, measure


# ---------------------------------------------------------------------------
# 1. Critic association contract: exact zero vs negligible nonzero correlation
# ---------------------------------------------------------------------------

async def test_association_contract_distinguishes_exact_zero_from_negligible_nonzero():
    """Exact sign validation stays strict (no arbitrary tolerance):
    - Tiny negative r (~ -0.003745) has sign='negative': direction='zero' MUST still block,
      while direction='unspecified' (for negligible/near-zero wording) and 'negative' pass.
    - Mathematically exact zero r (0) has sign='zero': direction='zero' passes while 'negative'/'positive' block."""
    # Tiny negative Pearson r (r ≈ -0.003745, matching the observed negligible-negative magnitude).
    df_tiny = pd.DataFrame({
        "setup_minutes": [10, 70, 130, 189],
        "activated_within_7d": [1, 0, 0, 1],
    })
    ctx = context(df_tiny, "onboarding")
    p = await measure(ctx, "pearson", table="onboarding", column="setup_minutes", second_column="activated_within_7d")
    val = float(p["claim"]["result"]["value"])
    assert -0.005 < val < -0.002
    ref = p["report_refs"][0]
    compiled = compile_report(
        draft_for(ref, "Essentially no linear relationship between `setup_minutes` and `activated_within_7d`"),
        ctx.deps.evidence,
    )
    checks = build_evidence_checks(compiled, ctx.deps.evidence, ctx.frames)
    assert len(checks) == 1
    assert checks[0]["measured_pairs"][0]["sign"] == "negative"
    assert "exact zero" in checks[0]["scope_note"] and "unspecified" in checks[0]["scope_note"]

    def _resp(direction: str) -> list[AssociationCheckResponse]:
        return [AssociationCheckResponse(
            check_id="EC1",
            kind="association",
            asserted_associations=[AssertedAssociation(
                columns=["activated_within_7d", "setup_minutes"],
                direction=direction,
                claim_refs=[1],
                group_scope="ungrouped",
            )],
            missing_pairs=[],
            asserts_interaction=False,
            asserted_interactions=[],
            rationale="Checked prose against claim 1.",
        )]

    # Negligible/non-directional prose -> direction="unspecified" passes cleanly!
    assert verify_evidence_check_responses(checks, _resp("unspecified")) is None
    assert classify_evidence_check_responses(checks, _resp("unspecified")) == ("ok", None)
    # Explicit tiny-negative prose -> direction="negative" passes cleanly!
    assert verify_evidence_check_responses(checks, _resp("negative")) is None
    # Exact sign validation preserved (NO arbitrary tolerance!): "zero" and "positive" still block fail-closed!
    err_zero = verify_evidence_check_responses(checks, _resp("zero"))
    assert err_zero is not None and "contradicts measured Pearson sign 'negative'" in err_zero
    assert "unspecified" in err_zero
    assert classify_evidence_check_responses(checks, _resp("zero"))[0] == "substantive"
    err_pos = verify_evidence_check_responses(checks, _resp("positive"))
    assert err_pos is not None and "contradicts measured Pearson sign 'negative'" in err_pos

    # Mathematically exact zero correlation (r == 0): sign='zero' accepts 'zero' and rejects 'negative'/'positive'.
    df_exact_zero = pd.DataFrame({
        "setup_minutes": [1, 2, 3, 4],
        "activated_within_7d": [1, 0, 0, 1],
    })
    ctx0 = context(df_exact_zero, "onboarding")
    p0 = await measure(ctx0, "pearson", table="onboarding", column="setup_minutes", second_column="activated_within_7d")
    assert p0["claim"]["result"]["value"] == "0"
    compiled0 = compile_report(draft_for(p0["report_refs"][0], "Exact zero linear correlation"), ctx0.deps.evidence)
    checks0 = build_evidence_checks(compiled0, ctx0.deps.evidence, ctx0.frames)
    assert checks0[0]["measured_pairs"][0]["sign"] == "zero"
    assert verify_evidence_check_responses(checks0, _resp("zero")) is None
    assert verify_evidence_check_responses(checks0, _resp("unspecified")) is None
    assert verify_evidence_check_responses(checks0, _resp("negative")) is not None
    assert verify_evidence_check_responses(checks0, _resp("positive")) is not None

    # Prompt / schema / field-guide contract alignment check.
    critic_prompt = agents.load_prompt("critic_auditor")
    assert "mathematically exact zero" in critic_prompt and "unspecified" in critic_prompt
    assert "exact zero" in AssertedAssociation.model_fields["direction"].description
    assert "exact zero" in _EVIDENCE_CHECK_FIELD_GUIDE["association"]["note"]


# ---------------------------------------------------------------------------
# 2. Safe recognition of exact, unambiguous bare backticked grounded columns
# ---------------------------------------------------------------------------

async def test_unambiguous_backticked_grounded_column_identifiers_pass_validation_and_correction():
    frame = pd.DataFrame({
        "activated_within_7d": [1, 0, 1, 0],
        "setup_minutes": [10.0, 20.0, 15.0, 25.0],
        "q1_sales": [100, 200, 300, 400],
        "address2": ["A", "B", "A", "B"],
    })
    ctx = context(frame, "onboarding")
    p = await measure(ctx, "pearson", table="onboarding", column="setup_minutes", second_column="activated_within_7d")
    ref = p["report_refs"][0]

    draft = AnalystDraft(
        selected_evidence=[ref],
        obligations=[],
        unsupported_claims=[],
        material_limitations=[
            "The pooled link between `setup_minutes` and `activated_within_7d` is linear-only; `q1_sales` and `address2` were excluded."
        ],
        validation_notes=["Verified correlation."],
        hypothesis_validation=(
            f"The pooled association between `setup_minutes` and `activated_within_7d` is negligible [[{ref}]]."
        ),
        final_report_markdown=(
            f"- `setup_minutes` and `activated_within_7d` show essentially no linear association [[{ref}]].\n"
            f"- Explicit role-bound column `activated_within_7d` also remains accepted [[{ref}]]."
        ),
        charts=[],
    )
    compiled = compile_report(draft, ctx.deps.evidence)
    assert check_claims(compiled, ctx.deps.evidence, ctx.frames) == []
    assert correction_request(draft, compiled, frames=ctx.frames)["targets"] == {}


@pytest.mark.parametrize("snippet", [
    # Fabricated / ungrounded column names
    "See `activated_within_30d` [[REF]].",
    "See `fake_col2` [[REF]].",
    # Bare (unbackticked) grounded column name
    "See activated_within_7d [[REF]].",
    # Wrong role prefix on a genuine grounded column name MUST STILL FAIL!
    "See table `activated_within_7d` [[REF]].",
    "See category `activated_within_7d` [[REF]].",
    "See obligation `activated_within_7d` [[REF]].",
    # Cross-role ambiguous column (same name as table Sheet1 or category cohort_1) MUST FAIL bare!
    "See `Sheet1` [[REF]].",
    "See `cohort_1` [[REF]].",
    "See `COHORT_1` [[REF]].",
    # Short/ambiguous 1-letter+digit column name (`q1`, `v2`) MUST FAIL bare!
    "See `q1` [[REF]].",
    "See `v2` [[REF]].",
    # Hyphenated or spaced column name MUST FAIL bare!
    "See `tier-1` [[REF]].",
    "See `Revenue 500` [[REF]].",
    # Purely numeric or quantity-shaped column names MUST FAIL bare!
    "See `2024` [[REF]].",
    "See `100` [[REF]].",
    "See `15%` [[REF]].",
    # Double backticks, fenced code blocks, and citation-splicing attacks MUST FAIL!
    "See ``activated_within_7d`` [[REF]].",
    "Result [[REF]].\n```\n`activated_within_7d`\n```",
    "See `activated_[[REF]]within_7d`.",
    # Mixing valid bare grounded column with ANY numeric literal MUST STILL FAIL!
    "`activated_within_7d` reached 24.8 percent [[REF]].",
    "`activated_within_7d` across 4000 rows [[REF]].",
])
async def test_ambiguous_fabricated_wrong_role_and_numeric_smuggling_still_rejected(snippet):
    frame = pd.DataFrame({
        "activated_within_7d": [1, 0],
        "Sheet1": [10, 20],       # collides with table name "Sheet1"
        "cohort_1": [1, 2],       # collides with observed category "cohort_1"
        "q1": [5, 6],             # ambiguous 1-letter + digit / obligation shape
        "v2": [7, 8],             # ambiguous 1-letter + digit
        "tier-1": [3, 4],         # hyphenated (not strict bare column shape)
        "Revenue 500": [1, 2],    # spaced prose-like
        "2024": [1, 2],
        "100": [1, 2],
        "15%": [1, 2],
        "grp": ["cohort_1", "other"],
    })
    ctx = context(frame, "Sheet1")
    grouped = await measure(ctx, "sum", table="Sheet1", column="activated_within_7d",
                            grouping={"columns": ["grp"], "missing": "exclude"})
    ref = grouped["report_refs"][0]
    obs = obligations_for(["Primary question?"], "Hypothesis.")
    md = snippet.replace("REF", ref)
    draft = draft_for(ref, "Ok")
    draft.final_report_markdown = md
    compiled = compile_report(draft, ctx.deps.evidence, obs)
    issues = check_claims(compiled, ctx.deps.evidence, ctx.frames, obligations=obs)
    assert TextIssue.LITERALS in issues, f"Expected TextIssue.LITERALS for: {snippet!r}"
    assert correction_request(draft, compiled, frames=ctx.frames, obligations=obs)["targets"]


async def test_cross_table_ambiguous_bare_column_rejected_while_role_bound_accepted():
    """When a digit-bearing column name exists in multiple source tables, bare backticks are rejected
    as ambiguous, whereas unique columns pass bare and ambiguous columns still pass with explicit role prefix."""
    orders = pd.DataFrame({"q1_sales": [10, 20], "order_v2": [1, 2]})
    returns = pd.DataFrame({"q1_sales": [1, 2], "return_v2": [3, 4]})
    ctx = context(orders, "Orders")
    ctx.frames["Returns"] = returns
    res = await measure(ctx, "sum", table="Orders", column="q1_sales")
    ref = res["report_refs"][0]

    # Unique column `order_v2` passes bare.
    draft_unique = draft_for(ref, "Unique `order_v2` summarized")
    compiled_unique = compile_report(draft_unique, ctx.deps.evidence)
    grounded = grounded_digit_identifiers(compiled_unique, ctx.frames, ())
    assert grounded.is_unambiguous_bare_column("order_v2")
    assert not grounded.is_unambiguous_bare_column("q1_sales")
    assert "q1_sales" in grounded.ambiguous_columns
    assert check_claims(compiled_unique, ctx.deps.evidence, ctx.frames) == []

    # Shared column `q1_sales` across Orders & Returns is rejected bare...
    draft_bare = draft_for(ref, "Ambiguous `q1_sales` summarized")
    compiled_bare = compile_report(draft_bare, ctx.deps.evidence)
    assert TextIssue.LITERALS in check_claims(compiled_bare, ctx.deps.evidence, ctx.frames)
    assert "report/0" in correction_request(draft_bare, compiled_bare, frames=ctx.frames)["targets"]

    # ...but explicit role-bound `column `q1_sales`` remains accepted!
    draft_role = draft_for(ref, "Explicit column `q1_sales` in Orders summarized")
    compiled_role = compile_report(draft_role, ctx.deps.evidence)
    assert check_claims(compiled_role, ctx.deps.evidence, ctx.frames) == []


async def test_role_bound_prefix_still_resolves_ambiguous_columns():
    """Ambiguous columns (cross-role collision or short 1-letter shape) still work when explicitly role-prefixed."""
    frame = pd.DataFrame({"Sheet1": [10, 20], "q1": [1, 2], "tier-1": [3, 4]})
    ctx = context(frame, "Sheet1")
    res = await measure(ctx, "sum", table="Sheet1", column="q1")
    ref = res["report_refs"][0]
    draft = draft_for(ref, "Column `Sheet1`, column `q1`, and column `tier-1` in table `Sheet1`")
    compiled = compile_report(draft, ctx.deps.evidence)
    grounded = grounded_digit_identifiers(compiled, ctx.frames, ())
    assert not grounded.is_unambiguous_bare_column("Sheet1")
    assert not grounded.is_unambiguous_bare_column("q1")
    assert not grounded.is_unambiguous_bare_column("tier-1")
    assert check_claims(compiled, ctx.deps.evidence, ctx.frames) == []


# ---------------------------------------------------------------------------
# 3. Ineffective correction detection & actionable retry feedback (no extra LLM calls)
# ---------------------------------------------------------------------------

async def test_ineffective_correction_detected_and_surfaced_to_retry_without_extra_inference(sources, runtime):
    """Reproduces K8 Attempt 2 no-op correction: correction_agent echoes a defective line unchanged.
    Application detects ineffective_edits=True, records correction_diagnostics, makes ZERO extra
    correction calls, and passes actionable correction_feedback into Attempt 2's Analyst prompt."""
    analyst_prompts: list[str] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount")
        ref = row["report_refs"][0]
        if len(analyst_prompts) == 1:
            return SimpleNamespace(output=draft_for(ref, "Sales reached 500 dollars"))
        return SimpleNamespace(output=draft_for(ref, "Sales total verified"))

    def noop_correction(prompt, *, usage_limits):
        req = json.loads(prompt)
        assert usage_limits.request_limit == 1
        # Echoes the defective literal-digit line verbatim unchanged!
        target, task = next(iter(req["targets"].items()))
        return SimpleNamespace(output=DraftCorrection(
            base_digest=req["base_digest"],
            edits=[CorrectedLine(target=target, text=task["line"])],
            reason="Rephrased line to remove literal digits.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.correction.side_effect = noop_correction
    result = await run_route("csv", sources)

    assert result["analysis_status"] == "completed", result["reason"]
    assert runtime.analyst.await_count == 2
    assert runtime.correction.await_count == 1  # Strictly 1-shot; zero extra inference calls!

    corr_rev = next(r for r in result["revision_history"] if r.get("stage") == "correction")
    assert corr_rev["status"] == "invalid"
    assert corr_rev["ineffective_edits"] is True
    assert corr_rev["correction_diagnostics"]["unchanged_targets"] == ["report/0"]
    assert corr_rev["correction_diagnostics"]["remaining_defects"] == [
        {"target": "report/0", "issue": "literal_digits"}
    ]
    assert "left target(s) unchanged (report/0)" in corr_rev["correction_diagnostics"]["guidance"]

    diag2 = json.loads(analyst_prompts[1].split("Previous decision and diagnostics:\n")[1].split("\n\nPrevious attempt:")[0])
    assert diag2["correction_feedback"] == corr_rev["correction_diagnostics"]


# ---------------------------------------------------------------------------
# 4. Consistent numeric-literal & citation rules for missing_citation + K8 end-to-end
# ---------------------------------------------------------------------------

async def test_missing_citation_correction_prompt_includes_allowed_identifiers_and_detects_added_literals():
    """Reproduces K8 Attempt 4: missing_citation target receives allowed_identifiers, prompt enforces
    universal no-literal-digits rule, and if correction_agent still writes '24.8', diagnostics flag it."""
    self_val_prompt = agents.load_prompt("self_validation")
    assert "UNIVERSAL RULES FOR EVERY CORRECTION TYPE" in self_val_prompt
    assert "missing_citation" in self_val_prompt
    assert "do NOT copy numeric values from the evidence text" in self_val_prompt

    frame = pd.DataFrame({"setup_minutes": [10.0, 20.0, 30.0, 40.0], "activated_within_7d": [1, 0, 1, 0]})
    ctx = context(frame, "onboarding")
    q3 = await measure(ctx, "q3", table="onboarding", column="setup_minutes")
    mean_s = await measure(ctx, "mean", table="onboarding", column="setup_minutes")
    r_mean, r_q3 = mean_s["report_refs"][0], q3["report_refs"][0]

    # Draft omits r_q3 from final_report_markdown -> ONLY a missing_citation target (no literal_digits targets).
    draft = AnalystDraft(
        selected_evidence=[r_mean, r_q3],
        obligations=[],
        unsupported_claims=[],
        material_limitations=[],
        validation_notes=["Verified."],
        hypothesis_validation=f"Checked `setup_minutes` and `activated_within_7d` [[{r_mean}]] [[{r_q3}]].",
        final_report_markdown=f"- Mean `setup_minutes` summarized [[{r_mean}]].",
        charts=[],
    )
    compiled = compile_report(draft, ctx.deps.evidence)
    req = correction_request(draft, compiled, frames=ctx.frames)
    assert list(req["targets"]) == [f"add/{r_q3}"]
    assert req["targets"][f"add/{r_q3}"]["issue"] == "missing_citation"
    # allowed_identifiers is now supplied even for pure missing_citation requests!
    assert req["allowed_identifiers"] == {"column": ["activated_within_7d"]}

    # Simulate K8 Attempt 4 bug: correction writes literal digits "24.8" in add/ev:...
    bad_corr = DraftCorrection(
        base_digest=req["base_digest"],
        edits=[CorrectedLine(target=f"add/{r_q3}", text=f"Upper quartile is 24.8 source units [[{r_q3}]].")],
        reason="Added missing citation.",
    )
    revised = apply_correction(draft, req, bad_corr)
    revised_report = compile_report(revised, ctx.deps.evidence)
    assert TextIssue.LITERALS in check_claims(revised_report, ctx.deps.evidence, ctx.frames)
    diag = diagnose_ineffective_correction(req, bad_corr, revised, revised_report, frames=ctx.frames)
    assert diag is not None
    assert diag["ineffective_edits"] is False
    assert diag["remaining_defects"] == [{"target": "report/1", "issue": "literal_digits"}]
    assert "including added findings for missing citations" in diag["guidance"]


async def test_k8_full_recovery_in_attempt1_with_bare_column_and_negligible_pearson(tmp_path, runtime):
    """End-to-end K8 autonomous scenario: bare `activated_within_7d` + tiny negative Pearson r (~ -0.003745)
    + Critic using direction='unspecified' publishes cleanly on Attempt 1 with zero retries."""
    csv_path = tmp_path / "onboarding.csv"
    pd.DataFrame({
        "randomized_variant": ["A", "B", "A", "B"],
        "setup_minutes": [10, 70, 130, 189],
        "activated_within_7d": [1, 0, 0, 1],
    }).to_csv(csv_path, index=False)

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        p = await measure(ctx, "pearson", table="onboarding", column="setup_minutes", second_column="activated_within_7d")
        r = p["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[r],
            obligations=[],
            unsupported_claims=[],
            material_limitations=[f"Linear-only check between `setup_minutes` and `activated_within_7d` [[{r}]]."],
            validation_notes=["Verified Pearson correlation."],
            hypothesis_validation=f"`setup_minutes` and `activated_within_7d` show essentially no linear relationship [[{r}]].",
            final_report_markdown=f"- `setup_minutes` and `activated_within_7d` show essentially no linear association [[{r}]].",
            charts=[],
        ))

    def critic(prompt):
        payload = json.loads(prompt)
        assert payload["evidence_checks"][0]["measured_pairs"][0]["sign"] == "negative"
        return SimpleNamespace(output=CriticReport(
            approved=True,
            presentation_approved=None,
            score=0.92,
            findings=[],
            evidence_check_responses=[AssociationCheckResponse(
                check_id="EC1",
                kind="association",
                asserted_associations=[AssertedAssociation(
                    columns=["activated_within_7d", "setup_minutes"],
                    direction="unspecified",
                    claim_refs=[1],
                    group_scope="ungrouped",
                )],
                missing_pairs=[],
                asserts_interaction=False,
                asserted_interactions=[],
                rationale="Prose accurately describes a negligible linear association without asserting exact zero.",
            )],
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await run_analysis_pipeline(str(csv_path), planning_mode="autonomous", render_presentation=False)
    assert result["analysis_status"] == "completed", result["reason"]
    assert runtime.analyst.await_count == 1
    assert runtime.correction.await_count == 0
    assert runtime.critic.await_count == 1
