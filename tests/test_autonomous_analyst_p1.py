"""Offline verification for P1: Experimental Analyst Autonomy on single-table CSV/Excel."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
from pptx import Presentation
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
import pytest

import agents
import lib.presentation as presentation
from lib.mission_utils import mission_exit_code
from lib.report_compiler import evidence_ref
import missions
import prompt_builders as pb
from schema import (
    AnalystDraft,
    AssertedAssociation,
    AssociationCheckResponse,
    BlockingFindingResolution,
    CorrectedLine,
    CriticalFinding,
    CriticReport,
    DraftCorrection,
    DraftObligation,
    RevisionRewrite,
)
from service_layer import run_analysis_pipeline
from test_mission_reliability import evidence_check_responses_for, runtime, sources
from test_scalar_measurements import measure
from test_validation_integrity import row_key


def _extract_current_evidence(prompt: str) -> dict:
    marker = "\nCurrent evidence:\n"
    assert marker in prompt
    return json.loads(prompt.split(marker, 1)[1])


def _first_profiler_row_ref(prompt: str, table: str) -> str:
    catalog = _extract_current_evidence(prompt)
    return catalog["profiler"][table]["row_count"]["report_ref"]


def _first_replayed_ref(prompt: str, method: str) -> str:
    catalog = _extract_current_evidence(prompt)
    for item in catalog.get("measurements", ()):
        if item.get("origin") == "replay" and item.get("status") == "computed":
            if item.get("spec", {}).get("method") == method:
                return item["report_refs"][0]
    raise AssertionError(f"No replayed measurement found for method={method!r}")


# ---------------------------------------------------------------------------
# 1. Prompt builder & prompt artifact sanity
# ---------------------------------------------------------------------------

def test_build_autonomous_analyst_prompt_structure_and_optional_blocks():
    template = agents.load_prompt("autonomous_analyst")
    # Concise, domain-neutral prompt without forced domain classification lists.
    assert len(template) < 3500
    for domain in ("RETAIL", "FINANCE", "SPORTS", "HEALTHCARE", "LOGISTICS"):
        assert domain not in template

    without = pb.build_autonomous_analyst_prompt(
        template=template,
        table_name="Orders",
        data_json='{"Orders":{"outliers":[],"missing_data":{},"correlations":{}}}',
        schema_context="'Orders' [population=analytical_rows]: amount (integer)",
    )
    assert without.startswith("CRITICAL — VERIFIED SCHEMA")
    assert "Orders" in without
    assert "DISCOVERY DIAGNOSTIC HINTS" not in without
    assert "PRELIMINARY PLANNING SUMMARY" not in without

    hints = {"name": "Orders", "row_count": 10, "inspected_rows": 10, "columns": []}
    summary = {"citable": False, "tables": [{"table": "Orders", "row_count": 10}]}
    with_hints = pb.build_autonomous_analyst_prompt(
        template=template,
        table_name="Orders",
        data_json='{"Orders":{}}',
        schema_context="'Orders' [population=analytical_rows]: amount (integer)",
        discovery_hints=hints,
        planning_summary=summary,
    )
    assert "DISCOVERY DIAGNOSTIC HINTS" in with_hints
    assert "PRELIMINARY PLANNING SUMMARY (read-only, non-citable hints):" in with_hints
    assert '"citable":false' in with_hints


# ---------------------------------------------------------------------------
# 2. Autonomous CSV and single-sheet Excel completion + zero CDO calls
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["csv", "one", "selected"])
async def test_autonomous_single_table_completion_zero_cdo_calls(kind, sources, runtime):
    target_sheet = "Sales" if kind == "selected" else None

    async def analyst(prompt, *, deps):
        assert "\nRequired analytical obligations: []" in prompt
        row_ref = _first_profiler_row_ref(prompt, "Sales")
        mean_out = await measure(SimpleNamespace(deps=deps), "mean", table="Sales", column="amount")
        mean_ref = mean_out["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[row_ref, mean_ref],
            obligations=[],
            validation_notes=["Checked row count and mean amount on analytical rows."],
            hypothesis_validation=f"Analytical assessment: Sales contains recorded observations [[{row_ref}]] with measured mean amount [[{mean_ref}]].",
            final_report_markdown=(
                f"Sales covers recorded rows [[{row_ref}]].\n"
                f"Measured mean amount across analytical rows is [[{mean_ref}]]."
            ),
            material_limitations=["Row counts do not establish distinct business entities."],
        ))

    runtime.analyst.side_effect = analyst
    result = await run_analysis_pipeline(
        sources[kind], target_sheet=target_sheet, planning_mode="autonomous",
    )

    assert mission_exit_code(result) == 0, result["reason"]
    assert result["route"] == "single-sheet"
    assert result["planning_mode"] == "autonomous"
    assert result["strategy"] is None
    assert result["analysis_status"] == "completed"
    assert result["validation_status"] == "scoped_checks_passed"
    assert result["critic_decision"] == "approved"
    assert result["presentation_status"] == "generated"
    assert result["pptx_path"] is not None and Path(result["pptx_path"]).is_file()

    # Zero CDO calls in autonomous mode.
    runtime.single.assert_not_called()
    runtime.multi.assert_not_called()
    runtime.analyst.assert_awaited_once()
    runtime.critic.assert_awaited_once()

    released = result["analytical_result"]
    assert released is not None
    assert released.obligations == ()
    assert "Analytical assessment:" in released.hypothesis_validation
    assert len(released.claims) == 2

    # Speaker notes avoid pretending a prior CDO hypothesis existed.
    deck = Presentation(result["pptx_path"])
    first_notes = deck.slides[0].notes_slide.notes_text_frame.text
    assert "Analytical assessment:" in first_notes
    assert "Hypothesis assessment:" not in first_notes


@pytest.mark.parametrize("kind", ["csv", "one"])
async def test_default_control_route_preserved(kind, sources, runtime):
    result = await run_analysis_pipeline(sources[kind])
    assert mission_exit_code(result) == 0, result["reason"]
    assert result["planning_mode"] == "cdo"
    assert result["strategy"] is not None
    runtime.single.assert_awaited_once()
    runtime.multi.assert_not_called()
    critic_payload = json.loads(runtime.critic.await_args.args[0])
    assert "planning_mode" not in critic_payload
    assert [ob["obligation_id"] for ob in critic_payload["obligations"]] == ["H_business", "Q1"]
    assert [ob.obligation_id for ob in result["analytical_result"].obligations] == ["H_business", "Q1"]


# ---------------------------------------------------------------------------
# 3. Actual model-facing context, privacy, eligibility & prompt consistency
# ---------------------------------------------------------------------------

async def test_autonomous_model_facing_context_privacy_eligibility_and_prompt_consistency(tmp_path, monkeypatch):
    monkeypatch.setenv("EXECUTION_BACKEND", "local")
    monkeypatch.setattr(missions, "openrouter_provider", Mock())
    monkeypatch.setattr(missions, "OUTPUT_DIR", tmp_path / "outputs")
    cdo_spy = Mock(side_effect=AssertionError("CDO must not be called in autonomous mode"))
    monkeypatch.setattr(missions.orchestrator_agent, "run", cdo_spy)
    monkeypatch.setattr(missions.multi_orchestrator_agent, "run", cdo_spy)

    path = tmp_path / "Operations.csv"
    pd.DataFrame({
        "order_id": list(range(1, 13)),
        "region": ["North"] * 6 + ["South"] * 6,
        "channel": ["Direct"] * 5 + ["Partner"] * 1 + ["Direct"] * 1 + ["Partner"] * 5,
        "amount": [10, 11, 12, 10, 11, 12, 10, 11, 12, 10, 11, 999999],
        "score": [2.0, 2.5, 3.0, 2.0, 2.5, 3.0, 2.0, 2.5, 3.0, 2.0, 2.5, None],
        "is_priority": [True, False] * 6,
        "event_date": pd.date_range("2025-01-01", periods=12, freq="D").strftime("%Y-%m-%d"),
        "notes": [f"SECRET_SAMPLE_ROW_VALUE_{i}" for i in range(12)],
    }).to_csv(path, index=False)

    analyst_messages: list[list] = []
    critic_messages: list[list] = []

    def fake_analyst_model(messages, info):
        analyst_messages.append(messages)
        user_text = "\n".join(
            str(getattr(part, "content", ""))
            for msg in messages for part in msg.parts
            if getattr(part, "part_kind", "") == "user-prompt"
        )
        row_ref = _first_profiler_row_ref(user_text, "Operations")
        draft = {
            "selected_evidence": [row_ref],
            "obligations": [],
            "unsupported_claims": [],
            "material_limitations": ["Observed row count reflects physical rows only."],
            "validation_notes": ["Inspected schema, profiler output, and verified row count."],
            "hypothesis_validation": f"Recorded observations in Operations total [[{row_ref}]].",
            "final_report_markdown": f"Operations contains recorded rows [[{row_ref}]].",
            "charts": [],
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, draft)])

    def fake_critic_model(messages, info):
        critic_messages.append(messages)
        decision = {
            "approved": True,
            "presentation_approved": None,
            "score": 0.9,
            "findings": [],
            "insight_scores": [],
            "structural_failures": [],
            "required_rewrites": [],
            "revision_instructions": None,
            "blocking_resolutions": [],
            "evidence_check_responses": [],
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, decision)])

    with (
        missions.analyst_agent.override(model=FunctionModel(fake_analyst_model)),
        missions.critic_agent.override(model=FunctionModel(fake_critic_model)),
    ):
        result = await run_analysis_pipeline(
            str(path), planning_mode="autonomous", render_presentation=False,
        )

    assert mission_exit_code(result) == 0, result["reason"]
    cdo_spy.assert_not_called()
    assert len(analyst_messages) == 1 and len(critic_messages) == 1

    analyst_parts = [part for msg in analyst_messages[0] for part in msg.parts]
    analyst_system = "\n".join(str(p.content) for p in analyst_parts if getattr(p, "part_kind", "") == "system-prompt")
    analyst_user = "\n".join(str(p.content) for p in analyst_parts if getattr(p, "part_kind", "") == "user-prompt")
    critic_parts = [part for msg in critic_messages[0] for part in msg.parts]
    critic_system = "\n".join(str(p.content) for p in critic_parts if getattr(p, "part_kind", "") == "system-prompt")
    critic_user = "\n".join(str(p.content) for p in critic_parts if getattr(p, "part_kind", "") == "user-prompt")

    # System and user prompts are mutually consistent for autonomous mode.
    assert "autonomous open exploration" in analyst_system
    assert "Role: Autonomous Generalist Data Analyst." in analyst_user
    assert "CRITICAL — VERIFIED SCHEMA" in analyst_user
    assert "DISCOVERY DIAGNOSTIC HINTS" in analyst_user
    assert "PRELIMINARY PLANNING SUMMARY (read-only, non-citable hints):" in analyst_user
    assert "\nRequired analytical obligations: []" in analyst_user
    assert 'When planning_mode is "autonomous"' in critic_system

    # Privacy protections preserved: no sample rows, sample values, outlier samples, or source path leaked.
    for text in (analyst_user, critic_user):
        assert "SECRET_SAMPLE_ROW_VALUE" not in text
        assert "sample_rows" not in text
        assert "sample_values" not in text
        assert "999999" not in text
        assert str(path) not in text

    # No arbitrary identifier exclusion: order_id remains profiled; Booleans and temporal stay excluded.
    profile = result["profile_results"]["Operations"]
    assert "order_id" in profile.correlations
    assert "is_priority" not in profile.correlations
    assert "event_date" not in profile.correlations
    assert any(o.column == "amount" for o in profile.outliers)

    # Diagnostic hints carry tentative metadata and category_mix/missingness signals.
    assert '"identifier_candidate"' in analyst_user
    assert '"unit_step":1' in analyst_user
    assert '"category_mix"' in analyst_user
    assert '"missingness_by_group"' in analyst_user
    assert '"numeric_shape"' in analyst_user

    # Critic receives explicit autonomous planning_mode with empty obligations and no fake hypotheses.
    critic_payload = json.loads(critic_user)
    assert critic_payload["planning_mode"] == "autonomous"
    assert critic_payload["obligations"] == []
    assert critic_payload["primary_questions"] == []
    assert critic_payload["business_hypothesis"] == ""
    assert critic_payload["cross_sheet_hypothesis"] == ""
    assert "proposed_presentation" not in critic_payload


# ---------------------------------------------------------------------------
# 4. Empty imposed obligations without fabricated hypotheses
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("defect", ["fabricated_obligation", "empty_assessment"])
async def test_autonomous_rejects_fabricated_obligations_and_empty_assessment(defect, sources, runtime):
    async def analyst(prompt, *, deps):
        row_ref = _first_profiler_row_ref(prompt, "Sales")
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[row_ref],
            obligations=(
                [DraftObligation(
                    obligation_id="H_business",
                    status="answered",
                    evidence_refs=[row_ref],
                    summary=f"Manufactured obligation [[{row_ref}]].",
                )]
                if defect == "fabricated_obligation"
                else []
            ),
            validation_notes=["Checked row count."],
            hypothesis_validation="" if defect == "empty_assessment" else f"Observed rows [[{row_ref}]].",
            final_report_markdown=f"Sales contains [[{row_ref}]].",
        ))

    runtime.auto_obligations = False
    runtime.analyst.side_effect = analyst
    result = await run_analysis_pipeline(
        sources["csv"], planning_mode="autonomous", render_presentation=False,
    )

    assert mission_exit_code(result) == 1
    assert result["analytical_result"] is None
    assert result["validation_status"] == "failed"
    runtime.single.assert_not_called()
    runtime.critic.assert_not_called()
    if defect == "fabricated_obligation":
        assert "unknown obligation_id" in (result["reason"] or "")
    else:
        assert "missing" in (result["reason"] or "").lower()


# ---------------------------------------------------------------------------
# 5. Legitimate absence of consequential findings
# ---------------------------------------------------------------------------

async def test_autonomous_legitimate_absence_of_consequential_findings(tmp_path, runtime):
    path = tmp_path / "Uniform.csv"
    pd.DataFrame({
        "group": ["A", "A", "A", "B", "B", "B"],
        "metric": [10, 10, 10, 10, 10, 10],
        "other": [5, 6, 5, 6, 5, 6],
    }).to_csv(path, index=False)

    async def analyst(prompt, *, deps):
        # Explore with Python tool (not citable), then verify with measure_table.
        ctx = SimpleNamespace(deps=deps)
        explore_res = json.loads(await agents.execute_python_analysis(
            ctx, "dfs['Uniform'].groupby('group')['metric'].mean().reset_index()", structured=True,
        ))
        assert explore_res["status"] == "computed"
        row_ref = _first_profiler_row_ref(prompt, "Uniform")
        grp_out = await measure(
            ctx, "mean", table="Uniform", column="metric",
            grouping={"columns": ["group"], "missing": "exclude", "view": "rank", "limit": 10},
        )
        grp_ref = grp_out["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[row_ref, grp_ref],
            obligations=[],
            unsupported_claims=[],
            material_limitations=[
                "Metric values are constant across observed groups; no subgroup difference exists to act on."
            ],
            validation_notes=["Explored grouped means and verified identical group averages via measure_table."],
            hypothesis_validation=(
                f"No consequential subgroup difference emerged across recorded observations [[{row_ref}]]: "
                f"measured mean metric is identical across observed groups [[{grp_ref}]]."
            ),
            final_report_markdown=(
                f"Across all recorded observations [[{row_ref}]], grouped mean metric shows no variation between groups [[{grp_ref}]].\n"
                "No actionable segment divergence is supported by the observed data."
            ),
            charts=[],
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.return_value.output = CriticReport(
        approved=True, presentation_approved=None, score=0.88, findings=[], insight_scores=[],
    )

    result = await run_analysis_pipeline(
        str(path), planning_mode="autonomous", render_presentation=False,
    )

    assert mission_exit_code(result) == 0, result["reason"]
    assert result["analysis_status"] == "completed"
    assert result["critic_decision"] == "approved"
    assert result["strategy"] is None
    runtime.single.assert_not_called()
    released = result["analytical_result"]
    assert released is not None
    assert released.obligations == ()
    assert released.charts == ()
    assert "No consequential subgroup difference emerged" in released.hypothesis_validation


# ---------------------------------------------------------------------------
# 6. Exploratory Python ineligibility, unsupported claims & failed mandatory checks
# ---------------------------------------------------------------------------

async def test_autonomous_blocks_exploratory_python_citation(sources, runtime):
    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        py_out = json.loads(await agents.execute_python_analysis(ctx, "print(len(dfs['Sales']))", structured=False))
        py_ref = evidence_ref(py_out["evidence_id"])
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[py_ref],
            obligations=[],
            validation_notes=["Ran exploratory Python."],
            hypothesis_validation=f"Exploratory count [[{py_ref}]].",
            final_report_markdown=f"Count from python [[{py_ref}]].",
        ))

    runtime.analyst.side_effect = analyst
    result = await run_analysis_pipeline(
        sources["csv"], planning_mode="autonomous", render_presentation=False,
    )

    assert mission_exit_code(result) == 1
    assert result["analytical_result"] is None
    assert "Exploratory Python" in (result["reason"] or "")
    runtime.single.assert_not_called()
    runtime.critic.assert_not_called()


@pytest.mark.parametrize("failure_mode", ["unsupported_claims", "failed_mandatory_column", "unrepaired_invalid"])
async def test_autonomous_rejects_unsupported_claims_and_failed_mandatory_checks(failure_mode, sources, runtime):
    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        row_ref = _first_profiler_row_ref(prompt, "Sales")
        if failure_mode == "failed_mandatory_column":
            # Mandatory measurement (default required=True) on nonexistent column -> immutable blocker.
            bad = await measure(ctx, "mean", table="Sales", column="nonexistent_col")
            assert bad["status"] == "failed"
        elif failure_mode == "unrepaired_invalid":
            # Mandatory invalid request omitting required policies and never repaired.
            raw = json.loads(await agents.measure_table(
                ctx, table="Sales",
                measurement={"method": "ratio_of_sums", "numerator_column": "amount", "denominator_column": "cost"},
                required=True,
            ))
            assert raw["status"] == "invalid"
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[row_ref],
            obligations=[],
            unsupported_claims=["Unverified revenue lift."] if failure_mode == "unsupported_claims" else [],
            validation_notes=["Attempted checks."],
            hypothesis_validation=f"Recorded rows [[{row_ref}]].",
            final_report_markdown=f"Observed rows [[{row_ref}]].",
        ))

    runtime.analyst.side_effect = analyst
    result = await run_analysis_pipeline(
        sources["csv"], planning_mode="autonomous", render_presentation=False,
    )

    assert mission_exit_code(result) == 1
    assert result["analytical_result"] is None
    assert result["validation_status"] == "failed"
    runtime.single.assert_not_called()
    runtime.critic.assert_not_called()
    if failure_mode == "failed_mandatory_column":
        # Immutable absent-column failure terminates on attempt 1 without futile retries.
        runtime.analyst.assert_awaited_once()


async def test_autonomous_allows_optional_failed_side_check_with_valid_core_evidence(sources, runtime):
    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        # Optional exploratory side check fails, core required measurement succeeds.
        opt = await measure(ctx, "mean", table="Sales", column="nonexistent_optional", required=False)
        assert opt["status"] == "failed"
        mean_out = await measure(ctx, "mean", table="Sales", column="amount", required=True)
        mean_ref = mean_out["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[mean_ref],
            obligations=[],
            validation_notes=["Discarded infeasible optional check; verified mean amount."],
            hypothesis_validation=f"Observed mean amount is [[{mean_ref}]].",
            final_report_markdown=f"Measured mean amount across Sales rows is [[{mean_ref}]].",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.return_value.output = CriticReport(approved=True, presentation_approved=None, score=0.85, findings=[])
    result = await run_analysis_pipeline(
        sources["csv"], planning_mode="autonomous", render_presentation=False,
    )

    assert mission_exit_code(result) == 0, result["reason"]
    assert result["analysis_status"] == "completed"
    runtime.single.assert_not_called()


# ---------------------------------------------------------------------------
# 7. Critic rejection, targeted revision, full recovery, replay & blocker continuity
# ---------------------------------------------------------------------------

async def test_autonomous_critic_rejection_targeted_revision_and_blocker_continuity(sources, runtime):
    causal_line = "Higher cost directly causes higher sales amount across recorded rows"

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        mean_out = await measure(ctx, "mean", table="Sales", column="amount")
        mean_ref = mean_out["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[mean_ref],
            obligations=[],
            validation_notes=["Measured mean amount."],
            hypothesis_validation=f"Mean sales amount is [[{mean_ref}]].",
            final_report_markdown=f"{causal_line} [[{mean_ref}]].",
        ))

    critic_calls: list[dict] = []

    def critic(prompt):
        payload = json.loads(prompt)
        critic_calls.append(payload)
        assert payload["planning_mode"] == "autonomous"
        assert payload["obligations"] == []
        if len(critic_calls) == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                presentation_approved=None,
                score=0.25,
                findings=[CriticalFinding(
                    finding_type="correlation_causation_error",
                    affected_insight=causal_line,
                    reason="Rephrase causal wording to descriptive non-causal language without claiming cost causes amount.",
                    severity="block",
                )],
                structural_failures=["Causal wording overstates descriptive evidence for cost and sales amount."],
                required_rewrites=[RevisionRewrite(
                    insight_id="insight_1",
                    issue_type="correlation_causation_error",
                    fix_instruction="Rephrase the cost and sales amount statement using non-causal descriptive wording.",
                )],
                revision_instructions="Rephrase the causal cost and sales amount wording into descriptive language.",
            ))
        req = payload["revision_resolution_request"]
        assert req["mode"] == "targeted_revision"
        fids = [item["finding_id"] for item in req["blocking_findings"]]
        assert fids == ["BF1"]
        return SimpleNamespace(output=CriticReport(
            approved=True,
            presentation_approved=None,
            score=0.86,
            findings=[],
            blocking_resolutions=[BlockingFindingResolution(
                finding_id="BF1",
                resolved=True,
                rationale="Causal claim was rephrased to descriptive non-causal wording.",
            )],
        ))

    def correction(prompt, **_kwargs):
        req = json.loads(prompt)
        assert req["mode"] == "post_critic_revision"
        target_key, task = next(iter(req["targets"].items()))
        ref = task["refs"][0]
        return SimpleNamespace(output=DraftCorrection(
            base_digest=req["base_digest"],
            edits=[CorrectedLine(
                target=target_key,
                text=f"Recorded sales amount has descriptive mean [[{ref}]] without implying causation.",
            )],
            reason="Rephrased causal wording to descriptive non-causal language.",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    runtime.correction.side_effect = correction

    result = await run_analysis_pipeline(
        sources["csv"], planning_mode="autonomous", render_presentation=False,
    )

    assert mission_exit_code(result) == 0, result["reason"]
    runtime.single.assert_not_called()
    runtime.analyst.assert_awaited_once()  # Targeted revision reused evidence without re-invoking Analyst.
    runtime.correction.assert_awaited_once()
    assert len(critic_calls) == 2
    assert any(entry.get("stage") == "post_critic_revision" and entry.get("status") == "validated"
               for entry in result["revision_history"])
    assert "without implying causation" in result["analytical_result"].narrative


async def test_autonomous_critic_rejection_full_recovery_replay_and_evidence_continuity(sources, runtime):
    analyst_prompts: list[str] = []
    attempt1_ref: list[str] = []

    async def analyst(prompt, *, deps):
        analyst_prompts.append(prompt)
        ctx = SimpleNamespace(deps=deps)
        if len(analyst_prompts) == 1:
            mean_out = await measure(ctx, "mean", table="Sales", column="amount", required=True)
            ref1 = mean_out["report_refs"][0]
            attempt1_ref.append(ref1)
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[ref1],
                obligations=[],
                validation_notes=["Measured mean amount."],
                hypothesis_validation=f"Initial mean amount [[{ref1}]].",
                final_report_markdown=f"Mean sales amount is [[{ref1}]].",
            ))
        # Attempt 2: verify deterministic replay of attempt 1 required measurement and blocker continuity.
        assert "outstanding_blockers" in prompt and "BF1" in prompt
        replayed_mean_ref = _first_replayed_ref(prompt, "mean")
        assert replayed_mean_ref != attempt1_ref[0]  # Fresh current-attempt report_ref.
        # Add newly requested cost mean without re-calling already-replayed amount mean.
        cost_out = await measure(ctx, "mean", table="Sales", column="cost", required=True)
        cost_ref = cost_out["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[replayed_mean_ref, cost_ref],
            obligations=[],
            validation_notes=["Reused replayed mean amount and measured mean cost."],
            hypothesis_validation=f"Mean amount [[{replayed_mean_ref}]] alongside mean cost [[{cost_ref}]].",
            final_report_markdown=(
                f"Mean sales amount is [[{replayed_mean_ref}]].\n"
                f"Mean cost across the same rows is [[{cost_ref}]]."
            ),
        ))

    critic_calls: list[dict] = []

    def critic(prompt):
        payload = json.loads(prompt)
        critic_calls.append(payload)
        assert payload["planning_mode"] == "autonomous"
        if len(critic_calls) == 1:
            return SimpleNamespace(output=CriticReport(
                approved=False,
                presentation_approved=None,
                score=0.25,
                findings=[CriticalFinding(
                    finding_type="unsupported_claim",
                    affected_insight="Mean sales amount lacks cost baseline.",
                    reason="Measure mean cost using measure_table before assessing commercial performance.",
                    severity="block",
                )],
                structural_failures=["Missing verified cost measurement."],
                required_rewrites=[RevisionRewrite(
                    insight_id="insight_1",
                    issue_type="unsupported_claim",
                    fix_instruction="Compute mean cost with measure_table and report both averages.",
                )],
                revision_instructions="Compute mean cost using measure_table.",
            ))
        req = payload["revision_resolution_request"]
        assert req["mode"] == "full_recovery"
        assert [item["finding_id"] for item in req["blocking_findings"]] == ["BF1"]
        return SimpleNamespace(output=CriticReport(
            approved=True,
            presentation_approved=None,
            score=0.9,
            findings=[],
            blocking_resolutions=[BlockingFindingResolution(
                finding_id="BF1",
                resolved=True,
                rationale="Verified mean cost was computed and paired with replayed mean amount.",
            )],
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic

    result = await run_analysis_pipeline(
        sources["csv"], planning_mode="autonomous", render_presentation=False,
    )

    assert mission_exit_code(result) == 0, result["reason"]
    runtime.single.assert_not_called()
    runtime.correction.assert_not_called()
    assert len(analyst_prompts) == 2
    assert len(critic_calls) == 2
    assert len(result["measurement_replay"]) == 1
    assert result["measurement_replay"][0]["replayed"] == 1
    assert result["measurement_replay"][0]["computed"] == 1
    assert len(result["analytical_result"].claims) == 2


async def test_autonomous_rejects_stale_historical_ref_on_retry(sources, runtime):
    stale_ref: list[str] = []

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        if not stale_ref:
            mean_out = await measure(ctx, "mean", table="Sales", column="amount", required=True)
            stale_ref.append(mean_out["report_refs"][0])
            return SimpleNamespace(output=AnalystDraft(
                selected_evidence=[stale_ref[0]],
                obligations=[],
                validation_notes=["Measured mean."],
                hypothesis_validation=f"Mean [[{stale_ref[0]}]].",
                final_report_markdown=f"Mean [[{stale_ref[0]}]].",
            ))
        # Improperly cite attempt 1's stale report_ref on attempt 2.
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[stale_ref[0]],
            obligations=[],
            validation_notes=["Reused stale ref."],
            hypothesis_validation=f"Mean [[{stale_ref[0]}]].",
            final_report_markdown=f"Mean [[{stale_ref[0]}]].",
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.return_value.output = CriticReport(
        approved=False,
        presentation_approved=None,
        score=0.2,
        findings=[CriticalFinding(
            finding_type="unsupported_claim",
            affected_insight="Needs additional check.",
            reason="Compute additional measurement with measure_table.",
            severity="block",
        )],
        structural_failures=["Incomplete evidence."],
        required_rewrites=[RevisionRewrite(
            insight_id="insight_1",
            issue_type="unsupported_claim",
            fix_instruction="Compute additional measurement with measure_table.",
        )],
    )

    result = await run_analysis_pipeline(
        sources["csv"], planning_mode="autonomous", render_presentation=False,
    )

    assert mission_exit_code(result) == 1
    assert result["analytical_result"] is None
    assert result["reason"] == "Selection lacks matching current aggregate evidence."
    last_attempt = runtime.validate.call_args.args[0]
    assert any("historical evidence reference" in issue.lower() for issue in (last_attempt.issues or ()))


# ---------------------------------------------------------------------------
# 8. Analytical completion without presentation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["csv", "one"])
async def test_autonomous_analytical_completion_without_presentation(kind, sources, runtime, monkeypatch):
    preview = Mock(side_effect=AssertionError("No preview expected when render_presentation=False"))
    monkeypatch.setattr(presentation, "build_presentation_preview", preview)
    runtime.critic.return_value.output = CriticReport(approved=True, presentation_approved=None, score=0.87, findings=[])

    async def analyst(prompt, *, deps):
        row_ref = _first_profiler_row_ref(prompt, "Sales")
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[row_ref],
            obligations=[],
            validation_notes=["Verified row count."],
            hypothesis_validation=f"Sales has recorded rows [[{row_ref}]].",
            final_report_markdown=f"Sales contains [[{row_ref}]].",
        ))

    runtime.analyst.side_effect = analyst
    result = await run_analysis_pipeline(
        sources[kind], planning_mode="autonomous", render_presentation=False,
    )

    assert mission_exit_code(result) == 0, result["reason"]
    assert result["planning_mode"] == "autonomous"
    assert result["strategy"] is None
    assert result["analysis_status"] == "completed"
    assert result["presentation_status"] == "skipped"
    assert result["pptx_path"] is None
    preview.assert_not_called()
    runtime.presentation.assert_not_called()
    runtime.single.assert_not_called()
    critic_payload = json.loads(runtime.critic.await_args.args[0])
    assert "proposed_presentation" not in critic_payload
    released = result["analytical_result"]
    attempt = runtime.validate.call_args.args[0]
    assert released is not None
    assert released.review_digest == attempt.review.digest == attempt.digest()
    assert released.obligations == ()


# ---------------------------------------------------------------------------
# 9. Unchanged relational behavior & no silent fallback
# ---------------------------------------------------------------------------

async def test_autonomous_rejects_multi_sheet_sql_and_invalid_mode_without_fallback(sources, runtime):
    multi_res = await run_analysis_pipeline(sources["multi"], planning_mode="autonomous")
    assert mission_exit_code(multi_res) == 1
    assert multi_res["route"] == "multi-sheet"
    assert multi_res["planning_mode"] == "autonomous"
    assert multi_res["analysis_status"] == "incomplete"
    assert "single-table" in (multi_res["reason"] or "").lower()

    sql_res = await run_analysis_pipeline(sources["sql"], is_sql=True, planning_mode="autonomous")
    assert mission_exit_code(sql_res) == 1
    assert sql_res["route"] == "sql"
    assert sql_res["planning_mode"] == "autonomous"
    assert sql_res["analysis_status"] == "incomplete"
    assert "single-table" in (sql_res["reason"] or "").lower()

    bad_res = await run_analysis_pipeline(sources["csv"], planning_mode="unexpected")  # type: ignore[arg-type]
    assert mission_exit_code(bad_res) == 1
    assert bad_res["analysis_status"] == "incomplete"
    assert "planning mode" in (bad_res["reason"] or "").lower()

    direct_multi = await missions._mission("multi-sheet", sources["multi"], None, None, planning_mode="autonomous")
    assert mission_exit_code(direct_multi) == 1
    assert "single-table" in (direct_multi["reason"] or "").lower()

    # Zero agent calls on any rejected route/mode (no silent fallback to CDO).
    runtime.single.assert_not_called()
    runtime.multi.assert_not_called()
    runtime.analyst.assert_not_called()
    runtime.critic.assert_not_called()


@pytest.mark.parametrize("kind", ["multi", "sql"])
async def test_relational_routes_unchanged_in_default_mode(kind, sources, runtime):
    result = await run_analysis_pipeline(sources[kind], is_sql=kind == "sql")
    assert mission_exit_code(result) == 0, result["reason"]
    assert result["route"] == ("sql" if kind == "sql" else "multi-sheet")
    assert result["planning_mode"] == "cdo"
    assert result["strategy"] is not None
    assert "Joined sales" in result["join_audits"]
    assert result["analysis_status"] == "completed"
    runtime.multi.assert_awaited_once()
    runtime.single.assert_not_called()
    assert [ob.obligation_id for ob in result["analytical_result"].obligations] == [
        "H_business", "H_cross_sheet", "Q1",
    ]


# ---------------------------------------------------------------------------
# 10. Population, precision & application-owned evidence checks in autonomous mode
# ---------------------------------------------------------------------------

async def test_autonomous_preserves_excel_population_and_csv_precision_protections(tmp_path, runtime):
    # 1. Excel with preamble row and header override preserves population provenance & limitations.
    wb_path = tmp_path / "Ledger.xlsx"
    df = pd.DataFrame({
        "entry": ["A", "B", "C", "D"],
        "amount": [10, 20, 30, 40],
    })
    with pd.ExcelWriter(wb_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Ledger", index=False, startrow=1)
        writer.sheets["Ledger"]["A1"] = "Quarterly Export Preamble"

    async def excel_analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        sum_out = await measure(ctx, "sum", table="Ledger", column="amount", required=True)
        sum_ref = sum_out["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[sum_ref],
            obligations=[],
            validation_notes=["Verified sum over analytical rows."],
            hypothesis_validation=f"Total amount across analytical rows is [[{sum_ref}]].",
            final_report_markdown=f"Recorded Ledger total is [[{sum_ref}]].",
        ))

    runtime.analyst.side_effect = excel_analyst
    runtime.critic.return_value.output = CriticReport(
        approved=True, presentation_approved=None, score=0.9, findings=[],
    )
    excel_res = await run_analysis_pipeline(
        str(wb_path),
        header_overrides={"Ledger": 2},
        planning_mode="autonomous",
        render_presentation=False,
    )
    assert mission_exit_code(excel_res) == 0, excel_res["reason"]
    runtime.single.assert_not_called()
    excel_rel = excel_res["analytical_result"]
    assert excel_rel is not None
    assert excel_rel.claims[0].result.value == "100"
    assert excel_rel.populations["Ledger"].header_row == 2
    assert any("header at row 2" in lim for lim in excel_rel.population_limitations)

    # 2. CSV with >2^53 integers preserves exact sum and binary64 numeric limitation.
    csv_path = tmp_path / "Precision.csv"
    csv_path.write_text("entry,big_amount\nA,9007199254740993\nB,1\nC,2\nD,3\n", encoding="utf-8")

    async def csv_analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        sum_out = await measure(ctx, "sum", table="Precision", column="big_amount", required=True)
        sum_ref = sum_out["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[sum_ref],
            obligations=[],
            validation_notes=["Verified exact integer sum."],
            hypothesis_validation=f"Exact total big_amount is [[{sum_ref}]].",
            final_report_markdown=f"Exact CSV total is [[{sum_ref}]].",
        ))

    runtime.analyst.side_effect = csv_analyst
    csv_res = await run_analysis_pipeline(
        str(csv_path),
        planning_mode="autonomous",
        render_presentation=False,
    )
    assert mission_exit_code(csv_res) == 0, csv_res["reason"]
    runtime.single.assert_not_called()
    csv_rel = csv_res["analytical_result"]
    assert csv_rel is not None
    assert csv_rel.claims[0].result.value == "9007199254740999"
    assert any("binary64" in lim for lim in csv_rel.numeric_limitations)


async def test_autonomous_enforces_application_evidence_checks(tmp_path, runtime):
    path = tmp_path / "Triplet.csv"
    pd.DataFrame({
        "x": [1, 2, 3, 4, 5],
        "y": [2, 4, 6, 8, 10],
        "z": [10, 8, 6, 4, 2],
    }).to_csv(path, index=False)

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        r_xy = (await measure(ctx, "pearson", table="Triplet", column="x", second_column="y"))["report_refs"][0]
        r_yz = (await measure(ctx, "pearson", table="Triplet", column="y", second_column="z"))["report_refs"][0]
        return SimpleNamespace(output=AnalystDraft(
            selected_evidence=[r_xy, r_yz],
            obligations=[],
            validation_notes=["Measured x-y and y-z Pearson correlations."],
            hypothesis_validation=f"Associations [[{r_xy}]] and [[{r_yz}]].",
            final_report_markdown=f"Observed x-y [[{r_xy}]] and y-z [[{r_yz}]], implying an x-z association.",
        ))

    def critic_reports_unmeasured_pair(prompt):
        payload = json.loads(prompt)
        assert payload["planning_mode"] == "autonomous"
        assert payload["evidence_checks"], "Expected association evidence check in autonomous mode"
        check = payload["evidence_checks"][0]
        assert check["kind"] == "association"
        assert ["x", "z"] in check["absent_adjacent_pairs"]
        return SimpleNamespace(output=CriticReport(
            approved=True,  # Forced to approved=False by CriticReport validator due to missing_pairs!
            presentation_approved=None,
            score=0.9,
            findings=[],
            evidence_check_responses=[AssociationCheckResponse(
                check_id=check["check_id"],
                asserted_associations=[
                    AssertedAssociation(columns=["x", "y"], direction="positive", claim_refs=[1], group_scope="ungrouped"),
                    AssertedAssociation(columns=["y", "z"], direction="negative", claim_refs=[2], group_scope="ungrouped"),
                ],
                missing_pairs=[["x", "z"]],
                rationale="Prose asserts x-z association without measuring it.",
            )],
        ))

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic_reports_unmeasured_pair

    result = await run_analysis_pipeline(
        str(path), planning_mode="autonomous", render_presentation=False,
    )

    assert mission_exit_code(result) == 2
    assert result["analysis_status"] == "rejected"
    assert result["analytical_result"] is None
    runtime.single.assert_not_called()
