"""Offline checks for analytical verdicts and independently derived insight value."""

import json
import math
import sqlite3

import pytest
from pydantic import ValidationError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from agents import critic_agent
from schema import CriticReport, InsightScore
from test_mission_reliability import run_route, runtime, sources


def insight(name="sales", strength=0.0, novelty=0.0, leverage=0.0):
    return dict(insight_id=name, insight_summary="Sales by region", statistical_strength=strength,
                novelty_score=novelty, decision_leverage=leverage)


def finding(severity):
    return dict(finding_type="missing_limitations", severity=severity,
                affected_insight="sales", reason="Explain coverage.")


@pytest.mark.parametrize("approved, findings, failures, ceiling, verdict", [
    (True, [finding("warn"), finding("block")], ["Missing evidence"], .30, False),
    (True, [finding("block")], [], .30, False),
    (True, [], ["Bad arithmetic"], .50, False),
    (False, [finding("warn")], [], .50, False),
    (False, [], [], .50, False),
    (True, [finding("warn")], [], .85, True),
    (True, [], [], 1., True),
])
def test_analytical_caps_are_monotone_and_idempotent(approved, findings, failures, ceiling, verdict):
    for raw in (0., math.nextafter(ceiling, 0), ceiling, math.nextafter(ceiling, 1), 1.):
        report = CriticReport(approved=approved, findings=findings, score=raw, structural_failures=failures)
        assert report.approved is verdict
        assert report.score == min(raw, ceiling)
        assert CriticReport.model_validate_json(report.model_dump_json()) == report


@pytest.mark.parametrize("field", ["statistical_strength", "novelty_score", "decision_leverage", "value_score",
                                   "overall_value_score", "score"])
@pytest.mark.parametrize("bad", [True, "0.8", -.01, 1.01, math.nan, math.inf, -math.inf])
def test_invalid_scores_are_rejected_before_computation(field, bad):
    data = dict(approved=True, findings=[], score=.7, insight_scores=[insight()])
    target = data if field in ("score", "overall_value_score") else data["insight_scores"][0]
    target[field] = bad
    with pytest.raises(ValidationError):
        CriticReport.model_validate(data)


@pytest.mark.parametrize("bad", [1, "true", "yes"])
def test_approval_requires_a_boolean(bad):
    with pytest.raises(ValidationError):
        CriticReport(approved=bad, findings=[], score=1)


def test_malformed_legacy_tier_and_id_list_still_fail_validation():
    with pytest.raises(ValidationError):
        InsightScore(**insight(), value_tier="excellent")
    with pytest.raises(ValidationError):
        CriticReport(approved=True, findings=[], score=1, low_value_insights="sales")


@pytest.mark.parametrize("scores, expected, tier", [
    ((.03, .82, .14), .30, "moderate_value"),  # float products sum to 0.29999999999999993
    ((.6, 1, .2), .60, "moderate_value"),      # float products sum to 0.6000000000000001
    ((0, 1, 0), .30, "moderate_value"),
    ((1, 0, 0), .40, "moderate_value"),
    ((0, 0, 1), .30, "moderate_value"),
    ((1, 1, 1), 1., "high_value"),
    ((math.nextafter(.3, 0),) * 3, math.nextafter(.3, 0), "low_value"),
    ((math.nextafter(.6, 1),) * 3, math.nextafter(.6, 1), "high_value"),
])
def test_value_boundaries_without_display_rounding(scores, expected, tier):
    item = InsightScore(**insight("a", *scores))
    assert (item.value_score, item.value_tier) == (expected, tier)


def test_exact_tiers_survive_rounding_of_serialized_scores():
    report = CriticReport(approved=True, findings=[], score=.8, insight_scores=[
        insight("below", math.nextafter(.3, 0), .3, .3),  # 0.299999999999999972
        insight("above", .6, math.nextafter(.6, 1), .6),  # 0.60000000000000003
    ])
    data = json.loads(report.model_dump_json())
    assert [(s["value_score"], s["value_tier"]) for s in data["insight_scores"]] == [
        (.3, "low_value"), (.6, "high_value")]
    assert data["low_value_insights"] == ["below"]
    assert CriticReport.model_validate_json(report.model_dump_json()).model_dump() == data


def test_mean_rounds_only_after_averaging_exact_scores():
    report = CriticReport(approved=True, findings=[], score=.8, insight_scores=[
        insight("below", math.nextafter(.3, 0), .3, .3), insight("other", .1, .1, .1),
    ])
    assert report.overall_value_score == float("0.199999999999999986")


def test_inconsistent_legacy_fields_cannot_override_components_or_survive_round_trip():
    report = CriticReport.model_validate(dict(
        approved=True, findings=[], score=0, low_value_insights=["ghost", "high"], overall_value_score=1,
        insight_scores=[
            dict(insight(" z "), value_score=1, value_tier="high_value"),
            dict(insight("high", .8, .6, .7), value_score=.72, value_tier="low_value"),
            insight("a", .1, .1, .1),
        ],
    ))
    assert report.approved and report.score == 0
    assert report.low_value_insights == ["z", "a"]
    assert report.overall_value_score == .27
    dumped = report.model_dump()
    assert [(s["value_score"], s["value_tier"]) for s in dumped["insight_scores"]] == [
        (0, "low_value"), (.71, "high_value"), (.1, "low_value")]
    assert CriticReport.model_validate_json(report.model_dump_json()).model_dump() == dumped
    # Derived fields must stay current even if the in-memory inputs change.
    report.insight_scores[0].statistical_strength = 1
    assert report.low_value_insights == ["a"]
    assert report.insight_scores[0].value_tier == "moderate_value"
    assert report.overall_value_score == pytest.approx(1.21 / 3)
    with pytest.raises(ValidationError):
        report.insight_scores[0].novelty_score = math.nan


def test_unscored_report_has_no_mean_or_low_ids():
    report = CriticReport(approved=False, findings=[], score=.1, overall_value_score=1, low_value_insights=["x"])
    assert report.overall_value_score is None and report.low_value_insights == []
    assert json.loads(report.model_dump_json())["overall_value_score"] is None
    report.insight_scores.append(InsightScore(**insight()))
    assert report.overall_value_score == 0 and report.low_value_insights == ["sales"]


@pytest.mark.parametrize("ids", [["  "], ["a", " a "], [str(i) for i in range(11)]])
def test_invalid_or_ambiguous_insight_collection_fails_closed(ids):
    with pytest.raises(ValidationError):
        CriticReport(approved=True, score=1, findings=[], insight_scores=[insight(i) for i in ids])


async def test_critic_tool_only_requests_independent_inputs():
    def respond(messages, info):
        tool = info.output_tools[0]
        schema = json.dumps(tool.parameters_json_schema)
        for key in ("value_score", "value_tier", "overall_value_score", "low_value_insights"):
            assert f'"{key}"' not in schema
        return ModelResponse(parts=[ToolCallPart(tool.name, dict(
            approved=True, score=.83, findings=[], insight_scores=[insight(str(i), .5) for i in range(10)]
        ))])

    with critic_agent.override(model=FunctionModel(respond)):
        report = (await critic_agent.run("Synthetic report")).output
    assert report.overall_value_score == .2 and len(report.low_value_insights) == 10


async def test_approved_low_value_preserves_publication_and_analytical_join_score(runtime, sources):
    runtime.critic.return_value.output = CriticReport(
        approved=True, presentation_approved=True, findings=[finding("warn")], score=1, insight_scores=[insight()])
    result = await run_route("sql", sources)
    runtime.critic.assert_awaited_once()
    assert result["critic_decision"] == "approved" and result["critic_score"] == .85
    assert result["presentation_status"] == "generated"
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT critic_score FROM join_records").fetchall() == [(.85,)]


@pytest.mark.parametrize("block", [False, True])
async def test_high_value_cannot_rescue_rejection_or_skip_retry_review(block, runtime, sources):
    runtime.critic.return_value.output = CriticReport(
        approved=block, findings=[finding("block")] if block else [], score=1,
        insight_scores=[dict(insight("a", 1, 1, 1), value_score=0, value_tier="low_value")],
        low_value_insights=["a"], overall_value_score=0, revision_instructions="Explain coverage.")
    result = await run_route("sql", sources)
    assert runtime.analyst.await_count == runtime.critic.await_count == 4
    assert result["critic_decision"] == "rejected" and result["critic_score"] == (.30 if block else .50)
    diagnostics = runtime.analyst.await_args.args[0].split("Previous decision and diagnostics:\n")[1]
    decision = json.loads(diagnostics.splitlines()[0])["decision"]
    assert decision["approved"] is False and decision["revision_instructions"] == "Explain coverage."
    assert decision["overall_value_score"] == 1 and decision["low_value_insights"] == []
    assert decision["insight_scores"][0]["value_tier"] == "high_value"
    runtime.presentation.assert_not_called()
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT COUNT(*) FROM join_records").fetchone() == (0,)
        assert db.execute("SELECT total_runs FROM run_log").fetchall() == [(1,)]


async def test_invalid_component_on_review_revalidation_never_publishes_or_updates_memory(runtime, sources):
    item = InsightScore(**insight()).model_copy(update={"novelty_score": 1.1})
    with pytest.raises(ValidationError):
        CriticReport(approved=True, score=.9, findings=[], insight_scores=[item])
    runtime.critic.return_value.output.insight_scores.append(item)
    with pytest.raises(ValidationError):
        CriticReport.model_validate(runtime.critic.return_value.output)
    result = await run_route("sql", sources)
    # Phase 1B allows at most 1 Critic-only retry on ValidationError and exhausts without extra Analyst retries.
    assert runtime.analyst.await_count == 1
    assert runtime.critic.await_count == 2
    assert result["critic_decision"] == "unavailable" and result["critic_score"] is None
    runtime.presentation.assert_not_called()
    with sqlite3.connect(runtime.memory) as db:
        for table in ("join_records", "run_log"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)
