"""
test_prompt_builders.py
-----------------------
Tests for prompt_builders.py — pure factory functions with zero external deps.
All tests are synchronous; no mocking required.
"""

import json
import pytest
from prompt_builders import (
    build_analyst_mission_prompt,
    build_retry_prompt,
    build_self_validation_prompt,
    build_cdo_single_prompt,
    build_cdo_multisheet_prompt,
)
from schema import StrategyExploration


# ---------------------------------------------------------------------------
# build_analyst_mission_prompt
# ---------------------------------------------------------------------------

class TestBuildAnalystMissionPrompt:
    TEMPLATE = (
        "Hypothesis: {hypothesis}\n"
        "Questions:\n{questions}\n"
        "Data:\n{data}\n"
        "Mode: {analysis_mode}\n"
        "Cross-sheet: {cross_sheet_hypothesis}"
    )

    def test_schema_header_prepended(self):
        result = build_analyst_mission_prompt(
            template=self.TEMPLATE,
            hypothesis="Sales are declining",
            questions=["Q1", "Q2"],
            data_json='{"key": "value"}',
            schema_context="orders: [id, amount]",
        )
        assert result.startswith("CRITICAL — VERIFIED SCHEMA")

    def test_schema_context_in_output(self):
        result = build_analyst_mission_prompt(
            template=self.TEMPLATE,
            hypothesis="H",
            questions=["Q"],
            data_json="{}",
            schema_context="Table 'sales' — columns: [id, revenue]",
        )
        assert "sales" in result
        assert "revenue" in result

    def test_hypothesis_injected(self):
        result = build_analyst_mission_prompt(
            template=self.TEMPLATE,
            hypothesis="Revenue is correlated with region",
            questions=[],
            data_json="{}",
            schema_context="ctx",
        )
        assert "Revenue is correlated with region" in result

    def test_questions_formatted_as_bullets(self):
        result = build_analyst_mission_prompt(
            template=self.TEMPLATE,
            hypothesis="H",
            questions=["First question", "Second question"],
            data_json="{}",
            schema_context="ctx",
        )
        assert "- First question" in result
        assert "- Second question" in result

    def test_data_json_injected(self):
        data = {"orders": {"row_count": 100}}
        result = build_analyst_mission_prompt(
            template=self.TEMPLATE,
            hypothesis="H",
            questions=[],
            data_json=json.dumps(data),
            schema_context="ctx",
        )
        assert "row_count" in result

    def test_analysis_mode_default_separate(self):
        result = build_analyst_mission_prompt(
            template=self.TEMPLATE,
            hypothesis="H",
            questions=[],
            data_json="{}",
            schema_context="ctx",
        )
        assert "separate" in result

    def test_analysis_mode_custom(self):
        result = build_analyst_mission_prompt(
            template=self.TEMPLATE,
            hypothesis="H",
            questions=[],
            data_json="{}",
            schema_context="ctx",
            analysis_mode="joined",
        )
        assert "joined" in result

    def test_cross_sheet_hypothesis_injected(self):
        result = build_analyst_mission_prompt(
            template=self.TEMPLATE,
            hypothesis="H",
            questions=[],
            data_json="{}",
            schema_context="ctx",
            cross_sheet_hypothesis="High orders correlate with high revenue",
        )
        assert "High orders correlate with high revenue" in result

    def test_empty_questions_list(self):
        result = build_analyst_mission_prompt(
            template=self.TEMPLATE,
            hypothesis="H",
            questions=[],
            data_json="{}",
            schema_context="ctx",
        )
        # Should not raise; questions block is just empty
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# build_retry_prompt
# ---------------------------------------------------------------------------

class TestBuildRetryPrompt:
    TEMPLATE = "Fix this:\n{revision_instructions}\n\nPrevious:\n{previous_narrative}"

    def test_no_schema_header(self):
        """Retry prompt intentionally omits the schema header (lean resend)."""
        result = build_retry_prompt(
            template=self.TEMPLATE,
            revision_instructions="Fix the math error in insight_1.",
            previous_narrative="Old report content.",
        )
        assert "CRITICAL — VERIFIED SCHEMA" not in result

    def test_revision_instructions_injected(self):
        result = build_retry_prompt(
            template=self.TEMPLATE,
            revision_instructions="Recalculate the percentage.",
            previous_narrative="Draft narrative.",
        )
        assert "Recalculate the percentage." in result

    def test_previous_narrative_injected(self):
        result = build_retry_prompt(
            template=self.TEMPLATE,
            revision_instructions="Fix it.",
            previous_narrative="The previous analysis found that...",
        )
        assert "The previous analysis found that..." in result

    def test_multiline_instructions_preserved(self):
        instructions = "- Fix insight_1\n- Fix insight_2\n- Fix insight_3"
        result = build_retry_prompt(
            template=self.TEMPLATE,
            revision_instructions=instructions,
            previous_narrative="draft",
        )
        assert "insight_1" in result
        assert "insight_3" in result


# ---------------------------------------------------------------------------
# build_self_validation_prompt
# ---------------------------------------------------------------------------

class TestBuildSelfValidationPrompt:
    TEMPLATE = "Validation notes:\n{validation_notes}\n\nDraft:\n{draft_narrative}"

    def test_schema_header_prepended(self):
        result = build_self_validation_prompt(
            template=self.TEMPLATE,
            schema_context="Table 'orders'",
            validation_notes=["step 1", "step 2"],
            draft_narrative="Draft report here.",
        )
        assert result.startswith("CRITICAL — VERIFIED SCHEMA")

    def test_validation_notes_joined_with_newlines(self):
        result = build_self_validation_prompt(
            template=self.TEMPLATE,
            schema_context="ctx",
            validation_notes=["First validation note.", "Second validation note."],
            draft_narrative="draft",
        )
        assert "First validation note." in result
        assert "Second validation note." in result

    def test_draft_narrative_injected(self):
        result = build_self_validation_prompt(
            template=self.TEMPLATE,
            schema_context="ctx",
            validation_notes=[],
            draft_narrative="Final narrative text.",
        )
        assert "Final narrative text." in result

    def test_empty_validation_notes(self):
        result = build_self_validation_prompt(
            template=self.TEMPLATE,
            schema_context="ctx",
            validation_notes=[],
            draft_narrative="draft",
        )
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# build_cdo_multisheet_prompt
# ---------------------------------------------------------------------------

class TestBuildCdoMultisheetPrompt:
    PRUNED_MAP = {
        "sheets": {
            "orders": {"columns": ["id", "amount"]},
            "customers": {"columns": ["id", "name"]},
        }
    }

    def test_dataset_structure_header_present(self):
        result = build_cdo_multisheet_prompt(
            pruned_map=self.PRUNED_MAP,
            memory_context="MEMORY: No prior runs.",
            lean_mode=False,
        )
        assert "DATASET STRUCTURE" in result

    def test_full_mode_label(self):
        result = build_cdo_multisheet_prompt(
            pruned_map=self.PRUNED_MAP,
            memory_context="",
            lean_mode=False,
        )
        assert "Full" in result

    def test_lean_mode_label(self):
        result = build_cdo_multisheet_prompt(
            pruned_map=self.PRUNED_MAP,
            memory_context="",
            lean_mode=True,
        )
        assert "Lean" in result

    def test_pruned_map_serialized_as_json(self):
        result = build_cdo_multisheet_prompt(
            pruned_map=self.PRUNED_MAP,
            memory_context="",
            lean_mode=False,
        )
        assert '"orders"' in result
        assert '"customers"' in result

    def test_memory_context_appended(self):
        memory = "MEMORY CONTEXT (schema_hash=abc123, runs=3)"
        result = build_cdo_multisheet_prompt(
            pruned_map=self.PRUNED_MAP,
            memory_context=memory,
            lean_mode=False,
        )
        assert memory in result

    def test_empty_pruned_map(self):
        result = build_cdo_multisheet_prompt(
            pruned_map={},
            memory_context="no memory",
            lean_mode=False,
        )
        assert isinstance(result, str)
        assert "DATASET STRUCTURE" in result


# ---------------------------------------------------------------------------
# CDO memory is injected exactly once in the real composed request
# ---------------------------------------------------------------------------

@pytest.mark.anyio
@pytest.mark.parametrize("populated", [True, False])
async def test_cdo_memory_context_sent_exactly_once(populated):
    from types import SimpleNamespace

    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    import missions
    from agents import AgentDeps, multi_orchestrator_agent
    from memory_schema import AnalystMemoryStore, QualityWarning

    store = AnalystMemoryStore(schema_hash="abc123")
    if populated:
        store.total_runs = 3
        store.quality_warnings = [QualityWarning(
            schema_hash="abc123", finding_type="x", affected_column_or_insight="UNIQUE_MARK_COL",
            reason="r", severity="warn")]
    block = store.to_cdo_context_block()
    assert block

    captured = []

    valid = {
        "business_hypothesis": "H", "primary_questions": ["Q"], "reasoning": "R",
        "analysis_mode": "separate", "cross_sheet_hypothesis": "X",
        "per_sheet_plans": [], "joins_to_execute": [],
    }

    def capture(messages, info):
        captured.append(messages)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, valid)])

    gmap = SimpleNamespace(sheets={}, model_dump=lambda **_: {"sheets": {}})
    with multi_orchestrator_agent.override(model=FunctionModel(capture)):
        strategy = await missions._shared_phase2_strategy(
            gmap, store, AgentDeps(memory_store=store, schema_hash="abc123"))

    assert strategy is not None and strategy.business_hypothesis == "H"
    assert len(captured) == 1

    assert captured, "agent was never invoked"
    request_text = "\n".join(
        str(getattr(part, "content", "")) for msg in captured[0] for part in msg.parts
    )
    assert request_text.count(block) == 1
    if populated:
        assert request_text.count("UNIQUE_MARK_COL") == 1


def test_build_cdo_single_and_multisheet_planning_summary_preserve_first_json_object():
    summary = {"citable": False, "tables": [{"table": "Sales", "row_count": 10}]}
    single = build_cdo_single_prompt("Sales", '{"name":"Sales","row_count":10}', summary)
    first_single, _ = json.JSONDecoder().raw_decode(single[single.index("{"):])
    assert first_single == {"name": "Sales", "row_count": 10}
    assert "PRELIMINARY PLANNING SUMMARY (read-only, non-citable hints):" in single

    multi = build_cdo_multisheet_prompt({"sheets": {"Sales": {}}}, "MEMORY", lean_mode=True, planning_summary=summary)
    first_multi, _ = json.JSONDecoder().raw_decode(multi[multi.index("{"):])
    assert first_multi == {"sheets": {"Sales": {}}}
    assert "PRELIMINARY PLANNING SUMMARY (read-only, non-citable hints):" in multi
    assert multi.endswith("MEMORY")


def test_build_analyst_mission_prompt_includes_optional_exploration_only_when_supplied():
    template = "H: {hypothesis}\nQ:\n{questions}\nD: {data}\nM: {analysis_mode}\nX: {cross_sheet_hypothesis}"
    without = build_analyst_mission_prompt(template, "H", ["Q1"], "{}", "ctx")
    assert "OPTIONAL EXPLORATORY CHECK" not in without
    exp = StrategyExploration(
        competing_explanation="Mix differences could shift the pooled rate.",
        discriminating_check="Compare grouped rates across strata.",
    )
    with_exp = build_analyst_mission_prompt(template, "H", ["Q1"], "{}", "ctx", exploration=exp)
    assert "OPTIONAL EXPLORATORY CHECK" in with_exp
    assert exp.competing_explanation in with_exp
    assert exp.discriminating_check in with_exp
