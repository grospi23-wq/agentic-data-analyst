"""Exercise the product agents through PydanticAI and OpenAI's HTTP serializer."""

import importlib.util
import json
import sys
from pathlib import Path

import dotenv
import httpx
import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.providers import openai
from schema import CriticReport


MODEL = "openai/gpt-5.4-mini"
EFFORT = "OPENROUTER_CRITIC_REASONING_EFFORT"


@pytest.fixture
def load_agents(monkeypatch):
    # Isolate import-time settings and keep the checkout's dotenv file out of the test.
    monkeypatch.setattr(dotenv, "load_dotenv", lambda: False)
    for role in ("CDO", "ANALYST", "CRITIC"):
        monkeypatch.delenv(f"OPENROUTER_{role}_MODEL", raising=False)
    for role in ("CDO", "ANALYST", "CRITIC", "CORRECTION"):
        monkeypatch.delenv(f"OPENROUTER_{role}_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("OPENROUTER_ANALYST_MAX_TOKENS", raising=False)
    monkeypatch.delenv("OPENROUTER_CRITIC_MAX_TOKENS", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def load(model=None, effort=None, http_client=None, *, env=None):
        for role in ("CDO", "ANALYST", "CRITIC"):
            monkeypatch.delenv(f"OPENROUTER_{role}_MODEL", raising=False)
        for role in ("CDO", "ANALYST", "CRITIC", "CORRECTION"):
            monkeypatch.delenv(f"OPENROUTER_{role}_REASONING_EFFORT", raising=False)
        monkeypatch.delenv("OPENROUTER_ANALYST_MAX_TOKENS", raising=False)
        monkeypatch.delenv("OPENROUTER_CRITIC_MAX_TOKENS", raising=False)
        if model is not None:
            monkeypatch.setenv("OPENROUTER_CRITIC_MODEL", model)
        if effort is not None:
            monkeypatch.setenv(EFFORT, effort)
        if env:
            for key, val in env.items():
                if val is None:
                    monkeypatch.delenv(key, raising=False)
                else:
                    monkeypatch.setenv(key, val)
        if http_client is not None:
            provider = openai.OpenAIProvider

            def mock_provider(**kwargs):
                if "openai_client" not in kwargs:
                    kwargs["http_client"] = http_client
                return provider(**kwargs)

            monkeypatch.setenv("OPENROUTER_API_KEY", "offline-placeholder")
            monkeypatch.setattr(openai, "OpenAIProvider", mock_provider)
        name = "_critic_reasoning_test_agents"
        path = Path(__file__).resolve().parents[1] / "agents.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.mark.parametrize("effort", ["", "HIGH", " high ", "xhigh", "untrusted-value"])
def test_invalid_explicit_effort(load_agents, effort):
    with pytest.raises(ValueError) as exc:
        load_agents(MODEL, effort)
    assert str(exc.value) == f"{EFFORT} must be unset or one of: none, low, medium, high."


@pytest.mark.parametrize(
    "model",
    [
        None,
        "openrouter/auto",
        "openrouter/free",
        "untrusted-model",
        " openai/gpt-5.4 ",
        "openai/",
        "/gpt-5.4",
        "openai//gpt-5.4",
        "openai/gpt-5.4/",
        "openai/gpt-5.4//mini",
        "openai/gpt-5.4:",
        "openai/gpt-5.4::free",
        "openai/gpt-5.4:free:",
        "openai/gpt-5.4:free:nitro",
        "openai/gpt-5.4:/free",
        "openai/gpt-5.4/:free",
        "openai/gpt-5.4:free/extra",
        "openai/:free",
    ],
)
def test_incompatible_explicit_model(load_agents, model):
    with pytest.raises(ValueError) as exc:
        load_agents(model, "high")
    assert str(exc.value) == (
        f"{EFFORT} requires an explicit OPENROUTER_CRITIC_MODEL in provider/model format (not openrouter/auto)."
    )


@pytest.mark.parametrize(("model", "effort"), [
    (MODEL, "high"),
    (MODEL, "medium"),
    ("openai/gpt-5.4", "low"),
    ("anthropic/claude-sonnet-4", "none"),
    ("deepseek/deepseek-r1:free", "medium"),
    ("provider/sub/model:thinking", "high"),
    (MODEL, None),
    (None, None),
])
async def test_serialized_reasoning_and_role_isolation(load_agents, model, effort):
    requests = []

    def respond(request):
        assert request.method == "POST"
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) > 1:
            return httpx.Response(400, json={"error": {"message": "End the offline request."}})
        tool, = body["tools"]
        return httpx.Response(200, json={
            "id": "offline", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "tool_calls": [{
                    "id": "offline-tool", "type": "function", "function": {
                        "name": tool["function"]["name"],
                        "arguments": json.dumps({"approved": True, "score": 0.9, "findings": []}),
                    },
                }],
            }}],
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        agents = load_agents(model, effort, client)
        assert not hasattr(agents, "orchestrator_agent")
        result = await agents.critic_agent.run("Review this synthetic report.")
        assert isinstance(result.output, CriticReport) and result.output.approved
        critic, = requests
        assert critic["model"] == (model or "openrouter/auto")
        assert critic["max_completion_tokens"] == 5000
        assert critic["messages"][0]["content"] == agents.load_prompt("critic_auditor")
        assert "reasoning_effort" not in critic
        if effort:
            assert critic["reasoning"] == {"effort": effort}
        else:
            assert "reasoning" not in critic
        for agent, cap in (
            (agents.multi_orchestrator_agent, 8000),
            (agents.analyst_agent, 8000), (agents.correction_agent, 2000),
        ):
            before = len(requests)
            with pytest.raises(ModelHTTPError, match="status_code: 400"):
                await agent.run("Exercise serialization with a synthetic input.")
            body, = requests[before:]
            assert body["model"] == "openrouter/auto" and body["max_completion_tokens"] == cap
            assert "reasoning" not in body and "reasoning_effort" not in body


@pytest.mark.parametrize(
    ("role_env", "model_env", "bad_effort", "expected_error"),
    [
        ("OPENROUTER_CDO_REASONING_EFFORT", "OPENROUTER_CDO_MODEL", "", "OPENROUTER_CDO_REASONING_EFFORT must be unset or one of: none, low, medium, high."),
        ("OPENROUTER_CDO_REASONING_EFFORT", "OPENROUTER_CDO_MODEL", "MEDIUM", "OPENROUTER_CDO_REASONING_EFFORT must be unset or one of: none, low, medium, high."),
        ("OPENROUTER_CDO_REASONING_EFFORT", "OPENROUTER_CDO_MODEL", " medium ", "OPENROUTER_CDO_REASONING_EFFORT must be unset or one of: none, low, medium, high."),
        ("OPENROUTER_CDO_REASONING_EFFORT", "OPENROUTER_CDO_MODEL", "xhigh-secret", "OPENROUTER_CDO_REASONING_EFFORT must be unset or one of: none, low, medium, high."),
        ("OPENROUTER_ANALYST_REASONING_EFFORT", "OPENROUTER_ANALYST_MODEL", "", "OPENROUTER_ANALYST_REASONING_EFFORT must be unset or one of: none, low, medium, high."),
        ("OPENROUTER_ANALYST_REASONING_EFFORT", "OPENROUTER_ANALYST_MODEL", "minimal-secret", "OPENROUTER_ANALYST_REASONING_EFFORT must be unset or one of: none, low, medium, high."),
        ("OPENROUTER_CORRECTION_REASONING_EFFORT", "OPENROUTER_ANALYST_MODEL", "", "OPENROUTER_CORRECTION_REASONING_EFFORT must be unset or one of: none, low."),
        ("OPENROUTER_CORRECTION_REASONING_EFFORT", "OPENROUTER_ANALYST_MODEL", "medium", "OPENROUTER_CORRECTION_REASONING_EFFORT must be unset or one of: none, low."),
        ("OPENROUTER_CORRECTION_REASONING_EFFORT", "OPENROUTER_ANALYST_MODEL", "high", "OPENROUTER_CORRECTION_REASONING_EFFORT must be unset or one of: none, low."),
        ("OPENROUTER_CORRECTION_REASONING_EFFORT", "OPENROUTER_ANALYST_MODEL", "secret-val", "OPENROUTER_CORRECTION_REASONING_EFFORT must be unset or one of: none, low."),
    ],
)
def test_invalid_role_effort_rejected_without_echoing_input(load_agents, role_env, model_env, bad_effort, expected_error):
    with pytest.raises(ValueError) as exc:
        load_agents(env={model_env: MODEL, role_env: bad_effort})
    assert str(exc.value) == expected_error
    if bad_effort.strip():
        assert "secret" not in str(exc.value)


@pytest.mark.parametrize(
    ("role_env", "model_env", "valid_effort"),
    [
        ("OPENROUTER_CDO_REASONING_EFFORT", "OPENROUTER_CDO_MODEL", "medium"),
        ("OPENROUTER_ANALYST_REASONING_EFFORT", "OPENROUTER_ANALYST_MODEL", "medium"),
        ("OPENROUTER_CORRECTION_REASONING_EFFORT", "OPENROUTER_ANALYST_MODEL", "none"),
    ],
)
@pytest.mark.parametrize("bad_model", [None, "openrouter/auto", "openrouter/free", "untrusted-secret-model", "  "])
def test_incompatible_role_model_rejected_without_echoing_input(
    load_agents, role_env, model_env, valid_effort, bad_model
):
    env = {role_env: valid_effort}
    if bad_model is not None:
        env[model_env] = bad_model
    with pytest.raises(ValueError) as exc:
        load_agents(env=env)
    assert str(exc.value) == (
        f"{role_env} requires an explicit {model_env} in provider/model format (not openrouter/auto)."
    )
    assert "untrusted-secret-model" not in str(exc.value)


async def test_all_roles_wire_payloads_decoupled_models_and_explicit_none(load_agents):
    """Verify independent models and reasoning efforts across all four active agents, including explicit none vs omitted."""
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "Stop after capture."}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        # 1. Decoupled Analyst vs Critic models and reasoning efforts:
        #    Analyst on openai/gpt-5.4 (medium), Critic on openai/gpt-5.4-mini (high),
        #    relational CDO on anthropic/claude-sonnet-4 (low), Correction inherits Analyst model with provider default.
        agents_rec = load_agents(
            env={
                "OPENROUTER_CDO_MODEL": "anthropic/claude-sonnet-4",
                "OPENROUTER_CDO_REASONING_EFFORT": "low",
                "OPENROUTER_ANALYST_MODEL": "openai/gpt-5.4",
                "OPENROUTER_ANALYST_REASONING_EFFORT": "medium",
                "OPENROUTER_CRITIC_MODEL": MODEL,
                "OPENROUTER_CRITIC_REASONING_EFFORT": "high",
            },
            http_client=client,
        )
        checks = [
            (agents_rec.multi_orchestrator_agent, "anthropic/claude-sonnet-4", 8000, {"effort": "low"}, agents_rec.AgentDeps()),
            (agents_rec.analyst_agent, "openai/gpt-5.4", 8000, {"effort": "medium"}, agents_rec.AnalystDeps(dfs={})),
            (agents_rec.correction_agent, "openai/gpt-5.4", 2000, None, None),  # Unset -> omitted (provider default), isolated from Analyst!
            (agents_rec.critic_agent, MODEL, 5000, {"effort": "high"}, None),
        ]
        for agent, expected_model, cap, expected_reasoning, deps in checks:
            before = len(requests)
            with pytest.raises(ModelHTTPError, match="status_code: 400"):
                if deps is not None:
                    await agent.run("Synthetic request.", deps=deps)
                else:
                    await agent.run("Synthetic request.")
            body, = requests[before:]
            assert body["model"] == expected_model
            assert body["max_completion_tokens"] == cap
            assert "reasoning_effort" not in body
            if expected_reasoning is None:
                assert "reasoning" not in body
            else:
                assert body["reasoning"] == expected_reasoning

        # Verify correction_agent retains single-request, zero-retry, and no function-tool guarantees.
        assert agents_rec.correction_agent._max_result_retries == 0
        assert agents_rec.correction_agent._model.client.max_retries == 0

        # 2. Explicit "none" sends {"reasoning": {"effort": "none"}} — distinct from omitted!
        agents_none = load_agents(
            env={
                "OPENROUTER_CDO_MODEL": MODEL,
                "OPENROUTER_CDO_REASONING_EFFORT": "none",
                "OPENROUTER_ANALYST_MODEL": "openai/gpt-5.4",
                "OPENROUTER_CORRECTION_REASONING_EFFORT": "none",
                "OPENROUTER_CRITIC_MODEL": "openai/gpt-5.4",
                "OPENROUTER_CRITIC_REASONING_EFFORT": "medium",
            },
            http_client=client,
        )
        for agent, expected_model, expected_reasoning, deps in (
            (agents_none.multi_orchestrator_agent, MODEL, {"effort": "none"}, agents_none.AgentDeps()),
            (agents_none.analyst_agent, "openai/gpt-5.4", None, agents_none.AnalystDeps(dfs={})),  # Analyst unset -> omitted!
            (agents_none.correction_agent, "openai/gpt-5.4", {"effort": "none"}, None),
            (agents_none.critic_agent, "openai/gpt-5.4", {"effort": "medium"}, None),
        ):
            before = len(requests)
            with pytest.raises(ModelHTTPError, match="status_code: 400"):
                if deps is not None:
                    await agent.run("Synthetic request.", deps=deps)
                else:
                    await agent.run("Synthetic request.")
            body, = requests[before:]
            assert body["model"] == expected_model
            assert "reasoning_effort" not in body
            if expected_reasoning is None:
                assert "reasoning" not in body
            else:
                assert body["reasoning"] == expected_reasoning
