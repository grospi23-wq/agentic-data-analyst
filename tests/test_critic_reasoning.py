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
    monkeypatch.delenv("OPENROUTER_ANALYST_MAX_TOKENS", raising=False)
    monkeypatch.delenv("OPENROUTER_CRITIC_MAX_TOKENS", raising=False)
    monkeypatch.delenv(EFFORT, raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def load(model=None, effort=None, http_client=None):
        if model is not None:
            monkeypatch.setenv("OPENROUTER_CRITIC_MODEL", model)
        if effort is not None:
            monkeypatch.setenv(EFFORT, effort)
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


@pytest.mark.parametrize("effort", ["", "medium", "HIGH", " high ", "untrusted-value"])
def test_invalid_explicit_effort(load_agents, effort):
    with pytest.raises(ValueError) as exc:
        load_agents(MODEL, effort)
    assert str(exc.value) == f"{EFFORT} must be unset or set to high."


@pytest.mark.parametrize("model", [None, "untrusted-model", "openai/gpt-5.4-mini-20260317"])
def test_incompatible_explicit_model(load_agents, model):
    with pytest.raises(ValueError) as exc:
        load_agents(model, "high")
    assert str(exc.value) == f"{EFFORT} requires OPENROUTER_CRITIC_MODEL={MODEL}."


@pytest.mark.parametrize(("model", "effort"), [(MODEL, "high"), (MODEL, None), (None, None)])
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
        result = await agents.critic_agent.run("Review this synthetic report.")
        assert isinstance(result.output, CriticReport) and result.output.approved
        critic, = requests
        assert critic["model"] == (model or "openrouter/auto")
        assert critic["max_completion_tokens"] == 5000
        assert critic["messages"][0]["content"] == agents.load_prompt("critic_auditor")
        assert "reasoning_effort" not in critic
        if effort:
            assert critic["reasoning"] == {"effort": "high"}
        else:
            assert "reasoning" not in critic
        for agent, cap in (
            (agents.orchestrator_agent, 8000), (agents.multi_orchestrator_agent, 8000),
            (agents.analyst_agent, 8000), (agents.correction_agent, 2000),
        ):
            before = len(requests)
            with pytest.raises(ModelHTTPError, match="status_code: 400"):
                await agent.run("Exercise serialization with a synthetic input.")
            body, = requests[before:]
            assert body["model"] == "openrouter/auto" and body["max_completion_tokens"] == cap
            assert "reasoning" not in body and "reasoning_effort" not in body
