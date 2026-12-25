"""Regression tests for opt-in Analyst and Critic per-request max output token configuration."""

import importlib.util
import json
import sys
from pathlib import Path

import dotenv
import httpx
import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.providers import openai
from schema import AnalystDraft, CriticReport


ANALYST_ENV = "OPENROUTER_ANALYST_MAX_TOKENS"
CRITIC_ENV = "OPENROUTER_CRITIC_MAX_TOKENS"
EFFORT_ENV = "OPENROUTER_CRITIC_REASONING_EFFORT"
GPT54_MINI = "openai/gpt-5.4-mini"


@pytest.fixture
def load_agents(monkeypatch):
    """Load an isolated copy of agents.py without reading the repository .env file."""
    monkeypatch.setattr(dotenv, "load_dotenv", lambda: False)
    for var in (
        "OPENROUTER_CDO_MODEL",
        "OPENROUTER_ANALYST_MODEL",
        "OPENROUTER_CRITIC_MODEL",
        ANALYST_ENV,
        CRITIC_ENV,
        EFFORT_ENV,
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    def load(*, env=None, http_client=None):
        if env:
            for key, value in env.items():
                if value is None:
                    monkeypatch.delenv(key, raising=False)
                else:
                    monkeypatch.setenv(key, value)
        if http_client is not None:
            provider = openai.OpenAIProvider

            def mock_provider(**kwargs):
                if "openai_client" not in kwargs:
                    kwargs["http_client"] = http_client
                return provider(**kwargs)

            monkeypatch.setenv("OPENROUTER_API_KEY", "offline-placeholder")
            monkeypatch.setattr(openai, "OpenAIProvider", mock_provider)
        name = "_role_output_limits_test_agents"
        path = Path(__file__).resolve().parents[1] / "agents.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    return load


def test_default_production_limits_preserved(load_agents):
    agents = load_agents()
    assert agents.orchestrator_agent.model_settings == {"max_tokens": 8000}
    assert agents.multi_orchestrator_agent.model_settings == {"max_tokens": 8000}
    assert agents.analyst_agent.model_settings == {"max_tokens": 8000}
    assert agents.critic_agent.model_settings == {"max_tokens": 5000}
    assert agents.correction_agent.model_settings == {"max_tokens": 2000}


@pytest.mark.parametrize(
    ("env_var", "value", "expected_analyst", "expected_critic"),
    [
        (ANALYST_ENV, "1000", 1000, 5000),
        (ANALYST_ENV, "8000", 8000, 5000),
        (ANALYST_ENV, "12000", 12000, 5000),
        (ANALYST_ENV, "16000", 16000, 5000),
        (CRITIC_ENV, "1000", 8000, 1000),
        (CRITIC_ENV, "5000", 8000, 5000),
        (CRITIC_ENV, "12000", 8000, 12000),
        (CRITIC_ENV, "16000", 8000, 16000),
    ],
)
def test_valid_normal_and_boundary_overrides_preserve_role_isolation(
    load_agents, env_var, value, expected_analyst, expected_critic
):
    agents = load_agents(env={env_var: value})
    assert agents.analyst_agent.model_settings == {"max_tokens": expected_analyst}
    assert agents.critic_agent.model_settings == {"max_tokens": expected_critic}
    assert agents.orchestrator_agent.model_settings == {"max_tokens": 8000}
    assert agents.multi_orchestrator_agent.model_settings == {"max_tokens": 8000}
    assert agents.correction_agent.model_settings == {"max_tokens": 2000}


@pytest.mark.parametrize("env_var", [ANALYST_ENV, CRITIC_ENV])
@pytest.mark.parametrize(
    "bad_value",
    [
        "",
        " ",
        "0",
        "-1",
        "-8000",
        "999",
        "16001",
        "32000",
        "999999999999999999999",
        " 16000",
        "16000 ",
        "\n16000",
        "+16000",
        "016000",
        "08000",
        "16_000",
        "16,000",
        "16000.0",
        "1.6e4",
        "true",
        "high",
        "\u0661\u0666\u0660\u0660\u0660",
    ],
)
def test_invalid_boundary_and_malformed_values_rejected(load_agents, env_var, bad_value):
    with pytest.raises(ValueError) as exc:
        load_agents(env={env_var: bad_value})
    assert str(exc.value) == f"{env_var} must be unset or an integer between 1000 and 16000."


def test_critic_override_preserves_reasoning_effort_validation(load_agents):
    agents = load_agents(
        env={
            "OPENROUTER_CRITIC_MODEL": GPT54_MINI,
            EFFORT_ENV: "high",
            CRITIC_ENV: "16000",
            ANALYST_ENV: "16000",
        }
    )
    assert agents.critic_agent.model_settings == {
        "max_tokens": 16000,
        "extra_body": {"reasoning": {"effort": "high"}},
    }
    assert agents.analyst_agent.model_settings == {"max_tokens": 16000}
    assert agents.orchestrator_agent.model_settings == {"max_tokens": 8000}
    assert agents.correction_agent.model_settings == {"max_tokens": 2000}

    with pytest.raises(ValueError, match="OPENROUTER_CRITIC_REASONING_EFFORT must be unset or set to high"):
        load_agents(
            env={
                "OPENROUTER_CRITIC_MODEL": GPT54_MINI,
                EFFORT_ENV: "medium",
                CRITIC_ENV: "16000",
            }
        )


async def test_effective_serialized_requests_and_role_isolation(load_agents):
    requests = []

    def respond(request):
        assert request.method == "POST"
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "Stop after capture."}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        agents = load_agents(
            env={
                "OPENROUTER_CRITIC_MODEL": GPT54_MINI,
                EFFORT_ENV: "high",
                ANALYST_ENV: "16000",
                CRITIC_ENV: "16000",
            },
            http_client=client,
        )
        expected = [
            (agents.orchestrator_agent, 8000, False, None),
            (agents.multi_orchestrator_agent, 8000, False, None),
            (agents.analyst_agent, 16000, False, agents.AnalystDeps(dfs={})),
            (agents.correction_agent, 2000, False, None),
            (agents.critic_agent, 16000, True, None),
        ]
        for agent, cap, expect_reasoning, deps in expected:
            before = len(requests)
            with pytest.raises(ModelHTTPError, match="status_code: 400"):
                if deps is not None:
                    await agent.run("Synthetic request.", deps=deps)
                else:
                    await agent.run("Synthetic request.")
            body, = requests[before:]
            assert body["max_completion_tokens"] == cap
            assert "reasoning_effort" not in body
            if expect_reasoning:
                assert body["reasoning"] == {"effort": "high"}
            else:
                assert "reasoning" not in body


async def test_configured_limits_persist_across_critic_and_analyst_sdk_retries(load_agents):
    """Both initial requests and PydanticAI SDK retry requests carry the configured role limits."""
    critic_requests = []
    analyst_requests = []

    def respond(request):
        body = json.loads(request.content)
        tool_names = {t["function"]["name"] for t in body.get("tools", [])}
        if "measure_table" in tool_names:
            analyst_requests.append(body)
            turn = len(analyst_requests)
            if turn == 1:
                # Plain text reply without calling the output tool forces a PydanticAI SDK retry.
                return httpx.Response(200, json={
                    "id": "analyst-1", "object": "chat.completion", "created": 1, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {
                        "role": "assistant", "content": "Drafting summary without invoking output tool.",
                    }}],
                })
            output_tool = next(
                t["function"]["name"] for t in body["tools"]
                if t["function"]["name"] not in ("measure_table", "execute_python_analysis")
            )
            return httpx.Response(200, json={
                "id": "analyst-2", "object": "chat.completion", "created": 2, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "tool_calls": [{
                        "id": "a-final", "type": "function", "function": {
                            "name": output_tool,
                            "arguments": json.dumps({
                                "selected_evidence": [],
                                "obligations": [],
                                "unsupported_claims": [],
                                "material_limitations": [],
                                "validation_notes": [],
                                "hypothesis_validation": "Synthetic retry check.",
                                "final_report_markdown": "Synthetic report.",
                                "charts": [],
                            }),
                        },
                    }],
                }}],
            })
        critic_requests.append(body)
        turn = len(critic_requests)
        if turn == 1:
            # Reasoning-only truncated reply forces PydanticAI Critic SDK retry (mirrors Run 16 Call 6 -> Call 7).
            return httpx.Response(200, json={
                "id": "critic-1", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "length", "message": {
                    "role": "assistant", "content": None, "reasoning": "Auditing report claims...",
                }}],
            })
        tool, = body["tools"]
        return httpx.Response(200, json={
            "id": "critic-2", "object": "chat.completion", "created": 2, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "tool_calls": [{
                    "id": "c-final", "type": "function", "function": {
                        "name": tool["function"]["name"],
                        "arguments": json.dumps({"approved": True, "score": 0.9, "findings": []}),
                    },
                }],
            }}],
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        agents = load_agents(
            env={
                "OPENROUTER_ANALYST_MODEL": GPT54_MINI,
                "OPENROUTER_CRITIC_MODEL": GPT54_MINI,
                EFFORT_ENV: "high",
                ANALYST_ENV: "16000",
                CRITIC_ENV: "16000",
            },
            http_client=client,
        )
        analyst_res = await agents.analyst_agent.run(
            "Synthesize synthetic report.",
            deps=agents.AnalystDeps(dfs={}),
        )
        assert isinstance(analyst_res.output, AnalystDraft)
        assert len(analyst_requests) == 2
        assert all(req["max_completion_tokens"] == 16000 for req in analyst_requests)
        assert all("reasoning" not in req and "reasoning_effort" not in req for req in analyst_requests)

        critic_res = await agents.critic_agent.run("Review synthetic report.")
        assert isinstance(critic_res.output, CriticReport) and critic_res.output.approved
        assert len(critic_requests) == 2
        assert all(req["max_completion_tokens"] == 16000 for req in critic_requests)
        assert all(req["reasoning"] == {"effort": "high"} for req in critic_requests)
        assert all("reasoning_effort" not in req for req in critic_requests)


def test_dotenv_isolation_and_process_env_precedence(tmp_path):
    """PYTHON_DOTENV_DISABLED=1 blocks .env; explicit process env overrides .env when enabled."""
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    (tmp_path / ".env").write_text(
        f"{ANALYST_ENV}=12000\n{CRITIC_ENV}=11000\n",
        encoding="utf-8",
    )
    script = (
        "import json, agents; "
        "print(json.dumps({'analyst': agents.analyst_agent.model_settings['max_tokens'], "
        "'critic': agents.critic_agent.model_settings['max_tokens'], "
        "'cdo': agents.orchestrator_agent.model_settings['max_tokens'], "
        "'correction': agents.correction_agent.model_settings['max_tokens']}))"
    )
    base_env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "PYTHONPATH": str(repo_root),
        "PYTHONUTF8": "1",
    }
    # 1. With PYTHON_DOTENV_DISABLED=1, .env is ignored and defaults remain 8000 / 5000.
    res_disabled = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        env={**base_env, "PYTHON_DOTENV_DISABLED": "1"},
        capture_output=True, text=True, check=True, timeout=30,
    )
    assert json.loads(res_disabled.stdout) == {
        "analyst": 8000, "critic": 5000, "cdo": 8000, "correction": 2000,
    }
    # 2. With process env set alongside .env, process env takes precedence.
    res_precedence = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        env={**base_env, ANALYST_ENV: "16000", CRITIC_ENV: "16000"},
        capture_output=True, text=True, check=True, timeout=30,
    )
    assert json.loads(res_precedence.stdout) == {
        "analyst": 16000, "critic": 16000, "cdo": 8000, "correction": 2000,
    }
