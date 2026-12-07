"""Lossless, symmetric correlation compaction at the model-facing boundary."""

import json
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import missions
from generated_modules.data_profiler import get_full_profile
from lib.profile_payload import CORRELATION_FORMAT, compact_correlations, expand_correlations, model_profile
from test_mission_reliability import run_route, runtime, sources  # noqa: F401
from schema import AggregateClaim, AnalystOutput
from test_validation_integrity import row_key


def sym(entries):
    matrix = {}
    for (a, b), v in entries.items():
        matrix.setdefault(a, {})[b] = v
        matrix.setdefault(b, {})[a] = v
    return matrix


@pytest.mark.parametrize("matrix", [
    sym({("a", "a"): 1.0, ("b", "b"): 1.0, ("a", "b"): -0.5}),
    sym({("a", "a"): 1.0, ("b", "b"): 1.0, ("c", "c"): 1.0, ("a", "b"): 0.0, ("b", "c"): -1.0}),
    sym({("a", "b"): 0.25, ("b", "c"): 0.75}),                       # sparse, no diagonals, a/c undefined
    sym({("a", "a"): 1.0, ("b", "b"): 1.0, ("c", "c"): 1.0, ("a", "c"): 0.1}),
    sym({("only", "only"): 1.0}),
])
def test_symmetric_matrices_reconstruct_exactly(matrix):
    payload = compact_correlations(matrix)
    assert payload["format"] == CORRELATION_FORMAT
    rebuilt = expand_correlations(payload)
    assert rebuilt == matrix and list(rebuilt) == list(matrix)
    stored = [(a, b) for a, row in payload["values"].items() for b in row]
    assert len(stored) == len({frozenset(p) for p in stored})  # each unordered pair once
    # An omitted pair is absent, never zero.
    assert all(b not in rebuilt.get(a, {}) for a, b in [("a", "c")] if matrix.get("a", {}).get("c") is None)


def test_empty_is_unchanged():
    assert compact_correlations({}) == {}


@pytest.mark.parametrize("matrix", [
    {"a": {"a": 1.0, "b": 0.5}, "b": {"b": 1.0}},                      # missing mirror
    {"a": {"a": 1.0, "b": 0.5}, "b": {"a": 0.4, "b": 1.0}},            # differing mirror
    {"a": {"a": 1.0, "z": 0.5}},                                       # unknown column
    {"a": {"b": 0.0}, "b": {"a": -0.0}},                               # sign of zero differs
])
def test_asymmetric_inputs_fall_back_unchanged(matrix):
    assert compact_correlations(matrix) is matrix


def test_real_profiles_roundtrip_negative_zero_constant_and_decimal():
    rng = np.random.default_rng(1)
    base = rng.normal(size=40)
    frame = pd.DataFrame({"x": base, "neg": -base, "noise": rng.normal(size=40), "const": 5.0,
                          "dec": [Decimal("1.10") * (i + 1) for i in range(40)],
                          "zero": [1.0, -1.0] * 20, "two": [1.0, 1.0, -1.0, -1.0] * 10})
    report = get_full_profile(frame)
    assert report.numeric_limitations or "const" not in report.correlations  # constant column is undefined
    original = report.model_dump()["correlations"]
    assert compact_correlations(original)["format"] == CORRELATION_FORMAT
    payload = model_profile(report)["correlations"]
    assert expand_correlations(payload) == original
    assert expand_correlations(json.loads(json.dumps(payload))) == original  # survives serialization
    assert original["x"]["neg"] < -0.999 and "const" not in original.get("x", {})
    assert report.correlations == original  # internal report untouched


def test_privacy_exclusions_and_other_fields_preserved():
    frame = pd.DataFrame({"a": [1, 2, 3, 100], "b": [2, 4, 7, 8]})
    report = get_full_profile(frame)
    full = report.model_dump(exclude={"outliers": {"__all__": {"sample_values"}}})
    mine = model_profile(report)
    assert {k: v for k, v in mine.items() if k != "correlations"} == {k: v for k, v in full.items() if k != "correlations"}
    assert all("sample_values" not in o for o in mine["outliers"])


def numeric_report(columns):
    rng = np.random.default_rng(columns)
    frame = pd.DataFrame(rng.normal(size=(60, columns)), columns=[f"metric_{i:02d}" for i in range(columns)])
    return get_full_profile(frame, correlation_columns=list(frame.columns))


@pytest.mark.parametrize("columns", [3, 5, 20, 50])
def test_profile_level_size_is_adaptive_and_never_larger(columns, capsys):
    report = numeric_report(columns)
    before = json.dumps(report.model_dump(exclude={"outliers": {"__all__": {"sample_values"}}}))
    chosen = model_profile(report)
    after = json.dumps(chosen)
    assert expand_correlations(json.loads(after)["correlations"]) == report.model_dump()["correlations"]
    compact = compact_correlations(report.model_dump()["correlations"])
    selected = "format" in chosen["correlations"]
    assert selected == (len(json.dumps(compact)) < len(json.dumps(report.model_dump()["correlations"])))
    with capsys.disabled():
        print(f"\nPROFILE-SIZE {columns} cols: {len(before)} -> {len(after)} chars "
              f"(saved {len(before) - len(after)}, {100 * (len(before) - len(after)) / len(before):.1f}%), "
              f"compact {'selected' if selected else 'not selected'}")
    assert len(after) <= len(before)
    if columns >= 20:
        assert selected and len(after) < len(before)
    if not selected:
        assert len(after) == len(before)  # no serialization overhead


def test_empty_small_and_asymmetric_matrices_carry_no_overhead():
    small = get_full_profile(pd.DataFrame({"a": [1, 2, 3], "b": [3, 1, 2]}))
    assert model_profile(small)["correlations"] == small.model_dump()["correlations"]
    empty = SimpleNamespace(model_dump=lambda **_: {"correlations": {}})
    assert model_profile(empty)["correlations"] == {}
    asymmetric = SimpleNamespace(model_dump=lambda **_: {"correlations": {"a": {"a": 1.0, "b": 0.5}, "b": {"b": 1.0}}})
    assert model_profile(asymmetric)["correlations"] == {"a": {"a": 1.0, "b": 0.5}, "b": {"b": 1.0}}


def test_no_correlation_text_in_system_prompts():
    from agents import load_prompt
    for name in ("analyst_synthesis", "critic_auditor", "self_validation"):
        assert CORRELATION_FORMAT not in load_prompt(name) and "symmetric" not in load_prompt(name).lower()


@pytest.mark.parametrize("columns", [3, 20])
async def test_actual_analyst_and_critic_payloads_and_prompt_savings(columns, tmp_path, runtime, monkeypatch, capsys):
    rng = np.random.default_rng(columns)
    path = tmp_path / "Sales.csv"
    pd.DataFrame(rng.normal(size=(12, columns)), columns=[f"metric_{i:02d}" for i in range(columns)]).to_csv(path, index=False)
    sources = {"csv": str(path)}
    runtime.single.return_value.output.correlation_columns = [f"metric_{i:02d}" for i in range(columns)]
    async def run():
        prompts, reviews = [], []

        async def analyst(prompt, *, deps):
            if not prompts or deps.evidence.attempt_id != getattr(analyst, "seen", None):
                analyst.seen = deps.evidence.attempt_id
                prompts.append(prompt)
            n = len(deps.dfs["Sales"])
            report = AnalystOutput(
                final_report_markdown="Coverage: [[1]]",
                hypothesis_validation="Descriptive only.",
                validation_notes=["Review assertion."],
                claims=[AggregateClaim(
                    table="Sales", unit="count",
                    numerator=n, denominator=n,
                    value=n, evidence_id=row_key(deps),
                )],
            )
            return SimpleNamespace(output=report)

        async def critic(prompt):
            reviews.append(prompt)
            return runtime.critic.return_value

        runtime.analyst.side_effect, runtime.critic.side_effect = analyst, critic
        result = await run_route("csv", sources)
        assert result["validation_status"] == "scoped_checks_passed"
        assert result["presentation_status"] == "generated", result["reason"]
        assert len(prompts) == len(reviews) == 1
        return prompts[0], reviews[0]

    prompt, review = await run()
    original = missions.model_profile
    monkeypatch.setattr(missions, "model_profile",
                        lambda r: r.model_dump(exclude={"outliers": {"__all__": {"sample_values"}}}))
    base_prompt, base_review = await run()
    monkeypatch.setattr(missions, "model_profile", original)
    profile = json.loads(review)["profiler"]["Sales"]["correlations"]
    assert (columns >= 20) == (profile.get("format") == CORRELATION_FORMAT)
    assert (columns >= 20) == (f'"{CORRELATION_FORMAT}"' in prompt)
    assert json.loads(base_review)["profiler"]["Sales"]["correlations"] == expand_correlations(profile)
    if columns < 20:  # Not selected: payloads are byte-identical to the original representation.
        # Attempt IDs differ per run, but their length is fixed, so identical size means zero overhead.
        assert (len(prompt), len(review)) == (len(base_prompt), len(base_review))
        assert json.loads(review)["profiler"] == json.loads(base_review)["profiler"]
    else:
        assert len(prompt) < len(base_prompt) and len(review) < len(base_review)
    with capsys.disabled():
        print(f"\n[{columns} numeric columns; system-prompt text excluded]", end="")
        for label, a, b in (("analyst prompt", base_prompt, prompt), ("critic payload", base_review, review)):
            print(f"\nPROMPT-SIZE {label}: chars {len(a)} -> {len(b)} (saved {len(a) - len(b)}); "
                  f"bytes {len(a.encode())} -> {len(b.encode())} (saved {len(a.encode()) - len(b.encode())})")
