"""Real-LLM integration tests (network, costs tokens). Skipped unless RUN_LIVE_LLM=1.

They never fall back to the scripted policy: with RUN_LIVE_LLM=1 a missing or unreachable provider
FAILS the test. A spy records exactly what the model returned, and the test checks that every tool
the agent executed was one the model asked for, in the same order and with the same call id.
Events go to logs/live_llm_test.jsonl, each tagged run_mode="live_llm".
"""
import json
import os

import pytest

from agent.llm_agent import EventLog, run_agent, schema_errors
from agent.providers import OllamaProvider, OpenAICompatibleProvider, make_provider
from agent.session import Session
from conftest import LIVE_ENV, ROOT
from navigation.validator import validate_route

LIVE_LOG = ROOT / "logs" / "live_llm_test.jsonl"
PREFIXES = ("LLM_", "OPENAI_", "OLLAMA_")

pytestmark = [pytest.mark.live, pytest.mark.skipif(
    LIVE_ENV.get("RUN_LIVE_LLM") != "1",
    reason="real-LLM test: set RUN_LIVE_LLM=1 and LLM_PROVIDER=openai|ollama (with its settings)")]


class Spy:
    """Wraps the real provider and keeps every raw reply the model produced."""

    def __init__(self, inner):
        self.inner, self.replies = inner, []
        self.name, self.model, self.live = inner.name, inner.model, inner.live

    def chat(self, messages, tools):
        reply = self.inner.chat(messages, tools)
        self.replies.append(reply)
        return reply


@pytest.fixture
def spy(monkeypatch):
    for k in [k for k in os.environ if k.startswith(PREFIXES)]:
        monkeypatch.delenv(k)
    for k, v in LIVE_ENV.items():
        if k.startswith(PREFIXES):
            monkeypatch.setenv(k, v)
    if LIVE_ENV.get("LLM_PROVIDER", "").strip().lower() not in ("openai", "ollama"):
        pytest.fail("RUN_LIVE_LLM=1 needs LLM_PROVIDER=openai or ollama; 'scripted' is not a real LLM")
    provider = make_provider()  # a configuration error fails the test, it is not skipped
    assert provider.live and isinstance(provider, (OpenAICompatibleProvider, OllamaProvider))
    return Spy(provider)


def run_live(spy, request, scene="case_a"):
    session = Session.start(ROOT / "datasets" / f"{scene}.json")
    offset = LIVE_LOG.stat().st_size if LIVE_LOG.exists() else 0
    result = run_agent(request, session, spy, EventLog(LIVE_LOG))
    with LIVE_LOG.open(encoding="utf-8") as f:
        f.seek(offset)
        events = [json.loads(line) for line in f if line.strip()]
    assert result["status"] != "error", f"live run failed: {result.get('error')}"
    assert not schema_errors(result)
    return result, events, session


def assert_model_drove_tools(spy, result, events):
    assert result["agent"]["run_mode"] == "live_llm"
    assert all(e["run_mode"] == "live_llm" for e in events)
    requested = [(c["id"], c["name"]) for r in spy.replies for c in r["tool_calls"]]
    executed = [(e["tool_call_id"], e["name"]) for e in events if e["event"] == "tool_call"]
    assert requested, "the model never requested a tool"
    # every executed call is one the model requested, in order (calls after an accepted finish are not run)
    assert executed == requested[:len(executed)] and executed
    return [name for _, name in executed]


def test_live_case_a_model_plans_and_finishes(spy):
    result, events, session = run_live(spy, "Find three routes and recommend the shortest.")
    names = assert_model_drove_tools(spy, result, events)
    assert "generate_routes" in names and names[-1] == "finish"
    assert result["status"] in ("ok", "partial")
    for route in result["routes"]:
        assert validate_route(route["waypoints"], session.scene)["valid"]


def test_live_constraint_update_is_interpreted_by_model(spy):
    result, events, session = run_live(spy, "Use case B obstacles and limit altitude to 4 m.")
    assert_model_drove_tools(spy, result, events)
    updates = [e["arguments"] for e in events if e["event"] == "tool_call" and e["name"] == "update_constraints"]
    assert updates, "the model did not call update_constraints"
    applied = result["constraints_applied"]
    assert applied["obstacle_ids"] == ["O1", "O2"] and applied["max_altitude"] == 4
    assert applied["max_distance"] == 30 and applied["clearance"] == 0.5  # unchanged values retained
    for route in result["routes"]:
        assert validate_route(route["waypoints"], session.scene)["valid"]


def test_live_case_c_infeasibility(spy):
    result, events, _ = run_live(spy, "Find three routes and recommend the shortest.", scene="case_c")
    names = assert_model_drove_tools(spy, result, events)
    assert "analyze_infeasibility" in names
    assert result["status"] == "infeasible" and result["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"
