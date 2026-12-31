import json

import pytest

import agent.tools as tools_mod
from agent.llm_agent import EventLog, run_agent, schema_errors
from agent.providers import OllamaProvider, OpenAICompatibleProvider, ProviderError, make_provider
from agent.scripted import ScriptedProvider, parse_request
from agent.session import Session, resolve_case
from conftest import ROOT

SCENE_A = str(ROOT / "datasets" / "case_a.json")


def test_parse_request():
    assert parse_request("Find three routes and recommend the shortest.") == {"preference": "shortest"}
    assert parse_request("Use case B obstacles and limit altitude to 4 m.") == {
        "use_case": "B", "use_case_scope": "obstacles", "max_altitude": 4.0}
    assert parse_request("Now find the route with the greatest clearance among the feasible routes.") == {
        "preference": "clearance"}
    assert parse_request("Change the minimum clearance to 0.8 m") == {"clearance": 0.8}


def test_resolve_case():
    assert resolve_case("B", ROOT / "datasets").name == "case_b.json"
    assert resolve_case("case_c.json", ROOT / "datasets").name == "case_c.json"
    with pytest.raises(ValueError):
        resolve_case("Z", ROOT / "datasets")


def test_session_persistence_and_retention(tmp_path):
    path = str(tmp_path / "s.json")
    s = Session.start(SCENE_A, path)
    s.update({"max_distance": 25})
    s.save(path)
    s2 = Session.start(SCENE_A, path)
    assert s2.scene["max_distance"] == 25
    s2.update({"use_case": "B", "max_altitude": 4})
    assert [o["id"] for o in s2.scene["obstacles"]] == ["O1", "O2"]
    assert s2.scene["max_distance"] == 25 and s2.scene["clearance"] == 0.5 and s2.scene["max_altitude"] == 4
    s2.update({"preference": "clearance"})
    assert s2.preference == "clearance" and s2.scene["max_altitude"] == 4
    with pytest.raises(ValueError):
        s2.update({"max_distance": -3})
    assert s2.scene["max_distance"] == 25  # failed update leaves state unchanged


def _run(provider, tmp_path, request="Find three routes and recommend the shortest."):
    s = Session.start(SCENE_A)
    log = EventLog(tmp_path / "log.jsonl")
    return run_agent(request, s, provider, log), (tmp_path / "log.jsonl").read_text().splitlines()


def test_successful_run_logs_events(tmp_path):
    r, lines = _run(ScriptedProvider(), tmp_path)
    assert r["status"] == "ok" and not schema_errors(r)
    assert r["agent"]["run_mode"] == "offline_scripted"
    assert all(json.loads(l)["run_mode"] == "offline_scripted" for l in lines)
    events = {json.loads(l)["event"] for l in lines}
    assert {"request_received", "scene_loaded", "llm_decision", "tool_call", "candidates_generated",
            "validation_results", "candidate_rejected", "ranking", "final_result"} <= events


def test_tool_failure_recovered_by_retry(tmp_path, monkeypatch):
    real, calls = tools_mod.generate_routes, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated transient failure")
        return real(*a, **k)
    monkeypatch.setattr(tools_mod, "generate_routes", flaky)
    r, lines = _run(ScriptedProvider(), tmp_path)
    assert r["status"] == "ok"
    assert any(json.loads(l)["event"] == "retry" for l in lines)


def test_tool_failure_unrecovered(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("simulated permanent failure")
    monkeypatch.setattr(tools_mod, "generate_routes", broken)
    r, lines = _run(ScriptedProvider(), tmp_path)
    assert r["status"] == "error" and r["error"]["code"] == "TOOL_FAILURE" and r["routes"] == []
    assert sum(json.loads(l)["event"] == "retry" for l in lines) == 4  # 1 call + 3 retries
    assert not schema_errors(r)


def test_llm_failure(tmp_path):
    class Down:
        name = "down"

        def chat(self, messages, tools):
            raise ProviderError("connection refused")
    r, _ = _run(Down(), tmp_path)
    assert r["status"] == "error" and r["error"]["code"] == "LLM_FAILURE" and not schema_errors(r)


class Replay:
    """Stub LLM that replays a fixed list of tool calls, then repeats the last one."""
    name = "replay"

    def __init__(self, calls):
        self.calls = calls
        self.i = 0

    def chat(self, messages, tools):
        name, args = self.calls[min(self.i, len(self.calls) - 1)]
        self.i += 1
        return {"content": "", "tool_calls": [{"id": f"c{self.i}", "name": name, "arguments": args}]}


def test_bad_tool_arguments_are_fed_back_then_bounded(tmp_path):
    r, _ = _run(Replay([("generate_routes", {"strategy": "teleport"})]), tmp_path)
    assert r["status"] == "error" and r["error"]["code"] == "TOOL_FAILURE"


def test_finish_refused_until_justified_and_llm_cannot_inject_routes(tmp_path):
    p = Replay([("generate_routes", {"strategy": "direct"}), ("finish", {"summary": "done, route is valid"}),
                ("generate_routes", {"strategy": "shortest"}), ("generate_routes", {"strategy": "vertical"}),
                ("finish", {"summary": "done"})])
    r, lines = _run(p, tmp_path)
    finishes = [json.loads(l)["result"] for l in lines if json.loads(l)["event"] == "tool_result"
                and json.loads(l)["name"] == "finish"]
    assert finishes[0]["accepted"] is False and finishes[-1]["accepted"] is True
    assert r["status"] == "ok" and r["attempts"] == 3
    assert r["rejected_routes"][0]["failed_checks"] == ["obstacle_clearance"]


def test_attempt_budget_is_enforced(tmp_path):
    r, _ = _run(Replay([("generate_routes", {"strategy": "direct"})] * 14 + [("finish", {})]), tmp_path)
    assert r["attempts"] == 12 and r["status"] == "not_found"
    assert r["shortfall"]["kind"] == "budget_exhausted" and not schema_errors(r)


def test_provider_selection_by_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1")
    assert isinstance(make_provider(), OllamaProvider)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    with pytest.raises(ProviderError):
        make_provider()
    monkeypatch.setenv("OPENAI_MODEL", "gpt-x")
    assert isinstance(make_provider(), OpenAICompatibleProvider)
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ProviderError):
        make_provider()


def test_provider_adapters_parse_tool_calls(monkeypatch):
    import agent.providers as prov
    sent = {}

    def fake_post(url, payload, headers, timeout):
        sent.update(url=url, payload=payload, headers=headers)
        if url.endswith("/chat/completions"):
            return {"choices": [{"message": {"content": None, "tool_calls": [
                {"id": "x", "function": {"name": "generate_routes", "arguments": '{"strategy": "shortest"}'}}]}}]}
        return {"message": {"content": "", "tool_calls": [
            {"function": {"name": "finish", "arguments": {"summary": "ok"}}}]}}
    monkeypatch.setattr(prov, "_post", fake_post)
    monkeypatch.setenv("OPENAI_MODEL", "m")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    out = OpenAICompatibleProvider().chat([{"role": "user", "content": "hi"}], [])
    assert out["tool_calls"][0]["arguments"] == {"strategy": "shortest"}
    assert sent["headers"]["Authorization"] == "Bearer test-key"
    msgs = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "finish", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "{}"}]
    out = OllamaProvider().chat(msgs, [])
    assert out["tool_calls"][0]["name"] == "finish" and sent["url"].endswith("/api/chat")
    assert sent["payload"]["messages"][0]["tool_calls"][0]["function"]["arguments"] == {}
    assert sent["payload"]["messages"][1]["tool_name"] == "finish"  # Ollama matches results by tool_name
    assert "tool_call_id" not in sent["payload"]["messages"][1]


def test_extra_arguments_are_ignored_and_reported(tmp_path):
    tb = tools_mod.Toolbox(Session.start(ROOT / "datasets" / "case_c.json"), EventLog(tmp_path / "l.jsonl"))
    out = tb.call("analyze_infeasibility", {"clearance": 0.5, "goal": [9, 5, 2]})
    assert out["ignored_arguments"] == ["clearance", "goal"]
    assert tb.proof is not None
    with pytest.raises(TypeError):
        tb.call("generate_routes", {})  # a missing required argument is still an error
