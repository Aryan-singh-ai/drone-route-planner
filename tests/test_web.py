"""The local web page: a real server on a free port, driven over HTTP with the offline stand-in."""
import json
import re
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

from agent.scripted import ScriptedProvider, parse_request
from conftest import load_case
from navigation.validator import validate_scene
from test_scenarios import check_routes
from web import server as web


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setattr(web, "load_dotenv", lambda: None)  # never use the developer's own .env
    srv = web.create_server(0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


def call(url, body=None, headers=None):
    data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def ask(site, **body):
    status, text = call(site + "/api/runs", {"scene": "A", "request": "Find three routes.", "mode": "offline", **body})
    assert status == 202, text
    return json.loads(text)["id"]


def wait(site, run_id):
    for _ in range(600):
        job = json.loads(call(f"{site}/api/runs/{run_id}")[1])
        if job["state"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("run did not end")


def test_page_offers_scenes_and_loads_nothing_from_elsewhere(site):
    status, html = call(site + "/")
    assert status == 200
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1))
    assert {"A", "B", "C"} <= {s["scene"]["id"] for s in data["scenes"]}
    for s in data["scenes"]:
        validate_scene(s["scene"])
    assert not re.search(r'(src|href)\s*=\s*["\']?(https?:)?//|@import', html)
    assert "__" not in re.sub(r"<script id=.data.*?</script>", "", html, flags=re.S)  # every placeholder was filled


def test_a_request_returns_valid_routes_and_the_steps(site):
    job = wait(site, ask(site, scene="B", request="Find three routes and limit altitude to 5 m."))
    assert job["state"] == "done"
    run = job["run"]
    assert run["result"]["status"] == "ok" and run["result"]["constraints_applied"]["max_altitude"] == 5
    assert run["result"]["agent"]["run_mode"] == "offline_scripted"
    check_routes(run["result"], {**load_case("b"), "max_altitude": 5})
    assert run["obstacles"] == load_case("b")["obstacles"]
    assert job["understood"] == {"max_altitude": 5}
    assert any("Attempt 1" in s["text"] for s in job["steps"])


def test_a_follow_up_keeps_earlier_settings_only_when_asked(site):
    first = wait(site, ask(site, request="Limit altitude to 4 m."))
    more = "Find the route with the greatest clearance."
    kept = wait(site, ask(site, request=more, previous=first["next"]))["run"]["result"]
    fresh = wait(site, ask(site, request=more))["run"]["result"]
    assert kept["constraints_applied"]["max_altitude"] == 4 and kept["preference"] == "clearance"
    assert fresh["constraints_applied"]["max_altitude"] == 9


def test_impossible_scene_is_an_answer_not_an_error(site):
    assert wait(site, ask(site, scene="C"))["run"]["result"]["status"] == "infeasible"


@pytest.mark.parametrize("body", [
    {"scene": "../../run"}, {"scene": None}, {"request": "  "}, {"request": 5}, {"request": "x" * 1001},
    {"mode": "other"}, {"previous": {"scene": {"id": "A"}, "preference": "shortest"}},
    {"previous": {"scene": load_case("a"), "preference": "fastest"}}, {"previous": "x"},
])
def test_bad_input_is_refused_with_a_message(site, body):
    status, text = call(site + "/api/runs", {"scene": "A", "request": "Find routes.", "mode": "offline", **body})
    assert status == 400 and json.loads(text)["error"]


def test_malformed_and_oversized_bodies_are_refused(site):
    assert call(site + "/api/runs", b"{nope")[0] == 400
    assert call(site + "/api/runs", b"[]")[0] == 400
    assert call(site + "/api/runs", b" " * 200_000)[0] == 413


def test_other_websites_cannot_use_the_server(site):
    body = {"scene": "A", "request": "Find routes.", "mode": "offline"}
    assert call(site + "/api/runs", body, {"Origin": "https://evil.example"})[0] == 403
    assert call(site + "/api/runs", body, {"Host": "evil.example"})[0] == 403
    assert call(site + "/", headers={"Host": "evil.example"})[0] == 403
    assert call(site + "/api/runs", body, {"Content-Type": "text/plain"})[0] == 415


def test_a_refusal_reaches_a_client_that_is_still_sending(site):
    # Closing before the body has arrived resets the connection on Windows, and the answer is lost.
    host, port = site.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=5) as s:
        s.sendall(f"POST /api/runs HTTP/1.1\r\nHost: {host}:{port}\r\nOrigin: https://evil.example\r\n"
                  "Content-Length: 1000\r\n\r\n".encode())
        time.sleep(0.3)
        for _ in range(10):
            s.sendall(b" " * 100)
            time.sleep(0.02)
        assert b" 403 " in s.recv(4096)


def test_a_box_count_is_used_and_unknown_requests_are_reported(site):
    job = wait(site, ask(site, request="7 boxes"))
    assert len(job["run"]["obstacles"]) == 7 and job["understood"] == {"box_count": 7} and not job["not_done"]
    assert wait(site, ask(site, request="7 trees"))["not_done"]


def test_unknown_paths_do_not_serve_files(site):
    for path in ("/run.py", "/../run.py", "/.env", "/api/runs/nope"):
        assert call(site + path)[0] == 404


def test_real_ai_is_offered_only_when_configured(site, monkeypatch):
    assert call(site + "/api/runs", {"scene": "A", "request": "Go.", "mode": "live"})[0] == 400
    assert web.live_model() is None
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_MODEL", "m")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert web.live_model() is None
    monkeypatch.setenv("OPENAI_API_KEY", "secret-value")
    assert web.live_model() == "m"
    assert "secret-value" not in call(site + "/")[1]


def test_only_one_run_at_a_time_and_it_can_be_stopped(site, monkeypatch):
    reached, release = threading.Event(), threading.Event()

    class Slow(ScriptedProvider):
        def chat(self, messages, tools):
            reached.set()
            release.wait(10)
            return super().chat(messages, tools)
    monkeypatch.setattr(web, "ScriptedProvider", Slow)
    run_id = ask(site)
    assert reached.wait(5)
    assert call(site + "/api/runs", {"scene": "A", "request": "Again.", "mode": "offline"})[0] == 409
    assert call(f"{site}/api/runs/{run_id}/stop", {})[0] == 200
    release.set()
    assert wait(site, run_id)["state"] == "stopped"
    assert wait(site, ask(site))["state"] == "done"


def test_a_crash_is_reported_and_does_not_block_the_next_run(site, monkeypatch):
    real = web.run_agent
    monkeypatch.setattr(web, "run_agent", lambda *a: 1 / 0)
    job = wait(site, ask(site))
    assert job["state"] == "failed" and job["error"]
    monkeypatch.setattr(web, "run_agent", real)
    assert wait(site, ask(site))["state"] == "done"


@pytest.mark.parametrize("text, expected", [
    ("Stay below 4 m", {"max_altitude": 4}), ("fly under 3.5 metres", {"max_altitude": 3.5}),
    ("Find three routes under 12 m long", {}),
])
def test_offline_stand_in_understands_plain_height_limits(text, expected):
    assert parse_request(text) == expected
