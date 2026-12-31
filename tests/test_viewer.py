"""The viewer page is built only from result, scene and log files."""
import json
import re

import pytest

from conftest import ROOT, load_case
from test_scenarios import REQ_A, _scene, run
from viewer.build import build, load_run, main

RESULTS = ROOT / "results"
LOG = ROOT / "logs" / "sample_run.jsonl"


def embedded(html):
    return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1))


def test_page_holds_every_saved_run_and_needs_no_network(tmp_path):
    out = tmp_path / "viewer.html"
    assert main(["--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    runs = embedded(html)["runs"]
    assert [r["name"] for r in runs] == ["result_A", "result_B", "result_B_clearance", "result_C"]
    assert runs[1]["result"] == json.loads((RESULTS / "result_B.json").read_text())
    assert runs[1]["obstacles"] == load_case("b")["obstacles"]
    assert not re.search(r'(src|href)\s*=\s*["\']?(https?:)?//|@import|fetch\(', html)


def test_steps_come_from_the_matching_request_in_the_log():
    a, c = (load_run(RESULTS / f"result_{n}.json", ROOT / "datasets", LOG) for n in "AC")
    text = " | ".join(s["text"] for s in a["steps"])
    assert "Attempt 1" in text and "Attempt 2" in text and "obstacle_clearance" in text
    assert not any("Attempt" in s["text"] for s in c["steps"])
    assert any("spans x=4..6" in s["text"] for s in c["steps"])


def test_a_result_without_a_log_entry_has_no_steps(tmp_path):
    r = json.loads((RESULTS / "result_A.json").read_text())
    r["request"] = "Something the log has never seen"
    p = tmp_path / "r.json"
    p.write_text(json.dumps(r))
    assert load_run(p, ROOT / "datasets", LOG)["steps"] == []


def test_text_from_a_result_cannot_become_markup(tmp_path):
    r = json.loads((RESULTS / "result_A.json").read_text())
    r["request"] = "</script><script>alert(1)</script>"
    p = tmp_path / "r.json"
    p.write_text(json.dumps(r))
    html = build([load_run(p, ROOT / "datasets", LOG)])
    assert "<script>alert" not in html
    assert embedded(html)["runs"][0]["result"]["request"] == r["request"]


def test_wrong_scene_is_refused(tmp_path):
    with pytest.raises(ValueError, match="obstacles"):
        load_run(RESULTS / "result_B.json", ROOT / "datasets" / "case_a.json", LOG)


def test_error_and_empty_results_can_be_shown(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    run(tmp_path, bad, REQ_A, "error")
    assert load_run(tmp_path / "error.json", ROOT / "datasets", LOG)["obstacles"] == []
    scene = _scene(tmp_path, obstacles=[])
    run(tmp_path, scene, REQ_A, "open")
    shown = load_run(tmp_path / "open.json", scene, tmp_path / "log.jsonl")
    assert shown["obstacles"] == [] and shown["steps"]
