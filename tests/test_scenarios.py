"""End-to-end runs through run.py with the stubbed LLM (offline)."""
import json

from agent.llm_agent import schema_errors
from navigation.geometry import routes_distinct
from navigation.validator import validate_route
from conftest import ROOT, load_case
from run import main

REQ_A = "Find three routes and recommend the shortest."


def run(tmp_path, scene, request, name, session=None):
    out = tmp_path / f"{name}.json"
    args = ["--scene", str(scene), "--request", request, "--out", str(out)]
    if session:
        args += ["--session", str(session)]
    assert main(args) == 0
    r = json.loads(out.read_text())
    assert not schema_errors(r), schema_errors(r)
    assert r["request"] == request
    return r


def check_routes(r, scene):
    for route in r["routes"]:
        v = validate_route(route["waypoints"], scene)
        assert v["valid"]
        assert abs(v["length_m"] - route["length_m"]) <= 0.01
        assert abs(v["min_clearance_m"] - route["min_clearance_m"]) <= 0.01
    ws = [x["waypoints"] for x in r["routes"]]
    assert all(routes_distinct(a, b) for i, a in enumerate(ws) for b in ws[i + 1:])
    assert [x["rank"] for x in r["routes"]] == list(range(1, len(ws) + 1))


def test_case_a_then_b_then_clearance_session(tmp_path):
    sess = tmp_path / "session.json"
    scene = ROOT / "datasets" / "case_a.json"
    a = run(tmp_path, scene, REQ_A, "A", sess)
    assert a["status"] == "ok" and a["recommended_route_id"] == "R1"
    check_routes(a, load_case("a"))
    assert a["routes"][0]["length_m"] <= a["routes"][1]["length_m"] <= a["routes"][2]["length_m"]

    b = run(tmp_path, scene, "Use case B obstacles and limit altitude to 4 m.", "B", sess)
    assert b["status"] == "ok" and b["scene_id"] == "B"
    assert b["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]
    assert b["constraints_applied"]["max_altitude"] == 4
    assert b["constraints_applied"]["max_distance"] == 30 and b["constraints_applied"]["clearance"] == 0.5
    check_routes(b, load_case("b"))

    bc = run(tmp_path, scene, "Now find the route with the greatest clearance among the feasible routes.", "BC", sess)
    assert bc["status"] == "ok" and bc["preference"] == "clearance"
    assert bc["constraints_applied"] == b["constraints_applied"]
    check_routes(bc, load_case("b"))
    cl = [x["min_clearance_m"] for x in bc["routes"]]
    assert cl == sorted(cl, reverse=True) and cl[0] > b["routes"][0]["min_clearance_m"]
    assert len(json.loads(sess.read_text())["history"]) == 3


def test_case_c_infeasible(tmp_path):
    c = run(tmp_path, ROOT / "datasets" / "case_c.json", REQ_A, "C")
    assert c["status"] == "infeasible" and c["routes"] == [] and c["recommended_route_id"] is None
    assert c["shortfall"]["kind"] == "proven" and c["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"


def test_malformed_input(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"id": "X", "bounds": {"min": [0, 0]}}')
    r = run(tmp_path, bad, REQ_A, "bad")
    assert r["status"] == "error" and r["error"]["code"] == "MALFORMED_INPUT"
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    assert run(tmp_path, broken, REQ_A, "broken")["error"]["code"] == "MALFORMED_INPUT"
    assert run(tmp_path, tmp_path / "missing.json", REQ_A, "missing")["status"] == "error"


def _scene(tmp_path, **kw):
    s = {**load_case("a"), **kw}
    p = tmp_path / "scene.json"
    p.write_text(json.dumps(s))
    return p


def test_not_found_without_proof(tmp_path):
    # goal sealed inside a hollow shell of six slabs: no route exists, but no single obstacle is a
    # wall across the whole space, so the agent must report not_found rather than infeasible
    lo, hi, t = 7.0, 10.0, 0.4
    shell = []
    for ax in range(3):
        for side in (lo - t, hi):
            mn, mx = [lo - t] * 3, [hi + t] * 3
            mn[ax], mx[ax] = side, side + t
            shell.append({"id": f"S{len(shell)}", "min": mn, "max": mx})
    p = _scene(tmp_path, bounds={"min": [0, 0, 0], "max": [12, 12, 12]}, goal=[8.5, 8.5, 8.5], start=[1, 1, 1],
               max_altitude=12, obstacles=shell)
    r = run(tmp_path, p, REQ_A, "nf")
    assert r["status"] == "not_found" and r["attempts"] == 12 and r["shortfall"]["kind"] == "budget_exhausted"


def test_partial_when_only_one_corridor(tmp_path):
    # a full-width block with a single narrow slot: only one distinct route fits
    obstacles = [{"id": "L", "min": [4, 0, 0], "max": [6, 4.5, 10]}, {"id": "R", "min": [4, 5.5, 0], "max": [6, 10, 10]}]
    p = _scene(tmp_path, obstacles=obstacles, clearance=0.5, max_altitude=3)
    r = run(tmp_path, p, REQ_A, "partial")
    assert r["status"] == "partial" and len(r["routes"]) in (1, 2)
    assert r["shortfall"]["kind"] == "budget_exhausted" and r["attempts"] == 12
    check_routes(r, json.loads(p.read_text()))
