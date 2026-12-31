"""Scenes where obstacles give the planner little or nothing to detour around, and large scenes."""
import json

import numpy as np
import pytest

from conftest import load_case
from navigation import planner
from navigation.geometry import point_box_distance, sample_route, segment_box_distance
from navigation.planner import _edges, generate_routes
from test_scenarios import REQ_A, _scene, check_routes, run

SLOT = [{"id": "L", "min": [4, 0, 0], "max": [6, 4.5, 10]}, {"id": "R", "min": [4, 5.5, 0], "max": [6, 10, 10]}]
FAR_BOX = [{"id": "far", "min": [8.5, 0, 8], "max": [9.5, 1, 9]}]


def strict_json(text):
    """Python accepts Infinity and NaN, but they are not JSON and other readers refuse them."""
    def refuse(name):
        raise ValueError(f"{name} is not valid JSON")
    return json.loads(text, parse_constant=refuse)


def many_boxes(n=30):
    rng, line, boxes = np.random.default_rng(1), sample_route([[1, 5, 2], [9, 5, 2]]), []
    while len(boxes) < n:
        lo = rng.uniform(0, 9, 3).round(2)
        hi = np.minimum(lo + rng.uniform(0.3, 1.2, 3), 10).round(2)
        if point_box_distance(line, lo, hi).min() > 0.6:
            boxes.append({"id": f"o{len(boxes)}", "min": lo.tolist(), "max": hi.tolist()})
    return boxes


@pytest.mark.parametrize("changes", [
    {"obstacles": []},
    {"obstacles": [], "max_altitude": 2},           # the route is already at the altitude limit
    {"obstacles": [], "max_distance": 9.5},         # little length to spare: the straight line is 8 m
    {"obstacles": FAR_BOX, "max_distance": 10},     # going around the only box would be too long
    {"obstacles": SLOT},                            # a narrow slot, but tall enough for several heights
], ids=["no obstacles", "low ceiling", "short range", "far box", "tall slot"])
@pytest.mark.parametrize("request_text", [REQ_A, "Find the route with the greatest clearance."], ids=["shortest", "clearance"])
def test_three_routes_where_there_is_room(tmp_path, changes, request_text):
    path = _scene(tmp_path, **changes)
    r = run(tmp_path, path, request_text, "open")
    assert r["status"] == "ok"
    check_routes(r, json.loads(path.read_text()))
    assert r["routes"][0]["length_m"] == 8.0  # the straight line is still recommended


def test_result_and_log_are_strict_json_without_obstacles(tmp_path):
    r = run(tmp_path, _scene(tmp_path, obstacles=[]), REQ_A, "strict")
    strict_json((tmp_path / "strict.json").read_text())
    for line in (tmp_path / "log.jsonl").read_text().splitlines():
        strict_json(line)
    assert "no obstacles" in r["explanation"] and "inf" not in r["explanation"]


def test_edge_clearance_is_exact_wherever_it_is_allowed():
    c = {**load_case("a"), "obstacles": many_boxes(12)}
    pts = np.random.default_rng(2).uniform(0, 9, (60, 3))
    _, C = _edges(pts, c)
    i, j = np.triu_indices(len(pts), 1)
    exact = np.min([segment_box_distance(pts[i], pts[j], o["min"], o["max"]) for o in c["obstacles"]], axis=0)
    ok = exact >= c["clearance"]
    assert ok.any() and not ok.all()
    assert np.allclose(C[i, j][ok], exact[ok], atol=1e-12)
    assert (C[i, j][~ok] < c["clearance"]).all()


def test_large_scene_needs_few_exact_measurements(monkeypatch):
    # counted rather than timed, so that the test does not depend on how busy the computer is
    pairs, measured = [], []

    def edges(pts, c):
        pairs.append(len(pts) * (len(pts) - 1) // 2 * len(c["obstacles"]))
        return _edges(pts, c)

    def distance(a, *rest):
        measured.append(len(a))
        return segment_box_distance(a, *rest)
    monkeypatch.setattr(planner, "_edges", edges)
    monkeypatch.setattr(planner, "segment_box_distance", distance)
    c = {**load_case("a"), "obstacles": many_boxes()}
    assert len(generate_routes(c, "shortest")) >= 3
    assert sum(measured) < 0.2 * sum(pairs)
