import copy

import pytest

from navigation.planner import generate_routes
from navigation.ranker import rank_routes, select_distinct
from navigation.validator import analyze_infeasibility, validate_route, validate_scene
from conftest import load_case

S, G = [1, 5, 2], [9, 5, 2]


def test_valid_detour(case_a):
    v = validate_route([S, [3.4, 7.6, 2], [6.6, 7.6, 2], G], case_a)
    assert v["valid"] and v["failed_checks"] == []


def test_direct_route_rejected(case_a):
    v = validate_route([S, G], case_a)
    assert not v["valid"] and v["failed_checks"] == ["obstacle_clearance"]


def test_segment_crossing_obstacle_between_valid_waypoints(case_a):
    # both waypoints are clear of O1 but the segment between them cuts through it
    v = validate_route([S, [3, 2, 2], [7, 8, 2], G], case_a)
    assert "obstacle_clearance" in v["failed_checks"]


def test_clearance_boundary_exact_is_valid(case_a):
    v = validate_route([S, [3.5, 7.5, 2], [6.5, 7.5, 2], G], case_a)  # exactly 0.5 m from O1
    assert v["valid"] and v["min_clearance_m"] == pytest.approx(0.5)
    v = validate_route([S, [3.5, 7.4999, 2], [6.5, 7.4999, 2], G], case_a)
    assert not v["valid"]


def test_altitude_and_bounds_violations(case_a):
    assert validate_route([S, [5, 5, 9.5], G], case_a)["failed_checks"] == ["altitude"]
    assert "bounds" in validate_route([S, [5, 11, 2], G], case_a)["failed_checks"]
    case_a["max_distance"] = 9
    assert "distance" in validate_route([S, [3.4, 7.6, 2], [6.6, 7.6, 2], G], case_a)["failed_checks"]


def test_route_structure_rules(case_a):
    with pytest.raises(ValueError):
        validate_route([S] + [[1, 5, 2]] * 29 + [G], case_a)   # 31 waypoints
    with pytest.raises(ValueError):
        validate_route([[0, 0, 0], G], case_a)                  # does not start at start
    with pytest.raises(ValueError):
        validate_route([S, [1, 2], G], case_a)                  # 2 coordinates


@pytest.mark.parametrize("mutate", [
    lambda s: s.pop("obstacles"),
    lambda s: s.update(start=[1, 2]),
    lambda s: s.update(max_distance=-1),
    lambda s: s.update(clearance="x"),
    lambda s: s["obstacles"].append({"id": "bad", "min": [5, 5, 5], "max": [1, 1, 1]}),
])
def test_malformed_scene(case_a, mutate):
    mutate(case_a)
    with pytest.raises(ValueError):
        validate_scene(case_a)


def test_infeasibility_proofs(case_a):
    assert not analyze_infeasibility(case_a)["proven"]
    assert not analyze_infeasibility(load_case("b"))["proven"]
    c = analyze_infeasibility(load_case("c"))
    assert c["proven"] and c["code"] == "WALL_SEPARATES_START_GOAL"
    bad = copy.deepcopy(case_a); bad["start"] = [5, 5, 2]
    assert analyze_infeasibility(bad)["code"] == "START_OR_GOAL_INVALID"
    far = copy.deepcopy(case_a); far["max_distance"] = 7
    assert analyze_infeasibility(far)["code"] == "DISTANCE_LIMIT"
    # a wall with a 1.2 m gap at the top (more than the clearance allows) is NOT provably infeasible
    gap = load_case("c"); gap["obstacles"][0]["max"] = [6, 10, 7.8]
    assert not analyze_infeasibility(gap)["proven"]
    # ...but a 0.4 m gap is (clearance 0.5)
    gap["obstacles"][0]["max"] = [6, 10, 8.6]
    assert analyze_infeasibility(gap)["proven"]


def test_planner_routes_validate_for_all_strategies():
    for case in ("a", "b"):
        c = load_case(case)
        for strategy in ("shortest", "lateral", "vertical", "clearance"):
            routes = generate_routes(c, strategy, 0.1)
            assert routes, (case, strategy)
            for r in routes:
                assert r[0] == c["start"] and r[-1] == c["goal"] and len(r) <= 30
                assert validate_route(r, c)["valid"]


def _r(length, clearance, wps):
    return {"length_m": length, "min_clearance_m": clearance, "waypoints": wps}


def test_ranking_tie_breaks():
    a = _r(10.0000, 0.6, [[0, 0, 0], [1, 1, 1], [2, 2, 2]])
    b = _r(10.0005, 0.9, [[0, 0, 0], [1, 1, 1], [2, 2, 2]])   # within 0.001 -> clearance decides
    c = _r(10.0, 0.6, [[0, 0, 0], [2, 2, 2]])                 # same metrics, fewer waypoints
    d = _r(10.0, 0.6, [[0, 0, 0], [0, 5, 1], [2, 2, 2]])      # lexicographic before a
    assert rank_routes([a, b, c, d], "shortest") == [b, c, d, a]
    e = _r(12.0, 2.0, [[0, 0, 0], [2, 2, 2]])
    f = _r(11.0, 2.0005, [[0, 0, 0], [2, 2, 2]])              # clearance tie -> shorter first
    assert rank_routes([a, e, f], "clearance") == [f, e, a]


def test_select_distinct_skips_near_duplicates():
    base = _r(10, 0.6, [[0, 0, 0], [3, 2, 0], [7, 2, 0], [10, 0, 0]])
    near = _r(10.1, 0.6, [[0, 0, 0], [3, 2.5, 0], [7, 2.5, 0], [10, 0, 0]])
    other = _r(10.2, 0.6, [[0, 0, 0], [3, -2, 0], [7, -2, 0], [10, 0, 0]])
    assert select_distinct([near, other, base], "shortest") == [base, other]
