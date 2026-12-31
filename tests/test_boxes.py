"""Asking for a number of boxes, and being told what was not done."""
import pytest

from agent.llm_agent import EventLog, run_agent, schema_errors
from agent.scripted import ScriptedProvider, parse_request, unused_parts
from agent.session import Session
from conftest import ROOT, load_case
from navigation.generator import MAX_BOXES, make_boxes
from navigation.validator import point_ok, validate_scene
from test_agent import Replay
from test_scenarios import check_routes


def run(request, provider=None):
    session = Session.start(ROOT / "datasets" / "case_a.json")
    return run_agent(request, session, provider or ScriptedProvider(), EventLog()), session


@pytest.mark.parametrize("count", [0, 1, 7, MAX_BOXES])
def test_boxes_are_separate_inside_bounds_and_clear_of_start_and_goal(count):
    scene = load_case("a")
    scene["obstacles"] = make_boxes(scene, count)
    validate_scene(scene)
    assert len(scene["obstacles"]) == count
    assert point_ok(scene["start"], scene) == [] and point_ok(scene["goal"], scene) == []
    for i, a in enumerate(scene["obstacles"]):
        assert all(0 <= lo < hi <= 10 for lo, hi in zip(a["min"], a["max"]))
        for b in scene["obstacles"][i + 1:]:
            assert any(a["max"][k] <= b["min"][k] or b["max"][k] <= a["min"][k] for k in range(2))


def test_the_same_count_gives_the_same_boxes():
    assert make_boxes(load_case("a"), 7) == make_boxes(load_case("a"), 7)


@pytest.mark.parametrize("count", [-1, MAX_BOXES + 1, 2.5, "7", True])
def test_bad_counts_are_refused(count):
    with pytest.raises(ValueError):
        make_boxes(load_case("a"), count)


@pytest.mark.parametrize("text, count", [
    ("7 boxes", 7), ("7 boxes scenario", 7), ("Seven boxes please", 7), ("a scene with 3 obstacles", 3),
    ("no boxes", 0), ("go around the two boxes", None), ("add 2 boxes", None), ("find routes", None),
])
def test_offline_stand_in_reads_box_counts(text, count):
    assert parse_request(text).get("box_count") == count


def test_seven_boxes_are_made_and_routed_around():
    result, session = run("7 boxes, stay below 6 m")
    assert len(session.scene["obstacles"]) == 7 and session.scene["max_altitude"] == 6
    assert result["status"] == "ok" and "not_done" not in result["agent"]
    check_routes(result, session.scene)


def test_a_scene_that_already_has_that_many_boxes_is_kept():
    _, session = run("1 box")
    assert session.scene["obstacles"] == load_case("a")["obstacles"]


@pytest.mark.parametrize("text, left", [
    ("Find three routes and recommend the shortest.", []), ("Find 3 routes", []), ("Stay below 4 m.", []),
    ("Use case B obstacles and limit altitude to 4 m.", []), ("7 boxes", []), ("7 trees", ["7"]),
    ("Find three routes under 12 m long", ["12"]), ("add 2 boxes", ["2"]), ("paint it blue", ["paint it blue"]),
])
def test_offline_stand_in_knows_what_it_did_not_use(text, left):
    assert unused_parts(text) == left


@pytest.mark.parametrize("request_text, reason", [("500 boxes", "500"), ("7 trees", "7"), ("paint it blue", "blue")])
def test_the_result_says_what_was_not_done(request_text, reason):
    result, _ = run(request_text)
    assert reason in result["agent"]["not_done"] and result["agent"]["not_done"] in result["explanation"]
    assert not schema_errors(result)


def test_a_model_that_ignores_the_box_count_is_caught():
    model = Replay([("generate_routes", {"strategy": "shortest"}), ("finish", {"summary": "All done."})])
    result, _ = run("7 boxes scenario", model)
    assert "7" in result["agent"]["not_done"]


def test_a_model_can_report_what_it_could_not_do():
    model = Replay([("generate_routes", {"strategy": "shortest"}),
                    ("finish", {"summary": "Done.", "not_done": "moving obstacles"})])
    result, _ = run("Make the box move", model)
    assert "moving obstacles" in result["agent"]["not_done"]
