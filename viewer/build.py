"""Builds viewer.html, a self-contained 3D view of finished runs.

    python -m viewer.build                                              every file in results/
    python -m viewer.build --result r.json --scene s.json --log l.jsonl     one run of your own

It only reads files that run.py wrote. It never plans, validates or changes a route.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _find_scene(scene, result):
    """`scene` is a scene file, or a folder in which the file with the result's scene id is looked up."""
    if Path(scene).is_file():
        return _read(scene)
    for path in sorted(Path(scene).glob("*.json")):
        data = _read(path)
        if data.get("id") == result["scene_id"]:
            return data
    raise ValueError(f"no scene with id '{result['scene_id']}' in {scene}; pass its file with --scene")


def _requests(log):
    """The log's events, grouped by request."""
    groups = []
    if log and Path(log).is_file():
        for line in Path(log).read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event["event"] == "request_received":
                groups.append([])
            if groups:
                groups[-1].append(event)
    return groups


def _belongs(events, result):
    """Whether these events produced this result: same request, outcome and ranked metrics."""
    last = events[-1]
    if events[0]["request"] != result["request"] or last["event"] != "final_result":
        return False
    if (last["status"], last["attempts"]) != (result["status"], result["attempts"]):
        return False
    ranked = next((e["ranked"] for e in reversed(events) if e["event"] == "ranking"), None)
    metrics = [(r["length_m"], r["min_clearance_m"]) for r in result["routes"]]
    return ranked is None or not metrics or [(r["length_m"], r["min_clearance_m"]) for r in ranked] == metrics


def _value(v):
    return ", ".join(map(str, v)) if isinstance(v, list) else str(v)


def describe_steps(events):
    """The log events of one run as short sentences."""
    steps, plan = [], {}

    def add(kind, text):
        steps.append({"kind": kind, "text": text})
    for e in events:
        name = e["event"]
        if name == "constraints_updated":
            changed = "; ".join(f"{k} = {_value(v)}" for k, v in e["changed"].items())
            add("info", f"Read the request: {changed or 'nothing to change'}")
        elif name == "infeasibility_analysis":
            add("bad" if e["proven"] else "info", f"Checked whether a route is impossible: {e['reason']}")
        elif name == "candidates_generated":
            plan = e
        elif name == "validation_results":
            valid = sum(r["valid"] for r in e["results"])
            failed = sorted({c for r in e["results"] for c in r["failed_checks"]})
            add("good" if valid else "bad",
                f"Attempt {e['attempt']}, strategy '{plan.get('strategy')}', margin {plan.get('margin')} m: "
                f"{valid} of {len(e['results'])} candidates valid"
                + (f"; failed {', '.join(failed)}" if failed else "")
                + f". Distinct valid routes so far: {e['distinct_valid_routes']}")
        elif name == "ranking":
            add("info", f"Ranked {len(e['ranked'])} distinct routes by {e['preference']}")
        elif name == "retry":
            add("bad", f"Retried {e['what']} after: {e['error']}")
        elif name == "agent_failure":
            add("bad", f"Stopped ({e['code']}): {e['message']}")
        elif name == "final_result":
            add("bad" if e["status"] in ("error", "infeasible", "not_found") else "good", f"Finished: {e['status']}")
    return steps


def load_run(result_path, scene, log) -> dict:
    result = _read(result_path)
    applied = result["constraints_applied"]
    data = {"bounds": None, "obstacles": []}
    if applied:
        data = _find_scene(scene, result)
        if [o["id"] for o in data["obstacles"]] != applied["obstacle_ids"]:
            raise ValueError(f"{Path(result_path).name} was not made with the obstacles of scene '{data['id']}'")
    events = next((g for g in reversed(_requests(log)) if _belongs(g, result)), [])
    return {"name": Path(result_path).stem, "result": result, "bounds": data["bounds"],
            "obstacles": data["obstacles"], "steps": describe_steps(events)}


def fill(template, data) -> str:
    """One self-contained page: the template with the shared style, the shared 3D code and the data."""
    parts = {"__STYLE__": (HERE / "style.css").read_text(encoding="utf-8"),
             "__VIEW__": (HERE / "view.js").read_text(encoding="utf-8"),
             # "<" is escaped so that no text inside the data can end the script element
             "__DATA__": json.dumps(data, allow_nan=False).replace("<", "\\u003c")}
    page = Path(template).read_text(encoding="utf-8")
    return re.sub("__(STYLE|VIEW|DATA)__", lambda m: parts[m.group()], page)


def build(runs) -> str:
    return fill(HERE / "template.html", {"runs": runs})


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build a self-contained 3D page from finished runs")
    p.add_argument("--result", nargs="+", type=Path, help="result files (default: everything in results/)")
    p.add_argument("--scene", type=Path, default=ROOT / "datasets", help="scene file, or folder of scenes")
    p.add_argument("--log", type=Path, default=ROOT / "logs" / "sample_run.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "viewer.html")
    a = p.parse_args(argv)
    try:
        runs = [load_run(f, a.scene, a.log) for f in a.result or sorted((ROOT / "results").glob("*.json"))]
        a.out.write_text(build(runs), encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        print(f"could not build the viewer: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {a.out} ({len(runs)} run(s)); open it in a browser")
    return 0


if __name__ == "__main__":
    sys.exit(main())
