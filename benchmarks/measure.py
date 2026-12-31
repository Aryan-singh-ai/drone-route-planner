"""Two measurements, printed as tables:

    python benchmarks/measure.py planning     time to plan three routes as the number of boxes grows
    python benchmarks/measure.py reading      how many requests the configured model reads correctly

"reading" only looks at the model's first tool call, because that is where it turns words into settings.
"""
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.llm_agent import EventLog, first_messages, run_agent  # noqa: E402
from agent.providers import make_provider  # noqa: E402
from agent.scripted import ScriptedProvider  # noqa: E402
from agent.session import Session  # noqa: E402
from agent.tools import TOOL_SCHEMAS  # noqa: E402
from run import load_dotenv  # noqa: E402

SCENE = ROOT / "datasets" / "case_a.json"
REQUESTS = [
    ("Stay below 4 m.", {"max_altitude": 4}),
    ("Limit altitude to 6 metres.", {"max_altitude": 6}),
    ("Don't let the drone go higher than four metres.", {"max_altitude": 4}),
    ("The ceiling is 5 m today.", {"max_altitude": 5}),
    ("Keep a clearance of 1 m.", {"clearance": 1}),
    ("Stay at least 0.8 m away from every box.", {"clearance": 0.8}),
    ("The route must not be longer than 12 m.", {"max_distance": 12}),
    ("Set the maximum distance to 20 m.", {"max_distance": 20}),
    ("Find the safest route.", {"preference": "clearance"}),
    ("I want the most room around the obstacles.", {"preference": "clearance"}),
    ("Give me the quickest way there.", {"preference": "shortest"}),
    ("7 boxes", {"box_count": 7}),
    ("7 boxes scenario", {"box_count": 7}),
    ("Give me a scene with twelve obstacles.", {"box_count": 12}),
    ("Use case B obstacles and limit altitude to 4 m.", {"use_case": "B", "max_altitude": 4}),
    ("5 boxes, stay under 6 m", {"box_count": 5, "max_altitude": 6}),
]


def planning():
    print("| Boxes | Shortest (s) | Greatest clearance (s) | Routes found |\n|---|---|---|---|")
    for count in (1, 5, 10, 15, 20):
        times, found = [], []
        for words in ("shortest", "greatest clearance"):
            took = []
            for _ in range(3):
                session = Session.start(SCENE)
                session.update({"box_count": count})
                began = time.perf_counter()
                result = run_agent(f"Find the {words} route.", session, ScriptedProvider(), EventLog())
                took.append(time.perf_counter() - began)
            times.append(f"{statistics.median(took):.2f}")
            found.append(str(len(result["routes"])))
        print(f"| {count} | {times[0]} | {times[1]} | {' / '.join(found)} |", flush=True)


def reads(provider, request):
    """The settings in the model's first call. Repeating a value the scene already has is not a mistake."""
    session = Session.start(SCENE)
    calls = provider.chat(first_messages(request, session), TOOL_SCHEMAS)["tool_calls"]
    args = calls[0]["arguments"] if calls and calls[0]["name"] == "update_constraints" else {}
    now = {**session.scene, "use_case_scope": args.get("use_case_scope")}
    return {k: v for k, v in args.items() if v is not None and k != "use_case_scope" and now.get(k) != v}


def reading():
    load_dotenv()
    provider = make_provider()
    right, took = 0, []
    print(f"Model: {provider.model}\n\n| Request | Read as | Correct |\n|---|---|---|")
    for request, expected in REQUESTS:
        began = time.perf_counter()
        got = reads(provider, request)
        took.append(time.perf_counter() - began)
        want = {k: v for k, v in expected.items() if (k, v) != ("preference", "shortest")}  # already the default
        right += got == want
        print(f"| {request} | `{json.dumps(got)}` | {'yes' if got == want else 'no'} |", flush=True)
    print(f"\n{right} of {len(REQUESTS)} correct, median {statistics.median(took):.1f} s per request")


if __name__ == "__main__":
    if sys.argv[1:] not in (["planning"], ["reading"]):
        sys.exit(__doc__)
    {"planning": planning, "reading": reading}[sys.argv[1]]()
