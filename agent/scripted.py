"""Offline stand-in for an LLM (LLM_PROVIDER=scripted): a deterministic policy that drives the SAME
tool-calling loop. Used by the test suite and for runs without network/LLM access. It interprets
requests with simple keyword rules, so it understands far less language than a real LLM."""
import json
import re

PLANS = {
    "shortest": [("direct", 0.1), ("shortest", 0.1), ("vertical", 0.1), ("lateral", 0.1), ("shortest", 0.0),
                 ("lateral", 0.0), ("vertical", 0.0), ("clearance", 0.1), ("shortest", 0.5), ("lateral", 1.0),
                 ("vertical", 1.0), ("shortest", 2.0)],
    "clearance": [("direct", 0.1), ("clearance", 0.1), ("shortest", 1.0), ("lateral", 1.0), ("vertical", 1.0),
                  ("shortest", 2.0), ("lateral", 2.0), ("vertical", 2.0), ("shortest", 0.5), ("lateral", 0.5),
                  ("vertical", 0.5), ("shortest", 0.0)],
}
NUM = r"(\d+(?:\.\d+)?)"


COUNTS = {w: i for i, w in enumerate("no one two three four five six seven eight nine ten eleven twelve".split())}
# "the two boxes" talks about boxes that are already there, and "add 2 boxes" is not supported
BOXES = (r"(?<![\w.-])(?<!the )(?<!these )(?<!those )(?<!add )(?<!remove )"
         rf"(\d+|{'|'.join(COUNTS)})\s+(?:(?:random|small|big|large|separate|different)\s+)?(?:box(?:es)?|obstacles?)\b")


def _read(text: str):
    """The changes a request asks for, and the text that no rule used."""
    t = " ".join(text.lower().split())
    ch = {}

    def take(pattern):
        nonlocal t
        m = re.search(pattern, t)
        if m:
            t = f"{t[:m.start()]} | {t[m.end():]}"
        return m

    has_obstacle = "obstacle" in t
    if m := take(r"\bcase[\s_-]*([a-z0-9])\b"):
        ch["use_case"] = m.group(1).upper()
        ch["use_case_scope"] = "obstacles" if has_obstacle else "scene"
    if m := take(BOXES):
        ch["box_count"] = COUNTS[m.group(1)] if m.group(1) in COUNTS else int(m.group(1))
    for key, pattern in (("max_altitude", rf"altitude\D{{0,20}}?{NUM}"),
                         ("max_distance", rf"(?:distance|travel)\D{{0,20}}?{NUM}"),
                         ("clearance", rf"clearance\D{{0,20}}?{NUM}")):
        if m := take(pattern):
            ch[key] = float(m.group(1))
    if "max_altitude" not in ch:  # "stay below 4 m"
        if m := take(rf"\b(?:stay|fly|keep)\w*\s+(?:below|under)\s+{NUM}"):
            ch["max_altitude"] = float(m.group(1))
    if take(r"(greatest|most|max(imum)?|highest|largest|best)\s+clearance|safest"):
        ch["preference"] = "clearance"
    elif take("shortest"):
        ch["preference"] = "shortest"
    return ch, t


def parse_request(text: str) -> dict:
    return _read(text)[0]


def unused_parts(text: str) -> list:
    """Numbers no rule used, or the whole request when nothing in it was recognised."""
    changes, rest = _read(text)
    rest = re.sub(r"\b3 (?:\w+ )?routes?\b", "routes", rest)  # three routes is what it always looks for
    numbers = re.findall(r"\d+(?:\.\d+)?", rest)
    if numbers or changes or re.search(r"\b(routes?|paths?|way|fly|go|plan|navigate)\b", rest):
        return numbers
    return [text.strip()]


def _call(name, **args):
    return {"content": "", "tool_calls": [{"id": f"s_{name}", "name": name, "arguments": args}]}


class ScriptedProvider:
    name = "scripted"
    model = "rule-policy"
    live = False  # NOT an LLM: deterministic keyword policy

    def chat(self, messages, tools):
        request = messages[1]["content"].split("\n", 1)[0].removeprefix("Request: ")
        state = json.loads(messages[1]["content"].rsplit("\n", 1)[1])
        done, pending = [], {}
        for m in messages[2:]:
            for c in m.get("tool_calls") or []:
                pending[c["id"]] = c["function"]["name"]
            if m["role"] == "tool":
                done.append((pending[m["tool_call_id"]], json.loads(m["content"])))
        if not done:
            changes = parse_request(request)
            return _call("update_constraints", **changes) if changes else _call("get_scene_information")
        left = unused_parts(request)
        note = {"not_done": "I did not understand " + ", ".join(f'"{x}"' for x in left)} if left else {}
        names = [n for n, _ in done]
        if "analyze_infeasibility" not in names:
            return _call("analyze_infeasibility")
        if dict(done)["analyze_infeasibility"].get("proven"):
            return _call("finish", summary="Infeasibility proven; no planning needed.", **note)
        if names[-1] == "rank_valid_routes":
            return _call("finish", summary="Found and ranked three distinct valid routes.", **note)
        gens = [r for n, r in done if n == "generate_routes"]
        if gens and gens[-1].get("distinct_valid_routes", 0) >= 3:
            return _call("rank_valid_routes")
        if len(gens) >= 12 or (gens and "error" in gens[-1]):
            return _call("finish", summary="Attempt budget used.", **note)
        pref = next((r["preference"] for n, r in done if n == "update_constraints" and "preference" in r),
                    state["preference"])
        strategy, margin = PLANS[pref][len(gens)]
        return _call("generate_routes", strategy=strategy, margin=margin)
