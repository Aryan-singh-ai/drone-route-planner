"""LLM-driven tool-calling loop, result assembly and schema validation."""
import json
import time
from pathlib import Path

import jsonschema

from .scripted import parse_request
from .tools import MAX_ATTEMPTS, TOOL_SCHEMAS, Toolbox

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema" / "result.schema.json"
MAX_TURNS = 40
RETRIES = 3  # a failed LLM or tool call is retried at most 3 times

SYSTEM_PROMPT = f"""You are a drone navigation agent working only through tools.
All geometry, validation and ranking are done by the tools; never invent coordinates or metrics.
Procedure:
1. If the user's request changes anything (scene/case obstacles, altitude, distance, clearance, start, goal,
   or preference: 'shortest' vs 'greatest clearance'), call update_constraints with ONLY the changed fields.
   'Use case B obstacles' -> use_case='B'. '7 boxes' -> box_count=7. Unchanged constraints are kept automatically.
2. Call analyze_infeasibility. If it proves infeasibility, call finish.
3. Call generate_routes (each call is one planning attempt, at most {MAX_ATTEMPTS}). Read the failed checks and
   the distinct route count; if fewer than 3 distinct valid routes, retry with a DIFFERENT strategy or margin
   (e.g. 'direct' first, then 'shortest', 'vertical', 'lateral', 'clearance', margin 0 for narrow gaps).
   For a 'greatest clearance' preference, include the 'clearance' strategy.
4. When 3 distinct valid routes exist, call rank_valid_routes, then finish with a one-sentence summary.
   If the user asked for something the tools cannot do, say so in finish's not_done argument.
Call one tool at a time."""


class EventLog:
    """One JSON object per line. Never receives secrets."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.context = {}  # added to every line, e.g. run_mode/provider/model
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event, **data):
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": round(time.time(), 3), **self.context, "event": event, **data}, default=str) + "\n")


class AgentFailure(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


BAD_CALL = (TypeError, ValueError, KeyError)  # caused by the LLM's arguments: fed back, not retried


def _with_retries(fn, log, what, no_retry=()):
    last = None
    for i in range(1 + RETRIES):
        try:
            return fn()
        except no_retry:
            raise
        except Exception as exc:  # transient failure: retry
            last = exc
            log("retry", what=what, try_no=i + 1, error=f"{type(exc).__name__}: {exc}")
    raise last


def run_mode(provider) -> str:
    """'live_llm' only for adapters that call a real model; everything else is labelled offline."""
    return "live_llm" if getattr(provider, "live", False) else "offline_scripted"


def tb_turns(messages) -> int:
    return sum(m["role"] == "assistant" for m in messages)


def first_messages(request, session) -> list:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Request: {request}\n\nCurrent session state (kept from earlier requests):\n"
                                    + json.dumps({"scene_id": session.scene["id"], "preference": session.preference,
                                                  **session.constraints_applied()})},
    ]


def what_was_not_done(request, session, tb) -> str:
    """Parts of the request that had no effect. The code checks box counts itself, because small
    models have ignored one and still reported success."""
    notes = [tb.refused] if tb.refused else []
    wanted, have = parse_request(request).get("box_count"), len(session.scene["obstacles"])
    if wanted is not None and wanted != have and not notes:
        notes.append(f"You asked for {wanted} boxes, but this scene has {have}")
    if tb.not_done:
        notes.append(tb.not_done)
    return "; ".join(notes)


def run_agent(request: str, session, provider, log: EventLog) -> dict:
    """Run one request through the LLM tool loop and return a schema-valid result dict."""
    tb = Toolbox(session, log)
    mode = run_mode(provider)
    log.context = {"run_mode": mode, "provider": getattr(provider, "name", "?"), "model": getattr(provider, "model", None)}
    log("request_received", request=request)
    log("scene_loaded", scene_id=session.scene["id"], constraints=session.constraints_applied(),
        preference=session.preference)
    messages = first_messages(request, session)
    bad_calls = 0
    try:
        for turn in range(MAX_TURNS):
            try:
                reply = _with_retries(lambda: provider.chat(messages, TOOL_SCHEMAS), log, "llm_call")
            except Exception as exc:
                raise AgentFailure("LLM_FAILURE", f"LLM call failed after {RETRIES} retries: {exc}")
            calls = reply["tool_calls"]
            log("llm_decision", turn=turn, content=reply["content"][:500], response_meta=reply.get("meta"),
                tools=[{"id": c["id"], "name": c["name"], "arguments": c["arguments"]} for c in calls])
            messages.append({"role": "assistant", "content": reply["content"],
                             **({"tool_calls": [{"id": c["id"], "type": "function", "function": {
                                 "name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in calls]}
                                if calls else {})})
            if not calls:
                messages.append({"role": "user", "content": "Continue by calling a tool; call finish when done."})
                continue
            for c in calls:
                log("tool_call", tool_call_id=c["id"], name=c["name"], arguments=c["arguments"])
                try:
                    if "__invalid_json__" in c["arguments"]:
                        raise ValueError("tool arguments were not valid JSON")
                    result = _with_retries(lambda: tb.call(c["name"], c["arguments"]), log, c["name"], BAD_CALL)
                    bad_calls = 0
                except BAD_CALL as exc:
                    bad_calls += 1
                    result = {"error": f"{type(exc).__name__}: {exc}"}
                    if bad_calls > RETRIES:
                        raise AgentFailure("TOOL_FAILURE", f"tool call {c['name']} failed repeatedly: {exc}")
                except Exception as exc:
                    raise AgentFailure("TOOL_FAILURE", f"tool {c['name']} failed after {RETRIES} retries: {exc}")
                log("tool_result", tool_call_id=c["id"], name=c["name"], result=result)
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)})
                if tb.finished:
                    break
            if tb.finished:
                break
        if not tb.finished:
            raise AgentFailure("LLM_FAILURE", f"agent did not finish within {MAX_TURNS} turns")
        result = build_result(session, tb, request)
    except AgentFailure as exc:
        log("agent_failure", code=exc.code, message=str(exc))
        result = build_result(session, tb, request, error={"code": exc.code, "message": str(exc)})
    result["agent"] = {**log.context, "llm_turns": tb_turns(messages), "summary": tb.summary}
    not_done = what_was_not_done(request, session, tb)
    if not_done:
        result["agent"]["not_done"] = not_done
        result["explanation"] += f" Not done: {not_done}."
    result = checked(result, session, request)
    log("final_result", status=result["status"], recommended_route_id=result["recommended_route_id"],
        attempts=result["attempts"])
    return result


def _fmt(r):
    return f"{r['id']} ({r['length_m']:.3f} m, min clearance {r['min_clearance_m']:.3f} m)"


def build_result(session, tb, request, error=None) -> dict:
    out = {"schema_version": "1.0", "scene_id": session.scene["id"], "request": request,
           "preference": session.preference, "constraints_applied": session.constraints_applied(),
           "attempts": tb.attempts, "max_attempts": MAX_ATTEMPTS}
    rejected = [{"id": f"X{i + 1}", "waypoints": r["waypoints"], "failed_checks": r["failed_checks"]}
                for i, r in enumerate(tb.rejected[:20])]
    if rejected:
        out["rejected_routes"] = rejected
    rej_note = (f" {len(tb.rejected)} candidate(s) were rejected by validation ("
                + ", ".join(sorted({c for r in tb.rejected for c in r["failed_checks"]})) + ").") if tb.rejected else ""
    if error:
        return {**out, "status": "error", "routes": [], "recommended_route_id": None, "error": error,
                "explanation": f"Request failed ({error['code']}): {error['message']}"}
    if tb.proof:
        return {**out, "status": "infeasible", "routes": [], "recommended_route_id": None,
                "shortfall": {"kind": "proven", "code": tb.proof["code"], "reason": tb.proof["reason"]},
                "explanation": "No valid route exists. " + tb.proof["reason"] + rej_note}
    chosen = tb.selected()
    routes = [{"id": f"R{i + 1}", "rank": i + 1, "waypoints": r["waypoints"], "length_m": r["length_m"],
               "min_clearance_m": r["min_clearance_m"],
               "validation": {"status": "valid", "checks": {"obstacle_clearance": True, "bounds": True,
                                                            "altitude": True, "distance": True}}}
              for i, r in enumerate(chosen)]
    out["routes"] = routes
    if not routes:
        return {**out, "status": "not_found", "recommended_route_id": None,
                "shortfall": {"kind": "budget_exhausted", "code": "SEARCH_BUDGET_EXHAUSTED",
                              "reason": f"No valid route found in {tb.attempts} planning attempts and no proof "
                                        f"of infeasibility applies."},
                "explanation": f"No valid route found after {tb.attempts} attempts; infeasibility could not be proven."
                               + rej_note}
    crit = "shortest" if session.preference == "shortest" else "highest-clearance"
    expl = (f"{_fmt(routes[0])} is the {crit} of {len(routes)} distinct valid route(s)."
            + (" Alternatives: " + "; ".join(_fmt(r) for r in routes[1:]) + "." if len(routes) > 1 else "")
            + (" There are no obstacles, so the clearance shown is the diagonal of the operating space."
               if not session.scene["obstacles"] else "") + rej_note)
    if len(routes) == 3:
        return {**out, "status": "ok", "recommended_route_id": "R1", "explanation": expl}
    return {**out, "status": "partial", "recommended_route_id": "R1",
            "shortfall": {"kind": "budget_exhausted", "code": "SEARCH_BUDGET_EXHAUSTED",
                          "reason": f"Only {len(routes)} distinct valid route(s) found in {tb.attempts} attempts."},
            "explanation": expl}


def schema_errors(result) -> list:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    v = jsonschema.Draft202012Validator(schema)
    return [f"{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in v.iter_errors(result)]


def checked(result, session, request) -> dict:
    """Validate against the supplied schema; replace an invalid result by a (valid) error result."""
    errs = schema_errors(result)
    if not errs:
        return result
    fallback = {"schema_version": "1.0", "scene_id": result.get("scene_id") or "unknown", "request": request,
                "status": "error", "preference": None, "constraints_applied": None, "routes": [],
                "recommended_route_id": None, "attempts": min(int(result.get("attempts", 0)), MAX_ATTEMPTS),
                "max_attempts": MAX_ATTEMPTS, "error": {"code": "OTHER", "message": "result failed schema validation: "
                                                         + "; ".join(errs)[:500]},
                "explanation": "Internal result did not match the output schema; no route is reported."}
    assert not schema_errors(fallback)
    return fallback
