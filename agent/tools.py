"""Tools the LLM can call. All numbers come from deterministic Python; the LLM only chooses."""
import inspect

from navigation.planner import STRATEGIES, generate_routes
from navigation.ranker import select_distinct
from navigation.validator import analyze_infeasibility, validate_route

MAX_ATTEMPTS = 12


def _fn(name, description, properties=None, required=None):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties or {}, "required": required or []}}}


TOOL_SCHEMAS = [
    _fn("get_scene_information", "Current constraints, preference, obstacles, attempts used and routes found so far."),
    _fn("update_constraints",
        "Apply constraint changes stated in the user's request. Only pass fields the user changed; "
        "everything else is kept. Call before planning if the request changes anything.",
        {"use_case": {"type": "string", "description": "Case name, e.g. 'B' to load case_b.json"},
         "use_case_scope": {"type": "string", "enum": ["obstacles", "scene"],
                            "description": "'obstacles' (default) takes only that case's obstacles; 'scene' replaces everything"},
         "box_count": {"type": "integer", "description": "replace the obstacles with this many generated boxes, 0 to 20. "
                                                         "Use it when the user asks for a number of boxes, e.g. '7 boxes'"},
         "max_altitude": {"type": "number"}, "max_distance": {"type": "number"},
         "clearance": {"type": "number", "description": "minimum obstacle clearance in metres"},
         "start": {"type": "array", "items": {"type": "number"}}, "goal": {"type": "array", "items": {"type": "number"}},
         "preference": {"type": "string", "enum": ["shortest", "clearance"]}}),
    _fn("analyze_infeasibility",
        "Try to prove mathematically that no valid route exists (invalid start/goal, distance limit, separating wall)."),
    _fn("generate_routes",
        "One planning attempt (max 12 per request): run the deterministic route generator with a strategy and "
        "validate every candidate. Returns metrics and failed checks. Change strategy/margin when retrying. "
        "Strategies: " + "; ".join(f"{k}: {v}" for k, v in STRATEGIES.items()),
        {"strategy": {"type": "string", "enum": list(STRATEGIES)},
         "margin": {"type": "number", "description": "extra metres beyond the clearance for detour waypoints (0..3, default 0.1; use 0 for narrow gaps)"}},
        ["strategy"]),
    _fn("rank_valid_routes", "Rank validated routes by the current preference and pick up to 3 distinct ones."),
    _fn("finish", "End the request. Accepted only with 3 distinct valid routes, a proven infeasibility, or 12 attempts used.",
        {"summary": {"type": "string", "description": "one or two sentences on what you did"},
         "not_done": {"type": "string", "description": "anything the user asked for that the tools could not do; "
                                                       "leave out if everything was done"}}),
]


class Toolbox:
    def __init__(self, session, log):
        self.session, self.log = session, log
        self.attempts = 0
        self.pool, self.rejected, self.proof = [], [], None
        self.finished, self.summary = False, ""
        self.not_done, self.refused = "", ""  # reported by the model / found by the code

    def _reset_plan(self):
        self.pool, self.rejected, self.proof = [], [], None

    def selected(self):
        return select_distinct(self.pool, self.session.preference)

    # ---- tools ---------------------------------------------------------------------------
    def get_scene_information(self):
        s = self.session.scene
        return {"scene_id": s["id"], "preference": self.session.preference, "bounds": s["bounds"],
                "start": s["start"], "goal": s["goal"], "max_altitude": s["max_altitude"],
                "max_distance": s["max_distance"], "clearance": s["clearance"], "obstacles": s["obstacles"],
                "attempts_used": self.attempts, "max_attempts": MAX_ATTEMPTS,
                "distinct_valid_routes": len(self.selected()), "infeasibility_proof": self.proof}

    def update_constraints(self, **changes):
        try:
            changed = self.session.update(changes)
        except ValueError as exc:
            asked = ", ".join(f"{k} = {v}" for k, v in changes.items() if v is not None)
            self.refused = f"These settings were not applied: {asked} ({exc})"
            raise
        self.refused = ""
        if set(changed) - {"preference"}:
            self._reset_plan()  # old candidates were validated against old constraints
        self.log("constraints_updated", changed=changed, constraints=self.session.constraints_applied(),
                 preference=self.session.preference)
        return {"changed": changed, "constraints": self.session.constraints_applied(),
                "preference": self.session.preference}

    def analyze_infeasibility(self):
        res = analyze_infeasibility(self.session.scene)
        if res["proven"]:
            self.proof = res
        self.log("infeasibility_analysis", **res)
        return res

    def generate_routes(self, strategy, margin=0.1):
        if self.attempts >= MAX_ATTEMPTS:
            return {"error": f"attempt budget exhausted ({MAX_ATTEMPTS}); call finish"}
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy '{strategy}'")
        margin = min(max(float(margin), 0.0), 3.0)
        if self.attempts:
            self.log("replan", next_attempt=self.attempts + 1, strategy=strategy, margin=margin,
                     reason=f"{len(self.selected())} distinct valid route(s) so far; "
                            f"{len(self.rejected)} candidate(s) rejected")
        c = self.session.scene
        candidates = generate_routes(c, strategy, margin)
        self.attempts += 1  # counted only once the generator call succeeded (failed calls are retried)
        self.log("candidates_generated", attempt=self.attempts, strategy=strategy, margin=margin, count=len(candidates))
        report = []
        known = {tuple(map(tuple, r["waypoints"])) for r in self.pool + self.rejected}
        for wps in candidates:
            v = validate_route(wps, c)
            entry = {"waypoints": wps, "length_m": round(v["length_m"], 3),
                     "min_clearance_m": round(v["min_clearance_m"], 3)}
            new = tuple(map(tuple, wps)) not in known
            known.add(tuple(map(tuple, wps)))
            if v["valid"]:
                if new:
                    self.pool.append(entry)
            elif new:
                self.rejected.append({**entry, "failed_checks": v["failed_checks"]})
                self.log("candidate_rejected", attempt=self.attempts, waypoints=wps, failed_checks=v["failed_checks"])
            report.append({"valid": v["valid"], "failed_checks": v["failed_checks"], "length_m": entry["length_m"],
                           "min_clearance_m": entry["min_clearance_m"], "waypoints": len(wps), "duplicate": not new})
        distinct = len(self.selected())
        self.log("validation_results", attempt=self.attempts, results=report, distinct_valid_routes=distinct)
        out = {"attempt": self.attempts, "attempts_remaining": MAX_ATTEMPTS - self.attempts, "candidates": report,
               "distinct_valid_routes": distinct}
        if not candidates:
            out["note"] = "generator found no path with this strategy/margin; try another strategy or margin 0"
        elif distinct < 3:
            out["note"] = "fewer than 3 distinct valid routes so far; retry with a different strategy or margin"
        return out

    def rank_valid_routes(self):
        chosen = self.selected()
        self.log("ranking", preference=self.session.preference,
                 ranked=[{"rank": i + 1, "length_m": r["length_m"], "min_clearance_m": r["min_clearance_m"]}
                         for i, r in enumerate(chosen)])
        return {"preference": self.session.preference,
                "routes": [{"rank": i + 1, "length_m": r["length_m"], "min_clearance_m": r["min_clearance_m"],
                            "waypoints": r["waypoints"]} for i, r in enumerate(chosen)]}

    def finish(self, summary="", not_done=""):
        n = len(self.selected())
        if n >= 3 or self.proof or self.attempts >= MAX_ATTEMPTS:
            self.finished, self.summary = True, str(summary)[:500]
            text = str(not_done or "").strip()
            self.not_done = "" if text.lower().strip(".") in ("none", "nothing", "n/a", "null") else text[:300]
            return {"accepted": True}
        return {"accepted": False,
                "reason": f"only {n} distinct valid route(s), no infeasibility proof and "
                          f"{MAX_ATTEMPTS - self.attempts} attempts left: try another strategy/margin or analyze_infeasibility"}

    def call(self, name, args):
        if name not in {t["function"]["name"] for t in TOOL_SCHEMAS}:
            raise KeyError(f"unknown tool '{name}'")
        fn = getattr(self, name)
        params = inspect.signature(fn).parameters
        if any(p.kind is p.VAR_KEYWORD for p in params.values()):
            return fn(**args)
        # Small models often add arguments a tool does not take: drop them and say so.
        extra = sorted(set(args) - set(params))
        result = fn(**{k: v for k, v in args.items() if k in params})
        if extra and isinstance(result, dict):
            result = {**result, "ignored_arguments": extra}
        return result
