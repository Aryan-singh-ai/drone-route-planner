"""Scene validation, route validation and infeasibility proofs (all deterministic)."""
import math

import numpy as np

from .geometry import TOL, distance, point_box_distance, route_clearance, route_length

MAX_WAYPOINTS = 30
CHECKS = ("obstacle_clearance", "bounds", "altitude", "distance")


def _point(v, name):
    if not (isinstance(v, (list, tuple)) and len(v) == 3
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)):
        raise ValueError(f"{name} must be a list of three finite numbers")
    return [float(x) for x in v]


def _number(v, name, positive=False, nonneg=False):
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number")
    if (positive and v <= 0) or (nonneg and v < 0):
        raise ValueError(f"{name} must be {'> 0' if positive else '>= 0'}")
    return float(v)


def validate_scene(scene: dict) -> dict:
    """Check a scene dict in the supplied dataset format; raise ValueError if malformed."""
    if not isinstance(scene, dict):
        raise ValueError("scene must be a JSON object")
    for key in ("id", "bounds", "start", "goal", "max_altitude", "max_distance", "clearance", "obstacles"):
        if key not in scene:
            raise ValueError(f"scene is missing '{key}'")
    if not isinstance(scene["id"], str) or not scene["id"]:
        raise ValueError("id must be a non-empty string")
    b = scene["bounds"]
    if not isinstance(b, dict):
        raise ValueError("bounds must be an object with min and max")
    bmin, bmax = _point(b.get("min"), "bounds.min"), _point(b.get("max"), "bounds.max")
    if any(lo > hi for lo, hi in zip(bmin, bmax)):
        raise ValueError("bounds.min must be <= bounds.max")
    _point(scene["start"], "start"), _point(scene["goal"], "goal")
    _number(scene["max_altitude"], "max_altitude")
    _number(scene["max_distance"], "max_distance", positive=True)
    _number(scene["clearance"], "clearance", nonneg=True)
    if not isinstance(scene["obstacles"], list):
        raise ValueError("obstacles must be a list")
    for i, ob in enumerate(scene["obstacles"]):
        if not isinstance(ob, dict) or not isinstance(ob.get("id"), str):
            raise ValueError(f"obstacle {i} needs a string id")
        lo, hi = _point(ob.get("min"), f"obstacle {ob['id']}.min"), _point(ob.get("max"), f"obstacle {ob['id']}.max")
        if any(x > y for x, y in zip(lo, hi)):
            raise ValueError(f"obstacle {ob['id']}: min must be <= max")
    if scene.get("preference", "shortest") not in ("shortest", "clearance"):
        raise ValueError("preference must be 'shortest' or 'clearance'")
    return scene


def allowed_box(c: dict):
    """The convex region allowed by bounds and altitude: (lo, hi) arrays."""
    lo = np.array(c["bounds"]["min"], float)
    hi = np.array(c["bounds"]["max"], float)
    hi[2] = min(hi[2], c["max_altitude"])
    return lo, hi


def open_clearance(c: dict) -> float:
    """The clearance reported when there are no obstacles. JSON has no infinity, so this is the
    diagonal of the operating space, which no distance between two points in it can exceed."""
    return distance(c["bounds"]["min"], c["bounds"]["max"])


def validate_route(waypoints, c: dict) -> dict:
    """Validate a whole route against constraints `c` (scene-format dict).

    Bounds and altitude define a convex box, so a straight segment lies inside it exactly when
    both endpoints do: checking every waypoint is an exact test for every point of every segment.
    Clearance uses the exact segment-to-box distance.
    """
    w = [_point(p, "waypoint") for p in waypoints]
    if not 2 <= len(w) <= MAX_WAYPOINTS:
        raise ValueError(f"a route needs 2..{MAX_WAYPOINTS} waypoints")
    if distance(w[0], c["start"]) > TOL or distance(w[-1], c["goal"]) > TOL:
        raise ValueError("route must start at start and end at goal")
    arr = np.array(w)
    bmin, bmax = np.array(c["bounds"]["min"]), np.array(c["bounds"]["max"])
    length = route_length(w)
    clearance = route_clearance(w, c["obstacles"])
    checks = {
        "obstacle_clearance": clearance >= c["clearance"] - TOL,
        "bounds": bool(np.all(arr >= bmin - TOL) and np.all(arr <= bmax + TOL)),
        "altitude": bool(np.all(arr[:, 2] <= c["max_altitude"] + TOL)),
        "distance": length <= c["max_distance"] + TOL,
    }
    return {
        "valid": all(checks.values()),
        "checks": checks,
        "failed_checks": [k for k in CHECKS if not checks[k]],
        "length_m": length,
        "min_clearance_m": clearance if math.isfinite(clearance) else open_clearance(c),
    }


def point_ok(p, c: dict) -> list:
    """Return the list of constraints a single point violates."""
    lo, hi = allowed_box(c)
    p = np.asarray(p, float)
    bad = []
    bmin, bmax = np.array(c["bounds"]["min"]), np.array(c["bounds"]["max"])
    if np.any(p < bmin - TOL) or np.any(p > bmax + TOL):
        bad.append("bounds")
    if p[2] > c["max_altitude"] + TOL:
        bad.append("altitude")
    for ob in c["obstacles"]:
        if float(point_box_distance(p, ob["min"], ob["max"])) < c["clearance"] - TOL:
            bad.append(f"clearance to {ob['id']}")
    return bad


def analyze_infeasibility(c: dict) -> dict:
    """Try to prove that no valid route exists. Returns {'proven': bool, 'code', 'reason'}.

    Proofs implemented (each is sufficient, none is necessary):
      1. start or goal itself violates bounds, altitude or clearance;
      2. the straight-line start-goal distance already exceeds max_distance;
      3. a single obstacle forms a wall: along some axis it lies between start and goal, and
         every point of the allowed cross-section inside its slab is closer than the clearance.
    """
    for name in ("start", "goal"):
        bad = point_ok(c[name], c)
        if bad:
            return {"proven": True, "code": "START_OR_GOAL_INVALID",
                    "reason": f"The {name} point {c[name]} violates: {', '.join(bad)}."}
    straight = distance(c["start"], c["goal"])
    if straight > c["max_distance"] + TOL:
        return {"proven": True, "code": "DISTANCE_LIMIT",
                "reason": f"The straight-line distance {straight:.3f} m already exceeds max_distance "
                          f"{c['max_distance']} m, so every route is too long."}
    lo, hi = allowed_box(c)
    s, g, cl = np.asarray(c["start"], float), np.asarray(c["goal"], float), c["clearance"]
    for ob in c["obstacles"]:
        omin, omax = np.asarray(ob["min"], float), np.asarray(ob["max"], float)
        for ax in range(3):
            between = (max(s[ax], g[ax]) >= omax[ax] and min(s[ax], g[ax]) <= omin[ax])
            if not between:
                continue
            others = [k for k in range(3) if k != ax]
            # largest per-axis gap between the allowed cross-section and the obstacle
            gaps = [max(omin[k] - lo[k], hi[k] - omax[k], 0.0) for k in others]
            worst = math.hypot(*gaps)
            if cl > 0 and worst < cl - TOL:
                axis = "xyz"[ax]
                return {"proven": True, "code": "WALL_SEPARATES_START_GOAL",
                        "reason": (f"Obstacle {ob['id']} spans {axis}={omin[ax]:g}..{omax[ax]:g} between start and "
                                   f"goal and covers the allowed cross-section (bounds with z <= {hi[2]:g}); the "
                                   f"farthest allowed point in that slab is {worst:.3f} m from it, less than the "
                                   f"required clearance {cl:g} m, so every path from start to goal must violate "
                                   f"the clearance.")}
    return {"proven": False, "code": None, "reason": "No infeasibility proof applies to this scene."}
