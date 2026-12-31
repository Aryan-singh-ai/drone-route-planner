"""Ranking with the assignment's tie-break rules and distinct-route selection."""
from functools import cmp_to_key

from .geometry import routes_distinct

TIE_M = 0.001


def compare(a: dict, b: dict, preference: str) -> int:
    """a, b: {'waypoints', 'length_m', 'min_clearance_m'} with metrics already rounded to 3 dp."""
    length = lambda r: r["length_m"]
    clear = lambda r: -r["min_clearance_m"]
    primary, secondary = (length, clear) if preference == "shortest" else (clear, length)
    d = primary(a) - primary(b)
    if abs(d) > TIE_M:
        return -1 if d < 0 else 1
    d = secondary(a) - secondary(b)
    if d != 0:
        return -1 if d < 0 else 1
    if len(a["waypoints"]) != len(b["waypoints"]):
        return -1 if len(a["waypoints"]) < len(b["waypoints"]) else 1
    wa, wb = [list(p) for p in a["waypoints"]], [list(p) for p in b["waypoints"]]
    return (wa > wb) - (wa < wb)


def rank_routes(routes: list, preference: str) -> list:
    return sorted(routes, key=cmp_to_key(lambda a, b: compare(a, b, preference)))


def select_distinct(routes: list, preference: str, k: int = 3) -> list:
    """Best-first greedy: keep a route only if it is distinct from every route already kept."""
    chosen = []
    for r in rank_routes(routes, preference):
        if all(routes_distinct(r["waypoints"], c["waypoints"]) for c in chosen):
            chosen.append(r)
            if len(chosen) == k:
                break
    return chosen
