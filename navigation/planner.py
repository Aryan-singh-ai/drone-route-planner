"""Deterministic candidate-route generator.

Nodes are placed on the edges of every obstacle box inflated by (clearance + margin), with
coordinates taken from the inflated box faces or from the start/goal coordinates, clamped into
the allowed region. Edges join every pair of nodes whose straight segment keeps the clearance
(exact segment-box distance). Paths are found with Dijkstra under a strategy-specific cost,
made diverse by forbidding nodes near routes already returned, and shortened by removing
waypoints whose bypass segment is still clear. Where obstacles offer too few detours (open
space, a tall slot), more nodes are placed around the routes already found.
"""
import itertools
import math

import numpy as np

from .geometry import (TOL, DISTINCT_M, point_box_distance, point_polyline_distance, route_length, routes_distinct,
                       segment_box_distance)
from .validator import MAX_WAYPOINTS, allowed_box

STRATEGIES = {
    "direct": "the straight segment start->goal",
    "shortest": "shortest detours around/over/under obstacles (visibility graph)",
    "lateral": "prefer horizontal detours around obstacle sides (vertical motion penalised)",
    "vertical": "prefer passing over/under obstacles in the start-goal vertical plane (sideways motion penalised)",
    "clearance": "maximise the minimum obstacle clearance (max-bottleneck search over several margins)",
}
CLEARANCE_MARGINS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
MARGIN_BUDGET = 24  # max (obstacle x margin) layers for the clearance strategy, bounds graph size
EDGE_CHUNK = 20_000
PENALTY = 4.0
FORBID_RADIUS = DISTINCT_M + 0.2  # aim clearly above the distinctness threshold
DETOUR_OFFSETS = (1.8, 2.6)       # how far from a found route its detour nodes are placed
DETOUR_POINTS = 7                 # places along a found route that get detour nodes
DETOUR_TRIES = 8                  # searches among detour nodes per planning attempt


def _nodes(c, margins):
    lo, hi = allowed_box(c)
    s, g = np.asarray(c["start"], float), np.asarray(c["goal"], float)
    pts = [s, g]
    for ob in c["obstacles"]:
        omin, omax = np.asarray(ob["min"], float), np.asarray(ob["max"], float)
        for m in margins:
            e = c["clearance"] + m
            ilo, ihi = omin - e, omax + e
            values = []  # per axis: (coordinate value, outward direction or 0 if not on a face)
            for ax in range(3):
                extra = sorted({v for v in (s[ax], g[ax]) if ilo[ax] < v < ihi[ax]})
                values.append([(omin[ax], -1), (omax[ax], 1)] + [(v, 0) for v in extra])
            for combo in itertools.product(*values):
                k = sum(d != 0 for _, d in combo)
                if k < 2:  # keep box edges and corners only
                    continue
                # square corner of the inflated box, and the point on its rounded (Euclidean) edge
                for off in (e, e / math.sqrt(k)):
                    pts.append(np.clip([v + d * off for v, d in combo], lo, hi))
    return _usable(np.array(pts), c)


def _detour_nodes(routes, c):
    """Nodes beside the given routes, in all directions, far enough away to lead to distinct routes."""
    lo, hi = allowed_box(c)
    dirs = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)], float)
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    pts = []
    for wps in routes:
        w = np.asarray(wps, float)
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))])
        at = np.linspace(0, along[-1], DETOUR_POINTS + 2)[1:-1]
        centres = np.stack([np.interp(at, along, w[:, ax]) for ax in range(3)], axis=1)
        pts += [centres + off * d for off in DETOUR_OFFSETS for d in dirs]
    # rounded like the output, so that what is checked here is exactly what is returned
    pts = np.round(np.clip(np.concatenate(pts), lo, hi), 4)
    for wps in routes:
        pts = pts[point_polyline_distance(pts, wps) >= FORBID_RADIUS]
    return pts


def _usable(pts, c):
    """Remove duplicate nodes and nodes too close to an obstacle; start and goal stay at index 0 and 1."""
    _, idx = np.unique(np.round(pts, 6), axis=0, return_index=True)
    keep = sorted(set(idx) | {0, 1})
    pts = pts[keep]
    # drop nodes that violate the clearance (start/goal are always kept at index 0/1)
    ok = np.ones(len(pts), bool)
    for ob in c["obstacles"]:
        ok &= point_box_distance(pts, ob["min"], ob["max"]) >= c["clearance"] - TOL
    ok[:2] = True
    return pts[ok]


def _edges(pts, c):
    """Length and clearance of every node pair. The clearance is exact unless it is below the
    required one; such an edge can never be used, so it is not measured any further."""
    n = len(pts)
    i, j = np.triu_indices(n, 1)
    # An edge is never clearer than its own ends, which are quick to measure.
    ends = np.full(n, np.inf)
    for ob in c["obstacles"]:
        ends = np.minimum(ends, point_box_distance(pts, ob["min"], ob["max"]))
    clear = np.minimum(ends[i], ends[j])
    floor = c["clearance"] - TOL
    for k in range(0, len(i), EDGE_CHUNK):  # chunked to bound memory
        a, b = pts[i[k:k + EDGE_CHUNK]], pts[j[k:k + EDGE_CHUNK]]
        low, high, best = np.minimum(a, b), np.maximum(a, b), clear[k:k + EDGE_CHUNK]
        for ob in c["obstacles"]:
            # The box around a segment is never farther from the obstacle than the segment itself,
            # so an obstacle that far away cannot lower the clearance and needs no exact distance.
            gap = np.maximum(np.maximum(low - ob["max"], ob["min"] - high), 0.0)
            near = np.flatnonzero((best >= floor) & ((gap * gap).sum(1) < best * best))
            if len(near):
                best[near] = np.minimum(best[near], segment_box_distance(a[near], b[near], ob["min"], ob["max"]))
    C = np.full((n, n), -np.inf)
    C[i, j] = C[j, i] = clear
    L = np.zeros((n, n))
    for ax in range(3):  # one axis at a time, to bound memory
        L += (pts[:, None, ax] - pts[None, :, ax]) ** 2
    return np.sqrt(L), C


def _dijkstra(W, allowed, s=0, t=1):
    n = len(W)
    dist, prev = np.full(n, np.inf), np.full(n, -1)
    done = ~allowed.copy()
    dist[s] = 0.0
    while True:
        cand = np.where(done, np.inf, dist)
        u = int(np.argmin(cand))
        if not math.isfinite(cand[u]):
            return None
        if u == t:
            break
        done[u] = True
        nd = dist[u] + W[u]
        better = (nd < dist) & ~done
        dist[better], prev[better] = nd[better], u
    path = [t]
    while path[-1] != s:
        path.append(int(prev[path[-1]]))
    return path[::-1]


def _shortcut(path, ok):
    """Greedily drop waypoints while the bypass edge is allowed."""
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = next(j for j in range(len(path) - 1, i, -1) if ok[path[i], path[j]])
        out.append(path[j])
        i = j
    return out


def _max_bottleneck(C, allowed, floor):
    """Largest threshold t >= floor such that start and goal are connected using edges with clearance >= t."""
    n = len(C)
    i, j = np.triu_indices(n, 1)
    sel = allowed[i] & allowed[j] & (C[i, j] >= floor)
    i, j, w = i[sel], j[sel], C[i, j][sel]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for k in np.argsort(-w, kind="stable"):
        parent[find(i[k])] = find(j[k])
        if find(0) == find(1):
            return float(w[k])
    return None


def generate_routes(c: dict, strategy: str = "shortest", margin: float = 0.1, count: int = 3) -> list:
    """Return candidate routes (lists of waypoints), aiming for `count` distinct ones. They are NOT validated here."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy '{strategy}'; choose from {sorted(STRATEGIES)}")
    s, g = [float(x) for x in c["start"]], [float(x) for x in c["goal"]]
    if strategy == "direct":
        return [[s, g]]
    margin = max(0.0, float(margin))
    margins = (margin,)
    if strategy == "clearance":
        k = max(2, min(len(CLEARANCE_MARGINS), MARGIN_BUDGET // max(1, len(c["obstacles"]))))
        margins = tuple(CLEARANCE_MARGINS[int(i)] for i in np.linspace(0, len(CLEARANCE_MARGINS) - 1, k).round())
    base = _nodes(c, margins)
    search = _Search(base, c, strategy)
    routes, distinct, too_long = [], [], False
    for _ in range(count):
        wps = search.next_route()
        if wps is None:
            break
        routes.append(wps)
        search.forbid_near(wps)
        too_long = route_length(wps) > c["max_distance"] + TOL
        if too_long:  # going around obstacles only gets longer from here
            break
        if all(routes_distinct(wps, r) for r in distinct):
            distinct.append(wps)

    search = None
    for _ in range(DETOUR_TRIES):
        if not distinct or len(distinct) >= count:
            break
        if search is None:
            search = _Search(_usable(np.concatenate([base, _detour_nodes(distinct, c)]), c), c, strategy)
            for r in distinct:
                search.forbid_near(r)
        wps = search.next_route()
        if wps is None:
            break
        if route_length(wps) <= c["max_distance"] + TOL and all(routes_distinct(wps, r) for r in distinct):
            distinct.append(wps)
            routes.append(wps)
            search = None  # look around the new route as well
        else:
            search.forbid_last()
    return routes


class _Search:
    """Repeated path searches over one set of nodes, some of which become forbidden along the way."""

    def __init__(self, pts, c, strategy):
        self.pts, self.strategy = pts, strategy
        self.ends = [[float(x) for x in c[k]] for k in ("start", "goal")]
        L, self.C = _edges(pts, c)
        self.floor = c["clearance"] - TOL
        self.W = L
        if strategy == "lateral":
            self.W = L + PENALTY * np.abs(pts[:, None, 2] - pts[None, :, 2])
        elif strategy == "vertical":
            h = np.subtract(self.ends[1][:2], self.ends[0][:2])
            perp = np.array([-h[1], h[0]]) / np.linalg.norm(h) if np.linalg.norm(h) > TOL else None
            dxy = pts[:, None, :2] - pts[None, :, :2]
            side = np.abs(dxy @ perp) if perp is not None else np.linalg.norm(dxy, axis=2)
            self.W = L + PENALTY * side
        self.allowed = np.ones(len(pts), bool)
        self.last = []

    def next_route(self):
        thr = self.floor
        if self.strategy == "clearance":
            thr = _max_bottleneck(self.C, self.allowed, self.floor)
            if thr is None:
                return None
        ok = self.C >= thr
        path = _dijkstra(np.where(ok, self.W, np.inf), self.allowed)
        if path is None:
            return None
        self.last = _shortcut(path, ok)
        if len(self.last) > MAX_WAYPOINTS:
            return None
        wps = [[round(float(v), 4) for v in self.pts[k]] for k in self.last]
        wps[0], wps[-1] = self.ends
        return wps

    def forbid_near(self, wps):
        near = point_polyline_distance(self.pts, wps) < FORBID_RADIUS
        near[:2] = False
        self.allowed &= ~near

    def forbid_last(self):
        self.allowed[self.last[1:-1]] = False
        if len(self.last) == 2:  # the straight segment has no node to forbid
            self.C[0, 1] = self.C[1, 0] = -np.inf
