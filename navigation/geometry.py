"""Deterministic computational geometry for point-drone routes among axis-aligned boxes."""
import math

import numpy as np

TOL = 1e-6          # numerical tolerance in metres (assignment rule)
SAMPLE_STEP = 0.02  # sampling step for the distinctness test (assignment rule)
DISTINCT_M = 1.5    # distinctness threshold (assignment rule)


def distance(a, b) -> float:
    """Euclidean point-to-point distance."""
    return float(np.linalg.norm(np.subtract(a, b, dtype=float)))


def point_box_distance(p, bmin, bmax):
    """Distance from point(s) p (shape (3,) or (M,3)) to the closed box [bmin, bmax]; 0 inside."""
    p = np.asarray(p, float)
    d = np.maximum(np.maximum(np.asarray(bmin, float) - p, 0.0), p - np.asarray(bmax, float))
    return np.linalg.norm(d, axis=-1)


def point_segment_distance(p, a, b):
    """Distance from point(s) p (shape (3,) or (M,3)) to the segment a-b."""
    p, a, b = np.asarray(p, float), np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    denom = float(ab @ ab)
    t = np.zeros(p.shape[:-1]) if denom == 0 else np.clip((p - a) @ ab / denom, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def point_polyline_distance(points, waypoints):
    """Distance from each point (M,3) to the nearest point of the polyline."""
    w = np.asarray(waypoints, float)
    best = np.full(len(points), np.inf)
    for a, b in zip(w[:-1], w[1:]):
        best = np.minimum(best, point_segment_distance(points, a, b))
    return best


def segment_box_distance(a, b, bmin, bmax):
    """Exact minimum distance from segment(s) a-b to the box [bmin, bmax].

    a, b: shape (3,) or (N,3). The squared distance along the segment, f(t), is a convex
    piecewise quadratic whose pieces change only where the segment crosses one of the six
    box planes. We split [0,1] at those crossings and minimise each quadratic analytically,
    so the result is exact (no sampling).
    """
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    lo, hi = np.asarray(bmin, float), np.asarray(bmax, float)
    d = b - a
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = np.concatenate([(lo - a) / d, (hi - a) / d], axis=1)  # (N,6)
    cross = np.where(np.isfinite(cross), np.clip(cross, 0.0, 1.0), 0.0)
    n = len(a)
    ts = np.sort(np.concatenate([np.zeros((n, 1)), np.ones((n, 1)), cross], axis=1), axis=1)
    best = np.full(n, np.inf)
    for j in range(ts.shape[1] - 1):
        t0, t1 = ts[:, j], ts[:, j + 1]
        pm = a + ((t0 + t1) / 2)[:, None] * d
        below, above = pm < lo, pm > hi
        # residual per axis r(t) = c0 + c1 t (zero when the axis is inside the slab)
        c0 = np.where(below, lo - a, np.where(above, a - hi, 0.0))
        c1 = np.where(below, -d, np.where(above, d, 0.0))
        qa, qb = (c1 * c1).sum(1), (c0 * c1).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            tstar = np.where(qa > 0, -qb / qa, t0)
        tstar = np.clip(tstar, t0, t1)
        r = c0 + c1 * tstar[:, None]
        best = np.minimum(best, (r * r).sum(1))
    return np.sqrt(best)


def route_length(waypoints) -> float:
    w = np.asarray(waypoints, float)
    return float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum())


def route_clearance(waypoints, obstacles) -> float:
    """Smallest distance from any point of the route to any obstacle box (inf if no obstacles)."""
    w = np.asarray(waypoints, float)
    best = math.inf
    for ob in obstacles:
        best = min(best, float(segment_box_distance(w[:-1], w[1:], ob["min"], ob["max"]).min()))
    return best


def sample_route(waypoints, step=SAMPLE_STEP):
    """Points along the route every `step` metres per segment (segment endpoints included)."""
    w = np.asarray(waypoints, float)
    pts = [w[:1]]
    for a, b in zip(w[:-1], w[1:]):
        n = max(1, math.ceil(distance(a, b) / step))
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        pts.append(a + t * (b - a))
    return np.concatenate(pts)


def routes_distinct(r1, r2, threshold=DISTINCT_M) -> bool:
    """Assignment definition, checked in both directions: some sampled point of each route is
    >= threshold from the other route. Distances are measured to the exact polyline, which is
    never larger than the distance to its samples, so this is at least as strict as sample-to-sample."""
    def far(p, q):
        return float(point_polyline_distance(sample_route(p), q).max()) >= threshold - TOL
    return far(r1, r2) and far(r2, r1)
