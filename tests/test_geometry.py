import math

import numpy as np
import pytest

from navigation.geometry import (distance, point_box_distance, point_segment_distance, route_clearance,
                                 route_length, routes_distinct, sample_route, segment_box_distance)

BOX = ([4, 3, 0], [6, 7, 5])


def test_point_distance():
    assert distance([0, 0, 0], [3, 4, 0]) == 5


@pytest.mark.parametrize("p,d", [([5, 5, 2], 0.0), ([3, 5, 2], 1.0), ([3, 2, 6], math.sqrt(3)), ([5, 7.5, 5], 0.5)])
def test_point_box_distance(p, d):
    assert point_box_distance(p, *BOX) == pytest.approx(d)


def test_point_segment_distance():
    assert point_segment_distance([1, 1, 0], [0, 0, 0], [2, 0, 0]) == pytest.approx(1)
    assert point_segment_distance([3, 0, 0], [0, 0, 0], [2, 0, 0]) == pytest.approx(1)  # beyond the end
    assert point_segment_distance([1, 1, 0], [0, 0, 0], [0, 0, 0]) == pytest.approx(math.sqrt(2))  # degenerate


def test_segment_box_cases():
    assert segment_box_distance([1, 5, 2], [9, 5, 2], *BOX)[0] == 0  # passes through
    assert segment_box_distance([1, 7.5, 2], [9, 7.5, 2], *BOX)[0] == pytest.approx(0.5)  # parallel to a face
    assert segment_box_distance([3, 8, 6], [7, 8, 6], *BOX)[0] == pytest.approx(math.sqrt(2))  # parallel to an edge
    # endpoints far away but the middle clips the corner region
    assert segment_box_distance([2, 9, 2], [8, 5 + 4 - 6, 2], *BOX)[0] < 0.5


def test_segment_box_matches_dense_sampling():
    rng = np.random.default_rng(0)
    a, b = rng.uniform(-2, 12, (300, 3)), rng.uniform(-2, 12, (300, 3))
    exact = segment_box_distance(a, b, *BOX)
    t = np.linspace(0, 1, 4001)[:, None]
    for i in range(300):
        pts = a[i] + t * (b[i] - a[i])
        dense = point_box_distance(pts, *BOX).min()
        assert exact[i] <= dense + 1e-9          # exact minimum never above any sample
        assert dense - exact[i] < 0.01            # and agrees with fine sampling


def test_route_metrics():
    w = [[1, 5, 2], [3.4, 7.6, 2], [6.6, 7.6, 2], [9, 5, 2]]
    assert route_length(w) == pytest.approx(10.277, abs=5e-4)
    assert route_clearance(w, [{"id": "O1", "min": BOX[0], "max": BOX[1]}]) == pytest.approx(0.6)


def test_sampling_step():
    s = sample_route([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    steps = np.linalg.norm(np.diff(s, axis=0), axis=1)
    assert steps.max() <= 0.02 + 1e-12 and np.allclose(s[0], [0, 0, 0]) and np.allclose(s[-1], [1, 1, 0])


def test_distinctness():
    base = [[0, 0, 0], [10, 0, 0]]
    detour = lambda off: [[0, 0, 0], [3, off, 0], [7, off, 0], [10, 0, 0]]
    assert routes_distinct(base, detour(2.0))
    assert not routes_distinct(base, detour(1.0))           # only wiggles 1 m away
    assert not routes_distinct(base, base)
    assert routes_distinct(detour(2.0), detour(-2.0))
    # one-directional: the short route lies on the long one, so it must not count as distinct
    assert not routes_distinct([[0, 0, 0], [10, 0, 0]], [[0, 0, 0], [10, 0, 0], [10, 3, 0], [10, 0, 0]])
