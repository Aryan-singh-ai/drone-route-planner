"""Makes a scene's boxes when the user asks for a number of them."""
import math
import random

from .geometry import point_box_distance

MAX_BOXES = 20


def make_boxes(scene: dict, count: int) -> list:
    """`count` separate boxes standing on the floor, clear of the start and goal.

    The count is also the random seed, so the same request always gives the same boxes.
    """
    if isinstance(count, float) and count.is_integer():
        count = int(count)  # some models send 7.0
    if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= MAX_BOXES:
        raise ValueError(f"the number of boxes must be a whole number from 0 to {MAX_BOXES}, not {count}")
    if count == 0:
        return []
    rng = random.Random(count)
    for _ in range(50):  # a layout can run out of room, so start again a few times
        boxes = _layout(scene, count, rng)
        if boxes:
            return boxes
    raise ValueError(f"there is no room for {count} boxes in this scene")


def _layout(scene, count, rng):
    (x0, y0, z0), (x1, y1, z1) = scene["bounds"]["min"], scene["bounds"]["max"]
    cell = math.sqrt((x1 - x0) * (y1 - y0) / count)  # floor side available to each box
    gap = min(2.2 * scene["clearance"], 0.25 * cell)
    keep_away = scene["clearance"] + 0.2
    boxes = []
    for _ in range(200 * count):
        w, d = rng.uniform(0.3, 0.5) * cell, rng.uniform(0.3, 0.5) * cell
        if w > x1 - x0 or d > y1 - y0:
            continue
        x, y = rng.uniform(x0, x1 - w), rng.uniform(y0, y1 - d)
        lo = [round(x, 2), round(y, 2), z0]
        hi = [min(round(x + w, 2), x1), min(round(y + d, 2), y1), round(z0 + rng.uniform(0.3, 0.9) * (z1 - z0), 2)]
        if any(a >= b for a, b in zip(lo, hi)):
            continue
        if any(point_box_distance(scene[p], lo, hi) < keep_away for p in ("start", "goal")):
            continue
        if any(all(lo[k] < b["max"][k] + gap and b["min"][k] < hi[k] + gap for k in (0, 1)) for b in boxes):
            continue
        boxes.append({"id": f"Box {len(boxes) + 1}", "min": lo, "max": hi})
        if len(boxes) == count:
            return boxes
    return None
