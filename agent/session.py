"""Session state persisted as JSON: active constraints (scene format), preference and request history."""
import copy
import json
import os
import re
from pathlib import Path

from navigation.generator import make_boxes
from navigation.validator import validate_scene


def load_scene(path) -> dict:
    with open(path, encoding="utf-8") as f:
        scene = json.load(f)
    return validate_scene(scene)


def resolve_case(name: str, scene_dir) -> Path:
    """'B', 'case B', 'case_b' or 'case_b.json' -> <scene_dir>/case_b.json."""
    m = re.fullmatch(r"\s*(?:case[\s_-]*)?([A-Za-z0-9]+)(?:\.json)?\s*", str(name), re.I)
    if not m:
        raise ValueError(f"cannot resolve case name '{name}'")
    path = Path(scene_dir) / f"case_{m.group(1).lower()}.json"
    if not path.exists():
        raise ValueError(f"case file not found: {path.as_posix()}")
    return path


class Session:
    def __init__(self, scene: dict, scene_dir, preference=None, history=None):
        self.scene = scene
        self.scene_dir = str(scene_dir)
        self.preference = preference or scene.get("preference") or "shortest"
        self.history = history or []

    @classmethod
    def start(cls, scene_path, session_path=None):
        """Load the session if the file exists, otherwise start from the scene file."""
        scene_dir = os.path.dirname(os.path.abspath(scene_path))
        if session_path and os.path.exists(session_path):
            with open(session_path, encoding="utf-8") as f:
                data = json.load(f)
            return cls(validate_scene(data["scene"]), scene_dir, data.get("preference"), data.get("history"))
        return cls(load_scene(scene_path), scene_dir)

    def save(self, session_path):
        tmp = f"{session_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"scene": self.scene, "preference": self.preference, "history": self.history}, f, indent=2)
        os.replace(tmp, session_path)  # atomic: never leaves a half-written session

    def update(self, changes: dict) -> dict:
        """Apply structured changes; every field not mentioned is retained. Returns what changed."""
        new = copy.deepcopy(self.scene)
        changed = {}
        if changes.get("use_case"):
            other = load_scene(resolve_case(changes["use_case"], self.scene_dir))
            if changes.get("use_case_scope", "obstacles") == "scene":
                new = copy.deepcopy(other)
                changed["scene"] = other["id"]
            else:
                new["obstacles"], new["id"] = copy.deepcopy(other["obstacles"]), other["id"]
                changed["obstacles"] = [o["id"] for o in other["obstacles"]]
        for key in ("start", "goal", "max_altitude", "max_distance", "clearance"):
            if changes.get(key) is not None:
                new[key] = changes[key]
                changed[key] = changes[key]
        validate_scene(new)  # raises ValueError on bad values; state untouched
        count = changes.get("box_count")
        if count is not None:
            if count != len(new["obstacles"]):  # a scene that already has that many keeps its own
                new["obstacles"] = make_boxes(new, count)
                new["id"] = f"{len(new['obstacles'])} boxes"
            changed["box_count"] = len(new["obstacles"])
        pref = changes.get("preference")
        if pref is not None:
            if pref not in ("shortest", "clearance"):
                raise ValueError("preference must be 'shortest' or 'clearance'")
            changed["preference"] = pref
            self.preference = pref
        self.scene = new
        return changed

    def constraints_applied(self) -> dict:
        s = self.scene
        return {"start": s["start"], "goal": s["goal"], "max_altitude": s["max_altitude"],
                "max_distance": s["max_distance"], "clearance": s["clearance"],
                "obstacle_ids": [o["id"] for o in s["obstacles"]]}
