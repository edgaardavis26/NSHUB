"""Persistent custom mission definitions built via HUD '+ Misi' without editing code."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

CUSTOM_MISSIONS_FILENAME = "custom_missions.json"
VALID_CUSTOM_CATEGORIES: tuple[str, ...] = (
    "grade_a",
    "grade_b",
    "grade_c",
    "special",
    "tp",
    "daily",
    "hunting_house",
    "event",
)


@dataclass(frozen=True)
class CustomMissionSpec:
    """User-defined Ninja Saga mission entry runnable via generic menu/walk/script."""

    key: str
    label: str
    category: str = "grade_a"
    page: int = 1
    row: int = 1
    has_forest_walk: bool = True
    combat_script_file: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "label": self.label,
            "category": self.category,
            "page": int(self.page),
            "row": int(self.row),
            "has_forest_walk": bool(self.has_forest_walk),
            "combat_script_file": str(self.combat_script_file or ""),
        }


def make_custom_mission_key(label: str) -> str:
    """Convert display label into a stable 'custom_<slug>' key."""
    slug = re.sub(r"[^a-z0-9]+", "_", (label or "").strip().lower()).strip("_")
    if not slug:
        slug = "misi_baru"
    if not slug.startswith("custom_"):
        slug = f"custom_{slug}"
    return slug[:48]


def _normalize_spec(raw: dict[str, object]) -> CustomMissionSpec | None:
    label = str(raw.get("label") or "").strip()
    key = str(raw.get("key") or "").strip()
    if not label and not key:
        return None
    if not key:
        key = make_custom_mission_key(label)
    if not key.startswith(("custom_", "cat_")):
        key = make_custom_mission_key(key)
    cat = str(raw.get("category") or "grade_a").strip().lower()
    if cat not in VALID_CUSTOM_CATEGORIES:
        cat = "grade_a"
    page = max(1, min(15, int(raw.get("page") or 1)))
    row = max(1, min(6, int(raw.get("row") or 1)))
    walk = bool(raw.get("has_forest_walk", True))
    script_f = str(raw.get("combat_script_file") or "").strip()
    return CustomMissionSpec(
        key=key,
        label=label or key,
        category=cat,
        page=page,
        row=row,
        has_forest_walk=walk,
        combat_script_file=script_f,
    )


def load_custom_missions(base_dir: Path | None) -> list[CustomMissionSpec]:
    """Load saved custom missions from custom_missions.json inside base_dir."""
    if base_dir is None:
        return []
    path = Path(base_dir) / CUSTOM_MISSIONS_FILENAME
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    items = raw.get("missions") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    out: list[CustomMissionSpec] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        spec = _normalize_spec(item)
        if spec is not None and spec.key not in seen:
            seen.add(spec.key)
            out.append(spec)
    return out


def _write_custom_missions(base_dir: Path, specs: list[CustomMissionSpec]) -> None:
    path = Path(base_dir) / CUSTOM_MISSIONS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "missions": [s.to_dict() for s in specs]}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_custom_mission(base_dir: Path, spec: CustomMissionSpec) -> list[CustomMissionSpec]:
    """Insert or update a CustomMissionSpec in custom_missions.json and return full list."""
    base_dir = Path(base_dir)
    norm = _normalize_spec(spec.to_dict())
    if norm is None:
        return load_custom_missions(base_dir)
    cur = [s for s in load_custom_missions(base_dir) if s.key != norm.key]
    cur.append(norm)
    _write_custom_missions(base_dir, cur)
    return cur


def delete_custom_mission(base_dir: Path, key: str) -> list[CustomMissionSpec]:
    """Remove a CustomMissionSpec by key and return remaining missions."""
    base_dir = Path(base_dir)
    cur = [s for s in load_custom_missions(base_dir) if s.key != key]
    _write_custom_missions(base_dir, cur)
    return cur
