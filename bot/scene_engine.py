"""Active Scene Fingerprinter, Click-Transition Graph, & Cross-PC Self-Calibrating Engine.

Learns game screens (scene clusters), `Scene + Click -> Next Scene` transitions, dead-click pruning,
mission archetypes (fusing live observations with SWF blueprints), and cross-PC local template
self-healing persisted safely per machine in `nshub_scene_graph.json`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any, Sequence

import cv2
import numpy as np

from bot.village_popups import estimate_village_canvas_bounds
from bot.vision import is_valid_local_template_override

SCENE_GRAPH_FILENAME = "nshub_scene_graph.json"
TEMPLATES_LOCAL_DIRNAME = "templates_local"
MAX_STORED_SCENES = 160
MAX_STORED_TRANSITIONS = 320

SELF_HEAL_EXCLUDED_PREFIXES: tuple[str, ...] = ("npc_", "enemy_", "slot_", "char_slot_", "btn_grade_")
SELF_HEAL_EXCLUDED_EXACT: frozenset[str] = frozenset(
    {
        "btn_hunting_house",
        "btn_event_turkey",
        "btn_eudemon_garden",
        "btn_exam_senior_tutor",
    }
)

_VILLAGE_FORBIDDEN_ACTION_EXACT: frozenset[str] = frozenset(
    {
        "generic_forest_walk",
        "kekkai_walk_search",
        "kekkai_signpost",
    }
)
_VILLAGE_FORBIDDEN_ACTION_PREFIXES: tuple[str, ...] = (
    "npc_",
    "kekkai_",
    "card_",
    "seal_",
    "target_",
    "weight_",
    "arrow_",
    "click_npc_",
    "click_lw_",
    "click_temple_",
)

_UNSAFE_RECOVERY_EXACT: frozenset[str] = frozenset(
    {
        "popup_captcha",
        "popup_defeat",
        "btn_token_ok",
        "btn_heart_plus",
        "btn_attack",
        "btn_charge",
        "btn_dodge",
        "btn_class_sensor",
        "btn_class_offense",
        "btn_jutsu_purple",
        "btn_win_close",
        "post_mission_share_close",
        "village_popup_close_x",
        "btn_jutsu_close",
        "btn_mission_back",
        "card_click_start",
        "card_click_card",
    }
)


def _is_safe_recovery_action(action_name: str, *, scene_type: str = "") -> bool:
    low = str(action_name or "").strip().lower()
    if not low or low in _UNSAFE_RECOVERY_EXACT:
        return False
    if low.startswith(("slot_", "btn_jutsu_", "enemy_", "popup_", "seal_", "card_", "village_popup_close")):
        return False
    st = str(scene_type or "").strip().lower()
    if st == "village" or st.startswith("village#"):
        if low in _VILLAGE_FORBIDDEN_ACTION_EXACT or low.startswith(_VILLAGE_FORBIDDEN_ACTION_PREFIXES):
            return False
    return True


def _hamming_hex(hex_a: str, hex_b: str) -> int:
    if not hex_a or not hex_b or len(hex_a) != len(hex_b):
        return 999
    try:
        return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()
    except ValueError:
        return 999


@dataclass(frozen=True)
class SceneFingerprint:
    """Compact visual + semantic fingerprint for one observed Ninja Saga screen."""

    scene_type: str
    dhash_hex: str
    color_sig: tuple[int, ...]
    cluster_id: str = ""


@dataclass(frozen=True)
class SceneActionSuggestion:
    """High-confidence learned recovery click suggestion for an observed scene."""

    scene_id: str
    action_name: str
    rel_x: float
    rel_y: float
    confidence: float
    successes: int
    attempts: int


def compute_scene_fingerprint(
    frame_bgr: np.ndarray,
    *,
    scene_type: str = "unknown",
    stage_rect: tuple[int, int, int, int] | None = None,
) -> SceneFingerprint:
    """Compute a resolution-independent 96-bit 12x8 stage dHash and 12-value color grid signature."""
    norm_type = str(scene_type or "unknown").strip().lower() or "unknown"
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 32 or frame_bgr.shape[1] < 32:
        return SceneFingerprint(scene_type=norm_type, dhash_hex="0" * 24, color_sig=(0,) * 12)

    cx0, cy0, cw, ch = estimate_village_canvas_bounds(frame_bgr, stage_rect=stage_rect)
    roi = frame_bgr[cy0 : cy0 + ch, cx0 : cx0 + cw]
    if roi.size == 0:
        roi = frame_bgr

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (13, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    dhash_hex = f"{bits:024x}"

    tiny_bgr = cv2.resize(roi, (2, 2), interpolation=cv2.INTER_AREA)
    color_sig = tuple(int(v) for v in tiny_bgr.flatten())
    return SceneFingerprint(scene_type=norm_type, dhash_hex=dhash_hex, color_sig=color_sig)


def compute_pc_fingerprint(
    monitors: Sequence[Any] | None = None,
    browser_hint: str = "",
) -> str:
    """Compute a short deterministic machine fingerprint (hostname + OS + monitors + mode)."""
    try:
        host = socket.gethostname().strip().lower()
    except Exception:
        host = "unknown"
    mon_desc = ""
    if monitors:
        dims: list[tuple[int, int]] = []
        for m in monitors:
            w = getattr(m, "width", None)
            h = getattr(m, "height", None)
            if w is not None and h is not None:
                dims.append((int(w), int(h)))
        dims.sort()
        mon_desc = ",".join(f"{w}x{h}" for w, h in dims)
    raw = f"{host}|{sys.platform}|{mon_desc}|{str(browser_hint or '').strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


class ActiveSceneEngine:
    """Persistent scene clusterer, click transition graph, mission classifier & template auto-healer."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir: Path | None = Path(base_dir) if base_dir is not None else None
        self.scenes: dict[str, dict[str, Any]] = {}
        self.transitions: dict[str, dict[str, Any]] = {}
        self.mission_profiles: dict[str, dict[str, Any]] = {}
        self.healed_templates: list[str] = []
        self.pc_calibration: dict[str, Any] = {
            "last_stage_w": 0,
            "last_stage_h": 0,
            "detected_scale": 1.0,
            "pc_fingerprint": "",
        }
        self._pending_click: dict[str, Any] | None = None
        self._last_healed_live: tuple[str, np.ndarray] | None = None
        self._dirty: bool = False
        self._last_flush_at: float = 0.0
        self.load()

    def graph_path(self) -> Path | None:
        if self.base_dir is None:
            return None
        return self.base_dir / SCENE_GRAPH_FILENAME

    def load(self) -> None:
        path = self.graph_path()
        if path is None or not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        if isinstance(raw.get("scenes"), dict):
            self.scenes = dict(raw["scenes"])
        if isinstance(raw.get("transitions"), dict):
            self.transitions = dict(raw["transitions"])
        if isinstance(raw.get("mission_profiles"), dict):
            self.mission_profiles = dict(raw["mission_profiles"])
        if isinstance(raw.get("healed_templates"), list):
            self.healed_templates = [str(x) for x in raw["healed_templates"] if str(x).strip()]
        if isinstance(raw.get("pc_calibration"), dict):
            self.pc_calibration.update(raw["pc_calibration"])

        # Auto-purge legacy poisoned Village transitions (e.g. generic_forest_walk clicking Clan)
        # and drifted/corrupt templates_local overrides that fail strict validation against canonical templates.
        purged = False
        for tk in list(self.transitions.keys()):
            entry = self.transitions.get(tk) or {}
            from_id = str(entry.get("from_scene") or "")
            act_name = str(entry.get("action_name") or "")
            if from_id.startswith("village#") and not _is_safe_recovery_action(act_name, scene_type="village"):
                del self.transitions[tk]
                purged = True
        if self.base_dir is not None:
            local_dir = self.base_dir / TEMPLATES_LOCAL_DIRNAME
            if local_dir.is_dir():
                for local_png in list(local_dir.glob("*.png")):
                    tname = local_png.stem
                    drop = tname in SELF_HEAL_EXCLUDED_EXACT or tname.startswith(SELF_HEAL_EXCLUDED_PREFIXES)
                    if not drop:
                        orig_png = self.base_dir / "templates" / local_png.name
                        if orig_png.is_file():
                            loc_raw = cv2.imread(str(local_png), cv2.IMREAD_UNCHANGED)
                            orig_raw = cv2.imread(str(orig_png), cv2.IMREAD_UNCHANGED)
                            if not is_valid_local_template_override(loc_raw, orig_raw, min_ncc=0.84):
                                drop = True
                    if drop:
                        try:
                            local_png.unlink()
                            purged = True
                        except OSError:
                            pass
                        if tname in self.healed_templates:
                            self.healed_templates = [x for x in self.healed_templates if x != tname]
        if purged:
            self._mark_dirty(flush_now=True)

    def _prune_if_needed(self) -> None:
        if len(self.scenes) > MAX_STORED_SCENES:
            ordered = sorted(
                self.scenes.items(),
                key=lambda kv: (float(kv[1].get("last_seen", 0.0)), int(kv[1].get("seen_count", 0))),
                reverse=True,
            )[:MAX_STORED_SCENES]
            keep_ids = {k for k, _ in ordered}
            self.scenes = dict(ordered)
            self.transitions = {
                tk: tv
                for tk, tv in self.transitions.items()
                if str(tv.get("from_scene") or "") in keep_ids
            }
        if len(self.transitions) > MAX_STORED_TRANSITIONS:
            ordered_t = sorted(
                self.transitions.items(),
                key=lambda kv: (
                    int(kv[1].get("successes", 0)),
                    int(kv[1].get("attempts", 0)),
                    float(kv[1].get("last_at", 0.0)),
                ),
                reverse=True,
            )[:MAX_STORED_TRANSITIONS]
            self.transitions = dict(ordered_t)

    def flush(self, *, force: bool = False) -> None:
        if not self._dirty and not force:
            return
        path = self.graph_path()
        if path is None:
            self._dirty = False
            return
        self._prune_if_needed()
        payload = {
            "version": 1,
            "scenes": self.scenes,
            "transitions": self.transitions,
            "mission_profiles": self.mission_profiles,
            "healed_templates": self.healed_templates,
            "pc_calibration": self.pc_calibration,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, path)
            self._dirty = False
            self._last_flush_at = time.monotonic()
        except OSError:
            pass

    def _mark_dirty(self, *, flush_now: bool = False) -> None:
        self._dirty = True
        if flush_now or (time.monotonic() - self._last_flush_at) >= 8.0:
            self.flush(force=flush_now)

    def update_pc_calibration(
        self,
        *,
        stage_w: int = 0,
        stage_h: int = 0,
        detected_scale: float | None = None,
    ) -> None:
        changed = False
        if stage_w > 0 and self.pc_calibration.get("last_stage_w") != int(stage_w):
            self.pc_calibration["last_stage_w"] = int(stage_w)
            changed = True
        if stage_h > 0 and self.pc_calibration.get("last_stage_h") != int(stage_h):
            self.pc_calibration["last_stage_h"] = int(stage_h)
            changed = True
        if detected_scale is not None and abs(float(self.pc_calibration.get("detected_scale", 1.0)) - float(detected_scale)) > 0.01:
            self.pc_calibration["detected_scale"] = round(float(detected_scale), 3)
            changed = True
        if changed:
            self._mark_dirty()

    def ensure_pc_environment(self, pc_fingerprint: str) -> bool:
        """Detect PC switch and reset PC-specific calibration/healed templates cleanly.

        Returns True when a previous different PC fingerprint was replaced.
        """
        fp = str(pc_fingerprint or "").strip()
        if not fp:
            return False
        prev = str(self.pc_calibration.get("pc_fingerprint") or "").strip()
        if not prev:
            self.pc_calibration["pc_fingerprint"] = fp
            self._mark_dirty()
            return False
        if prev != fp:
            self.pc_calibration["last_stage_w"] = 0
            self.pc_calibration["last_stage_h"] = 0
            self.pc_calibration["detected_scale"] = 1.0
            self.pc_calibration["pc_fingerprint"] = fp
            self.healed_templates.clear()
            if self.base_dir is not None:
                local_dir = self.base_dir / TEMPLATES_LOCAL_DIRNAME
                if local_dir.is_dir():
                    for stale_png in local_dir.glob("*.png"):
                        try:
                            stale_png.unlink()
                        except OSError:
                            pass
            self._mark_dirty(flush_now=True)
            return True
        return False

    def pop_last_healed_template(self) -> tuple[str, np.ndarray] | None:
        """Consume and return the most recent confirmed local self-healed template crop, if any."""
        item = self._last_healed_live
        self._last_healed_live = None
        return item

    def _save_healed_template(
        self,
        tmpl_name: str,
        crop_bgr: np.ndarray,
        *,
        canonical_size: tuple[int, int] | None = None,
    ) -> np.ndarray | None:
        if self.base_dir is None or crop_bgr is None or crop_bgr.size == 0:
            return None
        if tmpl_name.startswith(SELF_HEAL_EXCLUDED_PREFIXES) or tmpl_name in SELF_HEAL_EXCLUDED_EXACT:
            return None
        norm_crop = crop_bgr
        if canonical_size is not None and len(canonical_size) == 2:
            cw, ch = int(canonical_size[0]), int(canonical_size[1])
            if cw >= 8 and ch >= 8 and norm_crop.shape[:2] != (ch, cw):
                interp = (
                    cv2.INTER_AREA
                    if (cw < norm_crop.shape[1] or ch < norm_crop.shape[0])
                    else cv2.INTER_CUBIC
                )
                norm_crop = cv2.resize(norm_crop, (cw, ch), interpolation=interp)
        orig_path = self.base_dir / "templates" / f"{tmpl_name}.png"
        if orig_path.is_file():
            orig_raw = cv2.imread(str(orig_path), cv2.IMREAD_UNCHANGED)
            if orig_raw is not None and not is_valid_local_template_override(norm_crop, orig_raw, min_ncc=0.84):
                return None
        local_dir = self.base_dir / TEMPLATES_LOCAL_DIRNAME
        try:
            local_dir.mkdir(parents=True, exist_ok=True)
            out_path = local_dir / f"{tmpl_name}.png"
            tmp_path = local_dir / f"{tmpl_name}.tmp.png"
            if not cv2.imwrite(str(tmp_path), norm_crop):
                return None
            os.replace(tmp_path, out_path)
            if tmpl_name not in self.healed_templates:
                self.healed_templates.append(tmpl_name)
            self._mark_dirty(flush_now=True)
            return norm_crop
        except OSError:
            return None

    def _match_or_create_cluster(
        self,
        fp: SceneFingerprint,
        *,
        mission_mode: str,
        now_ts: float,
    ) -> str:
        best_id = ""
        best_dist = 999
        for cid, entry in self.scenes.items():
            if str(entry.get("scene_type") or "") != fp.scene_type:
                continue
            dist = _hamming_hex(fp.dhash_hex, str(entry.get("dhash_hex") or ""))
            if dist <= 14 and dist < best_dist:
                best_dist = dist
                best_id = cid

        if not best_id:
            candidate_id = f"{fp.scene_type}#{fp.dhash_hex[:6]}"
            suffix = 1
            while candidate_id in self.scenes:
                candidate_id = f"{fp.scene_type}#{fp.dhash_hex[:6]}_{suffix}"
                suffix += 1
            best_id = candidate_id
            self.scenes[best_id] = {
                "scene_type": fp.scene_type,
                "dhash_hex": fp.dhash_hex,
                "color_sig": list(fp.color_sig),
                "seen_count": 1,
                "last_seen": round(now_ts, 2),
                "missions": [mission_mode] if mission_mode else [],
            }
            self._mark_dirty()
            return best_id

        entry = self.scenes[best_id]
        entry["seen_count"] = int(entry.get("seen_count", 0)) + 1
        entry["last_seen"] = round(now_ts, 2)
        if mission_mode:
            missions = list(entry.get("missions") or ())
            if mission_mode not in missions:
                missions.append(mission_mode)
                entry["missions"] = missions[-20:]
        self._mark_dirty()
        return best_id

    def _record_mission_observation(
        self,
        mission_mode: str,
        scene_type: str,
        *,
        blueprint_kind: str = "",
    ) -> None:
        m_key = str(mission_mode or "").strip()
        if not m_key:
            return
        prof = self.mission_profiles.setdefault(
            m_key,
            {
                "runs": 0,
                "observed_scene_types": [],
                "archetype": "unknown",
                "has_walk": False,
                "has_battle": False,
                "has_seal": False,
                "has_card": False,
                "has_dialog": False,
            },
        )
        obs = list(prof.get("observed_scene_types") or ())
        if scene_type and scene_type != "unknown" and scene_type not in obs:
            obs.append(scene_type)
            prof["observed_scene_types"] = obs[-16:]
        if scene_type == "map_walk":
            prof["has_walk"] = True
        elif scene_type == "battle":
            prof["has_battle"] = True
        elif scene_type == "minigame_seal":
            prof["has_seal"] = True
        elif scene_type == "minigame_card":
            prof["has_card"] = True
        elif scene_type == "story_dialog":
            prof["has_dialog"] = True
        if blueprint_kind and not prof.get("blueprint_kind"):
            prof["blueprint_kind"] = str(blueprint_kind).strip().lower()
        prof["archetype"] = self.classify_mission_archetype(m_key, blueprint_kind=blueprint_kind)

    def note_mission_completed(self, mission_mode: str, *, blueprint_kind: str = "") -> None:
        m_key = str(mission_mode or "").strip()
        if not m_key:
            return
        prof = self.mission_profiles.setdefault(
            m_key,
            {
                "runs": 0,
                "observed_scene_types": [],
                "archetype": "unknown",
                "has_walk": False,
                "has_battle": False,
                "has_seal": False,
                "has_card": False,
                "has_dialog": False,
            },
        )
        prof["runs"] = int(prof.get("runs", 0)) + 1
        if blueprint_kind:
            prof["blueprint_kind"] = str(blueprint_kind).strip().lower()
        prof["archetype"] = self.classify_mission_archetype(m_key, blueprint_kind=blueprint_kind)
        self._mark_dirty(flush_now=True)

    def classify_mission_archetype(self, mission_mode: str, *, blueprint_kind: str = "") -> str:
        m_key = str(mission_mode or "").strip()
        prof = self.mission_profiles.get(m_key, {})
        bp = str(blueprint_kind or prof.get("blueprint_kind") or "").strip().lower()
        has_seal = bool(prof.get("has_seal")) or ("seal" in bp or "kekkai" in bp)
        has_card = bool(prof.get("has_card")) or ("minigame" in bp or "card" in bp or "memory" in bp or "quiz" in bp)
        has_walk = bool(prof.get("has_walk")) or ("walk" in bp)
        has_battle = bool(prof.get("has_battle")) or ("battle" in bp or "boss" in bp)
        has_dialog = bool(prof.get("has_dialog")) or ("story" in bp)

        if has_seal:
            return "kekkai_seal"
        if has_card and not has_battle:
            return "tp_card_minigame"
        if has_walk and has_battle:
            return "walk_and_battle"
        if has_battle and not has_walk:
            return "boss_rush"
        if has_dialog and not has_battle and not has_card:
            return "dialog_story"
        if has_battle or has_walk or has_card:
            return "hybrid"
        return "unknown"

    def observe_scene(
        self,
        frame_bgr: np.ndarray,
        *,
        scene_type: str = "unknown",
        mission_mode: str = "",
        stage_rect: tuple[int, int, int, int] | None = None,
        now: float | None = None,
        blueprint_kind: str = "",
    ) -> SceneFingerprint:
        """Fingerprint the current screen, update scene clusters, and resolve any pending click transition."""
        now_ts = time.monotonic() if now is None else float(now)
        raw_fp = compute_scene_fingerprint(frame_bgr, scene_type=scene_type, stage_rect=stage_rect)
        cluster_id = self._match_or_create_cluster(raw_fp, mission_mode=mission_mode, now_ts=now_ts)
        fp = SceneFingerprint(
            scene_type=raw_fp.scene_type,
            dhash_hex=raw_fp.dhash_hex,
            color_sig=raw_fp.color_sig,
            cluster_id=cluster_id,
        )
        self._record_mission_observation(mission_mode, fp.scene_type, blueprint_kind=blueprint_kind)

        pending = self._pending_click
        if pending is not None:
            prev_scene = str(pending["from_scene"])
            prev_hash = str(pending["from_dhash"])
            elapsed = max(0.0, now_ts - float(pending["clicked_at"]))
            visual_dist = _hamming_hex(prev_hash, fp.dhash_hex)
            changed = (cluster_id != prev_scene) or (visual_dist >= 6)
            if changed:
                self._resolve_pending_transition(pending, to_scene=cluster_id, latency_sec=elapsed, success=True, now_ts=now_ts)
                self._pending_click = None
            elif elapsed >= 1.2:
                self._resolve_pending_transition(pending, to_scene=cluster_id, latency_sec=elapsed, success=False, now_ts=now_ts)
                self._pending_click = None

        return fp

    def _resolve_pending_transition(
        self,
        pending: dict[str, Any],
        *,
        to_scene: str,
        latency_sec: float,
        success: bool,
        now_ts: float,
    ) -> None:
        from_scene = str(pending["from_scene"])
        action_name = str(pending["action_name"])
        t_key = f"{from_scene}|{action_name}"
        entry = self.transitions.get(t_key)
        if entry is None:
            entry = {
                "from_scene": from_scene,
                "action_name": action_name,
                "rel_x": round(float(pending["rel_x"]), 4),
                "rel_y": round(float(pending["rel_y"]), 4),
                "attempts": 0,
                "successes": 0,
                "dead_clicks": 0,
                "to_scenes": {},
                "ema_latency_sec": 0.0,
                "mission_modes": [],
                "last_at": round(now_ts, 2),
            }
            self.transitions[t_key] = entry

        entry["attempts"] = int(entry.get("attempts", 0)) + 1
        entry["last_at"] = round(now_ts, 2)
        alpha = 0.30
        prev_rx = float(entry.get("rel_x", pending["rel_x"]))
        prev_ry = float(entry.get("rel_y", pending["rel_y"]))
        entry["rel_x"] = round(prev_rx * (1.0 - alpha) + float(pending["rel_x"]) * alpha, 4)
        entry["rel_y"] = round(prev_ry * (1.0 - alpha) + float(pending["rel_y"]) * alpha, 4)
        m_mode = str(pending.get("mission_mode") or "").strip()
        if m_mode:
            modes = list(entry.get("mission_modes") or ())
            if m_mode not in modes:
                modes.append(m_mode)
                entry["mission_modes"] = modes[-16:]

        if success:
            entry["successes"] = int(entry.get("successes", 0)) + 1
            entry["dead_clicks"] = 0
            to_map = dict(entry.get("to_scenes") or {})
            to_map[to_scene] = int(to_map.get(to_scene, 0)) + 1
            entry["to_scenes"] = to_map
            prev_lat = float(entry.get("ema_latency_sec", 0.0))
            entry["ema_latency_sec"] = round(
                latency_sec if prev_lat <= 0.0 else (prev_lat * 0.70 + latency_sec * 0.30),
                3,
            )
            heal = pending.get("heal_candidate")
            if isinstance(heal, tuple) and len(heal) in (2, 3):
                tmpl_name = heal[0]
                crop_bgr = heal[1]
                can_size = heal[2] if len(heal) == 3 else None
                if isinstance(tmpl_name, str) and isinstance(crop_bgr, np.ndarray):
                    saved_crop = self._save_healed_template(
                        tmpl_name,
                        crop_bgr,
                        canonical_size=can_size,
                    )
                    if saved_crop is not None:
                        self._last_healed_live = (tmpl_name, saved_crop)
        else:
            entry["dead_clicks"] = int(entry.get("dead_clicks", 0)) + 1

        self._mark_dirty()

    def record_click(
        self,
        scene_fp: SceneFingerprint,
        action_name: str,
        click_pt: tuple[int, int],
        *,
        stage_rect: tuple[int, int, int, int],
        mission_mode: str = "",
        now: float | None = None,
        heal_candidate: tuple[str, np.ndarray] | tuple[str, np.ndarray, tuple[int, int]] | None = None,
    ) -> None:
        """Record an executed click with stage-normalized relative coordinates for transition verification."""
        if not scene_fp.cluster_id or not action_name:
            return
        if (
            scene_fp.scene_type == "village" or scene_fp.cluster_id.startswith("village#")
        ) and not _is_safe_recovery_action(action_name, scene_type="village"):
            return
        sx0, sy0, sw, sh = stage_rect
        rx = max(0.0, min(1.0, (float(click_pt[0]) - float(sx0)) / float(max(1, sw))))
        ry = max(0.0, min(1.0, (float(click_pt[1]) - float(sy0)) / float(max(1, sh))))
        now_ts = time.monotonic() if now is None else float(now)
        self._pending_click = {
            "from_scene": scene_fp.cluster_id,
            "from_dhash": scene_fp.dhash_hex,
            "action_name": str(action_name),
            "rel_x": rx,
            "rel_y": ry,
            "mission_mode": str(mission_mode or ""),
            "clicked_at": now_ts,
            "heal_candidate": heal_candidate,
        }

    def is_action_dead(self, scene_id: str, action_name: str) -> bool:
        """Return True if an action repeatedly failed to cause any scene change from `scene_id`."""
        entry = self.transitions.get(f"{scene_id}|{action_name}")
        if not entry:
            return False
        return int(entry.get("dead_clicks", 0)) >= 4 and int(entry.get("successes", 0)) == 0

    def suggest_recovery_action(
        self,
        scene_fp: SceneFingerprint,
        *,
        stage_rect: tuple[int, int, int, int],
        mission_mode: str = "",
        ox: int = 0,
        oy: int = 0,
    ) -> tuple[SceneActionSuggestion, tuple[int, int]] | None:
        """Return highest-confidence learned click for a scene cluster mapped into current screen coords."""
        candidate_scenes: list[tuple[str, float]] = []
        if scene_fp.cluster_id:
            candidate_scenes.append((scene_fp.cluster_id, 1.0))

        for cid, s_entry in self.scenes.items():
            if cid == scene_fp.cluster_id:
                continue
            dist = _hamming_hex(scene_fp.dhash_hex, str(s_entry.get("dhash_hex") or ""))
            if dist <= 12:
                similarity_bonus = max(0.60, 1.0 - (dist / 20.0))
                candidate_scenes.append((cid, similarity_bonus))

        scene_weights = dict(candidate_scenes)
        if not scene_weights:
            return None

        best_scored: tuple[float, SceneActionSuggestion] | None = None
        for entry in self.transitions.values():
            from_id = str(entry.get("from_scene") or "")
            if from_id not in scene_weights:
                continue
            act_name = str(entry.get("action_name") or "")
            eff_scene_type = scene_fp.scene_type or (from_id.split("#", 1)[0] if "#" in from_id else "")
            if not _is_safe_recovery_action(act_name, scene_type=eff_scene_type):
                continue
            if eff_scene_type == "village" or from_id.startswith("village#"):
                if not _is_safe_recovery_action(act_name, scene_type="village"):
                    continue
                # On Village, never replay another mission's click across unrelated mission modes!
                recorded_modes = entry.get("mission_modes") or ()
                if mission_mode and recorded_modes and mission_mode not in recorded_modes:
                    continue
            attempts = int(entry.get("attempts", 0))
            successes = int(entry.get("successes", 0))
            dead_clicks = int(entry.get("dead_clicks", 0))
            if successes < 2 or dead_clicks >= 3 or attempts <= 0:
                continue
            rate = float(successes) / float(attempts)
            if rate < 0.60:
                continue
            mode_bonus = 1.15 if (mission_mode and mission_mode in (entry.get("mission_modes") or ())) else 1.0
            conf = rate * scene_weights[from_id]
            score = conf * min(5.0, 1.0 + successes * 0.35) * mode_bonus
            sug = SceneActionSuggestion(
                scene_id=from_id,
                action_name=act_name,
                rel_x=float(entry.get("rel_x", 0.5)),
                rel_y=float(entry.get("rel_y", 0.5)),
                confidence=min(1.0, conf),
                successes=successes,
                attempts=attempts,
            )
            if best_scored is None or score > best_scored[0]:
                best_scored = (score, sug)

        if best_scored is None:
            return None
        sug = best_scored[1]
        sx0, sy0, sw, sh = stage_rect
        px = ox + int(round(sx0 + sug.rel_x * sw))
        py = oy + int(round(sy0 + sug.rel_y * sh))
        return sug, (px, py)

    def format_scene_summary(self, mission_mode: str = "") -> str:
        """Return compact 1-line scene-learning status for the HUD."""
        n_scenes = len(self.scenes)
        ok_trans = sum(1 for v in self.transitions.values() if int(v.get("successes", 0)) > 0)
        arch = self.classify_mission_archetype(mission_mode) if mission_mode else "unknown"
        arch_part = f" · Tipe:{arch}" if arch != "unknown" else ""
        heal_part = f" · Heal:{len(self.healed_templates)}" if self.healed_templates else ""
        return f"SceneGraph: {n_scenes} layar / {ok_trans} transisi{arch_part}{heal_part}"

    def format_scene_report(self) -> str:
        """Return detailed Discord/telemetry summary of learned scenes & mission archetypes."""
        n_scenes = len(self.scenes)
        n_trans = len(self.transitions)
        ok_trans = sum(1 for v in self.transitions.values() if int(v.get("successes", 0)) > 0)
        lines: list[str] = [
            f"🌐 **SceneEngine:** `{n_scenes}` layar unik | `{ok_trans}/{n_trans}` transisi terverifikasi | Skala PC `{self.pc_calibration.get('detected_scale', 1.0)}x`"
        ]
        if self.mission_profiles:
            m_items = [
                f"`{mk}`→`{mp.get('archetype', '?')}`"
                for mk, mp in sorted(self.mission_profiles.items())[:5]
                if str(mp.get("archetype", "unknown")) != "unknown"
            ]
            if m_items:
                lines.append("🧭 **Tipe Misi Terdeteksi:** " + ", ".join(m_items))
        if self.healed_templates:
            lines.append("🩹 **Scene Auto-Healed:** " + ", ".join(f"`{t}`" for t in self.healed_templates[:6]))
        return "\n".join(lines)
