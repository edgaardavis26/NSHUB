"""Live Record & Learn engine: watches manual player runs to classify mission logic & replay new scenes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import logging
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from bot.card_minigame import detect_scroll_card_board, is_pair_card_board_visible
from bot.scene_engine import compute_scene_fingerprint
from bot.seal_minigame import detect_kekkai_seal_board, is_kekkai_seals_hud_visible
from bot.target_minigame import is_christmas_santa_arena, is_wolf_defense_arena

logger = logging.getLogger(__name__)

LEARNED_MISSIONS_REL = "data/learned_missions.json"
LEARNED_PATCHES_REL = "data/learned_patches"
SHADOW_DEBUG_REL = "debug/shadow_teach"


@dataclass
class LearnedMissionProfile:
    """Compiled mission logic & visual click playbook learned from user demonstrations."""

    mission_mode: str
    label: str
    archetype: str = "custom_guided"
    has_battle: bool = False
    has_forest_walk: bool = False
    has_cutscene: bool = False
    detected_minigame: str = ""
    walk_hotspots: list[tuple[float, float]] = field(default_factory=list)
    playbook_steps: list[dict[str, Any]] = field(default_factory=list)
    clicks_recorded: int = 0
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["walk_hotspots"] = [[round(float(x), 4), round(float(y), 4)] for x, y in self.walk_hotspots]
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LearnedMissionProfile":
        spots: list[tuple[float, float]] = []
        for item in data.get("walk_hotspots") or ():
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                spots.append((float(item[0]), float(item[1])))
        steps = [dict(s) for s in (data.get("playbook_steps") or ()) if isinstance(s, dict)]
        return cls(
            mission_mode=str(data.get("mission_mode") or "").strip(),
            label=str(data.get("label") or "").strip(),
            archetype=str(data.get("archetype") or "custom_guided").strip(),
            has_battle=bool(data.get("has_battle", False)),
            has_forest_walk=bool(data.get("has_forest_walk", False)),
            has_cutscene=bool(data.get("has_cutscene", False)),
            detected_minigame=str(data.get("detected_minigame") or "").strip(),
            walk_hotspots=spots,
            playbook_steps=steps,
            clicks_recorded=int(data.get("clicks_recorded") or 0),
            updated_at=str(data.get("updated_at") or "").strip(),
        )


def _safe_key(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(text or "").strip())
    return cleaned or "mission"


def _hamming_hex(hex_a: str, hex_b: str) -> int:
    if not hex_a or not hex_b or len(hex_a) != len(hex_b):
        return 64
    try:
        return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()
    except ValueError:
        return 64


class ShadowTeacher:
    """Passively records trusted player clicks via CDP and compiles reusable mission profiles."""

    def __init__(
        self,
        base_dir: Path | None = None,
        *,
        scene_engine: Any = None,
        brain: Any = None,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.scene_engine = scene_engine
        self.brain = brain

        self.enabled: bool = False
        self.session_id: str = ""
        self.mission_mode: str = ""
        self.mission_label: str = ""
        self.total_clicks_learned: int = 0

        self._prev_frame: np.ndarray | None = None
        self._prev_stage_rect: tuple[int, int, int, int] | None = None
        self._prev_scene_type: str = "unknown"
        self._session_clicks: list[dict[str, Any]] = []
        self._seen_battle: bool = False
        self._seen_walk: bool = False
        self._seen_cutscene: bool = False
        self._consecutive_map_walk_ticks: int = 0
        self._detected_minigame: str = ""
        self._session_walk_hotspots: list[tuple[float, float]] = []
        self._session_playbook: list[dict[str, Any]] = []
        self._patch_cache: dict[str, np.ndarray | None] = {}
        self.last_matched_step_idx: int = 0
        self.learned_profiles: dict[str, LearnedMissionProfile] = {}
        self._append_mode: bool = False
        self._step_idx_offset: int = 0

        if self.base_dir is not None:
            self._load_profiles()

    def _profiles_path(self) -> Path | None:
        return None if self.base_dir is None else (self.base_dir / LEARNED_MISSIONS_REL)

    def _load_profiles(self) -> None:
        path = self._profiles_path()
        if path is None or not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        items = raw.get("profiles") if isinstance(raw.get("profiles"), dict) else {}
        for k, v in items.items():
            if isinstance(v, dict):
                prof = LearnedMissionProfile.from_dict(v)
                if prof.mission_mode:
                    self.learned_profiles[prof.mission_mode] = prof
                elif k:
                    prof.mission_mode = str(k)
                    self.learned_profiles[prof.mission_mode] = prof

    def _save_profiles(self) -> None:
        path = self._profiles_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "profiles": {k: v.to_dict() for k, v in sorted(self.learned_profiles.items())},
            }
            path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            logger.debug("Gagal menyimpan learned_missions.json: %s", exc)

    def get_profile(self, mission_mode: str) -> LearnedMissionProfile | None:
        return self.learned_profiles.get(str(mission_mode or "").strip())

    def start_session(self, mission_mode: str = "", label: str = "", *, append: bool = False) -> str:
        """Start a new Record & Learn demonstration session (optionally appending to existing profile)."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = f"{_safe_key(mission_mode)}_{stamp}"
        self.mission_mode = str(mission_mode or "custom_mission").strip()
        self.mission_label = str(label or self.mission_mode).strip()
        self._append_mode = bool(append)
        existing = self.get_profile(self.mission_mode) if self._append_mode else None
        self._step_idx_offset = (
            max((int(s.get("step_idx") or 0) for s in existing.playbook_steps), default=0)
            if existing is not None
            else 0
        )
        self.enabled = True
        self._prev_frame = None
        self._prev_stage_rect = None
        self._prev_scene_type = "unknown"
        self._session_clicks = []
        self._seen_battle = False
        self._seen_walk = False
        self._seen_cutscene = False
        self._consecutive_map_walk_ticks = 0
        self._detected_minigame = ""
        self._session_walk_hotspots = []
        self._session_playbook = []
        mode_tag = "TAMBAH LANGKAH" if self._append_mode else "AKTIF"
        logger.info("Mode Belajar Manual %s untuk '%s' (sesi=%s).", mode_tag, self.mission_label, self.session_id)
        return self.session_id

    def _detect_minigame_kind(self, frame_bgr: np.ndarray, stage_rect: tuple[int, int, int, int] | None) -> str:
        if is_wolf_defense_arena(frame_bgr, stage_rect=stage_rect):
            return "wolf_defense"
        if is_christmas_santa_arena(frame_bgr, stage_rect=stage_rect):
            return "christmas_santa"
        if is_kekkai_seals_hud_visible(frame_bgr) or detect_kekkai_seal_board(frame_bgr) is not None:
            return "kekkai_seal"
        if detect_scroll_card_board(frame_bgr) is not None:
            return "scroll_cards"
        if is_pair_card_board_visible(frame_bgr, stage_rect=stage_rect):
            return "pair_cards"
        return ""

    def _note_scene_signals(self, frame_bgr: np.ndarray, scene_type: str, stage_rect: tuple[int, int, int, int] | None) -> None:
        st = str(scene_type or "").lower()
        if st == "battle":
            self._seen_battle = True
            self._consecutive_map_walk_ticks = 0
        elif st == "map_walk":
            self._consecutive_map_walk_ticks += 1
            if self._consecutive_map_walk_ticks >= 4:
                self._seen_walk = True
        else:
            self._consecutive_map_walk_ticks = 0
            if st == "cutscene":
                self._seen_cutscene = True
            elif st in ("minigame_target", "wolf_defense", "christmas_santa", "target_shooter") and not self._detected_minigame:
                mg_det = self._detect_minigame_kind(frame_bgr, stage_rect)
                self._detected_minigame = mg_det if mg_det in ("wolf_defense", "christmas_santa") else "wolf_defense"
            elif st in ("kekkai", "kekkai_seal") and not self._detected_minigame:
                self._detected_minigame = "kekkai_seal"
            elif st in ("card_matching", "scroll_cards", "pair_cards") and not self._detected_minigame:
                self._detected_minigame = st
        if not self._detected_minigame:
            mg = self._detect_minigame_kind(frame_bgr, stage_rect)
            if mg:
                self._detected_minigame = mg

    def _write_step_artifacts(
        self,
        pre_frame: np.ndarray,
        fx: int,
        fy: int,
        xf: float,
        yf: float,
        step_idx: int,
        mission_key: str,
    ) -> str:
        if self.base_dir is None:
            return ""
        sess_dir = self.base_dir / SHADOW_DEBUG_REL / (self.session_id or "default")
        patch_dir = self.base_dir / LEARNED_PATCHES_REL
        try:
            sess_dir.mkdir(parents=True, exist_ok=True)
            patch_dir.mkdir(parents=True, exist_ok=True)
            ann = pre_frame.copy()
            cv2.drawMarker(ann, (fx, fy), (0, 255, 80), markerType=cv2.MARKER_CROSS, markerSize=24, thickness=2)
            cv2.putText(
                ann,
                f"#{step_idx} ({xf:.2f},{yf:.2f})",
                (max(6, fx - 55), max(22, fy - 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 80),
                2,
                cv2.LINE_AA,
            )
            cv2.imwrite(str(sess_dir / f"step_{step_idx:03d}.jpg"), ann, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

            fh, fw = pre_frame.shape[:2]
            half = 40
            x0, x1 = max(0, fx - half), min(fw, fx + half)
            y0, y1 = max(0, fy - half), min(fh, fy + half)
            patch = pre_frame[y0:y1, x0:x1]
            if patch.size > 0 and patch.shape[0] >= 24 and patch.shape[1] >= 24:
                cv2.imwrite(str(sess_dir / f"step_{step_idx:03d}_crop.png"), patch)
                patch_rel = f"{LEARNED_PATCHES_REL}/{_safe_key(mission_key)}_step_{step_idx:03d}.png"
                cv2.imwrite(str(self.base_dir / patch_rel), patch)
                self._patch_cache.pop(patch_rel, None)
                return patch_rel
        except OSError as exc:
            logger.debug("Gagal menulis artifak ShadowTeacher: %s", exc)
        return ""

    def _flush_latest_session_json(self) -> None:
        if self.base_dir is None:
            return
        out = self.base_dir / SHADOW_DEBUG_REL / "latest_session.json"
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "session_id": self.session_id,
                "mission_mode": self.mission_mode,
                "mission_label": self.mission_label,
                "seen_battle": self._seen_battle,
                "seen_walk": self._seen_walk,
                "seen_cutscene": self._seen_cutscene,
                "detected_minigame": self._detected_minigame,
                "walk_hotspots": [[round(x, 4), round(y, 4)] for x, y in self._session_walk_hotspots],
                "steps": self._session_clicks[-60:],
            }
            out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def observe_tick(
        self,
        session: Any,
        frame_bgr: np.ndarray,
        ox: int,
        oy: int,
        *,
        mission_mode: str = "",
        stage_rect: tuple[int, int, int, int] | None = None,
        detected_scene_type: str = "unknown",
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Install passive DOM click hook if needed, drain user clicks, and record visual steps."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        ts = time.monotonic() if now is None else float(now)
        mode_key = str(mission_mode or self.mission_mode or "custom_mission").strip()
        if self.enabled:
            self._note_scene_signals(frame_bgr, detected_scene_type, stage_rect)

        install_fn = getattr(session, "install_manual_click_observer", None)
        drain_fn = getattr(session, "drain_manual_clicks", None)
        clicks: list[dict[str, Any]] = []
        if callable(install_fn):
            install_fn()
        if self.enabled and callable(drain_fn):
            clicks = drain_fn() or []

        pre_frame = self._prev_frame if self._prev_frame is not None else frame_bgr
        pre_stage = self._prev_stage_rect if self._prev_stage_rect is not None else stage_rect
        pre_scene_type = (
            self._prev_scene_type
            if self._prev_frame is not None
            else detected_scene_type
        )

        fh, fw = pre_frame.shape[:2]
        sx_scale = float(getattr(session, "_scale_x", 1.0) or 1.0)
        sy_scale = float(getattr(session, "_scale_y", 1.0) or 1.0)
        rx, ry, rw, rh = pre_stage if pre_stage is not None else (0, 0, fw, fh)
        rw = max(1, int(rw))
        rh = max(1, int(rh))

        recorded_now: list[dict[str, Any]] = []
        if self.enabled and clicks:
            if self.scene_engine is not None:
                fp = self.scene_engine.observe_scene(
                    pre_frame,
                    scene_type=pre_scene_type,
                    mission_mode=mode_key,
                    stage_rect=pre_stage,
                    now=ts,
                )
            else:
                fp = compute_scene_fingerprint(pre_frame, scene_type=pre_scene_type, stage_rect=pre_stage)

            for clk in clicks:
                cx_css = float(clk.get("x") or 0.0)
                cy_css = float(clk.get("y") or 0.0)
                px = int(round(cx_css * sx_scale))
                py = int(round(cy_css * sy_scale))
                fx = max(0, min(fw - 1, px - int(ox)))
                fy = max(0, min(fh - 1, py - int(oy)))
                xf = max(0.0, min(1.0, float(fx - rx) / float(rw)))
                yf = max(0.0, min(1.0, float(fy - ry) / float(rh)))

                step_idx = self._step_idx_offset + len(self._session_clicks) + 1
                self.total_clicks_learned += 1
                is_non_playbook = pre_scene_type in (
                    ("minigame_target", "minigame_card", "minigame_seal")
                    if self._append_mode
                    else ("battle", "minigame_target", "minigame_card", "minigame_seal")
                )
                is_walk_area = (
                    not is_non_playbook
                    and (
                        pre_scene_type == "map_walk"
                        or pre_scene_type
                        not in (
                            "village",
                            "mission_room",
                            "mission_confirm",
                            "victory",
                            "select_character",
                            "event_menu",
                            "cutscene",
                        )
                    )
                    and (0.04 <= xf <= 0.96 if pre_scene_type == "map_walk" else 0.06 <= xf <= 0.94)
                    and (0.18 <= yf <= 0.88 if pre_scene_type == "map_walk" else 0.22 <= yf <= 0.86)
                )
                if is_walk_area:
                    self._seen_walk = True
                    self._session_walk_hotspots.append((round(xf, 4), round(yf, 4)))
                    if len(self._session_walk_hotspots) > 12:
                        self._session_walk_hotspots = self._session_walk_hotspots[-12:]
                    if self.brain is not None:
                        self.brain.record_mission_walk_hotspot(mode_key, xf, yf)

                action_tag = f"manual_step_{step_idx}"
                if self.scene_engine is not None:
                    self.scene_engine.record_click(
                        fp,
                        action_tag,
                        (fx, fy),
                        stage_rect=(rx, ry, rw, rh),
                        mission_mode=mode_key,
                        now=ts,
                    )

                patch_rel = ""
                if not is_non_playbook:
                    crop_src = pre_frame
                    y0, y1 = max(0, fy - 40), min(fh, fy + 40)
                    x0, x1 = max(0, fx - 40), min(fw, fx + 40)
                    if (
                        float(pre_frame[y0:y1, x0:x1].std()) < 8.0
                        and float(frame_bgr[y0:y1, x0:x1].std()) >= 8.0
                    ):
                        crop_src = frame_bgr
                    patch_rel = self._write_step_artifacts(crop_src, fx, fy, xf, yf, step_idx, mode_key)

                step_rec = {
                    "step_idx": step_idx,
                    "scene_id": fp.cluster_id or fp.dhash_hex,
                    "dhash": fp.dhash_hex,
                    "scene_type": pre_scene_type,
                    "fx": fx,
                    "fy": fy,
                    "xf": round(xf, 4),
                    "yf": round(yf, 4),
                    "patch_file": patch_rel,
                    "is_walk": is_walk_area,
                }
                self._session_clicks.append(step_rec)
                recorded_now.append(step_rec)
                if not is_non_playbook and len(self._session_playbook) < 24:
                    prev_pb = self._session_playbook[-1] if self._session_playbook else None
                    is_dup_nearby = (
                        prev_pb is not None
                        and prev_pb.get("scene_id") == step_rec["scene_id"]
                        and abs(int(prev_pb.get("fx") or 0) - fx) <= 24
                        and abs(int(prev_pb.get("fy") or 0) - fy) <= 24
                    )
                    if not is_dup_nearby:
                        self._session_playbook.append(step_rec)

            self._flush_latest_session_json()

        self._prev_frame = frame_bgr.copy()
        self._prev_stage_rect = stage_rect
        self._prev_scene_type = detected_scene_type
        return recorded_now

    def classify_archetype(self) -> str:
        """Infer the best matching NSHUB mission engine archetype from observed signals."""
        if self._detected_minigame in ("wolf_defense", "christmas_santa"):
            return "target_shooter"
        if self._detected_minigame == "kekkai_seal":
            return "kekkai_seal"
        if self._detected_minigame in ("pair_cards", "scroll_cards", "speed_match"):
            return "card_matching"
        if self._seen_walk and self._seen_battle:
            return "walk_and_battle"
        if self._seen_cutscene and self._seen_battle:
            return "cutscene_and_battle"
        if self._seen_battle:
            return "direct_battle"
        if self._seen_walk:
            return "walk_and_battle"
        return "custom_guided"

    def stop_and_compile(self) -> LearnedMissionProfile:
        """Compile recorded manual clicks into a persistent LearnedMissionProfile."""
        new_arch = self.classify_archetype()
        mode_key = self.mission_mode or "custom_mission"
        existing = self.learned_profiles.get(mode_key) if self._append_mode else None
        if existing is not None:
            merged_playbook: list[dict[str, Any]] = list(existing.playbook_steps)
            for st in self._session_playbook:
                fx = int(st.get("fx") or 0)
                fy = int(st.get("fy") or 0)
                sid = st.get("scene_id")
                if any(
                    prev.get("scene_id") == sid
                    and abs(int(prev.get("fx") or 0) - fx) <= 24
                    and abs(int(prev.get("fy") or 0) - fy) <= 24
                    for prev in merged_playbook
                ):
                    continue
                merged_playbook.append(st)
            merged_playbook = merged_playbook[:24]
            merged_minigame = self._detected_minigame or existing.detected_minigame
            merged_arch = new_arch
            if merged_minigame in ("wolf_defense", "christmas_santa"):
                merged_arch = "target_shooter"
            elif new_arch == "custom_guided" and existing.archetype != "custom_guided":
                merged_arch = existing.archetype
            profile = LearnedMissionProfile(
                mission_mode=mode_key,
                label=existing.label or self.mission_label or mode_key,
                archetype=merged_arch,
                has_battle=bool(existing.has_battle or self._seen_battle),
                has_forest_walk=bool(
                    existing.has_forest_walk or self._seen_walk or merged_arch == "walk_and_battle"
                ),
                has_cutscene=bool(existing.has_cutscene or self._seen_cutscene),
                detected_minigame=merged_minigame,
                walk_hotspots=(list(existing.walk_hotspots) + list(self._session_walk_hotspots))[-8:],
                playbook_steps=merged_playbook,
                clicks_recorded=int(existing.clicks_recorded) + len(self._session_clicks),
                updated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )
        else:
            profile = LearnedMissionProfile(
                mission_mode=mode_key,
                label=self.mission_label or mode_key,
                archetype=new_arch,
                has_battle=bool(self._seen_battle),
                has_forest_walk=bool(self._seen_walk or new_arch == "walk_and_battle"),
                has_cutscene=bool(self._seen_cutscene),
                detected_minigame=self._detected_minigame,
                walk_hotspots=list(self._session_walk_hotspots[-8:]),
                playbook_steps=list(self._session_playbook[:16]),
                clicks_recorded=len(self._session_clicks),
                updated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )
        self.learned_profiles[mode_key] = profile
        self._save_profiles()
        if self.scene_engine is not None:
            try:
                self.scene_engine.note_mission_completed(mode_key, blueprint_kind=profile.archetype)
                self.scene_engine.flush(force=True)
            except Exception:
                pass
        if self.brain is not None:
            try:
                self.brain.save(force=True)
            except Exception:
                pass
        self._flush_latest_session_json()
        self.enabled = False
        self._append_mode = False
        self._step_idx_offset = 0
        logger.info(
            "Belajar Manual selesai '%s': archetype=%s | %d klik | %d hotspot jalan | %d patch playbook.",
            profile.label,
            profile.archetype,
            profile.clicks_recorded,
            len(profile.walk_hotspots),
            len(profile.playbook_steps),
        )
        return profile

    def _load_patch(self, rel_path: str) -> np.ndarray | None:
        if not rel_path or self.base_dir is None:
            return None
        if rel_path in self._patch_cache:
            return self._patch_cache[rel_path]
        full = self.base_dir / rel_path
        img = cv2.imread(str(full), cv2.IMREAD_COLOR) if full.is_file() else None
        if img is not None and float(img.std()) < 8.0:
            img = None
        self._patch_cache[rel_path] = img
        return img

    def match_learned_playbook_click(
        self,
        mission_mode: str,
        frame_bgr: np.ndarray,
        *,
        stage_rect: tuple[int, int, int, int] | None = None,
        ox: int = 0,
        oy: int = 0,
        last_step_idx: int = 0,
        recent_steps: dict[int, float] | None = None,
        now: float | None = None,
        current_scene_type: str = "",
    ) -> tuple[int, int, str, float] | None:
        """Match saved enemy/button patches or scene fingerprint strictly inside the Flash stage."""
        prof = self.get_profile(mission_mode)
        if prof is None or not prof.playbook_steps or frame_bgr is None or frame_bgr.size == 0:
            return None
        fh, fw = frame_bgr.shape[:2]
        cur_t = time.monotonic() if now is None else float(now)

        rx, ry, rw, rh = stage_rect if stage_rect is not None else (0, 0, fw, fh)
        roi_x0 = max(0, min(fw - 1, int(rx)))
        roi_y0 = max(0, min(fh - 1, int(ry)))
        roi_x1 = max(roi_x0 + 1, min(fw, roi_x0 + max(1, int(rw))))
        roi_y1 = max(roi_y0 + 1, min(fh, roi_y0 + max(1, int(rh))))
        stage_view = frame_bgr[roi_y0:roi_y1, roi_x0:roi_x1]
        sv_h, sv_w = stage_view.shape[:2]

        # 1. Exact/high-confidence patch template match ordered forward so multi-button popups progress step-by-step
        ordered_steps = sorted(prof.playbook_steps, key=lambda s: int(s.get("step_idx") or 0))
        if current_scene_type == "village":
            village_steps = [s for s in ordered_steps if s.get("scene_type") == "village"]
            if village_steps:
                ordered_steps = village_steps
        patch_candidates: list[tuple[tuple[int, int, float], int, int, int, str, float]] = []
        for step in ordered_steps:
            patch_rel = str(step.get("patch_file") or "")
            patch = self._load_patch(patch_rel)
            if patch is None:
                continue
            ph, pw = patch.shape[:2]
            if ph >= sv_h or pw >= sv_w:
                continue
            res = cv2.matchTemplate(stage_view, patch, cv2.TM_CCOEFF_NORMED)
            _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(res)
            score = float(max_val)
            if score >= 0.84:
                step_idx = int(step.get("step_idx") or 0)
                cooled = (
                    recent_steps is not None
                    and (cur_t - float(recent_steps.get(step_idx, -1e9))) < 2.2
                )
                if not cooled and step_idx > last_step_idx:
                    tier = 0
                elif not cooled:
                    tier = 1
                else:
                    tier = 2
                abs_x = int(ox) + roi_x0 + int(max_loc[0]) + pw // 2
                abs_y = int(oy) + roi_y0 + int(max_loc[1]) + ph // 2
                lbl = f"learned_patch_{step_idx}"
                patch_candidates.append(((tier, step_idx, -score), step_idx, abs_x, abs_y, lbl, score))
        if patch_candidates:
            patch_candidates.sort(key=lambda item: item[0])
            _k, chosen_idx, ax, ay, lbl, sc = patch_candidates[0]
            self.last_matched_step_idx = chosen_idx
            return (ax, ay, lbl, sc)

        # 2. Fingerprint similarity fallback onto stage-normalized coordinates
        cur_fp = compute_scene_fingerprint(frame_bgr, scene_type="unknown", stage_rect=stage_rect)
        fp_candidates: list[tuple[tuple[int, int, int], int, int, int, str, float]] = []
        for step in ordered_steps:
            dist = _hamming_hex(cur_fp.dhash_hex, str(step.get("dhash") or ""))
            if dist <= 6:
                step_idx = int(step.get("step_idx") or 0)
                cooled = (
                    recent_steps is not None
                    and (cur_t - float(recent_steps.get(step_idx, -1e9))) < 2.2
                )
                tier = 0 if (not cooled and step_idx > last_step_idx) else (1 if not cooled else 2)
                xf = float(step.get("xf") or 0.5)
                yf = float(step.get("yf") or 0.5)
                abs_x = int(ox) + int(round(rx + xf * max(1, rw)))
                abs_y = int(oy) + int(round(ry + yf * max(1, rh)))
                score = max(0.75, 1.0 - dist / 24.0)
                lbl = f"learned_scene_{step_idx}"
                fp_candidates.append(((tier, dist, step_idx), step_idx, abs_x, abs_y, lbl, score))
        if fp_candidates:
            fp_candidates.sort(key=lambda item: item[0])
            _k, chosen_idx, ax, ay, lbl, sc = fp_candidates[0]
            self.last_matched_step_idx = chosen_idx
            return (ax, ay, lbl, sc)
        return None

    def format_compile_summary(self, prof: LearnedMissionProfile) -> str:
        """Format readable Indonesian summary shown in popup after user stops recording."""
        logic_names = {
            "walk_and_battle": "Jalan Mendekati Musuh + Auto Battle (Forest/Map Walk)",
            "direct_battle": "Langsung Battle (Arena / Boss)",
            "cutscene_and_battle": "Skip Cerita / Cutscene + Auto Battle",
            "kekkai_seal": "Navigasi Peta & Segel Kekkai Otomatis",
            "card_matching": f"Solver Kartu Otomatis ({prof.detected_minigame or 'card_matching'})",
            "target_shooter": "Penembak Target / Minigame Event Otomatis (Turkey / Christmas)",
            "custom_guided": "Replay Langkah Visual + Auto Battle Fallback",
        }
        logic_desc = logic_names.get(prof.archetype, prof.archetype)
        lines = [
            f"Misi dipelajari: {prof.label}",
            f"Logic terpilih otomatis: {logic_desc}",
            f"• Klik terekam: {prof.clicks_recorded}x",
            f"• Hotspot arah jalan/musuh: {len(prof.walk_hotspots)} titik",
            f"• Patch tombol/musuh tersimpan: {len([s for s in prof.playbook_steps if s.get('patch_file')])}",
            f"• Terdeteksi Battle: {'Ya' if prof.has_battle else 'Tidak'} | Walk: {'Ya' if prof.has_forest_walk else 'Tidak'} | Cutscene: {'Ya' if prof.has_cutscene else 'Tidak'}",
            "",
            "Sekarang cukup nyalakan MACRO: ON — bot otomatis memakai logic & posisi yang baru kamu ajarkan.",
        ]
        return "\n".join(lines)

    def format_status(self) -> str:
        if self.enabled:
            return f"Belajar Manual: AKTIF ({len(self._session_clicks)} klik)"
        return f"Belajar Manual: OFF ({len(self.learned_profiles)} misi dipelajari)"
