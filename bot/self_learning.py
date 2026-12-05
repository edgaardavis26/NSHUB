"""Lightweight persistent self-learning engine for NSHUB (nshub_brain.json + templates_local/)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from bot.combat_slots import BattleHudSnapshot, CombatDecision
from bot.progress import FriendCard
from bot.village_popups import estimate_village_canvas_bounds
from bot.vision import is_valid_local_template_override

BRAIN_FILENAME = "nshub_brain.json"
TEMPLATES_LOCAL_DIRNAME = "templates_local"
SELF_HEAL_EXCLUDED_PREFIXES: tuple[str, ...] = ("npc_", "enemy_", "slot_", "char_slot_")

_BOSS_NAME_KEYWORDS: tuple[str, ...] = (
    "boss",
    "king",
    "lord",
    "pumpkin",
    "turkey",
    "golem",
    "dragon",
    "giant",
    "snake",
    "orochi",
    "kage",
)


@dataclass(frozen=True)
class DetectedEnemyTarget:
    """One detected battle enemy with its HP/CP ratios, estimated stats, and click point."""

    index: int
    hp_ratio: float
    bar_box: tuple[int, int, int, int]
    click_point: tuple[int, int]
    bar_width: int
    cp_ratio: float | None = None
    name: str = ""
    level: int | None = None
    est_max_hp: int | None = None
    est_cur_hp: int | None = None
    est_max_cp: int | None = None
    est_cur_cp: int | None = None
    cp_is_estimated: bool = True


def estimate_enemy_base_hp_cp(
    level: int | None,
    *,
    name: str = "",
    bar_width: int = 128,
) -> tuple[int | None, int | None]:
    """Estimate baseline enemy Max HP and Max CP from level and enemy/boss class."""
    if level is None or int(level) <= 0:
        return None, None
    lv = int(level)
    base_hp = 60 + lv * 40
    base_cp = 60 + lv * 40
    low_name = (name or "").strip().lower()
    is_boss = any(k in low_name for k in _BOSS_NAME_KEYWORDS) or bar_width >= 155
    if is_boss:
        base_hp = int(round(base_hp * 2.0))
    return int(base_hp), int(base_cp)


def detect_battle_enemies_with_hp(
    frame_bgr: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
    *,
    max_enemies: int = 3,
    enemy_hints: Mapping[int, tuple[str, int | None, int | None]] | Sequence[tuple[str, int | None, int | None]] | None = None,
    anchor_box: tuple[int, int, int, int] | None = None,
) -> list[DetectedEnemyTarget]:
    """Detect up to `max_enemies` active enemy HP/CP bars & safe torso click targets on the right battle zone."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 120 or frame_bgr.shape[1] < 200:
        return []
    fh, fw = frame_bgr.shape[:2]
    cx0, cy0, cw, ch = estimate_village_canvas_bounds(frame_bgr)
    x0 = max(0, cx0 + int(cw * 0.50))
    x1 = min(fw, cx0 + int(cw * 0.96))
    y0 = max(0, cy0 + int(ch * 0.12))
    y1 = min(fh, cy0 + int(ch * 0.58))
    battle_bar_ceiling: int | None = None
    if anchor_box is not None:
        ax, ay, _aw, _ah = anchor_box
        # Strictly exclude the bottom Jutsu bar & Sage Mode toggle button (y >= ay + 32) from HP bar scanning!
        if ay > y0 + 40:
            y1 = min(y1, ay + 30)
            battle_bar_ceiling = offset_y + ay + 30
    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return []

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    red_mask = (r >= 135) & (r - g >= 55) & (r - b >= 70)
    if anchor_box is not None:
        # Also mask out Attack/Dodge center button cluster so btn_dodge is never read as an enemy HP bar
        ax, ay, aw, _ah = anchor_box
        sc_est = max(0.5, aw / 52.0)
        ex0 = max(0, int(round(ax - 8 * sc_est)) - x0)
        ex1 = min(roi.shape[1], int(round(ax + 122 * sc_est)) - x0)
        ey0 = max(0, int(round(ay - 6 * sc_est)) - y0)
        if ex1 > ex0 and ey0 < roi.shape[0]:
            red_mask[ey0:, ex0:ex1] = False
    blue_mask = (b >= 135) & (b - r >= 55) & (g >= 60)
    dark_track = (r <= 58) & (g <= 58) & (b <= 58)

    work_red = red_mask.copy()
    suppress_pad = max(26, int(ch * 0.055))
    max_bar_h = max(14, int(ch * 0.03))
    raw_hits: list[tuple[float, float | None, tuple[int, int, int, int], tuple[int, int], int]] = []

    for _ in range(max(1, max_enemies) * 3):
        if len(raw_hits) >= max_enemies:
            break
        row_red_counts = work_red.sum(axis=1)
        best_band_y: int | None = None
        best_red = 0
        for ry in range(0, max(1, roi.shape[0] - 4)):
            cnt = int(row_red_counts[ry : ry + 4].sum())
            if cnt > best_red:
                best_red = cnt
                best_band_y = ry
        if best_band_y is None or best_red < 16:
            break

        band_red = work_red[best_band_y : best_band_y + 4, :].any(axis=0)
        red_xs = np.where(band_red)[0]
        if not len(red_xs):
            break
        left_x = int(red_xs.min())
        right_red_x = int(red_xs.max())
        filled_span = right_red_x - left_x + 1

        row_slice = work_red[:, left_x : right_red_x + 1].sum(axis=1)
        row_thresh = max(4, filled_span // 3)
        bar_top = best_band_y
        while bar_top > 0 and row_slice[bar_top - 1] >= row_thresh:
            bar_top -= 1
        bar_bot = min(roi.shape[0] - 1, best_band_y + 3)
        while bar_bot + 1 < roi.shape[0] and row_slice[bar_bot + 1] >= row_thresh:
            bar_bot += 1
        bar_h = bar_bot - bar_top + 1

        bar_mid = (
            r[bar_top : bar_bot + 1].astype(np.float32)
            + g[bar_top : bar_bot + 1].astype(np.float32)
            + b[bar_top : bar_bot + 1].astype(np.float32)
        ).mean(axis=0) / 3.0
        out_slices = []
        if bar_top >= 2:
            t0 = max(0, bar_top - 3)
            out_slices.append(
                (r[t0:bar_top].astype(np.float32) + g[t0:bar_top].astype(np.float32) + b[t0:bar_top].astype(np.float32))
                / 3.0
            )
        if bar_bot + 2 < roi.shape[0]:
            b1 = min(roi.shape[0], bar_bot + 4)
            out_slices.append(
                (r[bar_bot + 1 : b1].astype(np.float32) + g[bar_bot + 1 : b1].astype(np.float32) + b[bar_bot + 1 : b1].astype(np.float32))
                / 3.0
            )
        if out_slices:
            out_ref = np.concatenate(out_slices, axis=0).mean(axis=0)
            track_col = dark_track[bar_top : bar_bot + 1, :].all(axis=0) & (np.abs(bar_mid - out_ref) >= 5.0)
        else:
            track_col = dark_track[best_band_y : best_band_y + 4, :].any(axis=0)

        band_bar = (band_red | track_col)[
            left_x : min(roi.shape[1], left_x + 150)
        ]
        max_span = filled_span
        gap = 0
        for idx, lit in enumerate(band_bar):
            if lit:
                max_span = idx + 1
                gap = 0
            else:
                gap += 1
                if gap > 4:
                    break
        total_w = max(filled_span, max_span, 70)

        # Scan directly below the HP bar for an enemy CP blue bar if present
        cp_ratio: float | None = None
        cp_y0 = min(roi.shape[0], bar_bot + 1)
        cp_y1 = min(roi.shape[0], bar_bot + 13)
        cp_x1 = min(roi.shape[1], left_x + total_w + 4)
        if cp_y1 > cp_y0 and cp_x1 > left_x + 8:
            cp_sub = blue_mask[cp_y0:cp_y1, left_x:cp_x1]
            cp_any_row = cp_sub.any(axis=0)
            cp_xs = np.where(cp_any_row)[0]
            if len(cp_xs) >= 8:
                cp_span = int(cp_xs.max()) - int(cp_xs.min()) + 1
                cp_ratio = max(0.0, min(1.0, float(cp_span) / float(total_w)))

        work_red[max(0, bar_top - suppress_pad) : min(roi.shape[0], bar_bot + suppress_pad + 1), :] = False
        max_fill = max(175, int(cw * 0.19))
        if filled_span < 8 or filled_span > max_fill or bar_h > max_bar_h or (total_w / float(max(1, bar_h))) < 3.0:
            continue

        hp_ratio = max(0.0, min(1.0, float(filled_span) / float(total_w)))
        abs_x = offset_x + x0 + left_x
        abs_y = offset_y + y0 + bar_top
        cx = abs_x + total_w // 2
        cy = min(offset_y + cy0 + int(ch * 0.68), abs_y + max(28, int(ch * 0.09)))
        if battle_bar_ceiling is not None and cy >= battle_bar_ceiling:
            # Lower enemy whose HP bar sits just above the Jutsu/Sage bar: click torso ABOVE HP bar!
            cy = max(offset_y + y0 + 18, abs_y - max(36, int(ch * 0.075)))
        raw_hits.append((hp_ratio, cp_ratio, (abs_x, abs_y, int(total_w), int(bar_h)), (int(cx), int(cy)), int(total_w)))

    raw_hits.sort(key=lambda item: (item[2][1], item[2][0]))
    out_targets: list[DetectedEnemyTarget] = []
    for idx, (hp_ratio, cp_ratio, bar_box, click_point, bar_width) in enumerate(raw_hits, start=1):
        hint: tuple[str, int | None, int | None] | None = None
        if isinstance(enemy_hints, Mapping):
            hint = enemy_hints.get(idx) or enemy_hints.get(0)
        elif isinstance(enemy_hints, (list, tuple)) and len(enemy_hints) > 0:
            hint = enemy_hints[idx - 1] if (idx - 1) < len(enemy_hints) else enemy_hints[0]

        h_name = str(hint[0] or "").strip() if hint else ""
        h_level = int(hint[1]) if (hint and hint[1] is not None) else None
        h_cal_hp = int(hint[2]) if (hint and hint[2] is not None and int(hint[2]) > 0) else None
        base_hp, base_cp = estimate_enemy_base_hp_cp(h_level, name=h_name, bar_width=bar_width)
        est_max_hp = h_cal_hp if h_cal_hp is not None else base_hp
        est_cur_hp = int(round(est_max_hp * hp_ratio)) if est_max_hp is not None else None
        est_max_cp = base_cp
        eff_cp_r = cp_ratio if cp_ratio is not None else 1.0
        est_cur_cp = int(round(est_max_cp * eff_cp_r)) if est_max_cp is not None else None
        out_targets.append(
            DetectedEnemyTarget(
                index=idx,
                hp_ratio=hp_ratio,
                bar_box=bar_box,
                click_point=click_point,
                bar_width=bar_width,
                cp_ratio=cp_ratio,
                name=h_name,
                level=h_level,
                est_max_hp=est_max_hp,
                est_cur_hp=est_cur_hp,
                est_max_cp=est_max_cp,
                est_cur_cp=est_cur_cp,
                cp_is_estimated=(cp_ratio is None),
            )
        )
    return out_targets


def format_enemy_status_line(enemies: Sequence[DetectedEnemyTarget]) -> str:
    """Format human-readable enemy HP & CP telemetry for HUD overlay and battle logs."""
    if not enemies:
        return ""
    if len(enemies) == 1:
        e = enemies[0]
        title_parts: list[str] = []
        if e.level is not None and e.level > 0:
            title_parts.append(f"Lv{e.level}")
        if e.name:
            title_parts.append(e.name)
        title = " ".join(title_parts) if title_parts else f"Musuh #{e.index}"
        hp_pct = int(round(e.hp_ratio * 100))
        if e.est_cur_hp is not None and e.est_max_hp is not None:
            hp_str = f"HP ~{e.est_cur_hp:,}/{e.est_max_hp:,} ({hp_pct}%)"
        else:
            hp_str = f"HP {hp_pct}%"
        if e.est_cur_cp is not None and e.est_max_cp is not None:
            if e.cp_ratio is not None:
                cp_pct = int(round(e.cp_ratio * 100))
                cp_str = f"CP {e.est_cur_cp:,}/{e.est_max_cp:,} ({cp_pct}%)"
            else:
                cp_str = f"CP ~{e.est_max_cp:,} (est)"
            return f"{title} · {hp_str} | {cp_str}"
        if e.cp_ratio is not None:
            return f"{title} · {hp_str} | CP {int(round(e.cp_ratio * 100))}%"
        return f"{title} · {hp_str}"

    parts: list[str] = []
    for e in enemies[:3]:
        tag = f"#{e.index}"
        if e.level is not None and e.level > 0:
            tag += f" Lv{e.level}"
        if e.name:
            tag += f" {e.name[:12]}"
        hp_pct = int(round(e.hp_ratio * 100))
        seg = f"{tag} {hp_pct}%"
        if e.est_cur_hp is not None and e.est_max_hp is not None:
            seg += f" (~{e.est_cur_hp:,}/{e.est_max_hp:,})"
        if e.est_cur_cp is not None:
            cp_tag = f"{int(round(e.cp_ratio * 100))}%" if e.cp_ratio is not None else "est"
            seg += f" CP~{e.est_cur_cp:,}({cp_tag})"
        parts.append(seg)
    return " · ".join(parts)


def estimate_enemy_hp_ratio(frame_bgr: np.ndarray) -> float | None:
    """Estimate active enemy HP bar fill ratio [0.0, 1.0] in the right battle zone."""
    enemies = detect_battle_enemies_with_hp(frame_bgr, max_enemies=1)
    return enemies[0].hp_ratio if enemies else None


def choose_ai_enemy_target(
    enemies: Sequence[DetectedEnemyTarget],
    *,
    strategy: str = "smart",
    skill_effect: str = "",
    prefer_finisher: bool = False,
) -> DetectedEnemyTarget | None:
    """Select the optimal enemy target based on HP ratios, strategy, and skill effect."""
    if not enemies:
        return None
    if len(enemies) == 1:
        return enemies[0]
    mode = str(strategy or "smart").strip().lower()
    if mode == "lowest_hp":
        return min(enemies, key=lambda e: (e.hp_ratio, e.index))
    if mode == "highest_hp":
        return max(enemies, key=lambda e: (e.hp_ratio, e.bar_width, -e.index))

    eff = str(skill_effect or "").strip().lower()
    is_debuff_or_dot = any(
        k in eff for k in ("stun", "blind", "restrict", "burn", "bleed", "poison", "weak", "internal_injur")
    )
    lowest = min(enemies, key=lambda e: (e.hp_ratio, e.index))
    if prefer_finisher or (lowest.hp_ratio <= 0.35 and not is_debuff_or_dot):
        return lowest
    if is_debuff_or_dot:
        return max(enemies, key=lambda e: (e.hp_ratio, e.bar_width, -e.index))
    return lowest


def _ema(old: float | None, new: float, alpha: float = 0.25) -> float:
    if old is None:
        return float(new)
    return (1.0 - alpha) * float(old) + alpha * float(new)


class SelfLearningBrain:
    """Tracks battle/menu performance and continuously tunes NSHUB decisions on disk."""

    def __init__(self, base_dir: Path | None, *, persist: bool = True, save_interval_seconds: float = 12.0) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.persist = bool(persist and self.base_dir is not None)
        self.save_interval_seconds = float(save_interval_seconds)
        self._dirty: bool = False
        self._last_save_at: float = 0.0

        # 1. Skill impact & cooldown profiler
        self.skill_stats: dict[str, dict[str, float]] = {}
        self._pending_cast: tuple[str, int, float | None, float | None] | None = None
        self._cooldown_start_turns: dict[str, int] = {}

        # 2. Smart friend combo ranker
        self.friend_combos: dict[str, dict[str, float]] = {}
        self.friend_individual: dict[str, dict[str, float]] = {}

        # 3. Self-tuning latency EMA per phase
        self.latencies: dict[str, dict[str, float]] = {}

        # 4. Self-healing template marginal streak counters
        self._marginal_streaks: dict[str, int] = {}
        self.healed_templates: list[str] = []

        # 5. Auto-CP threshold learner
        self.learned_low_cp_threshold: float | None = None
        self._cp_fail_samples: int = 0

        # 6. Forest click-offset memory (per NPC -> {"0": cnt, "1": cnt, "2": cnt})
        self.forest_offsets: dict[str, dict[str, int]] = {}

        # 7. Persistent all-time ROI leaderboard
        self.roi_profiles: dict[str, dict[str, object]] = {}

        # 8. Learned map walk encounter hotspots per mission_key -> [{"xf": float, "yf": float, "hits": float}, ...]
        self.mission_walk_hotspots: dict[str, list[dict[str, float]]] = {}

        # 9. Continuous per-mission Auto-Learn run analytics (total/walk/combat/menu/turns/delta/XP/hr)
        self.mission_analytics: dict[str, dict[str, float]] = {}

        # 10. Opener A/B Auto-Tuner per mission_mode -> {slot_id: {"uses": float, "avg_dur": float}}
        self.opener_stats: dict[str, dict[str, dict[str, float]]] = {}

        if self.base_dir is not None:
            self.load()

    @property
    def brain_path(self) -> Path | None:
        return (self.base_dir / BRAIN_FILENAME) if self.base_dir is not None else None

    @property
    def templates_local_dir(self) -> Path | None:
        return (self.base_dir / TEMPLATES_LOCAL_DIRNAME) if self.base_dir is not None else None

    def load(self) -> None:
        path = self.brain_path
        if path is None or not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        if isinstance(raw.get("skill_stats"), dict):
            self.skill_stats = {
                str(k): {str(sk): float(sv) for sk, sv in v.items()}
                for k, v in raw["skill_stats"].items()
                if isinstance(v, dict)
            }
        if isinstance(raw.get("friend_combos"), dict):
            self.friend_combos = {
                str(k): {str(sk): float(sv) for sk, sv in v.items()}
                for k, v in raw["friend_combos"].items()
                if isinstance(v, dict)
            }
        if isinstance(raw.get("friend_individual"), dict):
            self.friend_individual = {
                str(k): {str(sk): float(sv) for sk, sv in v.items()}
                for k, v in raw["friend_individual"].items()
                if isinstance(v, dict)
            }
        if isinstance(raw.get("latencies"), dict):
            self.latencies = {
                str(k): {str(sk): float(sv) for sk, sv in v.items()}
                for k, v in raw["latencies"].items()
                if isinstance(v, dict)
            }
        if isinstance(raw.get("healed_templates"), list):
            self.healed_templates = [str(x) for x in raw["healed_templates"]]
        if raw.get("learned_low_cp_threshold") is not None:
            try:
                self.learned_low_cp_threshold = float(raw["learned_low_cp_threshold"])
            except (TypeError, ValueError):
                pass
        self._cp_fail_samples = int(raw.get("cp_fail_samples", 0) or 0)
        if isinstance(raw.get("forest_offsets"), dict):
            self.forest_offsets = {
                str(k): {str(ok): int(ov) for ok, ov in v.items()}
                for k, v in raw["forest_offsets"].items()
                if isinstance(v, dict)
            }
        if isinstance(raw.get("roi_profiles"), dict):
            self.roi_profiles = {
                str(k): dict(v)
                for k, v in raw["roi_profiles"].items()
                if isinstance(v, dict)
            }
        if isinstance(raw.get("mission_walk_hotspots"), dict):
            loaded_hs: dict[str, list[dict[str, float]]] = {}
            for k, items in raw["mission_walk_hotspots"].items():
                if not isinstance(items, list):
                    continue
                clean_list = [
                    {
                        "xf": float(item["xf"]),
                        "yf": float(item["yf"]),
                        "hits": float(item.get("hits", 1.0)),
                    }
                    for item in items
                    if isinstance(item, dict) and "xf" in item and "yf" in item
                ]
                if clean_list:
                    loaded_hs[str(k)] = clean_list
            self.mission_walk_hotspots = loaded_hs
        if isinstance(raw.get("mission_analytics"), dict):
            self.mission_analytics = {
                str(k): {str(sk): float(sv) for sk, sv in v.items()}
                for k, v in raw["mission_analytics"].items()
                if isinstance(v, dict)
            }
        if isinstance(raw.get("opener_stats"), dict):
            self.opener_stats = {
                str(m): {
                    str(slot): {str(sk): float(sv) for sk, sv in stats.items()}
                    for slot, stats in slots_d.items()
                    if isinstance(stats, dict)
                }
                for m, slots_d in raw["opener_stats"].items()
                if isinstance(slots_d, dict)
            }

    def save(self, *, force: bool = False) -> None:
        if not self.persist or self.brain_path is None:
            return
        if not force and not self._dirty:
            return
        now = time.monotonic()
        if not force and self._last_save_at > 0.0 and (now - self._last_save_at) < self.save_interval_seconds:
            return
        payload = {
            "version": 1,
            "skill_stats": self.skill_stats,
            "friend_combos": self.friend_combos,
            "friend_individual": self.friend_individual,
            "latencies": self.latencies,
            "healed_templates": self.healed_templates,
            "learned_low_cp_threshold": self.learned_low_cp_threshold,
            "cp_fail_samples": self._cp_fail_samples,
            "forest_offsets": self.forest_offsets,
            "roi_profiles": self.roi_profiles,
            "mission_walk_hotspots": self.mission_walk_hotspots,
            "mission_analytics": self.mission_analytics,
            "opener_stats": self.opener_stats,
        }
        try:
            self.brain_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.brain_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp_path.replace(self.brain_path)
            self._dirty = False
            self._last_save_at = now
        except OSError:
            pass

    def _mark_dirty(self, *, flush: bool = False) -> None:
        self._dirty = True
        if flush:
            self.save(force=True)
        else:
            self.save(force=False)

    # ------------------------------------------------------------------
    # 1. Skill Impact & Cooldown Profiler + Low-HP Finisher
    # ------------------------------------------------------------------

    def record_skill_cast(
        self,
        action_key: str,
        turn_number: int,
        enemy_hp_ratio: float | None,
        cp_ratio: float | None = None,
    ) -> None:
        key = str(action_key or "").strip()
        if not key:
            return
        st = self.skill_stats.setdefault(key, {"uses": 0.0, "avg_hp_drop": 0.0, "cd_turns": 0.0, "cd_samples": 0.0})
        st["uses"] = float(st.get("uses", 0.0)) + 1.0
        self._pending_cast = (key, max(1, int(turn_number)), enemy_hp_ratio, cp_ratio)
        self._mark_dirty()

    def finalize_battle_outcome(self, *, enemy_defeated: bool = True) -> None:
        """Attribute remaining enemy HP to the killing blow if battle just ended."""
        if self._pending_cast is not None and enemy_defeated:
            key, _turn, prev_hp, _cp = self._pending_cast
            if prev_hp is not None and prev_hp > 0.0:
                st = self.skill_stats.setdefault(key, {"uses": 1.0, "avg_hp_drop": 0.0, "cd_turns": 0.0, "cd_samples": 0.0})
                old = st.get("avg_hp_drop") if st.get("uses", 0.0) > 1.0 else None
                st["avg_hp_drop"] = _ema(old, prev_hp, alpha=0.30)
                self._mark_dirty()
        self._pending_cast = None
        self._cooldown_start_turns.clear()

    def observe_turn_hud(
        self,
        hud: BattleHudSnapshot,
        turn_number: int,
        *,
        enemy_hp_ratio: float | None = None,
    ) -> None:
        t_cur = max(1, int(turn_number))
        if self._pending_cast is not None:
            key, prev_turn, prev_hp, prev_cp = self._pending_cast
            if t_cur > prev_turn:
                if prev_hp is not None and enemy_hp_ratio is not None:
                    drop = max(0.0, float(prev_hp) - float(enemy_hp_ratio))
                    st = self.skill_stats.setdefault(key, {"uses": 1.0, "avg_hp_drop": 0.0, "cd_turns": 0.0, "cd_samples": 0.0})
                    old = st.get("avg_hp_drop") if st.get("cd_samples", 0.0) > 0 or st.get("avg_hp_drop", 0.0) > 0.0 else None
                    st["avg_hp_drop"] = _ema(old, drop, alpha=0.30)
                    self._dirty = True
                if prev_cp is not None and key != "attack" and key != "charge":
                    self.record_cp_skill_outcome(prev_cp, succeeded=True)
                self._pending_cast = None

        all_slots: list[tuple[str, str]] = [
            (sid, slot.status) for sid, slot in hud.basic_slots.items()
        ] + [
            (tid, slot.status) for tid, slot in hud.talent_slots.items()
        ]
        for sid, status in all_slots:
            if status == "cooldown":
                self._cooldown_start_turns.setdefault(sid, t_cur)
            elif status == "ready" and sid in self._cooldown_start_turns:
                cd_dur = max(1, t_cur - self._cooldown_start_turns.pop(sid))
                st = self.skill_stats.setdefault(sid, {"uses": 0.0, "avg_hp_drop": 0.0, "cd_turns": 0.0, "cd_samples": 0.0})
                prev_samples = st.get("cd_samples", 0.0)
                old_cd = st.get("cd_turns") if prev_samples > 0.0 else None
                st["cd_turns"] = _ema(old_cd, float(cd_dur), alpha=0.35)
                st["cd_samples"] = prev_samples + 1.0
                self._dirty = True

    def should_use_low_hp_finisher(self, enemy_hp_ratio: float | None) -> bool:
        if enemy_hp_ratio is None:
            return False
        atk_stats = self.skill_stats.get("attack", {})
        if float(atk_stats.get("uses", 0.0)) >= 2.0 and float(atk_stats.get("avg_hp_drop", 0.0)) > 0.01:
            thresh = max(0.10, min(0.26, float(atk_stats["avg_hp_drop"]) * 1.15))
        else:
            thresh = 0.14
        return float(enemy_hp_ratio) <= thresh

    def rank_skills_by_impact(self, slot_ids: Sequence[str]) -> list[str]:
        return [
            sid
            for _idx, sid in sorted(
                enumerate(slot_ids),
                key=lambda item: (-float(self.skill_stats.get(item[1], {}).get("avg_hp_drop", 0.0)), item[0]),
            )
        ]

    def rank_skills_by_tactical_score(
        self,
        slot_ids: Sequence[str],
        *,
        equipped_skill_ids: Sequence[str] = (),
        hp_ratio: float | None = None,
        cp_ratio: float | None = None,
        enemy_hp_ratio: float | None = None,
        base_dir: Path | None = None,
    ) -> list[str]:
        """Rank ready basic skill slots using catalog stats + battle HP/CP/Enemy HP + learned ML impact."""
        if not slot_ids:
            return []
        from bot.game_catalog import get_skill_info

        cat_root = base_dir if base_dir is not None else self.base_dir
        low_hp = hp_ratio is not None and float(hp_ratio) <= 0.38
        low_cp = cp_ratio is not None and float(cp_ratio) <= 0.25
        enemy_healthy = enemy_hp_ratio is None or float(enemy_hp_ratio) >= 0.40

        def _score(pair: tuple[int, str]) -> tuple[float, int]:
            idx, slot_id = pair
            score = 0.0
            slot_num = int(slot_id[1:]) if len(slot_id) >= 2 and slot_id[0] == "B" and slot_id[1:].isdigit() else 0
            if 1 <= slot_num <= len(equipped_skill_ids):
                info = get_skill_info(equipped_skill_ids[slot_num - 1], cat_root)
                if info:
                    dmg = float(info.get("damage") or 0.0)
                    cp_cost = float(info.get("cp") or 0.0)
                    eff = str(info.get("effect_type") or "").lower()
                    score += min(120.0, dmg / 10.0)
                    if low_hp:
                        if any(k in eff for k in ("heal", "purify", "add_all_hp", "add_hp")):
                            score += 250.0
                        elif any(k in eff for k in ("stun", "blind", "dodge", "guard")):
                            score += 140.0
                    if enemy_healthy:
                        if "stun" in eff:
                            score += 85.0
                        elif any(k in eff for k in ("burn", "bleed")):
                            score += 70.0
                        elif any(k in eff for k in ("blind", "poison", "weak", "internal_injur", "buff", "berserker")):
                            score += 45.0
                    if low_cp and cp_cost >= 450.0:
                        score -= 45.0

            st = self.skill_stats.get(slot_id) or {}
            avg_drop = float(st.get("avg_hp_drop", 0.0))
            if avg_drop != 0.0:
                score += max(-40.0, min(120.0, avg_drop * 150.0))
            return (-score, idx)

        return [sid for _idx, sid in sorted(enumerate(slot_ids), key=_score)]

    def record_mission_opener(self, mission_mode: str, opener_slot: str, duration_sec: float) -> None:
        """Track average run duration per turn-1 opening skill so A/B auto-tuner learns fastest opener."""
        mkey = str(mission_mode or "").strip()
        skey = str(opener_slot or "").strip()
        if not mkey or not skey or float(duration_sec) <= 1.0:
            return
        bucket = self.opener_stats.setdefault(mkey, {}).setdefault(skey, {"uses": 0.0, "avg_dur": 0.0})
        uses = float(bucket.get("uses", 0.0)) + 1.0
        prev = float(bucket.get("avg_dur", 0.0))
        bucket["uses"] = uses
        bucket["avg_dur"] = float(duration_sec) if prev <= 0.0 else _ema(prev, float(duration_sec), alpha=0.35)
        self._mark_dirty(flush=False)

    def choose_best_opener(self, mission_mode: str, candidate_slots: Sequence[str]) -> str | None:
        """Explore untried top-3 turn-1 openers (<2 runs), then lock onto the fastest average opener."""
        mkey = str(mission_mode or "").strip()
        cands = [str(s).strip() for s in candidate_slots if str(s).strip()][:3]
        if not mkey or len(cands) < 2:
            return None
        mstats = self.opener_stats.get(mkey) or {}
        for sid in cands:
            if float((mstats.get(sid) or {}).get("uses", 0.0)) < 2.0:
                return sid
        measured = [
            (float((mstats.get(sid) or {}).get("avg_dur", 1e9)), sid)
            for sid in cands
            if float((mstats.get(sid) or {}).get("avg_dur", 0.0)) > 0.0
        ]
        if len(measured) < 2:
            return None
        measured.sort(key=lambda item: item[0])
        return measured[0][1]

    def choose_smart_ai_decision(
        self,
        hud: BattleHudSnapshot,
        *,
        equipped_skill_ids: Sequence[str] = (),
        enemies: Sequence[DetectedEnemyTarget] = (),
        enemy_hp_ratio: float | None = None,
        turn_number: int = 1,
        restriction_active: bool = False,
        blocked_actions: set[str] | frozenset[str] = frozenset(),
        use_talent: bool = True,
        smart_hp_cp_awareness: bool = True,
        low_cp_threshold: float = 0.18,
        low_hp_threshold: float = 0.38,
        base_dir: Path | None = None,
        mission_mode: str = "",
        cooldown_slots: set[str] | frozenset[str] = frozenset(),
        exact_enemy_hp: Sequence[int] | None = None,
    ) -> tuple[CombatDecision | None, str, str]:
        """Choose best battle action dynamically using HP, CP, Cooldown, Damage, Effect, Enemies, & ML stats."""
        if restriction_active:
            if hud.attack_slot.status == "ready" and "attack" not in blocked_actions:
                return (
                    CombatDecision(
                        action_key="attack",
                        slot=hud.attack_slot,
                        reason="restriction_attack",
                        skill_kind="attack",
                    ),
                    "",
                    "Restriction -> Attack biasa",
                )
            if hud.charge_slot.status == "ready" and "charge" not in blocked_actions:
                return (
                    CombatDecision(
                        action_key="charge",
                        slot=hud.charge_slot,
                        reason="restriction_charge",
                        skill_kind="charge",
                    ),
                    "",
                    "Restriction -> Charge",
                )
            return None, "", "tidak ada aksi siap"

        primary_enemy_hp = min((e.hp_ratio for e in enemies), default=enemy_hp_ratio)
        max_enemy_hp = max((e.hp_ratio for e in enemies), default=enemy_hp_ratio)
        enemy_count = len(enemies)
        target_enemy = min(enemies, key=lambda e: (e.hp_ratio, e.index)) if enemies else None
        telemetry_suffix = f" | {format_enemy_status_line(enemies)}" if enemies else ""

        # Conserve CP & cooldowns when remaining HP can be finished with Basic Attack.
        avg_atk_drop = float((self.skill_stats.get("attack") or {}).get("avg_hp_drop", 0.0))
        can_basic_finish = False
        if (
            enemy_count <= 1
            and target_enemy is not None
            and target_enemy.est_cur_hp is not None
            and target_enemy.est_max_hp is not None
        ):
            est_basic_dmg = (
                max(120.0, avg_atk_drop * target_enemy.est_max_hp)
                if avg_atk_drop > 0.0
                else (140.0 + float(target_enemy.level or 40) * 3.5)
            )
            if target_enemy.est_cur_hp <= est_basic_dmg * 1.05:
                can_basic_finish = True

        if (
            enemy_count <= 1
            and (can_basic_finish or self.should_use_low_hp_finisher(primary_enemy_hp))
            and hud.attack_slot.status == "ready"
            and "attack" not in blocked_actions
        ):
            hp_pct = int(round(float(primary_enemy_hp or 0.0) * 100))
            if target_enemy is not None and target_enemy.est_cur_hp is not None and target_enemy.est_max_hp is not None:
                fin_lbl = f"Finisher Attack (sisa HP musuh ~{target_enemy.est_cur_hp:,}/{target_enemy.est_max_hp:,}, {hp_pct}%)"
            else:
                fin_lbl = f"Finisher Attack (HP musuh {hp_pct}%)"
            return (
                CombatDecision(
                    action_key="attack",
                    slot=hud.attack_slot,
                    reason=f"smart_ai_finisher({hp_pct}%)",
                    skill_kind="attack",
                ),
                "",
                fin_lbl,
            )

        ready_talents = (
            [
                slot
                for tid, slot in hud.talent_slots.items()
                if slot.status == "ready" and tid not in blocked_actions
            ]
            if use_talent
            else []
        )
        eff_low_cp = self.get_effective_low_cp_threshold(low_cp_threshold)
        low_cp_now = bool(
            smart_hp_cp_awareness
            and hud.cp_ratio is not None
            and float(hud.cp_ratio) <= eff_low_cp
        )
        if low_cp_now:
            if ready_talents:
                t_best = max(
                    ready_talents,
                    key=lambda s: float((self.skill_stats.get(s.slot_id) or {}).get("avg_hp_drop", 0.0)),
                )
                return (
                    CombatDecision(
                        action_key=t_best.slot_id,
                        slot=t_best,
                        reason="smart_ai_low_cp_talent",
                        skill_kind="talent",
                    ),
                    "talent",
                    f"CP rendah -> Talent {t_best.slot_id} (0 CP)",
                )
            if (
                enemy_count <= 1
                and primary_enemy_hp is not None
                and float(primary_enemy_hp) <= 0.30
                and hud.attack_slot.status == "ready"
                and "attack" not in blocked_actions
            ):
                hp_pct = int(round(float(primary_enemy_hp) * 100))
                return (
                    CombatDecision(
                        action_key="attack",
                        slot=hud.attack_slot,
                        reason=f"smart_ai_low_cp_finisher({hp_pct}%)",
                        skill_kind="attack",
                    ),
                    "",
                    f"CP rendah + musuh sekarat ({hp_pct}%) -> Finisher Attack tanpa Charge",
                )
            if hud.charge_slot.status == "ready" and "charge" not in blocked_actions:
                return (
                    CombatDecision(
                        action_key="charge",
                        slot=hud.charge_slot,
                        reason="smart_ai_low_cp_charge",
                        skill_kind="charge",
                    ),
                    "",
                    f"CP rendah ({int(round(float(hud.cp_ratio or 0.0) * 100))}%) -> Charge",
                )

        from bot.game_catalog import get_skill_info

        cat_root = base_dir if base_dir is not None else self.base_dir
        low_hp_now = hud.hp_ratio is not None and float(hud.hp_ratio) <= float(low_hp_threshold)
        cp_conserve_mode = hud.cp_ratio is not None and float(hud.cp_ratio) <= 0.40
        enemy_healthy = max_enemy_hp is None or float(max_enemy_hp) >= 0.40
        single_weak_enemy = enemy_count == 1 and primary_enemy_hp is not None and float(primary_enemy_hp) < 0.25

        candidates: list[tuple[float, str, object, str, str]] = []
        for idx, (bid, slot) in enumerate(hud.basic_slots.items()):
            if slot.status != "ready" or bid in blocked_actions:
                continue
            score = 10.0
            eff = ""
            skill_name = bid
            slot_num = int(bid[1:]) if len(bid) >= 2 and bid[1:].isdigit() else 0
            if 1 <= slot_num <= len(equipped_skill_ids):
                info = get_skill_info(equipped_skill_ids[slot_num - 1], cat_root)
                if info:
                    skill_name = str(info.get("name") or bid)
                    dmg = float(info.get("damage") or 0.0)
                    cp_cost = float(info.get("cp") or 0.0)
                    cd = float(info.get("cooldown") or 0.0)
                    eff = str(info.get("effect_type") or "").lower()
                    eff_dur = float(info.get("effect_duration") or 0.0)
                    eff_amt = float(info.get("effect_amount") or 0.0)
                    stype = str(info.get("type") or "").lower()
                    target_str = str(info.get("target") or "").lower()

                    score += min(130.0, dmg / 8.0)
                    if cp_conserve_mode and cp_cost > 0.0:
                        score -= min(60.0, cp_cost / 18.0)
                    if low_cp_now and cp_cost >= 450.0:
                        score -= 55.0

                    if turn_number <= 2 or enemy_healthy:
                        score += min(30.0, cd * 4.0)
                    elif single_weak_enemy and cd >= 4.0:
                        score -= 45.0

                    if low_hp_now:
                        if any(k in eff for k in ("heal", "purify", "add_hp", "add_all_hp")):
                            score += 260.0 + min(40.0, eff_amt / 50.0)
                        elif any(k in eff for k in ("stun", "blind", "dodge", "guard", "protection")):
                            score += 150.0
                    if enemy_healthy:
                        if "stun" in eff:
                            score += 90.0 + min(20.0, eff_dur * 5.0)
                        elif any(k in eff for k in ("burn", "bleed", "poison")):
                            score += 75.0 + min(20.0, eff_dur * 4.0)
                        elif any(k in eff for k in ("blind", "weak", "internal_injur", "berserker", "buff", "strengthen")):
                            score += 55.0
                    if enemy_count >= 2:
                        is_aoe = (
                            "all" in stype
                            or "all" in eff
                            or "all" in target_str
                            or "aoe" in target_str
                            or "multi" in eff
                            or "add_all" in eff
                        )
                        if is_aoe:
                            score += 95.0

            st = self.skill_stats.get(bid) or {}
            avg_drop = float(st.get("avg_hp_drop", 0.0))
            cd_obs = float(st.get("cd_turns", 0.0))
            if avg_drop > 0.0:
                score += max(-40.0, min(140.0, avg_drop * 160.0))
                if cd_obs > 0.0:
                    score += min(25.0, (avg_drop / max(1.0, cd_obs)) * 80.0)

            # Calibrate skill Damage/CP/CD against remaining enemy HP & CP
            if 1 <= slot_num <= len(equipped_skill_ids):
                info_cal = get_skill_info(equipped_skill_ids[slot_num - 1], cat_root)
                if info_cal:
                    cal_dmg = float(info_cal.get("damage") or 0.0)
                    cal_cp = float(info_cal.get("cp") or 0.0)
                    cal_cd = float(info_cal.get("cooldown") or 0.0)
                    cal_eff = str(info_cal.get("effect_type") or "").lower()
                    if (
                        enemy_count == 1
                        and target_enemy is not None
                        and target_enemy.est_cur_hp is not None
                        and target_enemy.est_max_hp is not None
                        and (cal_dmg > 0.0 or avg_drop > 0.0)
                    ):
                        est_skill_dmg = max(cal_dmg, avg_drop * target_enemy.est_max_hp)
                        if est_skill_dmg >= target_enemy.est_cur_hp and cal_cp <= 280.0 and cal_cd <= 2.0:
                            score += 65.0
                        elif target_enemy.est_cur_hp < est_skill_dmg * 0.45 and (cal_cp >= 420.0 or cal_cd >= 4.0):
                            score -= 55.0
                    if any(e.cp_ratio is not None and e.cp_ratio >= 0.50 for e in enemies):
                        if any(k in cal_eff for k in ("burn_cp", "drain_cp", "meridians_seal", "reduce_target_cp")):
                            score += 45.0

            candidates.append((score, "basic", slot, eff, f"{skill_name} [{bid}] (skor {score:.0f}){telemetry_suffix}"))

        for tid, slot in hud.talent_slots.items():
            if not use_talent or slot.status != "ready" or tid in blocked_actions:
                continue
            score = 65.0 + (30.0 if cp_conserve_mode else 0.0)
            st = self.skill_stats.get(tid) or {}
            avg_drop = float(st.get("avg_hp_drop", 0.0))
            if avg_drop > 0.0:
                score += max(-30.0, min(140.0, avg_drop * 160.0))
            candidates.append((score, "talent", slot, "talent", f"Talent {tid} (0 CP, skor {score:.0f})"))

        if enemies and not low_hp_now and len(candidates) >= 2:
            from bot.combat_lookahead import LookaheadCandidate, evaluate_2turn_combat_plan

            est_hp_base = float(target_enemy.est_max_hp) if (target_enemy and target_enemy.est_max_hp) else 1500.0
            la_cands: list[LookaheadCandidate] = []
            for _sc, knd, slt, _ef, _lb in candidates:
                st = self.skill_stats.get(slt.slot_id) or {}
                avg_drop = float(st.get("avg_hp_drop", 0.0))
                cd_v = float(st.get("cd_turns", 0.0))
                cp_r = 0.0
                aoe_f = False
                if knd == "basic" and len(slt.slot_id) >= 2 and slt.slot_id[1:].isdigit():
                    sidx = int(slt.slot_id[1:])
                    if 1 <= sidx <= len(equipped_skill_ids):
                        inf = get_skill_info(equipped_skill_ids[sidx - 1], cat_root)
                        if inf:
                            if avg_drop <= 0.0:
                                avg_drop = float(inf.get("damage") or 0.0) / max(300.0, est_hp_base)
                            cd_v = max(cd_v, float(inf.get("cooldown") or 0.0))
                            cp_r = float(inf.get("cp") or 0.0) / 3000.0
                            eff_s = str(inf.get("effect_type") or "").lower()
                            tgt_s = str(inf.get("target") or "").lower()
                            typ_s = str(inf.get("type") or "").lower()
                            aoe_f = any(w in f"{eff_s} {tgt_s} {typ_s}" for w in ("all", "aoe", "multi"))
                la_cands.append(
                    LookaheadCandidate(
                        action_key=slt.slot_id,
                        slot_kind=("jutsu" if knd == "basic" else knd),
                        est_dmg_ratio=max(0.08, avg_drop),
                        cp_cost_ratio=cp_r,
                        cd_turns=cd_v,
                        is_aoe=aoe_f,
                    )
                )
            plan = evaluate_2turn_combat_plan(
                [e.hp_ratio for e in enemies],
                la_cands,
                cp_ratio=hud.cp_ratio,
                low_cp_threshold=eff_low_cp,
                exact_enemy_hp=exact_enemy_hp,
                cooldown_slots=cooldown_slots,
            )
            if plan is not None:
                best_k, plan_reason = plan
                boosted: list[tuple[float, str, object, str, str]] = []
                for sc, knd, slt, ef, lb in candidates:
                    if slt.slot_id == best_k:
                        boost = 55.0 if "1T Kill" in plan_reason else 35.0
                        boosted.append((sc + boost, knd, slt, ef, f"{lb} · {plan_reason}"))
                    else:
                        boosted.append((sc, knd, slt, ef, lb))
                candidates = boosted

        if turn_number == 1 and mission_mode and len(candidates) >= 2:
            ranked_sids = [
                slt.slot_id
                for _sc, _k, slt, _ef, _lb in sorted(candidates, key=lambda item: item[0], reverse=True)
                if slt.slot_id not in cooldown_slots
            ]
            ab_slot = self.choose_best_opener(mission_mode, ranked_sids)
            if ab_slot is not None:
                candidates = [
                    (sc + 45.0, knd, slt, ef, f"{lb} · Opener A/B") if slt.slot_id == ab_slot else (sc, knd, slt, ef, lb)
                    for sc, knd, slt, ef, lb in candidates
                ]

        if candidates:
            _sc, kind, slot, eff, label = max(candidates, key=lambda c: c[0])
            return (
                CombatDecision(
                    action_key=slot.slot_id,
                    slot=slot,
                    reason=f"smart_ai_{kind}({slot.slot_id})",
                    skill_kind=kind,
                ),
                eff,
                label,
            )

        if hud.attack_slot.status == "ready" and "attack" not in blocked_actions:
            return (
                CombatDecision(
                    action_key="attack",
                    slot=hud.attack_slot,
                    reason="smart_ai_fallback_attack",
                    skill_kind="attack",
                ),
                "",
                "Semua skill cooldown -> Attack biasa",
            )
        if hud.charge_slot.status == "ready" and "charge" not in blocked_actions:
            return (
                CombatDecision(
                    action_key="charge",
                    slot=hud.charge_slot,
                    reason="smart_ai_fallback_charge",
                    skill_kind="charge",
                ),
                "",
                "Fallback -> Charge",
            )
        return None, "", "tidak ada slot siap"

    # ------------------------------------------------------------------
    # 2. Smart Friend Combo Ranker
    # ------------------------------------------------------------------

    @staticmethod
    def _norm_friend_key(name: str) -> str:
        return "".join(ch for ch in (name or "").strip().lower() if ch.isalnum())

    def record_friend_combo_run(
        self,
        friends: Sequence[str],
        duration_seconds: float | None,
        xp_gain: int = 0,
    ) -> None:
        clean = sorted({self._norm_friend_key(f) for f in friends if self._norm_friend_key(f)})
        if not clean or duration_seconds is None or duration_seconds < 1.0:
            return
        dur = float(duration_seconds)
        xp_hr = (float(max(0, xp_gain)) / dur) * 3600.0 if xp_gain > 0 else 0.0

        combo_key = "+".join(clean)
        cb = self.friend_combos.setdefault(combo_key, {"runs": 0.0, "avg_seconds": 0.0, "avg_xp_hr": 0.0})
        prev_r = cb.get("runs", 0.0)
        cb["avg_seconds"] = _ema(cb.get("avg_seconds") if prev_r > 0 else None, dur, alpha=0.30)
        if xp_hr > 0.0:
            cb["avg_xp_hr"] = _ema(cb.get("avg_xp_hr") if prev_r > 0 else None, xp_hr, alpha=0.30)
        cb["runs"] = prev_r + 1.0

        for fkey in clean:
            fb = self.friend_individual.setdefault(fkey, {"runs": 0.0, "avg_seconds": 0.0, "avg_xp_hr": 0.0})
            fr = fb.get("runs", 0.0)
            fb["avg_seconds"] = _ema(fb.get("avg_seconds") if fr > 0 else None, dur, alpha=0.30)
            if xp_hr > 0.0:
                fb["avg_xp_hr"] = _ema(fb.get("avg_xp_hr") if fr > 0 else None, xp_hr, alpha=0.30)
            fb["runs"] = fr + 1.0

        self._mark_dirty()

    def rank_friends_by_performance(
        self,
        cards: Sequence[FriendCard],
        my_level: int | None,
    ) -> list[FriendCard]:
        """Keep Lv <= my_level priority while favoring proven faster/higher-ROI friends."""
        def _score(card_idx_item: tuple[int, FriendCard]) -> tuple[float, int, float, int]:
            idx, c = card_idx_item
            fkey = self._norm_friend_key(c.name)
            st = self.friend_individual.get(fkey, {})
            runs = float(st.get("runs", 0.0))
            avg_sec = float(st.get("avg_seconds", 0.0)) if runs >= 2.0 else 0.0
            # Primary: higher speed tier if proven fast, secondary: closer to player level, then lower avg_seconds
            has_proven = 1 if (runs >= 2.0 and avg_sec > 0.0) else 0
            lv_val = float(c.level if c.level is not None else 0)
            if my_level is not None and c.level is not None and c.level > my_level:
                lv_val = -1000.0
            perf_bonus = (120.0 / max(10.0, avg_sec)) if has_proven else 0.0
            return (-(lv_val + perf_bonus * 2.5), -has_proven, avg_sec if has_proven else 9999.0, idx)

        return [c for _idx, c in sorted(enumerate(cards), key=_score)]

    # ------------------------------------------------------------------
    # 3. Self-Tuning Latency & Debounce
    # ------------------------------------------------------------------

    def record_transition_latency(self, kind: str, elapsed_seconds: float) -> None:
        if elapsed_seconds <= 0.0 or elapsed_seconds > 5.0:
            return
        st = self.latencies.setdefault(kind, {"samples": 0.0, "ema_sec": 0.0})
        cnt = st.get("samples", 0.0)
        st["ema_sec"] = _ema(st.get("ema_sec") if cnt > 0 else None, float(elapsed_seconds), alpha=0.25)
        st["samples"] = cnt + 1.0
        self._mark_dirty()

    def get_tuned_debounce(
        self,
        kind: str,
        default_sec: float,
        min_sec: float,
        max_sec: float,
    ) -> float:
        st = self.latencies.get(kind)
        if not st or float(st.get("samples", 0.0)) < 3.0:
            return default_sec
        ema_val = float(st.get("ema_sec", default_sec))
        # Target ~1.15x observed transition latency bounded cleanly inside [min_sec, max_sec].
        return max(min_sec, min(max_sec, ema_val * 1.15))

    # ------------------------------------------------------------------
    # 4. Self-Healing Local Adaptive Templates
    # ------------------------------------------------------------------

    def record_marginal_template_match(
        self,
        name: str,
        crop_bgr: np.ndarray | None,
        score: float,
        *,
        threshold: float = 0.80,
        expected_shape: tuple[int, int] | None = None,
    ) -> Path | None:
        if (
            not name
            or name.startswith(SELF_HEAL_EXCLUDED_PREFIXES)
            or crop_bgr is None
            or crop_bgr.size == 0
            or crop_bgr.ndim != 3
            or crop_bgr.shape[0] < 16
            or crop_bgr.shape[1] < 16
            or (expected_shape is not None and crop_bgr.shape[:2] != expected_shape)
            or float(crop_bgr.std()) < 18.0
            or score < threshold
            or score >= min(0.92, threshold + 0.08)
        ):
            self._marginal_streaks[name] = 0
            return None

        streak = self._marginal_streaks.get(name, 0) + 1
        self._marginal_streaks[name] = streak
        if streak < 2 or self.templates_local_dir is None or not self.persist:
            return None

        if self.base_dir is not None:
            orig_path = self.base_dir / "templates" / f"{name}.png"
            if orig_path.is_file():
                orig_raw = cv2.imread(str(orig_path), cv2.IMREAD_UNCHANGED)
                if orig_raw is not None and not is_valid_local_template_override(crop_bgr, orig_raw):
                    self._marginal_streaks[name] = 0
                    return None

        try:
            self.templates_local_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.templates_local_dir / f"{name}.png"
            if cv2.imwrite(str(out_path), crop_bgr):
                if name not in self.healed_templates:
                    self.healed_templates.append(name)
                self._marginal_streaks[name] = 0
                self._mark_dirty(flush=True)
                return out_path
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # 5. Auto-CP Threshold Learner
    # ------------------------------------------------------------------

    def record_cp_skill_outcome(self, cp_ratio: float | None, *, succeeded: bool) -> None:
        if cp_ratio is None or cp_ratio < 0.0 or cp_ratio > 1.0:
            return
        if not succeeded:
            self._cp_fail_samples += 1
            target = max(0.10, min(0.35, float(cp_ratio) + 0.04))
            self.learned_low_cp_threshold = _ema(self.learned_low_cp_threshold, target, alpha=0.35)
            self._mark_dirty()
        elif self.learned_low_cp_threshold is not None and cp_ratio < self.learned_low_cp_threshold:
            # Character successfully cast a skill slightly below current threshold -> edge downward safely.
            target = max(0.10, float(cp_ratio) - 0.01)
            self.learned_low_cp_threshold = _ema(self.learned_low_cp_threshold, target, alpha=0.12)
            self._dirty = True

    def get_effective_low_cp_threshold(self, configured_ratio: float) -> float:
        base = float(configured_ratio)
        if self.learned_low_cp_threshold is None or self._cp_fail_samples < 1:
            return base
        blended = 0.55 * float(self.learned_low_cp_threshold) + 0.45 * base
        return max(0.10, min(0.35, blended))

    # ------------------------------------------------------------------
    # 6. Forest Click-Offset Memory
    # ------------------------------------------------------------------

    def record_forest_offset_success(self, npc_tmpl: str, offset_idx: int) -> None:
        if offset_idx not in (0, 1, 2) or not npc_tmpl:
            return
        counts = self.forest_offsets.setdefault(npc_tmpl, {"0": 0, "1": 0, "2": 0})
        k = str(offset_idx)
        counts[k] = int(counts.get(k, 0)) + 1
        self._mark_dirty()

    def get_preferred_forest_offset_order(self, npc_tmpl: str) -> tuple[int, int, int]:
        counts = self.forest_offsets.get(npc_tmpl)
        if not counts:
            return (0, 1, 2)
        ordered = sorted((0, 1, 2), key=lambda idx: (-int(counts.get(str(idx), 0)), idx))
        return (ordered[0], ordered[1], ordered[2])

    def record_mission_walk_hotspot(self, mission_key: str, xf: float, yf: float) -> None:
        """Record an approach/walk click fraction that directly triggered a battle encounter."""
        key = str(mission_key or "").strip()
        if not key:
            return
        cx = max(0.06, min(0.96, float(xf)))
        cy = max(0.24, min(0.78, float(yf)))
        entries = self.mission_walk_hotspots.setdefault(key, [])
        merged = False
        for entry in entries:
            ex = float(entry.get("xf", 0.5))
            ey = float(entry.get("yf", 0.5))
            if ((ex - cx) ** 2 + (ey - cy) ** 2) ** 0.5 <= 0.08:
                entry["xf"] = round(_ema(ex, cx, alpha=0.35), 4)
                entry["yf"] = round(_ema(ey, cy, alpha=0.35), 4)
                entry["hits"] = float(entry.get("hits", 1.0)) + 1.0
                merged = True
                break
        if not merged:
            entries.append({"xf": round(cx, 4), "yf": round(cy, 4), "hits": 1.0})
        entries.sort(key=lambda item: float(item.get("hits", 0.0)), reverse=True)
        if len(entries) > 4:
            del entries[4:]
        self._mark_dirty()

    def get_mission_walk_hotspots(self, mission_key: str) -> list[tuple[float, float]]:
        """Return learned encounter walk fractions ordered from highest hit count to lowest."""
        key = str(mission_key or "").strip()
        if not key:
            return []
        entries = sorted(
            self.mission_walk_hotspots.get(key, ()),
            key=lambda item: float(item.get("hits", 0.0)),
            reverse=True,
        )
        return [(float(item["xf"]), float(item["yf"])) for item in entries if "xf" in item and "yf" in item]

    # ------------------------------------------------------------------
    # 7. Auto-Pilot Best ROI Memory & Report
    # ------------------------------------------------------------------

    def record_roi_run(
        self,
        mission_mode: str,
        profile_label: str,
        duration_seconds: float | None,
        xp_gain: int,
        gold_gain: int,
    ) -> None:
        if duration_seconds is None or duration_seconds < 1.0:
            return
        prof = (profile_label or mission_mode).strip()
        bucket = self.roi_profiles.setdefault(
            prof,
            {
                "mission_mode": mission_mode,
                "runs": 0,
                "total_xp": 0,
                "total_gold": 0,
                "total_seconds": 0.0,
            },
        )
        bucket["mission_mode"] = mission_mode
        bucket["runs"] = int(bucket.get("runs", 0)) + 1
        bucket["total_xp"] = int(bucket.get("total_xp", 0)) + max(0, int(xp_gain))
        bucket["total_gold"] = int(bucket.get("total_gold", 0)) + max(0, int(gold_gain))
        bucket["total_seconds"] = float(bucket.get("total_seconds", 0.0)) + float(duration_seconds)
        self._mark_dirty(flush=True)

    def record_mission_run_analytics(
        self,
        mission_mode: str,
        *,
        total_sec: float | None,
        walk_sec: float = 0.0,
        combat_sec: float = 0.0,
        turns: int = 0,
        waves: int = 0,
        charges: int = 0,
        xp_gain: int = 0,
        gold_gain: int = 0,
    ) -> dict[str, float] | None:
        """Continuously track walk/combat/menu breakdown, turn efficiency & XP/hr every run."""
        if total_sec is None or float(total_sec) <= 0.5:
            return None
        key = str(mission_mode or "unknown").strip() or "unknown"
        tot = float(total_sec)
        w_sec = max(0.0, min(tot, float(walk_sec)))
        c_sec = max(0.0, min(tot - w_sec, float(combat_sec)))
        m_sec = max(0.0, tot - w_sec - c_sec)
        t_cnt = max(0, int(turns))
        wv_cnt = max(0, int(waves))
        chg_cnt = max(0, int(charges))
        xp_hr = (max(0, int(xp_gain)) / tot) * 3600.0
        gold_hr = (max(0, int(gold_gain)) / tot) * 3600.0

        cur = self.mission_analytics.get(key)
        if cur is None:
            entry: dict[str, float] = {
                "runs": 1.0,
                "total_sec_sum": tot,
                "best_sec": tot,
                "last_sec": tot,
                "prev_ema_sec": tot,
                "ema_total_sec": tot,
                "ema_walk_sec": w_sec,
                "ema_combat_sec": c_sec,
                "ema_menu_sec": m_sec,
                "ema_turns": float(t_cnt),
                "ema_waves": float(wv_cnt),
                "ema_charges": float(chg_cnt),
                "avg_sec_per_turn": (c_sec / t_cnt) if t_cnt > 0 else 0.0,
                "ema_xp_hr": xp_hr,
                "ema_gold_hr": gold_hr,
                "delta_sec": 0.0,
            }
            self.mission_analytics[key] = entry
        else:
            prev_ema = float(cur.get("ema_total_sec", tot))
            new_ema = _ema(prev_ema, tot, alpha=0.30)
            ema_c = _ema(cur.get("ema_combat_sec"), c_sec, alpha=0.30)
            ema_t = _ema(cur.get("ema_turns"), float(t_cnt), alpha=0.30)
            entry = {
                "runs": float(cur.get("runs", 0.0)) + 1.0,
                "total_sec_sum": float(cur.get("total_sec_sum", 0.0)) + tot,
                "best_sec": min(float(cur.get("best_sec", tot)), tot),
                "last_sec": tot,
                "prev_ema_sec": prev_ema,
                "ema_total_sec": new_ema,
                "ema_walk_sec": _ema(cur.get("ema_walk_sec"), w_sec, alpha=0.30),
                "ema_combat_sec": ema_c,
                "ema_menu_sec": _ema(cur.get("ema_menu_sec"), m_sec, alpha=0.30),
                "ema_turns": ema_t,
                "ema_waves": _ema(cur.get("ema_waves"), float(wv_cnt), alpha=0.30),
                "ema_charges": _ema(cur.get("ema_charges"), float(chg_cnt), alpha=0.30),
                "avg_sec_per_turn": (ema_c / ema_t) if ema_t > 0.2 else 0.0,
                "ema_xp_hr": _ema(cur.get("ema_xp_hr"), xp_hr, alpha=0.30),
                "ema_gold_hr": _ema(cur.get("ema_gold_hr"), gold_hr, alpha=0.30),
                "delta_sec": tot - prev_ema,
            }
            self.mission_analytics[key] = entry
        self._mark_dirty(flush=True)
        return entry

    def get_live_learning_summary(self, mission_mode: str) -> str:
        """Build a concise 1-line Indonesian Auto-Learn report for logs & HUD."""
        entry = self.mission_analytics.get(str(mission_mode or "").strip())
        if not entry:
            return ""
        runs = int(round(float(entry.get("runs", 0.0))))
        ema_t = float(entry.get("ema_total_sec", 0.0))
        best_t = float(entry.get("best_sec", 0.0))
        delta = float(entry.get("delta_sec", 0.0))
        walk_t = float(entry.get("ema_walk_sec", 0.0))
        combat_t = float(entry.get("ema_combat_sec", 0.0))
        menu_t = float(entry.get("ema_menu_sec", 0.0))
        turns = float(entry.get("ema_turns", 0.0))
        xp_hr = int(round(float(entry.get("ema_xp_hr", 0.0))))
        delta_tag = f" ({delta:+.1f}d)" if runs >= 2 else ""

        top_skills = sorted(
            (
                (k, float(v.get("avg_hp_drop", 0.0)))
                for k, v in self.skill_stats.items()
                if float(v.get("uses", 0.0)) > 0 and float(v.get("avg_hp_drop", 0.0)) > 0.01
            ),
            key=lambda x: x[1],
            reverse=True,
        )[:2]
        sk_part = ""
        if top_skills:
            sk_part = " | Top: " + ", ".join(f"{k}({int(round(d * 100))}%)" for k, d in top_skills)
        hs_cnt = len(self.mission_walk_hotspots.get(str(mission_mode or "").strip(), ()))
        hs_part = f" | Spot:{hs_cnt}" if hs_cnt > 0 else ""
        return (
            f"Learn({runs}x): {ema_t:.1f}d avg{delta_tag} (Best {best_t:.1f}d) · "
            f"Menu {menu_t:.0f}d/Jln {walk_t:.0f}d/Cbt {combat_t:.0f}d({turns:.1f}t) · "
            f"{xp_hr:,} XP/j{sk_part}{hs_part}"
        )

    def get_all_time_roi_summary(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for prof, stats in self.roi_profiles.items():
            runs = int(stats.get("runs", 0))
            tot_sec = float(stats.get("total_seconds", 0.0))
            tot_xp = float(stats.get("total_xp", 0.0))
            tot_gold = float(stats.get("total_gold", 0.0))
            if runs <= 0 or tot_sec <= 0.0:
                continue
            rows.append(
                {
                    "profile": prof,
                    "mission_mode": str(stats.get("mission_mode") or ""),
                    "runs": runs,
                    "avg_seconds": tot_sec / runs,
                    "xp_per_hour": (tot_xp / tot_sec) * 3600.0,
                    "gold_per_hour": (tot_gold / tot_sec) * 3600.0,
                }
            )
        rows.sort(key=lambda item: float(item["xp_per_hour"]), reverse=True)
        return rows

    def get_best_profile_for_mission(self, mission_mode: str) -> str | None:
        for row in self.get_all_time_roi_summary():
            if row.get("mission_mode") == mission_mode:
                return str(row["profile"])
        return None

    def format_brain_report(self) -> str:
        lines: list[str] = []
        roi_rows = self.get_all_time_roi_summary()
        if roi_rows:
            top = roi_rows[0]
            lines.append(
                f"🏆 **Best ROI:** `{top['profile']}` ({int(round(float(top['xp_per_hour']))):,} XP/j | {int(top['runs'])}x)"
            )
        else:
            lines.append("🏆 **Best ROI:** Belum ada data misi selesai.")

        top_skills = sorted(
            (
                (k, float(v.get("avg_hp_drop", 0.0)), float(v.get("cd_turns", 0.0)), int(v.get("uses", 0.0)))
                for k, v in self.skill_stats.items()
                if float(v.get("uses", 0.0)) > 0
            ),
            key=lambda x: x[1],
            reverse=True,
        )[:4]
        if top_skills:
            sk_str = ", ".join(f"`{k}` (~{int(round(d * 100))}% HP, CD {cd:.1f}t)" for k, d, cd, _u in top_skills)
            lines.append(f"⚔️ **Top Skill:** {sk_str}")

        combos = sorted(
            (
                (k, int(v.get("runs", 0.0)), float(v.get("avg_seconds", 0.0)))
                for k, v in self.friend_combos.items()
                if float(v.get("runs", 0.0)) > 0 and float(v.get("avg_seconds", 0.0)) > 0
            ),
            key=lambda x: x[2],
        )
        if combos:
            c_key, c_runs, c_sec = combos[0]
            lines.append(f"👥 **Duet Tercepat:** `{c_key}` ({c_sec:.1f}d avg, {c_runs}x)")

        if self.latencies:
            lat_str = ", ".join(
                f"{k}={int(round(float(v.get('ema_sec', 0.0)) * 1000))}ms"
                for k, v in sorted(self.latencies.items())
            )
            lines.append(f"⚡ **Latency:** {lat_str}")

        if self.learned_low_cp_threshold is not None:
            lines.append(f"🔵 **Auto-CP Charge:** `{int(round(self.learned_low_cp_threshold * 100))}%` ({self._cp_fail_samples} sampel)")

        if self.forest_offsets:
            off_parts = [
                f"{npc}→#{self.get_preferred_forest_offset_order(npc)[0]}"
                for npc in sorted(self.forest_offsets)[:4]
            ]
            lines.append(f"🌲 **Forest Offset:** {', '.join(off_parts)}")

        if self.healed_templates:
            lines.append(f"🩹 **Self-Healed:** {', '.join(self.healed_templates[:6])}")

        if self.mission_analytics:
            m_parts = [
                f"`{mk}` {float(mv.get('ema_total_sec', 0.0)):.1f}d avg ({int(round(float(mv.get('runs', 0.0))))}x, Jln {float(mv.get('ema_walk_sec', 0.0)):.0f}d / Cbt {float(mv.get('ema_combat_sec', 0.0)):.0f}d)"
                for mk, mv in sorted(self.mission_analytics.items())[:3]
            ]
            lines.append(f"🧠 **Auto-Learn Misi:** {', '.join(m_parts)}")

        if self.mission_walk_hotspots:
            hs_tot = sum(len(v) for v in self.mission_walk_hotspots.values())
            lines.append(f"🗺️ **Walk Hotspots:** {hs_tot} titik di {len(self.mission_walk_hotspots)} misi")

        return "\n".join(lines)
