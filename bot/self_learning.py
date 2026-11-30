"""Lightweight persistent self-learning engine for NSHUB (nshub_brain.json + templates_local/)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from bot.combat_slots import BattleHudSnapshot
from bot.progress import FriendCard

BRAIN_FILENAME = "nshub_brain.json"
TEMPLATES_LOCAL_DIRNAME = "templates_local"
SELF_HEAL_EXCLUDED_PREFIXES: tuple[str, ...] = ("npc_", "enemy_", "slot_", "char_slot_")


def estimate_enemy_hp_ratio(frame_bgr: np.ndarray) -> float | None:
    """Estimate active enemy HP bar fill ratio [0.0, 1.0] in the right battle zone."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 120 or frame_bgr.shape[1] < 200:
        return None
    fh, fw = frame_bgr.shape[:2]
    x0 = int(fw * 0.52)
    x1 = int(fw * 0.96)
    y0 = int(fh * 0.14)
    y1 = int(fh * 0.72)
    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    # Ninja Saga enemy HP bars have bright red/orange fill rows against dark border/empty tracks.
    red_mask = (r >= 135) & (r - g >= 55) & (r - b >= 70)
    dark_track = (r <= 58) & (g <= 58) & (b <= 58)
    row_red_counts = red_mask.sum(axis=1)
    best_band_y: int | None = None
    best_red = 0
    for ry in range(0, max(1, roi.shape[0] - 4)):
        cnt = int(row_red_counts[ry : ry + 4].sum())
        if cnt > best_red:
            best_red = cnt
            best_band_y = ry
    if best_band_y is None or best_red < 16:
        return None

    band_red = red_mask[best_band_y : best_band_y + 4, :].any(axis=0)
    red_xs = np.where(band_red)[0]
    if not len(red_xs):
        return None
    left_x = int(red_xs.min())
    right_red_x = int(red_xs.max())
    filled_span = right_red_x - left_x + 1
    if filled_span < 8:
        return None

    # Measure total bar track width extending right of left_x (red fill + dark empty remainder).
    band_bar = (band_red | dark_track[best_band_y : best_band_y + 4, :].any(axis=0))[left_x : min(roi.shape[1], left_x + 180)]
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
    return max(0.0, min(1.0, float(filled_span) / float(total_w)))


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

        return "\n".join(lines)
