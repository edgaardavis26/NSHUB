"""PC hardware tier auto-benchmarking, click-reaction check, and proactive Ruffle lag prediction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time

import numpy as np


def check_click_reaction(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    pt: tuple[int, int],
    *,
    half: int = 14,
) -> float:
    """Return mean absolute pixel delta [0..255] inside a local patch around `pt` after a click."""
    if (
        before_bgr is None
        or after_bgr is None
        or before_bgr.ndim != 3
        or after_bgr.ndim != 3
        or before_bgr.shape != after_bgr.shape
    ):
        return 0.0
    fh, fw = before_bgr.shape[:2]
    cx, cy = int(pt[0]), int(pt[1])
    x0 = max(0, cx - half)
    x1 = min(fw, cx + half + 1)
    y0 = max(0, cy - half)
    y1 = min(fh, cy + half + 1)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return 0.0
    patch_a = before_bgr[y0:y1, x0:x1].astype(np.int16)
    patch_b = after_bgr[y0:y1, x0:x1].astype(np.int16)
    return float(np.abs(patch_b - patch_a).mean())


@dataclass
class PerformanceWatchdog:
    """Measures capture latency & mission duration drift to predict Ruffle memory leaks early."""

    capture_ema_ms: float = 0.0
    capture_samples: int = 0
    pc_tier: str = "normal"  # "fast" | "normal" | "lite"
    mission_histories: dict[str, deque[float]] = field(default_factory=dict)
    mission_baselines: dict[str, float] = field(default_factory=dict)
    mission_slow_streaks: dict[str, int] = field(default_factory=dict)
    runs_since_refresh: int = 0
    last_proactive_refresh_at: float = 0.0
    last_telemetry: dict[str, object] = field(default_factory=dict)

    def record_capture_ms(self, ms: float) -> str:
        val = max(0.5, float(ms))
        if self.capture_samples == 0 or self.capture_ema_ms <= 0.0:
            self.capture_ema_ms = val
        else:
            self.capture_ema_ms = self.capture_ema_ms * 0.85 + val * 0.15
        self.capture_samples += 1
        if self.capture_ema_ms < 22.0:
            self.pc_tier = "fast"
        elif self.capture_ema_ms <= 55.0:
            self.pc_tier = "normal"
        else:
            self.pc_tier = "lite"
        return self.pc_tier

    def record_mission_duration(self, mission_mode: str, duration_sec: float | None) -> dict[str, object]:
        if duration_sec is None or float(duration_sec) <= 1.0:
            return {}
        key = str(mission_mode or "").strip() or "default"
        dur = float(duration_sec)
        hist = self.mission_histories.setdefault(key, deque(maxlen=12))
        prev_list = list(hist)

        base = self.mission_baselines.get(key)
        slow_streak = self.mission_slow_streaks.get(key, 0)
        z_score = 0.0
        slowdown_pct = 0.0

        if base is None:
            base = dur
            self.mission_baselines[key] = base
        elif len(prev_list) >= 3:
            mean_prev = sum(prev_list) / float(len(prev_list))
            var_prev = sum((x - mean_prev) ** 2 for x in prev_list) / float(len(prev_list))
            std_prev = max(2.5, math.sqrt(var_prev))
            z_score = (dur - base) / std_prev
            slowdown_pct = ((dur - base) / max(1.0, base)) * 100.0
            if slowdown_pct >= 22.0 or z_score >= 2.0:
                slow_streak += 1
            else:
                slow_streak = 0
                # Slowly adapt baseline when not actively degrading
                base = base * 0.85 + dur * 0.15
                self.mission_baselines[key] = base
        else:
            base = min(base, dur) * 0.4 + base * 0.6 if dur < base else base * 0.8 + dur * 0.2
            self.mission_baselines[key] = base
            slow_streak = 0

        self.mission_slow_streaks[key] = slow_streak
        self.runs_since_refresh += 1
        hist.append(dur)
        telemetry = {
            "mission_mode": key,
            "runs": len(hist),
            "baseline_sec": round(base, 2),
            "last_sec": round(dur, 2),
            "slowdown_pct": round(slowdown_pct, 1),
            "z_score": round(z_score, 2),
            "slow_streak": slow_streak,
        }
        self.last_telemetry = telemetry
        return telemetry

    def should_proactive_refresh(
        self,
        mission_mode: str,
        now: float | None = None,
        *,
        min_cooldown_sec: float = 600.0,
    ) -> tuple[bool, str]:
        now_t = time.monotonic() if now is None else float(now)
        if self.last_proactive_refresh_at > 0.0 and (now_t - self.last_proactive_refresh_at) < min_cooldown_sec:
            return False, ""
        if self.capture_samples >= 20 and self.capture_ema_ms >= 185.0 and self.runs_since_refresh >= 2:
            return True, (
                f"Proactive Anti-Lag: tangkapan layar berat ({self.capture_ema_ms:.0f}ms)"
                " -> refresh RAM Ruffle otomatis"
            )
        if self.runs_since_refresh >= 15 and self.capture_ema_ms >= 110.0:
            return True, (
                f"Proactive Anti-Lag: pembersihan RAM Ruffle rutin setelah {self.runs_since_refresh} misi"
                f" ({self.capture_ema_ms:.0f}ms)"
            )
        key = str(mission_mode or "").strip() or "default"
        hist = self.mission_histories.get(key)
        if not hist or len(hist) < 5:
            return False, ""
        base = self.mission_baselines.get(key, 0.0)
        if base <= 1.0:
            return False, ""
        slow_streak = self.mission_slow_streaks.get(key, 0)
        z_score = float(self.last_telemetry.get("z_score", 0.0)) if self.last_telemetry.get("mission_mode") == key else 0.0
        slow_pct = float(self.last_telemetry.get("slowdown_pct", 0.0)) if self.last_telemetry.get("mission_mode") == key else 0.0

        if slow_streak >= 3 and slow_pct >= 22.0:
            return True, f"Proactive Anti-Lag: durasi misi melambat +{slow_pct:.0f}% ({slow_streak}x berturut-turut vs baseline {base:.1f}d)"
        if z_score >= 2.2 and slow_pct >= 22.0 and slow_streak >= 2:
            return True, f"Proactive Anti-Lag: anomali lag browser (z={z_score:.1f}, +{slow_pct:.0f}%)"
        # Rolling 3-run average slowdown guard (>30% slower than baseline even without high capture ms)
        if len(hist) >= 6:
            recent3 = list(hist)[-3:]
            recent3_avg = sum(recent3) / 3.0
            if recent3_avg >= base * 1.30 and (recent3_avg - base) >= 12.0:
                pct3 = ((recent3_avg - base) / max(1.0, base)) * 100.0
                return True, (
                    f"Proactive Anti-Lag: rata-rata 3 run terakhir melambat +{pct3:.0f}% "
                    f"({recent3_avg:.1f}d vs baseline {base:.1f}d) -> reload bersih di sela misi"
                )
        return False, ""

    def mark_refreshed(self, now: float | None = None) -> None:
        self.last_proactive_refresh_at = time.monotonic() if now is None else float(now)
        self.mission_slow_streaks.clear()
        self.runs_since_refresh = 0

    def format_perf_badge(self) -> str:
        if self.capture_samples <= 0:
            return "PC: --"
        return f"PC: {self.pc_tier.upper()} {int(round(self.capture_ema_ms))}ms"
