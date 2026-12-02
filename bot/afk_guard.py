"""Windows AFK Anti-Sleep guard and Discord overnight session digest formatter."""

from __future__ import annotations

import ctypes
import sys

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002


class WindowsKeepAwake:
    """Prevent Windows sleep / monitor power-off while unattended macro sessions run."""

    def __init__(self) -> None:
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def acquire(self, *, keep_display: bool = True) -> bool:
        if self._active:
            return True
        if sys.platform != "win32":
            self._active = True
            return True
        flags = _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED
        if keep_display:
            flags |= _ES_DISPLAY_REQUIRED
        try:
            k32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
            if k32 is None:
                return False
            res = k32.SetThreadExecutionState(flags)
            self._active = bool(res != 0)
            return self._active
        except Exception:
            return False

    def release(self) -> None:
        if not self._active:
            return
        self._active = False
        if sys.platform != "win32":
            return
        try:
            k32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
            if k32 is not None:
                k32.SetThreadExecutionState(_ES_CONTINUOUS)
        except Exception:
            pass


def _fmt_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h = secs // 3600
    m = (secs % 3600) // 60
    s = secs % 60
    if h > 0:
        return f"{h}j {m}m {s}d"
    if m > 0:
        return f"{m}m {s}d"
    return f"{s}d"


def build_overnight_digest(
    *,
    username: str,
    mission_name: str,
    runs_completed: int,
    elapsed_seconds: float,
    start_level: int | None,
    current_level: int | None,
    xp_gained: int,
    gold_gained: int,
    xp_per_hour: float | None,
    avg_run_seconds: float | None,
    best_run_seconds: float | None,
    refreshes: int,
    recoveries: int,
    stop_reason: str,
    last_action: str,
    is_success: bool,
) -> tuple[str, str, int]:
    """Build rich Discord session summary embed tuple (title, description, color)."""
    lv_start = f"Lv {start_level}" if start_level is not None else "Lv ?"
    lv_now = f"Lv {current_level}" if current_level is not None else "Lv ?"
    lv_gain = (
        f" (+{current_level - start_level})"
        if (start_level is not None and current_level is not None and current_level > start_level)
        else ""
    )
    xp_hr_str = f"{int(round(xp_per_hour)):,}" if xp_per_hour is not None else "--"
    avg_str = f"{avg_run_seconds:.1f}d" if avg_run_seconds is not None else "--"
    best_str = f"{best_run_seconds:.1f}d" if best_run_seconds is not None else "--"

    title = "✅ Rekap Sesi NSHUB" if is_success else f"🛌 Ringkasan Sesi NSHUB ({stop_reason})"
    color = 0x22C55E if is_success else 0x38BDF8
    desc = (
        f"**Karakter:** `{username or '-'}`\n"
        f"**Misi:** {mission_name or '-'}\n"
        f"**Misi Selesai:** {runs_completed}x | **Durasi Sesi:** {_fmt_duration(elapsed_seconds)}\n"
        f"**Kecepatan Run:** Avg {avg_str} | Best {best_str}\n"
        f"**Level:** {lv_start} → {lv_now}{lv_gain}\n"
        f"**Hasil Total:** +{max(0, int(xp_gained)):,} XP | +{max(0, int(gold_gained)):,} Gold (~{xp_hr_str} XP/jam)\n"
        f"**Stabilitas:** Refresh {int(refreshes)}x | Auto-Recovery {int(recoveries)}x\n"
        f"**Alasan Berhenti:** `{stop_reason}`\n"
        f"**Aksi Terakhir:** `{last_action or '-'}`"
    )
    return title, desc, color
