"""Thread-safe ON/OFF macro toggle controller and global Windows hotkey monitor."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from typing import Callable

from bot.dpi import (
    VK_F8,
    VK_F10,
    get_cursor_pos,
    is_key_pressed,
)

logger = logging.getLogger("ninjasaga_boss_macro")

VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt
VK_X = ord("X")
VK_M = ord("M")
VK_Q = ord("Q")

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001


class MacroController:
    """Thread-safe pause/resume (ON/OFF) and stop state shared by runner, HUD, and hotkeys."""

    def __init__(self, *, start_active: bool = True) -> None:
        self._lock = threading.Lock()
        self._active = start_active
        self._stop_requested = False
        self._state_seq = 0
        self._wake_event = threading.Event()
        self._listeners: list[Callable[[bool, bool], None]] = []

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return not self._active

    @property
    def stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested

    def add_listener(self, cb: Callable[[bool, bool], None]) -> None:
        with self._lock:
            self._listeners.append(cb)

    def _notify(self) -> None:
        with self._lock:
            active = self._active
            stopped = self._stop_requested
            cbs = list(self._listeners)
        for cb in cbs:
            try:
                cb(active, stopped)
            except Exception:
                pass

    def toggle(self, source: str = "hotkey") -> bool:
        """Toggle ON/OFF state. Returns the new active state."""
        with self._lock:
            if self._stop_requested:
                return False
            self._active = not self._active
            self._state_seq += 1
            new_state = self._active
        self._wake_event.set()
        logger.info("Macro di-toggle [%s] -> %s", source, "ON (AKTIF)" if new_state else "OFF (JEDA)")
        self._notify()
        return new_state

    def set_active(self, active: bool, source: str = "ui") -> None:
        with self._lock:
            if self._stop_requested or self._active == active:
                return
            self._active = active
            self._state_seq += 1
        self._wake_event.set()
        logger.info("Macro diatur [%s] -> %s", source, "ON (AKTIF)" if active else "OFF (JEDA)")
        self._notify()

    def request_stop(self, source: str = "hotkey") -> None:
        with self._lock:
            if self._stop_requested:
                return
            self._stop_requested = True
            self._active = False
            self._state_seq += 1
        self._wake_event.set()
        logger.info("Stop diminta [%s]. Menghentikan macro.", source)
        self._notify()

    def sleep_interruptible(self, seconds: float) -> None:
        """Sleep up to `seconds`, waking immediately if paused or stopped."""
        if seconds <= 0:
            return
        deadline = time.monotonic() + seconds
        while True:
            with self._lock:
                if self._stop_requested or not self._active:
                    return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._wake_event.clear()
            self._wake_event.wait(timeout=min(0.06, remaining))

    def wait_until_active(self, poll_step: float = 0.1) -> bool:
        """Block cleanly while paused. Returns True when active, False if stopped."""
        while True:
            with self._lock:
                if self._stop_requested:
                    return False
                if self._active:
                    return True
            self._wake_event.clear()
            self._wake_event.wait(timeout=poll_step)


class GlobalHotkeyListener:
    """Monitors Windows global hotkeys (Alt+X, Ctrl+Alt+M, F8 to toggle; Ctrl+Alt+Q to stop)."""

    def __init__(
        self,
        controller: MacroController,
        *,
        enable_corner_failsafe: bool = True,
        poll_interval: float = 0.03,
    ) -> None:
        self.controller = controller
        self.enable_corner_failsafe = enable_corner_failsafe
        self.poll_interval = poll_interval
        self._stop_thread = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_toggle_at = 0.0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_thread.clear()
        self._thread = threading.Thread(target=self._run, name="GlobalHotkeyListener", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_thread.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _trigger_toggle(self, source: str) -> None:
        now = time.monotonic()
        if (now - self._last_toggle_at) < 0.25:
            return
        self._last_toggle_at = now
        self.controller.toggle(source=source)

    @staticmethod
    def _async_state(vk: int) -> int:
        if sys.platform != "win32":
            return 0
        try:
            return int(ctypes.windll.user32.GetAsyncKeyState(int(vk))) & 0xFFFF
        except (AttributeError, OSError):
            return 0

    def _run(self) -> None:
        # Flush stale bit-0 key history before polling.
        for vk in (VK_F8, VK_X, VK_M, VK_Q):
            self._async_state(vk)

        registered_ids: list[int] = []
        msg_struct = None
        if sys.platform == "win32":
            try:
                from ctypes import wintypes

                u32 = ctypes.windll.user32
                hotkeys = (
                    (1, MOD_ALT | MOD_NOREPEAT, VK_X),
                    (2, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_M),
                    (3, MOD_NOREPEAT, VK_F8),
                    (5, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_Q),
                )
                for hid, mods, vk in hotkeys:
                    if u32.RegisterHotKey(None, hid, mods, vk):
                        registered_ids.append(hid)
                msg_struct = wintypes.MSG()
            except Exception:
                registered_ids = []

        prev_f8 = False
        prev_alt_x = False
        prev_ctrl_alt_m = False
        prev_ctrl_alt_q = False

        try:
            while not self._stop_thread.is_set() and not self.controller.stop_requested:
                # 1. Process Win32 WM_HOTKEY events if RegisterHotKey succeeded
                if registered_ids and msg_struct is not None:
                    u32 = ctypes.windll.user32
                    while u32.PeekMessageW(ctypes.byref(msg_struct), None, WM_HOTKEY, WM_HOTKEY, PM_REMOVE):
                        hid = int(msg_struct.wParam)
                        if hid == 1:
                            self._trigger_toggle("Alt+X")
                        elif hid == 2:
                            self._trigger_toggle("Ctrl+Alt+M")
                        elif hid == 3:
                            self._trigger_toggle("F8")
                        elif hid == 5:
                            self.controller.request_stop("Ctrl+Alt+Q")
                            return

                # 2. Poll GetAsyncKeyState (catches quick taps via 0x0001 and held keys via 0x8000)
                f8_raw = self._async_state(VK_F8)
                f8_down = bool(f8_raw & 0x8000)
                f8_tapped = bool(f8_raw & 0x0001) and not prev_f8
                if (f8_down and not prev_f8) or f8_tapped:
                    self._trigger_toggle("F8")
                prev_f8 = f8_down

                alt_down = is_key_pressed(VK_MENU)
                ctrl_down = is_key_pressed(VK_CONTROL)

                x_raw = self._async_state(VK_X)
                alt_x_now = alt_down and not ctrl_down and bool(x_raw & 0x8001)
                if alt_x_now and not prev_alt_x:
                    self._trigger_toggle("Alt+X")
                prev_alt_x = alt_down and bool(x_raw & 0x8000)

                m_raw = self._async_state(VK_M)
                cam_now = ctrl_down and alt_down and bool(m_raw & 0x8001)
                if cam_now and not prev_ctrl_alt_m:
                    self._trigger_toggle("Ctrl+Alt+M")
                prev_ctrl_alt_m = ctrl_down and alt_down and bool(m_raw & 0x8000)

                q_raw = self._async_state(VK_Q)
                caq_now = ctrl_down and alt_down and bool(q_raw & 0x8001)
                if caq_now and not prev_ctrl_alt_q:
                    self.controller.request_stop("Ctrl+Alt+Q")
                    return
                prev_ctrl_alt_q = ctrl_down and alt_down and bool(q_raw & 0x8000)

                # 3. Top-left (0, 0) failsafe pauses macro instead of needing hard kill
                if self.enable_corner_failsafe and self.controller.is_active:
                    pos = get_cursor_pos()
                    if pos is not None and pos[0] <= 2 and pos[1] <= 2:
                        self._trigger_toggle("Pojok (0,0)")

                time.sleep(self.poll_interval)
        finally:
            if registered_ids and sys.platform == "win32":
                u32 = ctypes.windll.user32
                for hid in registered_ids:
                    try:
                        u32.UnregisterHotKey(None, hid)
                    except Exception:
                        pass
