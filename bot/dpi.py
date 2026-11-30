"""Windows DPI awareness, cursor tracking, and global hotkey helpers."""

from __future__ import annotations

import ctypes
import sys

VK_LBUTTON = 0x01
VK_ESCAPE = 0x1B
VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def enable_dpi_awareness() -> None:
    """Enable per-monitor DPI awareness on Windows so captures and clicks align 1:1."""
    if sys.platform != "win32":
        return

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except (AttributeError, OSError):
        pass

    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def is_key_pressed(vk_code: int) -> bool:
    """Return True if a virtual key is currently held down on Windows."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(int(vk_code)) & 0x8000)
    except (AttributeError, OSError):
        return False


def get_cursor_pos() -> tuple[int, int] | None:
    """Return current Windows desktop cursor coordinates (x, y)."""
    if sys.platform != "win32":
        return None
    try:
        pt = _Point()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
    except (AttributeError, OSError):
        pass
    return None


def is_emergency_stop_triggered() -> bool:
    """Return True when F8 is pressed or cursor is moved to top-left corner (<=2, <=2)."""
    if is_key_pressed(VK_F8):
        return True
    pos = get_cursor_pos()
    if pos is not None and pos[0] <= 2 and pos[1] <= 2:
        return True
    return False
