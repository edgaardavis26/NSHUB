"""Cursor-free Chromium CDP backend for running Ninja Saga on a secondary monitor."""

from __future__ import annotations

import base64
import json
import logging
import lzma
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from bot.amf_reader import (
    AmfDailyStatus,
    AmfFriendInfo,
    AmfHuntingBoss,
    AmfLiveSnapshot,
    AmfPlayerStats,
    AmfSkillLoadout,
    decode_amf_messages,
    parse_amf_full_payload,
    parse_amf_network_payload,
    sanitize_amf_for_schema,
)
from bot.config import GameRegion
from bot.dpi import is_emergency_stop_triggered
from bot.hotkeys import MacroController
from bot.progress import _normalize_ocr_fuzzy
from bot.runner import MacroPausedInterrupt

logger = logging.getLogger("ninjasaga_boss_macro")


class CdpProtocolError(RuntimeError):
    """Raised when Chromium DevTools Protocol returns a protocol error."""


@dataclass(frozen=True)
class MonitorBounds:
    """Windows monitor bounds in virtual desktop coordinates."""

    left: int
    top: int
    width: int
    height: int
    is_primary: bool = False


def get_monitors() -> list[MonitorBounds]:
    """Enumerate attached monitors via mss (index 1..N), with Linux/Xvfb fallback."""
    try:
        import mss

        with mss.MSS() as sct:
            raw = sct.monitors[1:]
            result: list[MonitorBounds] = []
            for idx, item in enumerate(raw):
                result.append(
                    MonitorBounds(
                        left=int(item["left"]),
                        top=int(item["top"]),
                        width=int(item["width"]),
                        height=int(item["height"]),
                        is_primary=bool(item.get("is_primary", idx == 0)),
                    )
                )
            if result:
                return result
    except Exception as exc:
        logger.debug("Fallback monitor default karena mss gagal: %s", exc)

    sw = int(os.environ.get("SCREEN_WIDTH", "1100"))
    sh = int(os.environ.get("SCREEN_HEIGHT", "1650"))
    return [MonitorBounds(left=0, top=0, width=sw, height=sh, is_primary=True)]


def format_monitor_label(index: int, mon: MonitorBounds, total: int) -> str:
    """Create a human-readable monitor label showing position and resolution."""
    if mon.is_primary:
        tag = "Utama"
    elif total > 1 and index == 0 and mon.left < 0:
        tag = "Kiri"
    elif total > 1 and index == total - 1 and mon.left > 0:
        tag = "Kanan"
    else:
        tag = "Sekunder"
    return f"Layar {index + 1} ({tag}): {mon.width}x{mon.height} ({mon.left},{mon.top})"


def list_monitor_choices() -> list[tuple[int, MonitorBounds, str]]:
    """Return [(index, MonitorBounds, label), ...] for all detected monitors."""
    monitors = get_monitors()
    total = len(monitors)
    return [(idx, mon, format_monitor_label(idx, mon, total)) for idx, mon in enumerate(monitors)]


def find_monitor_index(monitors: list[MonitorBounds], target: MonitorBounds) -> int:
    """Return the index of `target` inside `monitors` (or 0 if not matched)."""
    for idx, mon in enumerate(monitors):
        if (
            mon.left == target.left
            and mon.top == target.top
            and mon.width == target.width
            and mon.height == target.height
        ):
            return idx
    return 0


def pick_target_monitor(
    prefer: str = "secondary",
    monitor_index: int | None = None,
) -> MonitorBounds:
    """Pick monitor by explicit index when set, else secondary (right-hand) or primary."""
    monitors = get_monitors()
    if not monitors:
        return MonitorBounds(left=0, top=0, width=1100, height=1650, is_primary=True)

    if monitor_index is not None and 0 <= int(monitor_index) < len(monitors):
        return monitors[int(monitor_index)]

    if prefer == "secondary" and len(monitors) > 1:
        non_primary = [m for m in monitors if not m.is_primary]
        if non_primary:
            # Prefer rightmost secondary monitor when several exist.
            return max(non_primary, key=lambda m: m.left)
        return max(monitors, key=lambda m: m.left)

    primary = [m for m in monitors if m.is_primary]
    return primary[0] if primary else monitors[0]


def _is_electron_browser_exe(exe: Path | None) -> bool:
    """Return True when exe looks like FlashBrowser / Electron wrapper."""
    if exe is None:
        return False
    low = exe.name.lower()
    if "flashbrowser" in low or "electron" in low:
        return True
    try:
        return (exe.parent / "resources" / "app" / "browser.html").exists()
    except OSError:
        return False


def find_browser_executable(custom_exe: str | Path | None = None) -> Path:
    """Locate custom browser executable, or Chrome/Edge on Windows or Linux for CDP launch."""
    if custom_exe is not None and str(custom_exe).strip():
        raw_custom = os.path.expandvars(str(custom_exe).strip().strip('"'))
        custom_path = Path(raw_custom)
        if not custom_path.exists():
            raise FileNotFoundError(
                f"Executable browser kustom tidak ditemukan: {custom_path}"
            )
        return custom_path
    if sys.platform == "win32":
        candidates = [
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
            Path(os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe")),
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
            Path(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe")),
        ]
        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(
            "Google Chrome atau Microsoft Edge tidak ditemukan. Install salah satu untuk mode background."
        )

    linux_names = (
        "google-chrome-stable",
        "google-chrome",
        "chromium",
        "chromium-browser",
    )
    for name in linux_names:
        resolved = shutil.which(name)
        if resolved:
            return Path(resolved)
    for raw in ("/usr/bin/google-chrome-stable", "/usr/bin/google-chrome", "/usr/bin/chromium"):
        p = Path(raw)
        if p.exists():
            return p
    raise FileNotFoundError(
        "Google Chrome / Chromium tidak ditemukan di sistem Linux."
    )


class CdpWebSocket:
    """Minimal pure-stdlib RFC 6455 WebSocket client for localhost CDP."""

    def __init__(self, host: str, port: int, path: str, timeout: float = 10.0) -> None:
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(req.encode("ascii"))

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake ditutup sebelum selesai")
            buf += chunk
        head, rest = buf.split(b"\r\n\r\n", 1)
        status_line = head.decode("latin1").splitlines()[0]
        if "101 " not in status_line:
            raise ConnectionError(f"WebSocket handshake gagal: {status_line}")
        self._extra = rest

    def _recv_exact(self, n: int) -> bytes:
        chunks: list[bytes] = []
        if self._extra:
            take = min(n, len(self._extra))
            chunks.append(self._extra[:take])
            self._extra = self._extra[take:]
            n -= take
        while n > 0:
            part = self._sock.recv(n)
            if not part:
                raise ConnectionError("Koneksi WebSocket CDP terputus")
            chunks.append(part)
            n -= len(part)
        return b"".join(chunks)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        header = bytearray([0x80 | (opcode & 0x0F)])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        mask_key = os.urandom(4)
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def recv_text(self) -> str:
        fragments: list[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else b""
            data = self._recv_exact(length)
            if masked:
                data = bytes(b ^ mask_key[i % 4] for i, b in enumerate(data))

            if opcode == 0x8:
                raise ConnectionError("Browser menutup WebSocket CDP")
            if opcode == 0x9:
                self._send_frame(0xA, data)
                continue
            if opcode == 0xA:
                continue

            fragments.append(data)
            if fin:
                return b"".join(fragments).decode("utf-8")

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


def _parse_ws_url(ws_url: str) -> tuple[str, int, str]:
    if not ws_url.startswith("ws://"):
        raise ValueError(f"Format webSocketDebuggerUrl tidak didukung: {ws_url}")
    rest = ws_url[len("ws://") :]
    host_port, path = rest.split("/", 1)
    host, port_str = host_port.split(":", 1)
    return host, int(port_str), "/" + path


def list_cdp_targets(host: str = "127.0.0.1", port: int = 9222, timeout: float = 0.7) -> list[dict[str, Any]]:
    """Query Chromium's /json endpoint and return open target dicts."""
    with urllib.request.urlopen(f"http://{host}:{port}/json", timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [item for item in data if isinstance(item, dict)]


def extract_url_hint(target_url: str, default: str = "ninjasaga") -> str:
    """Extract a stable domain hint from target_url for matching existing CDP tabs."""
    raw = (target_url or "").strip().lower()
    if default in raw:
        return default
    parsed = urllib.parse.urlparse(raw if "://" in raw else f"https://{raw}")
    host = (parsed.hostname or "").strip().lower()
    if host.startswith("www."):
        host = host[4:]
    return host or default


def is_tcp_port_available(host: str, port: int) -> bool:
    """Return True only when no process is listening on (host, port)."""
    try:
        with socket.create_connection((host, port), timeout=0.15):
            return False
    except OSError:
        pass
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def find_free_cdp_port(host: str, preferred_port: int, scan_count: int = 40) -> int:
    """Return preferred_port if free, otherwise pick the next free localhost TCP port."""
    start = max(1024, int(preferred_port))
    for offset in range(scan_count + 1):
        cand = start + offset
        if cand <= 65535 and is_tcp_port_available(host, cand):
            return cand
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _is_electron_shell_target(target: dict[str, Any]) -> bool:
    """Return True for outer Electron UI shells (e.g. FlashBrowser's browser.html) hosting <webview> tabs."""
    if target.get("type") != "page":
        return False
    url = str(target.get("url", "")).lower().split("?", 1)[0].split("#", 1)[0]
    return url.startswith("file://") and url.endswith("/browser.html")


def select_game_page_target(
    targets: list[dict[str, Any]],
    url_hint: str = "ninjasaga",
    *,
    require_hint_match: bool = False,
) -> dict[str, Any] | None:
    """Prefer the Ninja Saga tab (including Electron <webview> tabs), rejecting outer shells and unrelated tabs."""
    pages = [
        t
        for t in targets
        if t.get("type") in ("page", "webview") and t.get("webSocketDebuggerUrl")
    ]
    if not pages:
        return None
    non_shell = [t for t in pages if not _is_electron_shell_target(t)]
    hint = url_hint.lower().strip()
    if hint:
        for t in (non_shell or pages):
            if hint in str(t.get("url", "")).lower():
                return t
        if require_hint_match:
            return None
    if not non_shell:
        # Electron shell appeared before its <webview> tab finished spawning; let caller keep polling.
        return None
    has_webview = any(t.get("type") == "webview" for t in non_shell)
    candidates = [t for t in non_shell if t.get("type") == "webview"] if has_webview else non_shell
    for t in candidates:
        url = str(t.get("url", "")).lower()
        if not url.startswith(("devtools://", "chrome://", "edge://", "chrome-extension://")):
            return t
    return candidates[0]


class CdpBrowserSession:
    """Thread-safe Chromium CDP controller with auto-launch on the secondary monitor."""

    def __init__(
        self,
        *,
        port: int = 9222,
        host: str = "127.0.0.1",
        profile_dir: Path | None = None,
        target_url: str = "https://ninjasaga.cc/play",
        prefer_monitor: str = "secondary",
        monitor_index: int | None = None,
        maximized: bool = False,
        auto_launch: bool = True,
        browser_exe: Path | None = None,
        auto_crop_game_area: bool = False,
        low_resource_browser_mode: bool = True,
        canonical_stage_width: int = 960,
        normalize_stage_scale: bool = True,
        enable_amf_listener: bool = False,
        base_dir: Path | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.profile_dir = profile_dir
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.target_url = target_url
        self.prefer_monitor = prefer_monitor
        self.monitor_index = int(monitor_index) if monitor_index is not None else None
        self.maximized = bool(maximized)
        self.auto_launch = auto_launch
        self.browser_exe = browser_exe
        self.auto_crop_game_area = bool(auto_crop_game_area)
        self.low_resource_browser_mode = bool(low_resource_browser_mode)
        self.canonical_stage_width = max(320, int(canonical_stage_width))
        self.normalize_stage_scale = bool(normalize_stage_scale)
        self.enable_amf_listener = bool(enable_amf_listener)

        self._lock = threading.Lock()
        self._ws: CdpWebSocket | None = None
        self._active_ws_url: str = ""
        self._msg_id = 0
        self._scale_x = 1.0
        self._scale_y = 1.0
        self._norm_x = 1.0
        self._norm_y = 1.0
        self._last_shot_shape: tuple[int, int] | None = None
        self._raw_shot_shape: tuple[int, int] | None = None
        self._stage_css_width: float = 0.0
        self._stage_rect_frame: tuple[int, int, int, int] | None = None
        self._stage_probe_at: float = 0.0
        self._cached_crop_css: tuple[int, int, int, int] | None = None
        self._cached_crop_viewport: tuple[int, int] | None = None
        self._cached_crop_scroll: tuple[int, int] = (0, 0)
        self._cached_crop_stage_rel: tuple[int, int, int, int] | None = None
        self._crop_probe_at: float = 0.0
        self._reloaded_at: float = 0.0
        self._fast_capture_mode: bool = False
        self._launched_proc: subprocess.Popen[bytes] | None = None
        self._launched_electron: bool = False
        self._selected_target_type: str = "page"
        self._owns_port: bool = False
        self._auto_scrolled_startup: bool = False
        self._scroll_generation: int = 0
        self._amf_lock = threading.Lock()
        self._amf_friends: dict[str, AmfFriendInfo] = {}
        self._amf_friend_aliases: dict[str, str] = {}
        self._amf_player_stats: AmfPlayerStats | None = None
        self._amf_hunting_bosses: list[AmfHuntingBoss] = []
        self._amf_daily_status: AmfDailyStatus = AmfDailyStatus()
        self._amf_skill_loadout: AmfSkillLoadout = AmfSkillLoadout()
        self._amf_stop_event = threading.Event()
        self._amf_thread: threading.Thread | None = None
        if self.enable_amf_listener and self.profile_dir is not None:
            self._load_amf_cache()

    def _url_hint(self) -> str:
        return extract_url_hint(self.target_url)

    def _saved_port_file(self) -> Path | None:
        if self.profile_dir is None:
            return None
        return self.profile_dir / ".cdp_port"

    def _read_saved_port(self) -> int | None:
        port_file = self._saved_port_file()
        if port_file is None or not port_file.exists():
            return None
        try:
            val = int(port_file.read_text(encoding="utf-8").strip())
            if 1024 <= val <= 65535:
                return val
        except (OSError, ValueError):
            pass
        return None

    def _write_saved_port(self, port: int) -> None:
        port_file = self._saved_port_file()
        if port_file is None:
            return
        try:
            port_file.parent.mkdir(parents=True, exist_ok=True)
            port_file.write_text(str(int(port)), encoding="utf-8")
        except OSError as exc:
            logger.debug("Gagal menyimpan .cdp_port: %s", exc)

    def _connect_existing(
        self,
        *,
        port: int | None = None,
        require_hint_match: bool = True,
    ) -> bool:
        probe_port = self.port if port is None else int(port)
        try:
            targets = list_cdp_targets(self.host, probe_port, timeout=0.6)
        except Exception:
            return False
        target = select_game_page_target(
            targets,
            url_hint=self._url_hint(),
            require_hint_match=require_hint_match,
        )
        if target is None:
            if require_hint_match and targets:
                sample_urls = [
                    str(t.get("url", ""))
                    for t in targets
                    if t.get("type") in ("page", "webview") and not _is_electron_shell_target(t)
                ][:2]
                logger.info(
                    "Port CDP %d dipakai aplikasi lain (%s), bukan Ninja Saga — diabaikan.",
                    probe_port,
                    ", ".join(sample_urls) or "tanpa tab game",
                )
            return False

        ws_url = str(target["webSocketDebuggerUrl"])
        ws_host, ws_port, ws_path = _parse_ws_url(ws_url)
        ws = CdpWebSocket(ws_host, ws_port, ws_path, timeout=15.0)
        self._ws = ws
        self._active_ws_url = ws_url
        self._selected_target_type = str(target.get("type") or "page")
        self.port = probe_port
        self._last_shot_shape = None
        logger.info("Terhubung ke tab browser CDP (port %d): %s", self.port, target.get("url", ws_url))
        try:
            self._call_locked("Emulation.setFocusEmulationEnabled", {"enabled": True})
        except Exception as exc:
            logger.debug("Emulation.setFocusEmulationEnabled dilewati: %s", exc)
        if self.enable_amf_listener:
            self._start_amf_listener(ws_url)
        return True

    def _seed_electron_preferences(
        self,
        profile: Path,
        win_w: int,
        win_h: int,
    ) -> None:
        """Seed FlashBrowser/Electron user-preferences.json on first launch so window size & homepage fit NSHUB."""
        pref_path = profile / "user-preferences.json"
        if pref_path.exists():
            return
        try:
            payload: dict[str, Any] = {
                "windowBounds": {
                    "width": int(win_w),
                    "height": int(win_h),
                    "isMax": bool(self.maximized),
                }
            }
            if self.target_url:
                payload["homepage"] = self.target_url
            pref_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.debug("Gagal menulis user-preferences.json Electron: %s", exc)

    def _move_process_window_win32_locked(
        self,
        mon: MonitorBounds,
        *,
        maximized: bool,
    ) -> bool:
        """Move/resize the launched browser's top-level Win32 window when Browser.getWindowForTarget is unsupported."""
        if sys.platform != "win32" or self._launched_proc is None:
            return False
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            target_pid = int(self._launched_proc.pid)
            found_hwnds: list[int] = []

            enum_proc_t = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

            def _cb(hwnd: int, _lparam: int) -> bool:
                if not user32.IsWindowVisible(hwnd):
                    return True
                pid = wintypes.DWORD(0)
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if int(pid.value) == target_pid:
                    found_hwnds.append(int(hwnd))
                return True

            user32.EnumWindows(enum_proc_t(_cb), 0)
            if not found_hwnds:
                return False
            hwnd = found_hwnds[0]
            sw_restore = 9
            sw_maximize = 3
            user32.ShowWindow(hwnd, sw_restore)
            if maximized:
                safe_x = mon.left + max(40, mon.width // 8)
                safe_y = mon.top + max(40, mon.height // 8)
                safe_w = min(960, max(640, mon.width // 2))
                safe_h = min(720, max(480, mon.height // 2))
                user32.MoveWindow(hwnd, int(safe_x), int(safe_y), int(safe_w), int(safe_h), True)
                user32.ShowWindow(hwnd, sw_maximize)
            else:
                user32.MoveWindow(
                    hwnd,
                    int(mon.left),
                    int(mon.top),
                    max(800, int(mon.width)),
                    max(600, int(mon.height)),
                    True,
                )
            return True
        except Exception as exc:
            logger.debug("Fallback Win32 MoveWindow dilewati: %s", exc)
            return False

    def _launch_browser(self, *, safe_gpu: bool = False) -> None:
        exe = self.browser_exe or find_browser_executable()
        is_electron = _is_electron_browser_exe(exe)
        self._launched_electron = is_electron
        mon = pick_target_monitor(self.prefer_monitor, self.monitor_index)
        # Keep window tall enough for the full Ninja Saga stage while staying inside monitor height
        win_w = min(mon.width, max(1060, mon.width))
        win_h = min(mon.height, 1600)

        profile = self.profile_dir or (Path.cwd() / "browser_profile")
        profile.mkdir(parents=True, exist_ok=True)
        self.profile_dir = profile
        if is_electron:
            self._seed_electron_preferences(profile, win_w, win_h)

        if not is_tcp_port_available(self.host, self.port):
            old_port = self.port
            self.port = find_free_cdp_port(self.host, old_port + 1)
            logger.info(
                "Port CDP %d sudah dipakai aplikasi lain — otomatis pindah ke port %d.",
                old_port,
                self.port,
            )
        self._write_saved_port(self.port)
        self._owns_port = True

        cmd = [
            str(exe),
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={profile}",
            f"--window-position={mon.left},{mon.top}",
            f"--window-size={win_w},{win_h}",
            "--force-device-scale-factor=1",
            "--high-dpi-support=1",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows",
            "--disable-features=CalculateNativeWinOcclusion",
            "--disable-ipc-flooding-protection",
        ]
        if not is_electron:
            cmd.extend(["--no-first-run", "--no-default-browser-check", "--new-window"])
        if not safe_gpu:
            cmd.append("--enable-gpu-rasterization")
        if self.maximized and not is_electron:
            cmd.append("--start-maximized")
        if self.low_resource_browser_mode:
            cmd.append("--mute-audio")
            if not is_electron:
                cmd.extend(
                    [
                        "--disable-extensions",
                        "--disable-component-update",
                        "--disable-background-networking",
                    ]
                )
        if sys.platform != "win32":
            cmd.append("--disable-dev-shm-usage")
            if Path("/.dockerenv").exists() or os.environ.get("CHROME_NO_SANDBOX") == "1":
                cmd.append("--no-sandbox")
        if not is_electron:
            cmd.append(self.target_url)
        logger.info(
            "Membuka browser khusus (%s) di monitor %s (%dx%d di %d,%d, port CDP %d)...",
            exe.name,
            self.prefer_monitor,
            win_w,
            win_h,
            mon.left,
            mon.top,
            self.port,
        )
        self._launched_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _apply_monitor_bounds_locked(
        self,
        mon: MonitorBounds,
        *,
        maximized: bool | None = None,
    ) -> None:
        if self._ws is None:
            return
        use_max = self.maximized if maximized is None else bool(maximized)
        try:
            win_info = self._call_locked("Browser.getWindowForTarget", {})
        except Exception as exc:
            logger.debug("Browser.getWindowForTarget tidak tersedia: %s", exc)
            if self._move_process_window_win32_locked(mon, maximized=use_max):
                self._last_shot_shape = None
                self._raw_shot_shape = None
                self._stage_css_width = 0.0
                self._stage_probe_at = 0.0
                self._norm_x = 1.0
                self._norm_y = 1.0
                self._invalidate_crop_cache()
                logger.info(
                    "Jendela browser dipindahkan via Win32 ke layar %dx%d di (%d, %d) [maximized=%s].",
                    mon.width,
                    mon.height,
                    mon.left,
                    mon.top,
                    use_max,
                )
            return
        wid = win_info.get("windowId")
        if wid is None:
            return

        try:
            self._call_locked(
                "Browser.setWindowBounds",
                {"windowId": wid, "bounds": {"windowState": "normal"}},
            )
            if use_max:
                safe_x = mon.left + max(40, mon.width // 8)
                safe_y = mon.top + max(40, mon.height // 8)
                safe_w = min(960, max(640, mon.width // 2))
                safe_h = min(720, max(480, mon.height // 2))
                self._call_locked(
                    "Browser.setWindowBounds",
                    {
                        "windowId": wid,
                        "bounds": {"left": safe_x, "top": safe_y, "width": safe_w, "height": safe_h},
                    },
                )
                self._call_locked(
                    "Browser.setWindowBounds",
                    {"windowId": wid, "bounds": {"windowState": "maximized"}},
                )
            else:
                self._call_locked(
                    "Browser.setWindowBounds",
                    {
                        "windowId": wid,
                        "bounds": {
                            "left": mon.left,
                            "top": mon.top,
                            "width": max(800, mon.width),
                            "height": max(600, mon.height),
                        },
                    },
                )
        except Exception as exc:
            logger.debug("Browser.setWindowBounds dilewati: %s", exc)
            return
        self._last_shot_shape = None
        self._raw_shot_shape = None
        self._stage_css_width = 0.0
        self._stage_probe_at = 0.0
        self._norm_x = 1.0
        self._norm_y = 1.0
        self._invalidate_crop_cache()
        logger.info(
            "Jendela browser dipindahkan ke layar %dx%d di (%d, %d) [maximized=%s].",
            mon.width,
            mon.height,
            mon.left,
            mon.top,
            use_max,
        )

    def apply_monitor_bounds(
        self,
        mon: MonitorBounds,
        *,
        maximized: bool | None = None,
        monitor_index: int | None = None,
    ) -> None:
        """Move and resize/maximize the CDP browser window onto `mon`."""
        if monitor_index is not None:
            self.monitor_index = int(monitor_index)
        if maximized is not None:
            self.maximized = bool(maximized)
        self.ensure_connected()
        with self._lock:
            self._apply_monitor_bounds_locked(mon, maximized=self.maximized)

    def _scroll_bottom_expr(self, *, only_if_needed: bool = False) -> str:
        cond = "maxScroll >= 8 && curY < maxScroll - 6"
        if only_if_needed:
            cond += " && curY < 160"
        return (
            "(() => {"
            " const doc = document.documentElement;"
            " const body = document.body;"
            " const sh = Math.max(doc ? doc.scrollHeight : 0, body ? body.scrollHeight : 0);"
            " const ih = window.innerHeight || (doc ? doc.clientHeight : 0) || 0;"
            " const maxScroll = Math.max(0, sh - ih);"
            " const curY = window.scrollY || window.pageYOffset || 0;"
            f" if ({cond}) {{"
            "  window.scrollTo({ top: maxScroll, behavior: 'instant' });"
            "  const newY = window.scrollY || window.pageYOffset || 0;"
            "  return { scrolled: true, maxScroll: maxScroll, curY: newY, atBottom: newY >= maxScroll - 6, ready: document.readyState };"
            " }"
            " return { scrolled: false, maxScroll: maxScroll, curY: curY, atBottom: maxScroll > 0 && curY >= maxScroll - 6, ready: document.readyState };"
            "})()"
        )

    def _schedule_startup_scroll(self, *, delay_before_first: float = 0.0) -> None:
        if self._auto_scrolled_startup and delay_before_first <= 0.0:
            return
        self._scroll_generation += 1
        gen = self._scroll_generation
        if delay_before_first <= 0.0:
            try:
                res = self._call_locked(
                    "Runtime.evaluate",
                    {"expression": self._scroll_bottom_expr(only_if_needed=False), "returnByValue": True},
                )
                val = res.get("result", {}).get("value") or {}
                if isinstance(val, dict) and val.get("scrolled") and int(val.get("maxScroll") or 0) > 0 and val.get("ready") == "complete":
                    self._invalidate_crop_cache()
                    logger.info("Browser otomatis scroll ke paling bawah agar area game terlihat penuh.")
            except Exception:
                pass

        def _wait_and_scroll() -> None:
            if delay_before_first > 0.0:
                time.sleep(delay_before_first)
            stable_bottom_hits = 0
            last_max_scroll = -1
            for _ in range(30):
                with self._lock:
                    if gen != self._scroll_generation or self._auto_scrolled_startup:
                        return
                try:
                    res = self.call(
                        "Runtime.evaluate",
                        {"expression": self._scroll_bottom_expr(only_if_needed=False), "returnByValue": True},
                    )
                    val = res.get("result", {}).get("value") or {}
                    if isinstance(val, dict) and val.get("ready") == "complete":
                        max_sc = int(val.get("maxScroll") or 0)
                        at_bottom = bool(val.get("atBottom"))
                        if val.get("scrolled"):
                            self._invalidate_crop_cache()
                            logger.info("Browser otomatis scroll ke paling bawah (maxScroll=%d).", max_sc)
                            stable_bottom_hits = 1 if (at_bottom and max_sc == last_max_scroll) else 0
                        elif at_bottom and max_sc > 0 and max_sc == last_max_scroll:
                            stable_bottom_hits += 1
                            if stable_bottom_hits >= 3:
                                self._auto_scrolled_startup = True
                                self._invalidate_crop_cache()
                                if self.low_resource_browser_mode:
                                    with self._lock:
                                        if self._ws is not None:
                                            self.apply_browser_anti_lag(True)
                                return
                        else:
                            stable_bottom_hits = 0
                        last_max_scroll = max_sc
                except Exception:
                    # Page.reload destroys transient execution contexts; wait and keep retrying.
                    stable_bottom_hits = 0
                time.sleep(0.45)

        threading.Thread(target=_wait_and_scroll, name="BrowserStartupScroll", daemon=True).start()

    def scroll_game_into_view_if_needed(self, *, force: bool = False) -> bool:
        """Scroll Ninja Saga /play to bottom so game canvas & bottom bar stay completely visible."""
        try:
            res = self.call(
                "Runtime.evaluate",
                {
                    "expression": self._scroll_bottom_expr(only_if_needed=not force),
                    "returnByValue": True,
                },
            )
            val = res.get("result", {}).get("value") or {}
            scrolled = bool(isinstance(val, dict) and val.get("scrolled"))
            if scrolled:
                self._invalidate_crop_cache()
            return scrolled
        except Exception as exc:
            logger.debug("Scroll game viewport dilewati: %s", exc)
            return False

    def _cleanup_stale_profile_locks(self) -> None:
        if self.profile_dir is None:
            return
        for lock_name in ("SingletonLock", "SingletonCookie", "SingletonSocket"):
            lock_path = self.profile_dir / lock_name
            try:
                if lock_path.exists() or lock_path.is_symlink():
                    lock_path.unlink()
            except OSError:
                pass

    def _navigate_tab_if_needed_locked(self) -> None:
        if self._ws is None or not self.target_url:
            return
        hint = self._url_hint()
        try:
            res = self._call_locked(
                "Runtime.evaluate",
                {"expression": "window.location.href || ''", "returnByValue": True},
            )
            cur_url = str(res.get("result", {}).get("value") or "").lower()
            if hint and hint in cur_url:
                return
            self._call_locked("Page.navigate", {"url": self.target_url})
        except Exception as exc:
            logger.debug("Navigasi ulang tab CDP dilewati: %s", exc)

    def ensure_connected(self, wait_seconds: float = 15.0) -> None:
        with self._lock:
            if self._ws is not None:
                return
            if self._connect_existing(require_hint_match=True):
                self._owns_port = True
                if self.monitor_index is not None or self.maximized:
                    target_mon = pick_target_monitor(self.prefer_monitor, self.monitor_index)
                    self._apply_monitor_bounds_locked(target_mon, maximized=self.maximized)
                self._schedule_startup_scroll()
                return
            saved_port = self._read_saved_port()
            if saved_port is not None and saved_port != self.port:
                if self._connect_existing(port=saved_port, require_hint_match=True):
                    self._owns_port = True
                    if self.monitor_index is not None or self.maximized:
                        target_mon = pick_target_monitor(self.prefer_monitor, self.monitor_index)
                        self._apply_monitor_bounds_locked(target_mon, maximized=self.maximized)
                    self._schedule_startup_scroll()
                    return
            if not self.auto_launch:
                raise ConnectionError(
                    f"Tidak ada tab Ninja Saga CDP di {self.host}:{self.port} dan auto_launch dimatikan"
                )
            self._launch_browser(safe_gpu=False)
            retried_safe_gpu = False
            deadline = time.monotonic() + wait_seconds
            while time.monotonic() < deadline:
                if self._connect_existing(require_hint_match=False):
                    if self._launched_electron or self._selected_target_type == "webview":
                        self._navigate_tab_if_needed_locked()
                    if self.maximized or self._launched_electron:
                        target_mon = pick_target_monitor(self.prefer_monitor, self.monitor_index)
                        self._apply_monitor_bounds_locked(target_mon, maximized=self.maximized)
                    self._schedule_startup_scroll()
                    return
                if self._launched_proc is not None and self._launched_proc.poll() is not None:
                    # Chrome exits immediately when an existing process already holds `profile_dir`.
                    fallback_ports = tuple(
                        dict.fromkeys([p for p in (saved_port, *range(9222, 9236)) if p is not None and p != self.port])
                    )
                    matched_cand = self._connect_existing(port=self.port, require_hint_match=False)
                    if not matched_cand:
                        for cand_port in fallback_ports:
                            if self._connect_existing(port=cand_port, require_hint_match=True):
                                matched_cand = True
                                break
                    if matched_cand:
                        self._navigate_tab_if_needed_locked()
                        if self.maximized:
                            target_mon = pick_target_monitor(self.prefer_monitor, self.monitor_index)
                            self._apply_monitor_bounds_locked(target_mon, maximized=True)
                        self._schedule_startup_scroll()
                        return
                    if not retried_safe_gpu:
                        retried_safe_gpu = True
                        logger.warning(
                            "Browser keluar lebih cepat saat start (code=%s) — mencoba ulang mode Safe GPU tanpa gpu-rasterization.",
                            self._launched_proc.returncode,
                        )
                        self._cleanup_stale_profile_locks()
                        self._launch_browser(safe_gpu=True)
                        deadline = time.monotonic() + max(12.0, wait_seconds * 0.75)
                        continue
                    raise ConnectionError(
                        f"Browser langsung tertutup saat dibuka (exit={self._launched_proc.returncode}). "
                        "Tutup jendela Chrome/Edge NSHUB yang masih tersisa lalu coba lagi."
                    )
                time.sleep(0.2)
            raise TimeoutError(
                f"Browser CDP gagal merespons di port {self.port} dalam {wait_seconds:.0f} detik"
            )

    def _call_locked(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._ws is not None
        self._msg_id += 1
        req_id = self._msg_id
        self._ws.send_text(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self._ws.recv_text())
            if msg.get("id") != req_id:
                continue
            if "error" in msg:
                err = msg["error"]
                raise CdpProtocolError(f"CDP {method} gagal: {err}")
            return dict(msg.get("result", {}))

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a CDP method cleanly, reconnecting automatically if the tab refreshed."""
        self.ensure_connected()
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(4):
                try:
                    return self._call_locked(method, params)
                except (ConnectionError, TimeoutError, OSError, CdpProtocolError) as exc:
                    last_exc = exc
                    if self._ws is not None:
                        self._ws.close()
                        self._ws = None
                    if attempt < 3:
                        time.sleep(0.25)
                        self._connect_existing(require_hint_match=not self._owns_port)
                        if self._ws is not None:
                            continue
            assert last_exc is not None
            raise last_exc

    def _refresh_css_scale(self, img_w: int, img_h: int) -> None:
        now_t = time.monotonic()
        probe_interval = 2.0 if self._stage_css_width >= 300.0 else 1.5
        need_reprobe = (
            self._raw_shot_shape != (img_w, img_h)
            or (self.normalize_stage_scale and (now_t - self._stage_probe_at) >= probe_interval)
        )
        if not need_reprobe:
            return
        self._stage_probe_at = now_t
        js = (
            "(() => {"
            " const vw = window.innerWidth || 0, vh = window.innerHeight || 0;"
            " const dpr = window.devicePixelRatio || 1;"
            " let sw = 0, sl = 0, st = 0, sh = 0, bestScore = -1;"
            " const checkEl = (el, offX, offY, tier) => {"
            "  if (!el || !el.getBoundingClientRect) return;"
            "  const r = el.getBoundingClientRect();"
            "  if (r.width >= 300 && r.height >= 200) {"
            "   const ar = r.width / Math.max(1, r.height);"
            "   const tierBonus = (tier || 0) * 50000000;"
            "   const fitBonus = (ar >= 0.85 && ar <= 1.90) ? 10000000 : 0;"
            "   const sc = tierBonus + fitBonus + (r.width * r.height);"
            "   if (sc > bestScore) { bestScore = sc; sw = r.width; sl = r.left + offX; st = r.top + offY; sh = r.height; }"
            "  }"
            " };"
            " const scanDoc = (doc, offX, offY) => {"
            "  if (!doc || !doc.querySelectorAll) return;"
            "  for (const el of doc.querySelectorAll('canvas, ruffle-player, embed, object')) {"
            "   checkEl(el, offX, offY, 2);"
            "   try { if (el.shadowRoot) { for (const sub of el.shadowRoot.querySelectorAll('canvas')) checkEl(sub, offX, offY, 2); } } catch (e) {}"
            "  }"
            "  for (const ifr of doc.querySelectorAll('iframe')) {"
            "   checkEl(ifr, offX, offY, 1);"
            "   try { if (ifr.contentDocument) { const ir = ifr.getBoundingClientRect(); scanDoc(ifr.contentDocument, offX + ir.left, offY + ir.top); } } catch (e) {}"
            "  }"
            " };"
            " scanDoc(document, 0, 0);"
            " return [vw, vh, dpr, sw, sl, st, sh];"
            "})()"
        )
        try:
            res = self.call(
                "Runtime.evaluate",
                {
                    "expression": js,
                    "returnByValue": True,
                },
            )
            vals = res.get("result", {}).get("value")
            if isinstance(vals, list) and len(vals) >= 2 and float(vals[0]) > 0 and float(vals[1]) > 0:
                css_w = float(vals[0])
                css_h = float(vals[1])
                raw_sx = float(img_w) / css_w
                raw_sy = float(img_h) / css_h
                stage_w = float(vals[3]) if len(vals) >= 4 else 0.0
                stage_l = float(vals[4]) if len(vals) >= 5 else 0.0
                stage_t = float(vals[5]) if len(vals) >= 6 else 0.0
                stage_h = float(vals[6]) if len(vals) >= 7 else 0.0
                norm_x = 1.0
                norm_y = 1.0
                if self.normalize_stage_scale and len(vals) >= 3:
                    dpr_val = float(vals[2]) if len(vals) >= 3 else 1.0
                    eff_sx = raw_sx if abs(raw_sx - 1.0) > 0.015 else dpr_val
                    if stage_w >= 300.0:
                        eff_stage_w = stage_w
                        if stage_h >= 200.0 and (stage_w / stage_h) > 1.85:
                            eff_stage_w = min(stage_w, stage_h * (960.0 / 550.0))
                        stage_px = eff_stage_w * max(0.5, eff_sx)
                        uni = float(self.canonical_stage_width) / max(1.0, stage_px)
                        uni = max(0.45, min(2.0, uni))
                        norm_x = uni
                        norm_y = uni
                    elif raw_sx > 1.015 or raw_sy > 1.015:
                        norm_x = max(0.45, min(2.0, 1.0 / raw_sx))
                        norm_y = max(0.45, min(2.0, 1.0 / raw_sy))
                if abs(norm_x - 1.0) <= 0.015:
                    norm_x = 1.0
                if abs(norm_y - 1.0) <= 0.015:
                    norm_y = 1.0
                self._norm_x = norm_x
                self._norm_y = norm_y
                self._stage_css_width = stage_w
                self._scale_x = raw_sx * norm_x
                self._scale_y = raw_sy * norm_y
                self._raw_shot_shape = (img_w, img_h)
                nw = max(1, int(round(img_w * norm_x)))
                nh = max(1, int(round(img_h * norm_y)))
                self._last_shot_shape = (nw, nh)
                if stage_w >= 300.0 and stage_h >= 200.0:
                    rx0 = max(0, min(nw - 100, int(round(stage_l * self._scale_x))))
                    ry0 = max(0, min(nh - 100, int(round(stage_t * self._scale_y))))
                    rw = min(nw - rx0, max(300, int(round(stage_w * self._scale_x))))
                    rh = min(nh - ry0, max(200, int(round(stage_h * self._scale_y))))
                    self._stage_rect_frame = (rx0, ry0, rw, rh)
                else:
                    self._stage_rect_frame = None
                logger.debug(
                    "Kalibrasi CDP: raw=%dx%d, viewport=%.0fx%.0f, stage=%.0f, norm=(%.3f,%.3f), scale=(%.3f,%.3f)",
                    img_w,
                    img_h,
                    css_w,
                    css_h,
                    stage_w,
                    norm_x,
                    norm_y,
                    self._scale_x,
                    self._scale_y,
                )
        except Exception as exc:
            logger.debug("Gagal membaca viewport innerWidth/innerHeight: %s", exc)

    def _normalize_frame_scale(self, frame: np.ndarray) -> np.ndarray:
        if abs(self._norm_x - 1.0) <= 0.015 and abs(self._norm_y - 1.0) <= 0.015:
            return frame
        h, w = frame.shape[:2]
        new_w = max(1, int(round(w * self._norm_x)))
        new_h = max(1, int(round(h * self._norm_y)))
        if new_w == w and new_h == h:
            return frame
        interp = cv2.INTER_AREA if (new_w < w or new_h < h) else cv2.INTER_CUBIC
        return cv2.resize(frame, (new_w, new_h), interpolation=interp)

    def set_auto_crop(self, enabled: bool) -> None:
        self.auto_crop_game_area = bool(enabled)
        self.force_recalibrate()
        if self._ws is not None:
            try:
                self.apply_browser_anti_lag(bool(enabled))
            except Exception:
                pass

    def apply_browser_anti_lag(self, enabled: bool = True) -> dict[str, object]:
        """Minimize non-game web bloat, CSS animations & Ruffle rendering cost inside the active tab."""
        flag = "true" if enabled else "false"
        js = f"""(() => {{
  const styleId = 'nshub-anti-lag-style';
  let styleEl = document.getElementById(styleId);
  if (!{flag}) {{
    if (styleEl) styleEl.remove();
    for (const el of document.querySelectorAll('[data-nshub-hidden="1"]')) {{
      el.style.display = el.getAttribute('data-nshub-prev-display') || '';
      el.removeAttribute('data-nshub-hidden');
      el.removeAttribute('data-nshub-prev-display');
    }}
    return {{ ok: true, enabled: false }};
  }}
  if (!styleEl) {{
    styleEl = document.createElement('style');
    styleEl.id = styleId;
    styleEl.textContent = `
      *:not(canvas):not(ruffle-player):not(embed):not(object) {{
        animation-duration: 0.001ms !important;
        transition-duration: 0.001ms !important;
        box-shadow: none !important;
        text-shadow: none !important;
        backdrop-filter: none !important;
        filter: none !important;
      }}
      canvas, ruffle-player, embed, object {{
        image-rendering: optimizeSpeed !important;
      }}
    `;
    (document.head || document.documentElement).appendChild(styleEl);
  }}
  const games = Array.from(document.querySelectorAll('canvas, ruffle-player, embed, object, iframe'));
  let bestGame = null, bestArea = 0;
  for (const g of games) {{
    const r = g.getBoundingClientRect();
    if (r.width >= 300 && r.height >= 200) {{
      const a = r.width * r.height;
      if (a > bestArea) {{ bestArea = a; bestGame = g; }}
    }}
    try {{
      const tag = (g.tagName || '').toLowerCase();
      if (tag === 'embed' || tag === 'object' || tag === 'ruffle-player') {{
        if (g.getAttribute('quality') !== 'low') g.setAttribute('quality', 'low');
        if ('quality' in g && typeof g.quality === 'string') g.quality = 'low';
      }}
    }} catch (_) {{}}
  }}
  for (const m of document.querySelectorAll('audio, video')) {{
    try {{ m.muted = true; m.pause(); }} catch (_) {{}}
  }}
  const keepSet = new Set();
  if (bestGame) {{
    let p = bestGame;
    while (p) {{ keepSet.add(p); p = p.parentElement; }}
  }}
  let hiddenCount = 0;
  const bloatSelectors = 'footer, [id*="ad" i]:not([id*="load" i]):not([id*="head" i]), [class*="ad-"], [class*="ads" i], [id*="chat" i], [class*="chat" i], [class*="sidebar" i]';
  for (const el of document.querySelectorAll(bloatSelectors)) {{
    if (keepSet.has(el)) continue;
    if (bestGame && el.contains(bestGame)) continue;
    if (el.querySelector('canvas, ruffle-player, embed, object, form, input[type="password"]')) continue;
    if (el.getAttribute('data-nshub-hidden') !== '1') {{
      el.setAttribute('data-nshub-prev-display', el.style.display || '');
      el.setAttribute('data-nshub-hidden', '1');
      el.style.display = 'none';
      hiddenCount += 1;
    }}
  }}
  return {{ ok: true, enabled: true, hidden: hiddenCount, has_game: Boolean(bestGame) }};
}})()"""
        try:
            res = self.call("Runtime.evaluate", {"expression": js, "returnByValue": True})
            val = res.get("result", {}).get("value")
            if isinstance(val, dict):
                if val.get("ok") and int(val.get("hidden") or 0) > 0:
                    self._invalidate_crop_cache()
                return val
        except Exception as exc:
            logger.debug("Browser anti-lag dilewati: %s", exc)
        return {"ok": False, "enabled": bool(enabled)}

    def _invalidate_crop_cache(self) -> None:
        self._cached_crop_css = None
        self._cached_crop_viewport = None
        self._cached_crop_scroll = (0, 0)
        self._cached_crop_stage_rel = None
        self._crop_probe_at = 0.0
        self._last_shot_shape = None

    def force_recalibrate(self) -> None:
        """Reset cached viewport/stage scale and crop bounds for immediate recalibration."""
        self._invalidate_crop_cache()
        self._raw_shot_shape = None
        self._stage_css_width = 0.0
        self._stage_rect_frame = None
        self._stage_probe_at = 0.0

    def get_stage_rect_in_frame(self) -> tuple[int, int, int, int] | None:
        """Return cached (x, y, w, h) of the live Ninja Saga canvas inside captured frames."""
        return self._stage_rect_frame

    def fit_game_to_viewport(self) -> dict[str, object]:
        """Auto-zoom & center the Ninja Saga stage inside the current browser viewport cleanly."""
        js = (
            "(() => {"
            " const docEl = document.documentElement;"
            " if (docEl) docEl.style.zoom = '';"
            " const vw = window.innerWidth || 0, vh = window.innerHeight || 0;"
            " if (vw < 100 || vh < 100) return null;"
            " const els = document.querySelectorAll('canvas, ruffle-player, embed, object, iframe');"
            " let bestEl = null, bestRect = null, bestArea = 0;"
            " for (const el of els) {"
            "  const r = el.getBoundingClientRect();"
            "  if (r.width >= 300 && r.height >= 200) {"
            "   const a = r.width * r.height;"
            "   if (a > bestArea) { bestArea = a; bestEl = el; bestRect = r; }"
            "  }"
            " }"
            " if (!bestEl || !bestRect) return null;"
            " const zx = (vw - 12) / Math.max(1, bestRect.width);"
            " const zy = (vh - 12) / Math.max(1, bestRect.height);"
            " const zoom = Math.max(0.55, Math.min(2.25, Math.min(zx, zy)));"
            " if (docEl) docEl.style.zoom = zoom.toFixed(3);"
            " try { bestEl.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' }); } catch (_) {}"
            " const r2 = bestEl.getBoundingClientRect();"
            " return [zoom, r2.width, r2.height, vw, vh];"
            "})()"
        )
        try:
            res = self.call("Runtime.evaluate", {"expression": js, "returnByValue": True})
            vals = res.get("result", {}).get("value")
            if not isinstance(vals, list) or len(vals) < 5:
                return {"ok": False, "reason": "Kanvas game Ninja Saga belum ditemukan di tab."}
            zoom_val = float(vals[0])
            stage_w = float(vals[1])
            vw = int(round(float(vals[3])))
            vh = int(round(float(vals[4])))
            self.force_recalibrate()
            try:
                self.capture_frame_with_offset()
            except Exception:
                pass
            return {
                "ok": True,
                "zoom": zoom_val,
                "stage_w": stage_w,
                "viewport": (vw, vh),
            }
        except Exception as exc:
            return {"ok": False, "reason": str(exc)}

    def _amf_cache_file(self) -> Path | None:
        if self.profile_dir is None:
            return None
        return Path(self.profile_dir) / "amf_live_cache.json"

    def _load_amf_cache(self) -> None:
        cache_path = self._amf_cache_file()
        if cache_path is None or not cache_path.is_file():
            return
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        with self._amf_lock:
            raw_aliases = data.get("friend_aliases")
            if isinstance(raw_aliases, dict):
                for k, v in raw_aliases.items():
                    ks, vs = str(k).strip(), str(v).strip()
                    if ks and vs:
                        self._amf_friend_aliases[ks] = vs
            raw_friends = data.get("friends")
            if isinstance(raw_friends, list):
                for item in raw_friends:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("name") or "").strip()
                    if not name:
                        continue
                    lv_raw = item.get("level")
                    lv = int(lv_raw) if isinstance(lv_raw, (int, float)) else None
                    rec_raw = item.get("recruit_last_time")
                    rec = int(rec_raw) if isinstance(rec_raw, (int, float)) else None
                    aliases_raw = item.get("alias_names") or []
                    aliases = tuple(str(a).strip() for a in aliases_raw if str(a).strip()) if isinstance(aliases_raw, list) else ()
                    af = AmfFriendInfo(
                        name=name,
                        level=lv,
                        uid=str(item.get("uid") or "").strip(),
                        character_id=str(item.get("character_id") or "").strip(),
                        recruit_last_time=rec,
                        alias_names=aliases,
                    )
                    nk = _normalize_ocr_fuzzy(af.name) or af.name.strip().lower()
                    if nk:
                        self._amf_friends[nk] = af
            ps = data.get("player_stats")
            if isinstance(ps, dict):
                lv_raw = ps.get("level")
                xp_raw = ps.get("xp")
                gold_raw = ps.get("gold")
                self._amf_player_stats = AmfPlayerStats(
                    name=str(ps.get("name") or "").strip(),
                    level=int(lv_raw) if isinstance(lv_raw, (int, float)) else None,
                    xp=int(xp_raw) if isinstance(xp_raw, (int, float)) else None,
                    gold=int(gold_raw) if isinstance(gold_raw, (int, float)) else None,
                    character_id=str(ps.get("character_id") or "").strip(),
                )
        if self._amf_friends:
            logger.info("Cache AMF lokal dimuat: %d teman tersimpan.", len(self._amf_friends))

    def _save_amf_cache(self) -> None:
        cache_path = self._amf_cache_file()
        if cache_path is None:
            return
        with self._amf_lock:
            payload: dict[str, object] = {
                "friend_aliases": dict(self._amf_friend_aliases),
                "friends": [
                    {
                        "name": af.name,
                        "level": af.level,
                        "uid": af.uid,
                        "character_id": af.character_id,
                        "recruit_last_time": af.recruit_last_time,
                        "alias_names": list(af.alias_names),
                    }
                    for af in self._amf_friends.values()
                ],
            }
            if self._amf_player_stats is not None:
                ps = self._amf_player_stats
                payload["player_stats"] = {
                    "name": ps.name,
                    "level": ps.level,
                    "xp": ps.xp,
                    "gold": ps.gold,
                    "character_id": ps.character_id,
                }
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except Exception as exc:
            logger.debug("Gagal menyimpan amf_live_cache.json: %s", exc)

    def ingest_amf_payload(self, raw_bytes: bytes) -> None:
        """Decode one passive AMF response payload and merge live friends/stats/hunting/daily/skills."""
        full = parse_amf_full_payload(raw_bytes)
        friends: list[AmfFriendInfo] = full["friends"]
        aliases: dict[str, str] = full.get("friend_aliases") or {}
        stats: AmfPlayerStats | None = full["player_stats"]
        bosses: list[AmfHuntingBoss] = full["hunting_bosses"]
        daily: AmfDailyStatus | None = full["daily_status"]
        loadout: AmfSkillLoadout | None = full["skill_loadout"]
        inv_upd: dict[str, int] | None = full["inventory_update"]

        dirty = False
        new_friend_count: int | None = None

        def _attach_alias(af: AmfFriendInfo, alias_map: dict[str, str]) -> AmfFriendInfo:
            extra: list[str] = list(af.alias_names)
            for id_val in (af.uid, af.character_id):
                if id_val and id_val in alias_map:
                    cand = alias_map[id_val]
                    if cand and cand.lower() != af.name.lower() and cand not in extra:
                        extra.append(cand)
            merged_aliases = tuple(extra)
            if merged_aliases == af.alias_names:
                return af
            return AmfFriendInfo(
                name=af.name,
                level=af.level,
                uid=af.uid,
                character_id=af.character_id,
                recruit_last_time=af.recruit_last_time,
                alias_names=merged_aliases,
            )

        with self._amf_lock:
            prev_friend_count = len(self._amf_friends)
            if aliases:
                for k, v in aliases.items():
                    if k and v and self._amf_friend_aliases.get(k) != v:
                        self._amf_friend_aliases[k] = v
                        dirty = True
                for nk, existing in list(self._amf_friends.items()):
                    updated = _attach_alias(existing, self._amf_friend_aliases)
                    if updated is not existing:
                        self._amf_friends[nk] = updated
                        dirty = True
            if friends:
                for af in friends:
                    af_enriched = _attach_alias(af, self._amf_friend_aliases)
                    nk = _normalize_ocr_fuzzy(af_enriched.name) or af_enriched.name.strip().lower()
                    if nk:
                        if self._amf_friends.get(nk) != af_enriched:
                            dirty = True
                        self._amf_friends[nk] = af_enriched
                if len(self._amf_friends) != prev_friend_count and self._amf_friends:
                    new_friend_count = len(self._amf_friends)
                logger.debug("AMF reader mencatat %d teman aktif (total cache: %d).", len(friends), len(self._amf_friends))
            if stats is not None:
                if self._amf_player_stats != stats:
                    dirty = True
                self._amf_player_stats = stats
                logger.debug("AMF player stats: %s Lv %s XP %s", stats.name, stats.level, stats.xp)
            if inv_upd:
                cur_stats = self._amf_player_stats
                if cur_stats is not None:
                    self._amf_player_stats = AmfPlayerStats(
                        name=cur_stats.name,
                        level=cur_stats.level,
                        xp=inv_upd.get("xp", cur_stats.xp),
                        gold=inv_upd.get("gold", cur_stats.gold),
                        character_id=cur_stats.character_id,
                    )
                if "pet_xp" in inv_upd:
                    sl = self._amf_skill_loadout
                    self._amf_skill_loadout = AmfSkillLoadout(
                        equipped_skill_ids=sl.equipped_skill_ids,
                        profiles=sl.profiles,
                        bloodline_skill_ids=sl.bloodline_skill_ids,
                        senjutsu_skill_ids=sl.senjutsu_skill_ids,
                        pet_name=sl.pet_name,
                        pet_level=sl.pet_level,
                        pet_xp=inv_upd["pet_xp"],
                    )
            if bosses:
                self._amf_hunting_bosses = list(bosses)
            if daily is not None:
                cur_d = self._amf_daily_status
                merged_q = dict(cur_d.remain_quotas)
                merged_q.update(daily.remain_quotas)
                self._amf_daily_status = AmfDailyStatus(
                    daily_roulette_ready=(
                        daily.daily_roulette_ready if daily.daily_roulette_ready is not None else cur_d.daily_roulette_ready
                    ),
                    wishing_tree_ready=(
                        daily.wishing_tree_ready if daily.wishing_tree_ready is not None else cur_d.wishing_tree_ready
                    ),
                    daily_reward_claimable=(
                        daily.daily_reward_claimable if daily.daily_reward_claimable is not None else cur_d.daily_reward_claimable
                    ),
                    daily_stamp_available=(
                        daily.daily_stamp_available if daily.daily_stamp_available is not None else cur_d.daily_stamp_available
                    ),
                    consecutive_days=(
                        daily.consecutive_days if daily.consecutive_days is not None else cur_d.consecutive_days
                    ),
                    pending_gift_requests=(
                        daily.pending_gift_requests if daily.pending_gift_requests > 0 or daily.remain_quotas else cur_d.pending_gift_requests
                    ),
                    remain_quotas=merged_q,
                )
            if loadout is not None:
                cur_s = self._amf_skill_loadout
                merged_prof = dict(cur_s.profiles)
                merged_prof.update(loadout.profiles)
                self._amf_skill_loadout = AmfSkillLoadout(
                    equipped_skill_ids=loadout.equipped_skill_ids or cur_s.equipped_skill_ids,
                    profiles=merged_prof,
                    bloodline_skill_ids=loadout.bloodline_skill_ids or cur_s.bloodline_skill_ids,
                    senjutsu_skill_ids=loadout.senjutsu_skill_ids or cur_s.senjutsu_skill_ids,
                    pet_name=loadout.pet_name or cur_s.pet_name,
                    pet_level=loadout.pet_level if loadout.pet_level is not None else cur_s.pet_level,
                    pet_xp=loadout.pet_xp if loadout.pet_xp is not None else cur_s.pet_xp,
                )

        if new_friend_count is not None:
            logger.info("AMF reader aktif: %d teman tersimpan (nama & level akurat 100%%).", new_friend_count)
        if dirty and self.profile_dir is not None:
            self._save_amf_cache()

    def get_amf_friends(self) -> list[AmfFriendInfo]:
        with self._amf_lock:
            items = list(self._amf_friends.values())
        items.sort(key=lambda item: (item.level if item.level is not None else -1), reverse=True)
        return items

    def get_amf_player_stats(self) -> AmfPlayerStats | None:
        with self._amf_lock:
            return self._amf_player_stats

    def get_amf_snapshot(self) -> AmfLiveSnapshot:
        with self._amf_lock:
            friends = list(self._amf_friends.values())
            friends.sort(key=lambda item: (item.level if item.level is not None else -1), reverse=True)
            return AmfLiveSnapshot(
                friends=friends,
                player_stats=self._amf_player_stats,
                hunting_bosses=list(self._amf_hunting_bosses),
                daily_status=self._amf_daily_status,
                skill_loadout=self._amf_skill_loadout,
            )

    def _start_amf_listener(self, ws_url: str) -> None:
        if self._amf_thread is not None and self._amf_thread.is_alive():
            return
        self._amf_stop_event.clear()

        def _worker() -> None:
            current_ws_url = ws_url
            learned_mission_ids: set[str] = set()
            while not self._amf_stop_event.is_set():
                ws_host, ws_port, ws_path = _parse_ws_url(current_ws_url)
                ws: CdpWebSocket | None = None
                req_urls: dict[str, str] = {}
                mission_reqs: dict[str, str] = {}
                pending: dict[int, str] = {}
                pending_missions: dict[int, str] = {}
                msg_id = 1
                try:
                    ws = CdpWebSocket(ws_host, ws_port, ws_path, timeout=0.6)
                    ws.send_text(json.dumps({"id": msg_id, "method": "Network.enable", "params": {}}))
                    while not self._amf_stop_event.is_set():
                        try:
                            raw_msg = ws.recv_text()
                        except (socket.timeout, TimeoutError):
                            continue
                        except (ConnectionError, OSError):
                            break
                        try:
                            msg = json.loads(raw_msg)
                        except Exception:
                            continue
                        if "id" in msg and msg["id"] in pending:
                            pending.pop(msg["id"], None)
                            res = msg.get("result") or {}
                            body_str = str(res.get("body") or "")
                            if body_str:
                                try:
                                    raw_b = base64.b64decode(body_str) if res.get("base64Encoded") else body_str.encode("utf-8", errors="replace")
                                except Exception:
                                    raw_b = body_str.encode("utf-8", errors="replace")
                                self.ingest_amf_payload(raw_b)
                            continue
                        if "id" in msg and msg["id"] in pending_missions:
                            learned_id = pending_missions.pop(msg["id"])
                            res = msg.get("result") or {}
                            body_str = str(res.get("body") or "")
                            if body_str:
                                try:
                                    from bot.mission_blueprint import analyze_mission_swf_bytes, save_mission_blueprint

                                    raw_b = base64.b64decode(body_str) if res.get("base64Encoded") else body_str.encode("latin1", errors="replace")
                                    bp = analyze_mission_swf_bytes(raw_b, msn_id=learned_id)
                                    save_mission_blueprint(self.base_dir or Path.cwd(), bp)
                                    learned_mission_ids.add(learned_id)
                                    logger.info(
                                        "Mission Learner otomatis mempelajari %s (%s, walk=%s)!",
                                        bp.msn_id,
                                        bp.kind,
                                        bp.has_walk_area,
                                    )
                                except Exception as exc:
                                    logger.debug("Mission Learner lewati %s: %s", learned_id, exc)
                            continue
                        method = msg.get("method")
                        params = msg.get("params") or {}
                        if method == "Network.responseReceived":
                            req_id = str(params.get("requestId") or "")
                            resp = params.get("response") or {}
                            mime = str(resp.get("mimeType") or "").lower()
                            url = str(resp.get("url") or "").lower()
                            if req_id and ("x-amf" in mime or mime.endswith("/amf")):
                                req_urls[req_id] = url
                            elif req_id:
                                m_msn = re.search(r"/swf/mission/mission_(\d+)\.swf", url, re.IGNORECASE)
                                if m_msn:
                                    m_id_cand = f"msn{m_msn.group(1)}"
                                    if m_id_cand not in learned_mission_ids:
                                        already_known = False
                                        try:
                                            from bot.mission_blueprint import get_mission_blueprint

                                            already_known = get_mission_blueprint(
                                                self.base_dir or Path.cwd(),
                                                m_id_cand,
                                            ) is not None
                                        except Exception:
                                            already_known = False
                                        if already_known:
                                            learned_mission_ids.add(m_id_cand)
                                        else:
                                            mission_reqs[req_id] = m_id_cand
                        elif method == "Network.loadingFinished":
                            req_id = str(params.get("requestId") or "")
                            if req_id in req_urls:
                                req_urls.pop(req_id, None)
                                msg_id += 1
                                pending[msg_id] = req_id
                                ws.send_text(
                                    json.dumps(
                                        {
                                            "id": msg_id,
                                            "method": "Network.getResponseBody",
                                            "params": {"requestId": req_id},
                                        }
                                    )
                                )
                            elif req_id in mission_reqs:
                                m_id = mission_reqs.pop(req_id)
                                msg_id += 1
                                pending_missions[msg_id] = m_id
                                ws.send_text(
                                    json.dumps(
                                        {
                                            "id": msg_id,
                                            "method": "Network.getResponseBody",
                                            "params": {"requestId": req_id},
                                        }
                                    )
                                )
                except Exception as exc:
                    logger.debug("Listener AMF pasif terputus (akan reconnect): %s", exc)
                finally:
                    if ws is not None:
                        ws.close()
                if self._amf_stop_event.wait(1.5):
                    break
                try:
                    targets = list_cdp_targets(self.host, self.port, timeout=1.0)
                    tgt = select_game_page_target(targets, url_hint=self._url_hint(), require_hint_match=False)
                    if tgt and tgt.get("webSocketDebuggerUrl"):
                        current_ws_url = str(tgt["webSocketDebuggerUrl"])
                except Exception:
                    pass

        self._amf_thread = threading.Thread(target=_worker, name="CdpAmfPassiveReader", daemon=True)
        self._amf_thread.start()

    def reload(self, *, ignore_cache: bool = False) -> bool:
        """Reload the current browser tab cleanly via CDP Page.reload."""
        self._invalidate_crop_cache()
        self._reloaded_at = time.monotonic()
        self._raw_shot_shape = None
        self._stage_css_width = 0.0
        self._stage_probe_at = 0.0
        self._norm_x = 1.0
        self._norm_y = 1.0
        try:
            self.call("HeapProfiler.collectGarbage", {}, timeout=1.5)
        except Exception:
            pass
        try:
            self.call("Page.reload", {"ignoreCache": ignore_cache})
            logger.info("Tab browser CDP berhasil di-refresh (ignore_cache=%s).", ignore_cache)
            self._auto_scrolled_startup = False
            self._schedule_startup_scroll(delay_before_first=0.85)
            return True
        except Exception as exc:
            logger.warning("Gagal me-refresh tab browser CDP: %s", exc)
            return False

    def _detect_game_crop_css(self) -> tuple[int, int, int, int] | None:
        if not self.auto_crop_game_area:
            return None
        now_t = time.monotonic()
        if self._reloaded_at > 0.0 and (now_t - self._reloaded_at) < 4.0:
            return None
        if self._cached_crop_css is not None:
            if (now_t - self._crop_probe_at) >= 2.0 and self._cached_crop_viewport is not None:
                self._crop_probe_at = now_t
                try:
                    vres = self.call(
                        "Runtime.evaluate",
                        {
                            "expression": "[window.innerWidth || 0, window.innerHeight || 0, Math.round(window.scrollX || window.pageXOffset || 0), Math.round(window.scrollY || window.pageYOffset || 0)]",
                            "returnByValue": True,
                        },
                    )
                    vvals = vres.get("result", {}).get("value")
                    if isinstance(vvals, list) and len(vvals) >= 4:
                        cur_vp = (int(vvals[0]), int(vvals[1]))
                        cur_scroll = (int(vvals[2]), int(vvals[3]))
                        if cur_vp != self._cached_crop_viewport or cur_scroll != self._cached_crop_scroll:
                            logger.info(
                                "Viewport/scroll browser berubah %s scroll=%s -> %s scroll=%s; reset cache crop.",
                                self._cached_crop_viewport,
                                self._cached_crop_scroll,
                                cur_vp,
                                cur_scroll,
                            )
                            self._invalidate_crop_cache()
                except Exception:
                    pass
            if self._cached_crop_css is not None:
                return self._cached_crop_css
        if self._crop_probe_at > 0.0 and (now_t - self._crop_probe_at) < 2.0:
            return None
        self._crop_probe_at = now_t
        js = (
            "(() => {"
            " if (document.readyState !== 'complete') return null;"
            " const vw = window.innerWidth || 0, vh = window.innerHeight || 0;"
            " const sx = window.scrollX || window.pageXOffset || 0;"
            " const sy = window.scrollY || window.pageYOffset || 0;"
            " let best = null, bestScore = -1;"
            " const checkEl = (el, offX, offY, tier) => {"
            "  if (!el || !el.getBoundingClientRect) return;"
            "  const r = el.getBoundingClientRect();"
            "  if (r.width >= 400 && r.height >= 300) {"
            "   const ar = r.width / Math.max(1, r.height);"
            "   const tierBonus = (tier || 0) * 50000000;"
            "   const fitBonus = (ar >= 0.85 && ar <= 1.90) ? 10000000 : 0;"
            "   const sc = tierBonus + fitBonus + (r.width * r.height);"
            "   if (sc > bestScore) { bestScore = sc; best = {left: r.left + offX, top: r.top + offY, width: r.width, height: r.height}; }"
            "  }"
            " };"
            " const scanDoc = (doc, offX, offY) => {"
            "  if (!doc || !doc.querySelectorAll) return;"
            "  for (const el of doc.querySelectorAll('canvas, ruffle-player, embed, object, iframe')) {"
            "   const isIfr = el.tagName === 'IFRAME';"
            "   checkEl(el, offX, offY, isIfr ? 1 : 2);"
            "   try { if (el.shadowRoot) { for (const sub of el.shadowRoot.querySelectorAll('canvas')) checkEl(sub, offX, offY, 2); } } catch (e) {}"
            "   try { if (isIfr && el.contentDocument) { const ir = el.getBoundingClientRect(); scanDoc(el.contentDocument, offX + ir.left, offY + ir.top); } } catch (e) {}"
            "  }"
            " };"
            " scanDoc(document, 0, 0);"
            " return best ? [vw, vh, best.left, best.top, best.width, best.height, sx, sy] : null;"
            "})()"
        )
        try:
            res = self.call("Runtime.evaluate", {"expression": js, "returnByValue": True})
            vals = res.get("result", {}).get("value")
            if isinstance(vals, list) and len(vals) >= 6:
                vw, vh, rx, ry, rw, rh = (float(v) for v in vals[:6])
                sx = float(vals[6]) if len(vals) >= 7 else 0.0
                sy = float(vals[7]) if len(vals) >= 8 else 0.0
                if vw > 0 and vh > 0 and rw >= 400 and rh >= 300:
                    pad_x = 16
                    pad_top = 16
                    pad_bottom = 80 if rh >= 680 else 260
                    cx = max(0, int(rx) - pad_x)
                    cy = max(0, int(ry) - pad_top)
                    x2 = min(int(vw), int(rx + rw) + pad_x)
                    y2 = min(int(vh), int(ry + rh) + pad_bottom)
                    cw = x2 - cx
                    ch = y2 - cy
                    if cw >= 400 and ch >= 300 and (cw < int(vw) - 80 or ch < int(vh) - 120):
                        self._cached_crop_css = (cx, cy, cw, ch)
                        self._cached_crop_viewport = (int(vw), int(vh))
                        self._cached_crop_scroll = (int(round(sx)), int(round(sy)))
                        self._cached_crop_stage_rel = (
                            max(0, int(round(rx)) - cx),
                            max(0, int(round(ry)) - cy),
                            max(1, int(round(rw))),
                            max(1, int(round(rh))),
                        )
                        logger.info(
                            "Auto-Crop area game CDP aktif: (%d, %d) %dx%d dari viewport %dx%d (scroll=%d,%d)",
                            cx,
                            cy,
                            cw,
                            ch,
                            int(vw),
                            int(vh),
                            self._cached_crop_scroll[0],
                            self._cached_crop_scroll[1],
                        )
                        return self._cached_crop_css
        except Exception as exc:
            logger.debug("Auto-crop area game dilewati: %s", exc)
        return None

    def try_web_auto_login(self, username: str, password: str) -> str:
        """Detect landing ('PLAY NOW!') or login page in DOM, clear autofill, enter credentials, and submit."""
        user_js = json.dumps(username.strip())
        pass_js = json.dumps(password)
        js = f"""(() => {{
  const targetUser = {user_js};
  const targetPass = {pass_js};
  const isVis = (el) => {{
    if (!el) return false;
    const r = el.getBoundingClientRect();
    const st = window.getComputedStyle(el);
    return r.width > 5 && r.height > 5 && st.visibility !== 'hidden' && st.display !== 'none';
  }};
  for (const g of document.querySelectorAll('canvas, ruffle-player, embed, object, iframe')) {{
    const r = g.getBoundingClientRect();
    if (r.width >= 400 && r.height >= 300 && isVis(g)) {{
      if (g.tagName !== 'IFRAME') return 'in_game';
      const src = String(g.src || '').toLowerCase();
      if (src.includes('.swf') || src.includes('cdn.ninjasaga')) return 'in_game';
    }}
  }}
  const allInputs = Array.from(document.querySelectorAll('input')).filter(isVis);
  const pwInput = allInputs.find(el => (el.type || '').toLowerCase() === 'password');
  if (pwInput) {{
    const pwIdx = allInputs.indexOf(pwInput);
    let userInput = null;
    for (let i = pwIdx - 1; i >= 0; i--) {{
      const tp = (allInputs[i].type || 'text').toLowerCase();
      if (['text', 'email', 'tel', 'search', ''].includes(tp)) {{ userInput = allInputs[i]; break; }}
    }}
    if (!targetUser || !targetPass) return 'login_form_no_credentials';
    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
    const setVal = (el, val) => {{
      if (!el) return;
      el.focus();
      if (setter) setter.call(el, ''); else el.value = '';
      el.dispatchEvent(new Event('input', {{ bubbles: true }}));
      if (setter) setter.call(el, val); else el.value = val;
      el.dispatchEvent(new Event('input', {{ bubbles: true }}));
      el.dispatchEvent(new Event('change', {{ bubbles: true }}));
    }};
    setVal(userInput, targetUser);
    setVal(pwInput, targetPass);
    const form = pwInput.form || (userInput && userInput.form) || document;
    const btns = Array.from(form.querySelectorAll('button, input[type="submit"], a')).filter(isVis);
    const loginBtn = btns.find(b => ((b.innerText || b.value || '').toUpperCase().includes('LOGIN'))) ||
                     btns.find(b => (b.type || '').toLowerCase() === 'submit');
    if (loginBtn) {{
      loginBtn.click();
    }} else if (pwInput.form) {{
      if (pwInput.form.requestSubmit) pwInput.form.requestSubmit();
      else pwInput.form.submit();
    }}
    return 'submitted_login';
  }}
  const clickables = Array.from(document.querySelectorAll('a, button, [role="button"]')).filter(isVis);
  const playNow = clickables.find(el => (el.innerText || '').trim().toUpperCase().includes('PLAY NOW'));
  if (playNow) {{
    playNow.click();
    return 'clicked_play_now';
  }}
  return 'none';
}})()"""
        try:
            res = self.call("Runtime.evaluate", {"expression": js, "returnByValue": True})
            val = str(res.get("result", {}).get("value") or "none")
            if val in ("clicked_play_now", "submitted_login"):
                with self._lock:
                    self._auto_scrolled_startup = False
                    self._schedule_startup_scroll(delay_before_first=1.0)
            elif val == "in_game" and not self._auto_scrolled_startup:
                self.scroll_game_into_view_if_needed()
            return val
        except Exception as exc:
            logger.debug("Pengecekan auto-login DOM dilewati: %s", exc)
            return "none"

    def set_fast_capture_mode(self, enabled: bool) -> None:
        """Toggle lower-latency JPEG compression for twitch event minigames without changing scale."""
        self._fast_capture_mode = bool(enabled)

    def capture_frame_with_offset(self) -> tuple[np.ndarray, int, int]:
        """Capture game canvas crop (when enabled) or full tab viewport as BGR + pixel offset."""
        jpeg_quality = 45 if self._fast_capture_mode else 62
        crop = self._detect_game_crop_css()
        if crop is not None:
            cx, cy, cw, ch = crop
            scroll_x, scroll_y = self._cached_crop_scroll
            shot = self.call(
                "Page.captureScreenshot",
                {
                    "format": "jpeg",
                    "quality": jpeg_quality,
                    "fromSurface": True,
                    "clip": {"x": cx + scroll_x, "y": cy + scroll_y, "width": cw, "height": ch, "scale": 1},
                },
            )
            raw = base64.b64decode(shot["data"])
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Gagal mendekode screenshot crop dari browser CDP")
            h, w = frame.shape[:2]
            raw_sx = float(w) / float(cw)
            raw_sy = float(h) / float(ch)
            if self.normalize_stage_scale and self._stage_css_width >= 300.0:
                stage_px = self._stage_css_width * max(0.5, raw_sx)
                norm = max(0.45, min(2.0, float(self.canonical_stage_width) / max(1.0, stage_px)))
            else:
                norm = (1.0 / raw_sx) if (self.normalize_stage_scale and raw_sx > 1.015) else 1.0
            if abs(norm - 1.0) <= 0.015:
                norm = 1.0
            self._norm_x = norm
            self._norm_y = norm
            self._scale_x = raw_sx * norm
            self._scale_y = raw_sy * norm
            frame = self._normalize_frame_scale(frame)
            nh, nw = frame.shape[:2]
            self._last_shot_shape = (nw, nh)
            rel = self._cached_crop_stage_rel
            if rel is not None:
                rx0 = max(0, min(nw - 1, int(round(rel[0] * self._scale_x))))
                ry0 = max(0, min(nh - 1, int(round(rel[1] * self._scale_y))))
                rw_px = max(1, min(nw - rx0, int(round(rel[2] * self._scale_x))))
                rh_px = max(1, min(nh - ry0, int(round(rel[3] * self._scale_y))))
                self._stage_rect_frame = (rx0, ry0, rw_px, rh_px)
            else:
                self._stage_rect_frame = (0, 0, nw, nh)
            return (
                np.ascontiguousarray(frame),
                int(round(cx * self._scale_x)),
                int(round(cy * self._scale_y)),
            )

        shot = self.call("Page.captureScreenshot", {"format": "jpeg", "quality": jpeg_quality, "fromSurface": True})
        raw = base64.b64decode(shot["data"])
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Gagal mendekode screenshot PNG dari browser CDP")
        h, w = frame.shape[:2]
        self._refresh_css_scale(w, h)
        frame = self._normalize_frame_scale(frame)
        return np.ascontiguousarray(frame), 0, 0

    def capture_frame_bgr(self) -> np.ndarray:
        """Capture current tab viewport cleanly as contiguous BGR numpy array."""
        frame, _ox, _oy = self.capture_frame_with_offset()
        return frame

    def screenshot_to_css(self, x: int, y: int) -> tuple[float, float]:
        return (float(x) / self._scale_x, float(y) / self._scale_y)

    def dispatch_mouse(
        self,
        event_type: str,
        x: int,
        y: int,
        *,
        button: str = "none",
        buttons: int = 0,
        click_count: int = 0,
    ) -> None:
        cx, cy = self.screenshot_to_css(x, y)
        params: dict[str, Any] = {
            "type": event_type,
            "x": cx,
            "y": cy,
            "buttons": buttons,
        }
        if button != "none":
            params["button"] = button
        if click_count > 0:
            params["clickCount"] = click_count
        self.call("Input.dispatchMouseEvent", params)

    def install_manual_click_observer(self) -> bool:
        """Install idempotent passive pointerdown observer on top window and same-origin game iframes."""
        js = (
            "(() => {"
            " window.__nshubManualClicks = window.__nshubManualClicks || [];"
            " const pushClick = (cx, cy, btn) => {"
            "  try {"
            "   const arr = window.__nshubManualClicks;"
            "   arr.push({"
            "    x: Number(cx || 0),"
            "    y: Number(cy || 0),"
            "    t: Date.now(),"
            "    vw: window.innerWidth || 0,"
            "    vh: window.innerHeight || 0,"
            "    sx: window.scrollX || window.pageXOffset || 0,"
            "    sy: window.scrollY || window.pageYOffset || 0,"
            "    button: Number(btn || 0)"
            "   });"
            "   if (arr.length > 64) arr.splice(0, arr.length - 64);"
            "  } catch (_) {}"
            " };"
            " if (!window.__nshubManualObserverInstalled) {"
            "  window.__nshubManualObserverInstalled = true;"
            "  window.addEventListener('pointerdown', (e) => {"
            "   if (!e.isTrusted) return;"
            "   pushClick(e.clientX, e.clientY, e.button);"
            "  }, { capture: true, passive: true });"
            " }"
            " let hookedCount = 1;"
            " for (const f of document.querySelectorAll('iframe')) {"
            "  try {"
            "   const fw = f.contentWindow;"
            "   if (!fw) continue;"
            "   hookedCount += 1;"
            "   if (fw.__nshubIframeClickHooked) continue;"
            "   fw.__nshubIframeClickHooked = true;"
            "   fw.addEventListener('pointerdown', (e) => {"
            "    if (!e.isTrusted) return;"
            "    const r = f.getBoundingClientRect();"
            "    pushClick(Number(e.clientX || 0) + Number(r.left || 0), Number(e.clientY || 0) + Number(r.top || 0), e.button);"
            "   }, { capture: true, passive: true });"
            "  } catch (_) {}"
            " }"
            " return hookedCount > 0;"
            "})()"
        )
        try:
            res = self.call("Runtime.evaluate", {"expression": js, "returnByValue": True})
            return bool(res.get("result", {}).get("value"))
        except Exception:
            return False

    def drain_manual_clicks(self) -> list[dict[str, Any]]:
        """Atomically read and clear recorded trusted user clicks from the page DOM."""
        js = (
            "(() => {"
            " const arr = window.__nshubManualClicks;"
            " if (!Array.isArray(arr) || arr.length === 0) return [];"
            " return arr.splice(0, arr.length);"
            "})()"
        )
        try:
            res = self.call("Runtime.evaluate", {"expression": js, "returnByValue": True})
            vals = res.get("result", {}).get("value")
            return [dict(v) for v in vals if isinstance(v, dict)] if isinstance(vals, list) else []
        except Exception:
            return []

    def get_diagnostics_snapshot(self) -> dict[str, Any]:
        """Return non-sensitive runtime browser calibration & crop diagnostics."""
        return {
            "port": int(self.port),
            "viewport": self._cached_crop_viewport,
            "crop_css": self._cached_crop_css,
            "crop_scroll": self._cached_crop_scroll,
            "stage_rect_frame": self._stage_rect_frame,
            "stage_css_width": float(self._stage_css_width),
            "scale_x": round(float(self._scale_x), 4),
            "scale_y": round(float(self._scale_y), 4),
            "norm_x": round(float(self._norm_x), 4),
            "norm_y": round(float(self._norm_y), 4),
            "last_shot_shape": self._last_shot_shape,
            "auto_crop_game_area": bool(self.auto_crop_game_area),
            "low_resource_browser_mode": bool(self.low_resource_browser_mode),
        }

    def reconnect_if_needed(self) -> bool:
        """Verify live CDP WebSocket and transparently reconnect if Chrome tab crashed/reloaded."""
        try:
            if self._ws is not None:
                res = self.call("Runtime.evaluate", {"expression": "1", "returnByValue": True}, timeout=2.5)
                if res.get("result", {}).get("value") == 1:
                    return True
        except Exception:
            pass
        with self._lock:
            if self._ws is not None:
                try:
                    self._ws.close()
                except Exception:
                    pass
                self._ws = None
        try:
            self.ensure_connected()
            self.force_recalibrate()
            return True
        except Exception as exc:
            logger.debug("Reconnect CDP gagal: %s", exc)
            return False

    def close(self) -> None:
        """Close the WebSocket connection cleanly (keeps browser tab open so login persists)."""
        self._amf_stop_event.set()
        with self._lock:
            if self._ws is not None:
                self._ws.close()
                self._ws = None


class CdpScreenBackend:
    """ScreenBackend that captures directly from Chromium CDP without touching desktop windows."""

    def __init__(self, session: CdpBrowserSession) -> None:
        self.session = session

    def grab(self, region: GameRegion | None = None) -> tuple[np.ndarray, int, int]:
        # Desktop GameRegion coordinates belong to monitor-wide mss; CDP already crops to the game tab.
        _ = region
        return self.session.capture_frame_with_offset()

    def get_stage_rect_in_frame(self) -> tuple[int, int, int, int] | None:
        return self.session.get_stage_rect_in_frame()

    def force_recalibrate(self) -> None:
        self.session.force_recalibrate()

    def set_fast_capture_mode(self, enabled: bool) -> None:
        self.session.set_fast_capture_mode(enabled)

    def reload(self) -> bool:
        return self.session.reload()

    def try_auto_login(self, username: str, password: str) -> str:
        return self.session.try_web_auto_login(username, password)

    def get_amf_friends(self) -> list[AmfFriendInfo]:
        return self.session.get_amf_friends()

    def get_amf_player_stats(self) -> AmfPlayerStats | None:
        return self.session.get_amf_player_stats()

    def get_amf_snapshot(self) -> AmfLiveSnapshot:
        return self.session.get_amf_snapshot()

    def close(self) -> None:
        self.session.close()


class CdpInputBackend:
    """Cursor-free InputBackend injecting mouse events directly into Chromium CDP."""

    def __init__(
        self,
        session: CdpBrowserSession,
        *,
        rng: random.Random | None = None,
        emergency_stop_fn: Callable[[], bool] = is_emergency_stop_triggered,
        controller: MacroController | None = None,
    ) -> None:
        self.session = session
        self._rng = rng or random.Random()
        self._emergency_stop_fn = emergency_stop_fn
        self._controller = controller
        self._last_xy: tuple[int, int] | None = None

    def _check_control(self) -> None:
        if self._controller is not None:
            if self._controller.stop_requested:
                raise KeyboardInterrupt("Dihentikan melalui kontrol macro")
            if self._controller.is_paused:
                raise MacroPausedInterrupt()
        elif self._emergency_stop_fn():
            raise KeyboardInterrupt("Emergency stop triggered (F8 atau pojok kiri-atas)")

    def move(self, x: int, y: int, duration: float = 0.0) -> None:
        self._check_control()
        if duration <= 0.004 and self._last_xy == (x, y):
            return
        start_x, start_y = self._last_xy if self._last_xy is not None else (x, y)
        steps = 2 if duration > 0.004 else 1
        for i in range(1, steps + 1):
            frac = i / steps
            ix = round(start_x + (x - start_x) * frac)
            iy = round(start_y + (y - start_y) * frac)
            self.session.dispatch_mouse("mouseMoved", ix, iy)
            if duration > 0.004 and i < steps:
                self.sleep(duration / steps)
        self._last_xy = (x, y)

    def click(self, x: int, y: int) -> None:
        self._check_control()
        self.move(x, y, duration=0.0)
        self._check_control()
        self.session.dispatch_mouse(
            "mousePressed",
            x,
            y,
            button="left",
            buttons=1,
            click_count=1,
        )
        self.sleep(self._rng.uniform(0.002, 0.005))
        self.session.dispatch_mouse(
            "mouseReleased",
            x,
            y,
            button="left",
            buttons=0,
            click_count=1,
        )
        self._last_xy = (x, y)

    def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            self._check_control()
            return
        deadline = time.monotonic() + seconds
        while True:
            self._check_control()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if self._controller is not None:
                self._controller.sleep_interruptible(min(0.08, remaining))
            else:
                time.sleep(min(0.08, remaining))


_SENSITIVE_TOKEN_RE = re.compile(r"(password|passwd|secret|token|cookie|session|auth)", re.IGNORECASE)
_SENSITIVE_URL_PARAMS = frozenset({"fb_at", "access_token", "fb_sig", "token", "password", "passwd", "secret", "key", "hash_time"})
_PRINTABLE_TOKEN_RE = re.compile(rb"[A-Za-z0-9_.\-]{3,40}")


def redact_sensitive_url_params(url: str) -> str:
    """Redact sensitive auth/session query parameter values from captured URLs."""
    try:
        parsed = urllib.parse.urlsplit(url)
        if not parsed.query:
            return url
        pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        redacted = [
            (k, "[REDACTED]" if k.lower() in _SENSITIVE_URL_PARAMS else v)
            for k, v in pairs
        ]
        return urllib.parse.urlunsplit(parsed._replace(query=urllib.parse.urlencode(redacted)))
    except Exception:
        return url
_STATIC_ASSET_EXTS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".css",
    ".woff",
    ".woff2",
    ".ttf",
    ".js",
    ".svg",
    ".ico",
    ".mp3",
    ".ogg",
    ".wav",
    ".swf",
)


def extract_printable_amf_tokens(raw_bytes: bytes, *, max_tokens: int = 40) -> list[str]:
    """Extract readable ASCII tokens from JSON/text/AMF payloads while redacting secrets."""
    if not raw_bytes:
        return []
    out: list[str] = []
    seen: set[str] = set()
    redact_next = False
    for match in _PRINTABLE_TOKEN_RE.finditer(raw_bytes):
        tok = match.group(0).decode("ascii", errors="ignore").strip()
        if len(tok) < 3:
            continue
        if redact_next:
            redact_next = False
            continue
        if _SENSITIVE_TOKEN_RE.search(tok):
            redact_next = True
            if "[REDACTED]" not in seen:
                seen.add("[REDACTED]")
                out.append("[REDACTED]")
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
            if len(out) >= max_tokens:
                break
    return out


def sniff_cdp_network_responses(
    port: int = 9222,
    duration_seconds: float = 15.0,
    url_hint: str = "ninjasaga",
) -> list[dict[str, object]]:
    """Attach read-only to Chromium CDP Network events and summarize non-static API payloads."""
    targets = list_cdp_targets("127.0.0.1", int(port), timeout=1.0)
    target = select_game_page_target(targets, url_hint=url_hint, require_hint_match=False)
    if target is None or not target.get("webSocketDebuggerUrl"):
        raise RuntimeError(f"Tidak menemukan tab browser Ninja Saga di CDP port {port}.")

    host, port_num, ws_path = _parse_ws_url(str(target["webSocketDebuggerUrl"]))
    ws = CdpWebSocket(host, port_num, ws_path, timeout=0.6)
    captured: list[dict[str, object]] = []
    req_meta: dict[str, tuple[str, int, str]] = {}
    pending_bodies: dict[int, str] = {}
    msg_id = 1

    try:
        ws.send_text(json.dumps({"id": msg_id, "method": "Network.enable", "params": {}}))
        deadline = time.monotonic() + max(1.0, float(duration_seconds))
        while time.monotonic() < deadline or pending_bodies:
            if time.monotonic() >= deadline + 1.5:
                break
            try:
                raw_msg = ws.recv_text()
            except (socket.timeout, TimeoutError):
                if time.monotonic() >= deadline and not pending_bodies:
                    break
                continue
            except (ConnectionError, OSError):
                break

            try:
                msg = json.loads(raw_msg)
            except Exception:
                continue

            if "id" in msg and msg["id"] in pending_bodies:
                req_id = pending_bodies.pop(msg["id"])
                url, status, mime = req_meta.pop(req_id, ("", 0, ""))
                res = msg.get("result") or {}
                body_str = str(res.get("body") or "")
                is_b64 = bool(res.get("base64Encoded", False))
                try:
                    raw_bytes = base64.b64decode(body_str) if is_b64 else body_str.encode("utf-8", errors="replace")
                except Exception:
                    raw_bytes = body_str.encode("utf-8", errors="replace")

                stripped = raw_bytes.lstrip()
                if stripped.startswith((b"{", b"[")):
                    fmt = "json"
                elif "amf" in mime.lower() or "amf" in url.lower() or any(b < 9 for b in raw_bytes[:32]):
                    fmt = "amf/binary"
                else:
                    fmt = "text"

                captured.append(
                    {
                        "url": redact_sensitive_url_params(url),
                        "status": status,
                        "mime": mime,
                        "size": len(raw_bytes),
                        "format": fmt,
                        "sample_tokens": extract_printable_amf_tokens(raw_bytes),
                    }
                )
                continue

            method = msg.get("method")
            params = msg.get("params") or {}
            if method == "Network.responseReceived":
                req_id = str(params.get("requestId") or "")
                resp = params.get("response") or {}
                url = str(resp.get("url") or "")
                clean_path = urllib.parse.urlparse(url).path.lower()
                if req_id and not clean_path.endswith(_STATIC_ASSET_EXTS):
                    req_meta[req_id] = (url, int(resp.get("status") or 0), str(resp.get("mimeType") or ""))
            elif method == "Network.loadingFinished":
                req_id = str(params.get("requestId") or "")
                if req_id in req_meta and time.monotonic() < deadline:
                    msg_id += 1
                    pending_bodies[msg_id] = req_id
                    ws.send_text(
                        json.dumps(
                            {
                                "id": msg_id,
                                "method": "Network.getResponseBody",
                                "params": {"requestId": req_id},
                            }
                        )
                    )
    finally:
        ws.close()

    return captured


def _decode_cdp_post_data(req: dict[str, Any]) -> bytes:
    entries = req.get("postDataEntries")
    if isinstance(entries, list) and entries:
        buf = bytearray()
        for ent in entries:
            if isinstance(ent, dict) and ent.get("bytes"):
                try:
                    buf.extend(base64.b64decode(str(ent["bytes"])))
                except Exception:
                    pass
        if buf:
            return bytes(buf)
    raw_pd = req.get("postData")
    if isinstance(raw_pd, str) and raw_pd:
        return raw_pd.encode("latin1", errors="replace")
    return b""


_DATA_ASSET_KEYWORDS: tuple[str, ...] = (
    "mission",
    "skill",
    "enemy",
    "grade",
    "fierce",
    "blacksmith",
    "hell fire",
    "hunting",
)
_HEX_BLOB_RE = re.compile(r"^[0-9a-fA-F]{32,}$")
_DATA_SKIP_URL_PARTS: tuple[str, ...] = (
    "google-analytics",
    "googletagmanager",
    "cloudflareinsights",
    "gravatar.com",
    "/cdn-cgi/",
    "ruffle",
)
_DATA_SKIP_EXTS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".mp3",
    ".wav",
    ".ogg",
    ".css",
    ".woff",
    ".woff2",
    ".wasm",
)
_DATA_SKIP_MIME_PREFIXES: tuple[str, ...] = ("image/", "audio/", "font/", "text/css")
_DATA_CAPTURE_EXTS: tuple[str, ...] = (".swf", ".json", ".xml", ".bin", ".dat", ".zip", ".txt")
_DATA_CAPTURE_MIMES: tuple[str, ...] = ("shockwave-flash", "json", "xml", "octet-stream", "x-amf")
_CANDIDATE_ASSET_NAME_RE = re.compile(
    r"(data|mission|skill|enemy|library|item|lang|config|version|game|main|ninja)",
    re.IGNORECASE,
)


def inspect_swf_or_data_bytes(raw_bytes: bytes) -> dict[str, object]:
    """Inspect SWF (FWS/CWS/ZWS), JSON, XML, or binary game data payloads safely."""
    body = raw_bytes
    stripped = raw_bytes.lstrip()
    decompressed_ok = False
    fmt = "binary"

    if raw_bytes[:3] == b"FWS":
        fmt = "swf_fws"
        decompressed_ok = True
    elif raw_bytes[:3] == b"CWS":
        fmt = "swf_cws"
        try:
            body = raw_bytes[:8] + zlib.decompress(raw_bytes[8:])
            decompressed_ok = True
        except zlib.error:
            body = raw_bytes
            decompressed_ok = False
    elif raw_bytes[:3] == b"ZWS":
        fmt = "swf_zws"
        try:
            if len(raw_bytes) > 12:
                try:
                    decomp = lzma.LZMADecompressor(format=lzma.FORMAT_ALONE)
                    body = raw_bytes[:8] + decomp.decompress(raw_bytes[12:])
                except lzma.LZMAError:
                    body = raw_bytes[:8] + lzma.decompress(raw_bytes[12:])
                decompressed_ok = True
        except lzma.LZMAError:
            body = raw_bytes
            decompressed_ok = False
    elif stripped.startswith((b"{", b"[")):
        fmt = "json"
        decompressed_ok = True
    elif stripped.startswith(b"<"):
        fmt = "xml"
        decompressed_ok = True

    scan_buf = body[: 16 * 1024 * 1024]
    raw_runs = re.findall(rb"[ -~]{4,80}", scan_buf)
    keyword_hits: dict[str, int] = {kw: 0 for kw in _DATA_ASSET_KEYWORDS}
    prioritized: list[str] = []
    fallback: list[str] = []
    seen_strings: set[str] = set()

    for run in raw_runs:
        text = run.decode("ascii", errors="ignore").strip()
        if len(text) < 4 or (" " not in text and _HEX_BLOB_RE.match(text)):
            continue
        lower = text.lower()
        matched_kw = False
        for kw in _DATA_ASSET_KEYWORDS:
            if kw in lower:
                keyword_hits[kw] += 1
                matched_kw = True
        if text in seen_strings:
            continue
        seen_strings.add(text)
        if matched_kw and len(prioritized) < 40:
            prioritized.append(text)
        elif len(fallback) < 12:
            fallback.append(text)

    sample_strings = prioritized[:40]
    if len(sample_strings) < 40:
        for item in fallback:
            if item not in sample_strings:
                sample_strings.append(item)
            if len(sample_strings) >= 40:
                break

    return {
        "format": fmt,
        "raw_size": len(raw_bytes),
        "decompressed_size": len(body),
        "decompressed_ok": decompressed_ok,
        "keyword_hits": keyword_hits,
        "sample_strings": sample_strings,
    }


def dump_amf_schema_session(
    port: int = 9222,
    duration_seconds: float = 120.0,
    url_hint: str = "ninjasaga",
    output_path: Path | None = None,
) -> list[dict[str, object]]:
    """Listen read-only on CDP Network for AMF/JSON calls, sanitize secrets, and save schema report."""
    targets = list_cdp_targets("127.0.0.1", int(port), timeout=1.0)
    target = select_game_page_target(targets, url_hint=url_hint, require_hint_match=False)
    if target is None or not target.get("webSocketDebuggerUrl"):
        raise RuntimeError(f"Tidak menemukan tab browser Ninja Saga di CDP port {port}.")

    host, port_num, ws_path = _parse_ws_url(str(target["webSocketDebuggerUrl"]))
    ws = CdpWebSocket(host, port_num, ws_path, timeout=0.6)
    captured: list[dict[str, object]] = []
    req_info: dict[str, dict[str, Any]] = {}
    pending_bodies: dict[int, str] = {}
    msg_id = 1

    try:
        ws.send_text(json.dumps({"id": msg_id, "method": "Network.enable", "params": {}}))
        deadline = time.monotonic() + max(2.0, float(duration_seconds))
        while time.monotonic() < deadline or pending_bodies:
            if time.monotonic() >= deadline + 1.5:
                break
            try:
                raw_msg = ws.recv_text()
            except (socket.timeout, TimeoutError):
                if time.monotonic() >= deadline and not pending_bodies:
                    break
                continue
            except (ConnectionError, OSError):
                break

            try:
                msg = json.loads(raw_msg)
            except Exception:
                continue

            if "id" in msg and msg["id"] in pending_bodies:
                req_id = pending_bodies.pop(msg["id"])
                meta = req_info.pop(req_id, {})
                res = msg.get("result") or {}
                body_str = str(res.get("body") or "")
                is_b64 = bool(res.get("base64Encoded", False))
                try:
                    raw_bytes = base64.b64decode(body_str) if is_b64 else body_str.encode("utf-8", errors="replace")
                except Exception:
                    raw_bytes = body_str.encode("utf-8", errors="replace")

                mime = str(meta.get("mime") or "")
                url = redact_sensitive_url_params(str(meta.get("url") or ""))
                svc_method = str(meta.get("service_method") or "")
                req_sample = meta.get("request_sample")

                resp_schema: Any = None
                stripped = raw_bytes.lstrip()
                if stripped.startswith((b"{", b"[")):
                    try:
                        resp_schema = sanitize_amf_for_schema(json.loads(stripped.decode("utf-8", errors="replace")))
                    except Exception:
                        resp_schema = None
                else:
                    msgs = decode_amf_messages(raw_bytes)
                    if msgs:
                        if not svc_method:
                            svc_method = ", ".join(m["target_uri"] for m in msgs if m.get("target_uri"))
                        bodies = [sanitize_amf_for_schema(m["body"]) for m in msgs]
                        resp_schema = bodies[0] if len(bodies) == 1 else bodies

                idx = len(captured) + 1
                entry: dict[str, object] = {
                    "index": idx,
                    "url": url,
                    "service_method": svc_method,
                    "mime": mime,
                    "size": len(raw_bytes),
                    "request_sample": req_sample,
                    "response_schema": resp_schema,
                }
                captured.append(entry)
                lbl = svc_method or mime
                print(f"  [+{idx}] {lbl} ({len(raw_bytes)} B) -> {url}")
                continue

            method = msg.get("method")
            params = msg.get("params") or {}
            if method == "Network.requestWillBeSent":
                req_id = str(params.get("requestId") or "")
                req = params.get("request") or {}
                if req_id and str(req.get("method") or "").upper() == "POST":
                    post_bytes = _decode_cdp_post_data(req)
                    svc = ""
                    rsample: Any = None
                    if post_bytes:
                        req_msgs = decode_amf_messages(post_bytes)
                        if req_msgs:
                            svc = ", ".join(m["target_uri"] for m in req_msgs if m.get("target_uri"))
                            sb = [sanitize_amf_for_schema(m["body"]) for m in req_msgs]
                            rsample = sb[0] if len(sb) == 1 else sb
                    req_info[req_id] = {
                        "url": str(req.get("url") or ""),
                        "service_method": svc,
                        "request_sample": rsample,
                    }
            elif method == "Network.responseReceived":
                req_id = str(params.get("requestId") or "")
                resp = params.get("response") or {}
                url = str(resp.get("url") or "")
                mime = str(resp.get("mimeType") or "").lower()
                is_amf = "x-amf" in mime or mime.endswith("/amf")
                is_api_json = "json" in mime and ("b-cdn.net/api" in url.lower() or "ninjasaga.cc/api" in url.lower())
                if req_id and (is_amf or is_api_json):
                    info = req_info.setdefault(req_id, {})
                    info["url"] = url
                    info["mime"] = mime
                    info["capture"] = True
                elif req_id in req_info:
                    req_info.pop(req_id, None)
            elif method == "Network.loadingFinished":
                req_id = str(params.get("requestId") or "")
                meta = req_info.get(req_id)
                if meta and meta.get("capture") and time.monotonic() < deadline:
                    msg_id += 1
                    pending_bodies[msg_id] = req_id
                    ws.send_text(
                        json.dumps(
                            {
                                "id": msg_id,
                                "method": "Network.getResponseBody",
                                "params": {"requestId": req_id},
                            }
                        )
                    )
    except KeyboardInterrupt:
        print("\n[NSHUB CDP] Rekaman dihentikan oleh user (Ctrl+C). Menyimpan hasil...")
    finally:
        ws.close()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "captured_count": len(captured),
            "endpoints": captured,
        }
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return captured


def _should_capture_data_asset(url: str, mime: str) -> bool:
    url_lower = url.lower()
    mime_lower = mime.lower()
    url_path = urllib.parse.urlsplit(url_lower).path

    if any(part in url_lower for part in _DATA_SKIP_URL_PARTS):
        return False
    if url_path.endswith(_DATA_SKIP_EXTS) or mime_lower.startswith(_DATA_SKIP_MIME_PREFIXES):
        return False

    if url_path.endswith(_DATA_CAPTURE_EXTS):
        return True
    if any(m in mime_lower for m in _DATA_CAPTURE_MIMES):
        return True
    return ("ninjasaga.cc" in url_lower or "b-cdn.net" in url_lower) and (
        "html" not in mime_lower and "javascript" not in mime_lower
    )


def dump_game_data_assets_session(
    port: int = 9222,
    duration_seconds: float = 25.0,
    url_hint: str = "ninjasaga",
    output_path: Path | None = None,
    cache_dir: Path | None = None,
) -> list[dict[str, object]]:
    """Listen read-only on CDP Network for SWF/JSON/XML game catalog assets and inspect strings."""
    targets = list_cdp_targets("127.0.0.1", int(port), timeout=1.0)
    target = select_game_page_target(targets, url_hint=url_hint, require_hint_match=False)
    if target is None or not target.get("webSocketDebuggerUrl"):
        raise RuntimeError(f"Tidak menemukan tab browser Ninja Saga di CDP port {port}.")

    host, port_num, ws_path = _parse_ws_url(str(target["webSocketDebuggerUrl"]))
    ws = CdpWebSocket(host, port_num, ws_path, timeout=3.0)
    captured: list[dict[str, object]] = []
    req_info: dict[str, dict[str, str]] = {}
    pending_bodies: dict[int, str] = {}
    msg_id = 2

    try:
        ws.send_text(
            json.dumps(
                {
                    "id": 1,
                    "method": "Network.enable",
                    "params": {"maxTotalBufferSize": 67108864, "maxResourceBufferSize": 33554432},
                }
            )
        )
        ws.send_text(
            json.dumps(
                {
                    "id": 2,
                    "method": "Network.setCacheDisabled",
                    "params": {"cacheDisabled": True},
                }
            )
        )
        deadline = time.monotonic() + max(2.0, float(duration_seconds))
        while time.monotonic() < deadline or pending_bodies:
            if time.monotonic() >= deadline + 2.0:
                break
            try:
                raw_msg = ws.recv_text()
            except (socket.timeout, TimeoutError):
                if time.monotonic() >= deadline and not pending_bodies:
                    break
                continue
            except (ConnectionError, OSError):
                break

            try:
                msg = json.loads(raw_msg)
            except Exception:
                continue

            if "id" in msg and msg["id"] in pending_bodies:
                req_id = pending_bodies.pop(msg["id"])
                meta = req_info.pop(req_id, {})
                res = msg.get("result") or {}
                body_str = str(res.get("body") or "")
                is_b64 = bool(res.get("base64Encoded", False))
                try:
                    raw_bytes = base64.b64decode(body_str) if is_b64 else body_str.encode("utf-8", errors="replace")
                except Exception:
                    raw_bytes = body_str.encode("utf-8", errors="replace")

                raw_url = str(meta.get("url") or "")
                mime = str(meta.get("mime") or "")
                redacted_url = redact_sensitive_url_params(raw_url)
                info = inspect_swf_or_data_bytes(raw_bytes)

                idx = len(captured) + 1
                cached_file = ""
                url_path = urllib.parse.urlsplit(raw_url).path
                kw_hits = info.get("keyword_hits") or {}
                hit_total = sum(int(v) for v in kw_hits.values()) if isinstance(kw_hits, dict) else 0
                is_candidate = (
                    hit_total > 0
                    or str(info.get("format") or "") in ("swf_fws", "swf_cws", "swf_zws", "json", "xml")
                    or bool(_CANDIDATE_ASSET_NAME_RE.search(url_path))
                )
                if cache_dir is not None and 0 < len(raw_bytes) <= 25 * 1024 * 1024 and is_candidate:
                    cache_dir_path = Path(cache_dir)
                    cache_dir_path.mkdir(parents=True, exist_ok=True)
                    basename = Path(url_path).name or "asset.bin"
                    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", basename)[:80] or "asset.bin"
                    cached_path = cache_dir_path / f"{idx:02d}_{safe_name}"
                    cached_path.write_bytes(raw_bytes)
                    cached_file = str(cached_path)

                entry: dict[str, object] = {
                    "index": idx,
                    "url": redacted_url,
                    "mime": mime,
                    "size": len(raw_bytes),
                    "format": info["format"],
                    "decompressed_size": info["decompressed_size"],
                    "decompressed_ok": info["decompressed_ok"],
                    "keyword_hits": info["keyword_hits"],
                    "sample_strings": info["sample_strings"],
                    "cached_file": cached_file,
                }
                captured.append(entry)
                print(
                    f"  [+{idx}] {info['format']} ({len(raw_bytes)} B -> {info['decompressed_size']} B, "
                    f"hits={hit_total}) -> {redacted_url}"
                )
                continue

            method = msg.get("method")
            params = msg.get("params") or {}
            if method == "Network.responseReceived":
                req_id = str(params.get("requestId") or "")
                resp = params.get("response") or {}
                url = str(resp.get("url") or "")
                mime = str(resp.get("mimeType") or "").lower()
                if req_id and _should_capture_data_asset(url, mime):
                    req_info[req_id] = {"url": url, "mime": mime}
            elif method == "Network.loadingFinished":
                req_id = str(params.get("requestId") or "")
                if req_id in req_info and time.monotonic() < deadline:
                    msg_id += 1
                    pending_bodies[msg_id] = req_id
                    ws.send_text(
                        json.dumps(
                            {
                                "id": msg_id,
                                "method": "Network.getResponseBody",
                                "params": {"requestId": req_id},
                            }
                        )
                    )
    except KeyboardInterrupt:
        print("\n[NSHUB CDP] Rekaman katalog aset dihentikan oleh user (Ctrl+C). Menyimpan hasil...")
    finally:
        try:
            ws.send_text(
                json.dumps(
                    {
                        "id": msg_id + 1,
                        "method": "Network.setCacheDisabled",
                        "params": {"cacheDisabled": False},
                    }
                )
            )
        except Exception:
            pass
        ws.close()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "captured_count": len(captured),
            "assets": captured,
        }
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return captured


def _cli_main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="NSHUB CDP utility & read-only network sniffer")
    parser.add_argument("--sniff-network", action="store_true", help="Intip respons non-aset dari tab game Ninja Saga")
    parser.add_argument(
        "--dump-amf-schema",
        action="store_true",
        help="Rekam skema AMF/JSON secara pasif & sensor rahasia ke file JSON untuk pemetaan game",
    )
    parser.add_argument(
        "--dump-game-catalog",
        action="store_true",
        help="Rekam & inspeksi aset SWF/JSON/XML statis game secara pasif untuk memetakan daftar misi & jutsu",
    )
    parser.add_argument("--out", default=None, help="Path output JSON untuk --dump-amf-schema / --dump-game-catalog")
    parser.add_argument("--port", type=int, default=9222, help="Port CDP Chromium (default: 9222)")
    parser.add_argument("--seconds", type=float, default=None, help="Durasi perekaman detik")
    args = parser.parse_args(argv)

    if args.dump_game_catalog:
        dur = float(args.seconds) if args.seconds is not None else 25.0
        out_path = Path(args.out or "game_assets_report.json")
        cache_dir = Path("game_data_cache")
        print(f"[NSHUB CDP] Memantau aset data/SWF game secara pasif di port {args.port} selama {dur:.0f} detik...")
        print("-> Silakan REFRESH tab Ninja Saga sekarang lalu buka Mission Room. Tekan Ctrl+C kalau sudah cukup.\n")
        rows = dump_game_data_assets_session(
            port=args.port,
            duration_seconds=dur,
            output_path=out_path,
            cache_dir=cache_dir,
        )
        print(f"\n[SELESAI] {len(rows)} aset/data tersimpan aman ke: {out_path.resolve()}")
        if cache_dir.exists():
            print(f"[CACHE] File data kandidat disimpan di folder lokal: {cache_dir.resolve()}")
        return 0

    if args.dump_amf_schema:
        dur = float(args.seconds) if args.seconds is not None else 120.0
        out_path = Path(args.out or "amf_schema_report.json")
        print(f"[NSHUB CDP] Merekam skema AMF pasif di port {args.port} maksimal {dur:.0f} detik...")
        print("-> Silakan keliling menu/desa/skill/misi/battle. Tekan Ctrl+C kapan saja kalau sudah selesai!\n")
        rows = dump_amf_schema_session(port=args.port, duration_seconds=dur, output_path=out_path)
        print(f"\n[SELESAI] {len(rows)} respons AMF/API tersimpan aman ke: {out_path.resolve()}")
        return 0

    if not args.sniff_network:
        parser.print_help()
        return 0

    dur = float(args.seconds) if args.seconds is not None else 15.0
    print(f"[NSHUB CDP] Menyimak Network tab Ninja Saga di port {args.port} selama {dur:.0f} detik...")
    print("-> Silakan refresh game atau buka layar/menu teman sekarang agar payload friendlist tertangkap.\n")
    rows = sniff_cdp_network_responses(port=args.port, duration_seconds=dur)
    if not rows:
        print("Tidak ada respons XHR/AMF/JSON non-aset yang tertangkap selama periode tersebut.")
        return 0

    for idx, item in enumerate(rows, start=1):
        print(f"{idx}. [{item['status']}] ({item['format']}, {item['size']} B, {item['mime']}) {item['url']}")
        tokens = item.get("sample_tokens") or []
        if tokens:
            print("   Token:", ", ".join(str(t) for t in tokens[:24]))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
