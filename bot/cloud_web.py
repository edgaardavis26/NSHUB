"""Lightweight Mobile-PWA web dashboard, MJPEG live stream, remote controls & Quick Tunnel server."""

from __future__ import annotations

import http.server
import json
import re
import shutil
import socket
import subprocess
import threading
import time
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np

from bot.config import MISSION_MODE_LABELS, MISSION_MODES

if TYPE_CHECKING:
    from bot.config import BotConfig
    from bot.hotkeys import MacroController

_PWA_MANIFEST = json.dumps(
    {
        "name": "NSHUB Remote — Ninja Saga",
        "short_name": "NSHUB",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0f172a",
        "theme_color": "#0f172a",
        "description": "Kontrol jarak jauh & Live View real-time Ninja Saga Smart Macro PC.",
        "icons": [
            {
                "src": "/icon.svg",
                "sizes": "any",
                "type": "image/svg+xml",
                "purpose": "any maskable",
            }
        ],
    }
).encode("utf-8")

_PWA_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
    '<rect width="128" height="128" rx="28" fill="#0f172a"/>'
    '<circle cx="64" cy="64" r="46" fill="none" stroke="#38bdf8" stroke-width="8"/>'
    '<text x="64" y="76" text-anchor="middle" font-family="sans-serif" font-weight="900" '
    'font-size="42" fill="#38bdf8">NS</text>'
    "</svg>"
).encode("utf-8")

_PWA_SW_JS = (
    "self.addEventListener('install', (e) => self.skipWaiting());\n"
    "self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));\n"
    "self.addEventListener('fetch', () => {});\n"
).encode("utf-8")

_TRY_CLOUDFLARE_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)


def _detect_local_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = str(s.getsockname()[0] or "").strip()
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    return "127.0.0.1"


_HTML_PAGE = """<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover" />
  <meta name="theme-color" content="#0f172a" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
  <link rel="manifest" href="/manifest.webmanifest" />
  <link rel="icon" href="/icon.svg" type="image/svg+xml" />
  <title>NSHUB Remote — Live Control</title>
  <style>
    * { box-sizing:border-box; }
    body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:#0b1120; color:#e2e8f0; }
    .wrap { max-width:980px; margin:0 auto; padding:14px; }
    .card { background:#111827; border:1px solid #1e293b; border-radius:14px; padding:14px 16px; margin-bottom:12px; }
    h1 { font-size:19px; margin:0 0 8px; color:#38bdf8; display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }
    .badge { font-size:11px; padding:4px 8px; border-radius:999px; background:#1e293b; color:#94a3b8; font-weight:700; }
    .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
    button, a.btn, select { border:0; border-radius:9px; padding:10px 14px; font-weight:700; font-size:13.5px; cursor:pointer; text-decoration:none; display:inline-flex; align-items:center; gap:6px; }
    select { background:#0f172a; color:#f1f5f9; border:1px solid #334155; font-weight:600; max-width:100%; }
    .on { background:#16a34a; color:#fff; }
    .off { background:#d97706; color:#fff; }
    .vnc { background:#2563eb; color:#fff; }
    .sub { background:#1e293b; color:#e2e8f0; border:1px solid #334155; }
    .sub.active { background:#0369a1; border-color:#38bdf8; color:#fff; }
    .stop { background:#dc2626; color:#fff; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:8px; margin-top:10px; }
    .stat { background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:9px 11px; }
    .stat small { color:#94a3b8; display:block; font-size:11px; margin-bottom:2px; }
    .stat b { font-size:14.5px; }
    img#preview { width:100%; max-height:66vh; object-fit:contain; border-radius:10px; border:1px solid #334155; display:block; margin:0 auto; background:#020617; }
    .hint { color:#94a3b8; font-size:12px; margin-top:8px; line-height:1.45; }
    .pill-row { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>
        <span>⚡ NSHUB Remote Panel</span>
        <span class="badge" id="lanBadge">LAN: --</span>
      </h1>
      <div class="row">
        <button id="toggleBtn" class="off" onclick="toggleMacro()">Memuat...</button>
        <button class="sub" onclick="reloadTab()">🔄 Reload Game</button>
        <button id="tunnelBtn" class="vnc" onclick="toggleTunnel()">🌍 Tunnel Publik</button>
        <button class="stop" onclick="stopMacro()">⏹ STOP</button>
      </div>
      <div class="row" style="margin-top:10px;">
        <select id="missionSel" onchange="switchMission(this.value)" style="flex:1;min-width:220px;"></select>
      </div>
      <div class="pill-row">
        <button id="sageBtn" class="sub" onclick="toggleFlag('auto_sage_mode_enabled')">🔥 Auto-Sage: OFF</button>
        <button id="finisherBtn" class="sub" onclick="toggleFlag('smart_finisher_enabled')">🎯 Smart Finisher: ON</button>
        <button id="antilagBtn" class="sub" onclick="toggleFlag('proactive_antilag_refresh')">🛡️ Anti-Lag Reload: ON</button>
      </div>
      <div id="tunnelBox" class="hint" style="display:none;color:#38bdf8;font-weight:600;"></div>

      <div class="grid">
        <div class="stat"><small>Status</small><b id="stateTxt">-</b></div>
        <div class="stat"><small>Misi Selesai</small><b id="runsTxt">0</b></div>
        <div class="stat"><small>Refill 30 Token</small><b id="refillsTxt">0</b></div>
        <div class="stat"><small>Aksi Terakhir</small><b id="actionTxt">-</b></div>
      </div>
      <div class="grid" style="margin-top:8px;">
        <div class="stat"><small>Level &amp; EXP</small><b id="xpTxt">Lv -- | -- XP/j</b></div>
        <div class="stat"><small>Waktu (Terakhir / Avg / Best)</small><b id="speedTxt">-- / -- / --</b></div>
        <div class="stat"><small>Target &amp; ETA</small><b id="etaTxt">--</b></div>
        <div class="stat"><small>Belajar &amp; AFK</small><b id="shadowTxt">-</b></div>
      </div>
      <div class="stat" style="margin-top:10px;">
        <small>Grafik Tren Kecepatan Run (detik/run, terbaru di kanan)</small>
        <svg id="speedChart" viewBox="0 0 540 72" style="width:100%;height:72px;display:block;margin-top:4px;"></svg>
      </div>
      <p class="hint">
        Tips HP: Buka URL LAN di Chrome Android (Wi-Fi sama) lalu pilih <b>Tambahkan ke Layar Utama (Install PWA)</b> agar tampil seperti aplikasi native. Untuk akses dari luar rumah, klik <b>🌍 Tunnel Publik</b>.
      </p>
    </div>
    <div class="card">
      <div class="row" style="justify-content:space-between;margin-bottom:8px;">
        <b>📺 Live View Game (Real-Time 4 FPS)</b>
        <span id="liveBadge" style="color:#4ade80;font-size:12px;font-weight:700;">● LIVE STREAM</span>
      </div>
      <img id="preview" src="/api/live.mjpeg" alt="Live View layar game akan tampil di sini..." />
    </div>
  </div>
  <script>
    if ('serviceWorker' in navigator) {
      navigator.serviceWorker.register('/sw.js').catch(() => {});
    }
    let lastSettings = {};
    let missionsPopulated = false;

    async function refresh() {
      try {
        const res = await fetch('/api/status');
        const s = await res.json();
        const btn = document.getElementById('toggleBtn');
        if (s.stop_requested) {
          btn.textContent = 'BERHENTI';
          btn.className = 'stop';
        } else if (s.active) {
          btn.textContent = '⏸ MACRO: ON';
          btn.className = 'on';
        } else {
          btn.textContent = '▶ MACRO: OFF';
          btn.className = 'off';
        }
        document.getElementById('stateTxt').textContent = s.stop_requested ? 'Berhenti' : (s.active ? 'AKTIF (ON)' : 'DIJEDA (OFF)');
        const rCap = s.max_runs === null ? '∞' : s.max_runs;
        const tCap = s.max_refills === null ? '∞' : s.max_refills;
        document.getElementById('runsTxt').textContent = `${s.runs} / ${rCap}`;
        document.getElementById('refillsTxt').textContent = s.allow_token_refill ? `${s.refills} / ${tCap}` : 'OFF';
        document.getElementById('actionTxt').textContent = s.last_action || '-';
        if (s.lan_url) {
          document.getElementById('lanBadge').textContent = s.lan_url.replace('http://', '');
        }
        const tBox = document.getElementById('tunnelBox');
        const tBtn = document.getElementById('tunnelBtn');
        if (s.tunnel_url) {
          tBox.style.display = 'block';
          tBox.innerHTML = `🌍 Tunnel Aktif: <a href="${s.tunnel_url}" target="_blank" style="color:#38bdf8;">${s.tunnel_url}</a>`;
          tBtn.textContent = '⏹ Tutup Tunnel';
        } else {
          tBox.style.display = 'none';
          tBtn.textContent = '🌍 Tunnel Publik';
        }

        lastSettings = s.settings || {};
        setPill('sageBtn', '🔥 Auto-Sage', !!lastSettings.auto_sage_mode_enabled);
        setPill('finisherBtn', '🎯 Smart Finisher', lastSettings.smart_finisher_enabled !== false);
        setPill('antilagBtn', '🛡️ Anti-Lag Reload', lastSettings.proactive_antilag_refresh !== false);

        const sel = document.getElementById('missionSel');
        if (sel && Array.isArray(s.missions)) {
          if (!missionsPopulated) {
            sel.innerHTML = s.missions.map(m => `<option value="${m.id}">${m.label}</option>`).join('');
            missionsPopulated = true;
          }
          if (s.mission_mode && sel.value !== s.mission_mode) {
            sel.value = s.mission_mode;
          }
        }

        try {
          const aRes = await fetch('/api/analytics');
          if (aRes.ok) {
            const a = await aRes.json();
            const lv = a.current_level ? `Lv ${a.current_level}` : 'Lv --';
            const xph = a.xp_per_hour ? `${Math.round(a.xp_per_hour).toLocaleString()} XP/j` : '-- XP/j';
            const curXp = (a.current_xp !== null && a.current_xp !== undefined && a.max_xp) ? ` (${Math.round(a.current_xp).toLocaleString()}/${Math.round(a.max_xp).toLocaleString()})` : '';
            document.getElementById('xpTxt').textContent = `${lv}${curXp} | ${xph}`;
            const lastD = a.last_duration ? `${a.last_duration.toFixed(1)}d` : '--';
            const avgD = a.avg_duration ? `${a.avg_duration.toFixed(1)}d` : '--';
            const bestD = a.best_duration ? `${a.best_duration.toFixed(1)}d` : '--';
            document.getElementById('speedTxt').textContent = `${lastD} / ${avgD} / ${bestD}`;
            document.getElementById('etaTxt').textContent = a.eta_text || '--';
            const shLbl = a.shadow_active ? `AKTIF (${a.shadow_clicks || 0} klik)` : `OFF (${a.shadow_missions || 0} misi)`;
            const afkLbl = a.keep_awake ? 'AFK: ON' : 'AFK: OFF';
            document.getElementById('shadowTxt').textContent = `${shLbl} · ${afkLbl}`;
            const durs = Array.isArray(a.recent_durations) ? a.recent_durations : [];
            const svg = document.getElementById('speedChart');
            if (svg && durs.length > 0) {
              const mx = Math.max(...durs, 10);
              const bw = Math.max(8, Math.floor(540 / durs.length) - 3);
              svg.innerHTML = durs.map((v, idx) => {
                const bh = Math.max(4, Math.round((v / mx) * 56));
                const x = idx * (bw + 3);
                const y = 66 - bh;
                return `<rect x="${x}" y="${y}" width="${bw}" height="${bh}" rx="2" fill="#38bdf8"><title>${v.toFixed(1)}d</title></rect>`;
              }).join('');
            }
          }
        } catch (_e) {}
      } catch (e) {}
    }

    function setPill(id, label, on) {
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = `${label}: ${on ? 'ON' : 'OFF'}`;
      el.className = on ? 'sub active' : 'sub';
    }
    async function toggleMacro() {
      await fetch('/api/toggle', { method: 'POST' });
      await refresh();
    }
    async function stopMacro() {
      if (!confirm('Hentikan total macro?')) return;
      await fetch('/api/stop', { method: 'POST' });
      await refresh();
    }
    async function reloadTab() {
      await fetch('/api/reload', { method: 'POST' });
      await refresh();
    }
    async function switchMission(mode) {
      await fetch('/api/mission', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mission_mode: mode }),
      });
      await refresh();
    }
    async function toggleFlag(key) {
      const next = !lastSettings[key];
      await fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ [key]: next }),
      });
      await refresh();
    }
    async function toggleTunnel() {
      const res = await fetch('/api/tunnel', { method: 'POST' });
      const data = await res.json();
      if (data.error) alert(data.error);
      await refresh();
    }

    const previewImg = document.getElementById('preview');
    let mjpegFallbackTimer = null;
    if (previewImg) {
      previewImg.onerror = () => {
        const badge = document.getElementById('liveBadge');
        if (badge) badge.textContent = '● AUTO-REFRESH';
        if (!mjpegFallbackTimer) {
          mjpegFallbackTimer = setInterval(() => {
            previewImg.src = '/api/screenshot.jpg?t=' + Date.now();
          }, 600);
        }
      };
    }
    refresh();
    setInterval(refresh, 1000);
  </script>
</body>
</html>
"""


class CloudWebServer:
    """Thread-safe Mobile-PWA HTTP server exposing /health, MJPEG Live View, remote controls & Quick Tunnel."""

    def __init__(
        self,
        controller: "MacroController",
        config: "BotConfig",
        *,
        host: str = "127.0.0.1",
        port: int = 8081,
        on_switch_mission: Callable[[str], bool] | None = None,
        on_reload_tab: Callable[[], bool] | None = None,
        on_update_settings: Callable[[dict[str, object]], dict[str, object]] | None = None,
    ) -> None:
        self.controller = controller
        self.config = config
        self.host = host
        self.port = int(port)
        self.on_switch_mission = on_switch_mission
        self.on_reload_tab = on_reload_tab
        self.on_update_settings = on_update_settings

        self._lock = threading.Lock()
        self._runs = 0
        self._refills = 0
        self._last_action = "Menunggu..."
        self._last_jpeg: bytes | None = None
        self._last_encode_at = 0.0
        self._analytics: dict[str, object] = {}
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lan_ip = _detect_local_lan_ip()
        self._tunnel_proc: subprocess.Popen[str] | None = None
        self._tunnel_url: str | None = None

    def update_progress(self, runs: int, refills: int, action: str) -> None:
        with self._lock:
            self._runs = runs
            self._refills = refills
            self._last_action = action

    def update_analytics(self, payload: dict[str, object]) -> None:
        with self._lock:
            self._analytics = dict(payload)

    def analytics_payload(self) -> dict[str, object]:
        with self._lock:
            return dict(self._analytics)

    def update_preview_frame(self, frame_bgr: np.ndarray) -> None:
        now = time.monotonic()
        with self._lock:
            if (now - self._last_encode_at) < 0.24 and self._last_jpeg is not None:
                return
            self._last_encode_at = now
        h, w = frame_bgr.shape[:2]
        if w > 960:
            scale = 960.0 / float(w)
            resized = cv2.resize(frame_bgr, (960, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        else:
            resized = frame_bgr
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if ok:
            with self._lock:
                self._last_jpeg = buf.tobytes()

    def start_quick_tunnel(self, timeout: float = 8.0) -> tuple[str | None, str]:
        """Start an optional Cloudflare Quick Tunnel (`cloudflared`) for outside-LAN remote access."""
        with self._lock:
            if self._tunnel_url and self._tunnel_proc is not None and self._tunnel_proc.poll() is None:
                return self._tunnel_url, "ok"
        exe = shutil.which("cloudflared")
        if not exe:
            return (
                None,
                "cloudflared belum terpasang di PC. Install lewat 'winget install Cloudflare.cloudflared' atau gunakan URL LAN Wi-Fi.",
            )
        try:
            proc = subprocess.Popen(
                [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except Exception as exc:
            return None, f"Gagal jalankan cloudflared: {exc}"

        found_url: list[str] = []
        done_evt = threading.Event()

        def _reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                m = _TRY_CLOUDFLARE_RE.search(line)
                if m and not found_url:
                    found_url.append(m.group(0))
                    done_evt.set()
                    break

        threading.Thread(target=_reader, name="CloudflaredReader", daemon=True).start()
        done_evt.wait(timeout=timeout)
        if found_url:
            with self._lock:
                self._tunnel_proc = proc
                self._tunnel_url = found_url[0]
            return found_url[0], "ok"
        try:
            proc.terminate()
        except Exception:
            pass
        return None, "Timeout menunggu URL trycloudflare.com."

    def stop_quick_tunnel(self) -> None:
        with self._lock:
            proc = self._tunnel_proc
            self._tunnel_proc = None
            self._tunnel_url = None
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass

    def status_payload(self) -> dict[str, object]:
        with self._lock:
            missions = [
                {"id": m, "label": MISSION_MODE_LABELS.get(m, m)}
                for m in MISSION_MODES
            ]
            return {
                "active": self.controller.is_active,
                "stop_requested": self.controller.stop_requested,
                "runs": self._runs,
                "refills": self._refills,
                "last_action": self._last_action,
                "max_runs": self.config.max_runs,
                "max_refills": self.config.max_token_refills,
                "allow_token_refill": self.config.allow_token_refill,
                "mission_mode": self.config.mission_mode,
                "missions": missions,
                "lan_url": f"http://{self._lan_ip}:{self.port}/",
                "tunnel_url": self._tunnel_url,
                "settings": {
                    "auto_sage_mode_enabled": bool(getattr(self.config, "auto_sage_mode_enabled", False)),
                    "smart_finisher_enabled": bool(getattr(self.config, "smart_finisher_enabled", True)),
                    "proactive_antilag_refresh": bool(getattr(self.config, "proactive_antilag_refresh", True)),
                },
            }

    def start(self) -> None:
        if self._httpd is not None:
            return
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _send_bytes(self, code: int, content_type: str, body: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _read_json_body(self) -> dict[str, object]:
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    n = 0
                if n <= 0 or n > 65536:
                    return {}
                raw = self.rfile.read(n)
                try:
                    data = json.loads(raw.decode("utf-8", errors="replace"))
                    return data if isinstance(data, dict) else {}
                except Exception:
                    return {}

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._send_bytes(200, "text/html; charset=utf-8", _HTML_PAGE.encode("utf-8"))
                elif path == "/manifest.webmanifest":
                    self._send_bytes(200, "application/manifest+json; charset=utf-8", _PWA_MANIFEST)
                elif path == "/icon.svg":
                    self._send_bytes(200, "image/svg+xml", _PWA_ICON_SVG)
                elif path == "/sw.js":
                    self._send_bytes(200, "application/javascript; charset=utf-8", _PWA_SW_JS)
                elif path == "/health":
                    self._send_bytes(200, "application/json", b'{"ok":true}')
                elif path == "/api/status":
                    body = json.dumps(parent.status_payload()).encode("utf-8")
                    self._send_bytes(200, "application/json", body)
                elif path == "/api/analytics":
                    body = json.dumps(parent.analytics_payload()).encode("utf-8")
                    self._send_bytes(200, "application/json", body)
                elif path == "/api/screenshot.jpg":
                    with parent._lock:
                        jpg = parent._last_jpeg
                    if jpg is None:
                        self._send_bytes(404, "text/plain", b"No frame yet")
                    else:
                        self._send_bytes(200, "image/jpeg", jpg)
                elif path == "/api/live.mjpeg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Pragma", "no-cache")
                    self.end_headers()
                    try:
                        while parent._httpd is not None:
                            with parent._lock:
                                jpg = parent._last_jpeg
                            if jpg is not None:
                                chunk = (
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n"
                                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                                    + jpg
                                    + b"\r\n"
                                )
                                self.wfile.write(chunk)
                                self.wfile.flush()
                            time.sleep(0.28)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        return
                else:
                    self._send_bytes(404, "text/plain", b"Not found")

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/api/toggle":
                    new_state = parent.controller.toggle("web_panel")
                    body = json.dumps({"active": new_state}).encode("utf-8")
                    self._send_bytes(200, "application/json", body)
                elif path == "/api/stop":
                    parent.controller.request_stop("web_panel")
                    self._send_bytes(200, "application/json", b'{"stopped":true}')
                elif path == "/api/reload":
                    ok = bool(parent.on_reload_tab()) if parent.on_reload_tab is not None else False
                    self._send_bytes(200, "application/json", json.dumps({"reloaded": ok}).encode("utf-8"))
                elif path == "/api/mission":
                    payload = self._read_json_body()
                    mode = str(payload.get("mission_mode") or "").strip()
                    ok = False
                    if mode and (mode in MISSION_MODES or mode.startswith(("cat_", "custom_"))):
                        if parent.on_switch_mission is not None:
                            ok = bool(parent.on_switch_mission(mode))
                        else:
                            parent.config.mission_mode = mode
                            parent.config.mission_name = MISSION_MODE_LABELS.get(mode, mode)
                            ok = True
                    self._send_bytes(200, "application/json", json.dumps({"ok": ok, "mission_mode": parent.config.mission_mode}).encode("utf-8"))
                elif path == "/api/settings":
                    payload = self._read_json_body()
                    if parent.on_update_settings is not None:
                        updated = parent.on_update_settings(payload)
                    else:
                        updated = {}
                        for key in ("auto_sage_mode_enabled", "smart_finisher_enabled", "proactive_antilag_refresh"):
                            if key in payload and hasattr(parent.config, key):
                                setattr(parent.config, key, bool(payload[key]))
                                updated[key] = bool(payload[key])
                    self._send_bytes(200, "application/json", json.dumps({"ok": True, "settings": updated}).encode("utf-8"))
                elif path == "/api/tunnel":
                    if parent._tunnel_url:
                        parent.stop_quick_tunnel()
                        self._send_bytes(200, "application/json", json.dumps({"tunnel_url": None}).encode("utf-8"))
                    else:
                        url, msg = parent.start_quick_tunnel()
                        self._send_bytes(
                            200,
                            "application/json",
                            json.dumps({"tunnel_url": url, "error": None if url else msg}).encode("utf-8"),
                        )
                else:
                    self._send_bytes(404, "text/plain", b"Not found")

            def log_message(self, format: str, *args) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="CloudWebServer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.stop_quick_tunnel()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
