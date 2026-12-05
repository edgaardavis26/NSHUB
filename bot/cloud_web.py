"""Lightweight web dashboard & healthcheck server for cloud / Docker deployments."""

from __future__ import annotations

import http.server
import json
import threading
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from bot.config import BotConfig
    from bot.hotkeys import MacroController

_HTML_PAGE = """<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Ninja Saga Macro — Cloud Control</title>
  <style>
    body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:#0f172a; color:#e2e8f0; }
    .wrap { max-width:980px; margin:0 auto; padding:20px; }
    .card { background:#1e293b; border:1px solid #334155; border-radius:12px; padding:16px 20px; margin-bottom:16px; }
    h1 { font-size:20px; margin:0 0 8px; }
    .row { display:flex; flex-wrap:wrap; gap:12px; align-items:center; }
    button, a.btn { border:0; border-radius:8px; padding:12px 18px; font-weight:700; font-size:15px; cursor:pointer; text-decoration:none; display:inline-block; }
    .on { background:#16a34a; color:#fff; }
    .off { background:#d97706; color:#fff; }
    .vnc { background:#2563eb; color:#fff; }
    .stop { background:#dc2626; color:#fff; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin-top:12px; }
    .stat { background:#0f172a; border-radius:8px; padding:10px 12px; }
    .stat small { color:#94a3b8; display:block; }
    .stat b { font-size:16px; }
    img#preview { max-width:100%; max-height:68vh; border-radius:8px; border:1px solid #334155; display:block; margin:0 auto; background:#020617; }
    .hint { color:#94a3b8; font-size:13px; margin-top:8px; line-height:1.45; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>Ninja Saga Smart Macro — Cloud Panel</h1>
      <div class="row">
        <button id="toggleBtn" class="off" onclick="toggleMacro()">Memuat...</button>
        <a class="btn vnc" href="/vnc.html?autoconnect=1&resize=scale&path=websockify" target="_blank">Buka Layar Chrome (noVNC)</a>
        <button class="stop" onclick="stopMacro()">STOP Total</button>
      </div>
      <div class="grid">
        <div class="stat"><small>Status</small><b id="stateTxt">-</b></div>
        <div class="stat"><small>Misi Selesai</small><b id="runsTxt">0</b></div>
        <div class="stat"><small>Refill 30 Token</small><b id="refillsTxt">0</b></div>
        <div class="stat"><small>Aksi Terakhir</small><b id="actionTxt">-</b></div>
      </div>
      <div class="grid" style="margin-top:8px;">
        <div class="stat"><small>Level &amp; EXP</small><b id="xpTxt">Lv -- | -- XP/j</b></div>
        <div class="stat"><small>Waktu Misi (Terakhir / Avg / Best)</small><b id="speedTxt">-- / -- / --</b></div>
        <div class="stat"><small>Target &amp; ETA</small><b id="etaTxt">--</b></div>
        <div class="stat"><small>Belajar Manual &amp; AFK</small><b id="shadowTxt">-</b></div>
      </div>
      <div class="stat" style="margin-top:10px;">
        <small>Grafik Tren Kecepatan Run (detik/run, terbaru di kanan)</small>
        <svg id="speedChart" viewBox="0 0 540 72" style="width:100%;height:72px;display:block;margin-top:4px;"></svg>
      </div>
      <p class="hint">
        Langkah awal: klik <b>Buka Layar Chrome (noVNC)</b> untuk login Ninja Saga sekali di tab Chrome cloud.
        Setelah masuk menu game, kembali ke sini dan klik <b>MACRO: ON</b>. Setelah aktif, tab ini/PC boleh ditutup.
      </p>
    </div>
    <div class="card">
      <div class="row" style="justify-content:space-between;margin-bottom:8px;">
        <b>📺 Live View Game (Real-Time Stream)</b>
        <span id="liveBadge" style="color:#4ade80;font-size:12px;font-weight:700;">● LIVE STREAM</span>
      </div>
      <img id="preview" src="/api/live.mjpeg" alt="Live View layar game akan tampil di sini..." />
    </div>
  </div>
  <script>
    async function refresh() {
      try {
        const res = await fetch('/api/status');
        const s = await res.json();
        const btn = document.getElementById('toggleBtn');
        if (s.stop_requested) {
          btn.textContent = 'BERHENTI';
          btn.className = 'stop';
        } else if (s.active) {
          btn.textContent = 'MACRO: ON (Klik untuk OFF)';
          btn.className = 'on';
        } else {
          btn.textContent = 'MACRO: OFF (Klik untuk ON)';
          btn.className = 'off';
        }
        document.getElementById('stateTxt').textContent = s.stop_requested ? 'Berhenti' : (s.active ? 'AKTIF (ON)' : 'DIJEDA (OFF)');
        const rCap = s.max_runs === null ? '∞' : s.max_runs;
        const tCap = s.max_refills === null ? '∞' : s.max_refills;
        document.getElementById('runsTxt').textContent = `${s.runs} / ${rCap}`;
        document.getElementById('refillsTxt').textContent = s.allow_token_refill ? `${s.refills} / ${tCap}` : 'OFF';
        document.getElementById('actionTxt').textContent = s.last_action || '-';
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
            const etaEl = document.getElementById('etaTxt');
            if (etaEl) {
              etaEl.textContent = a.eta_text || '--';
            }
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
    async function toggleMacro() {
      await fetch('/api/toggle', { method: 'POST' });
      await refresh();
    }
    async function stopMacro() {
      if (!confirm('Hentikan total macro di container?')) return;
      await fetch('/api/stop', { method: 'POST' });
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
    """Thread-safe HTTP server exposing /health, live control dashboard, and JPEG preview."""

    def __init__(
        self,
        controller: "MacroController",
        config: "BotConfig",
        *,
        host: str = "127.0.0.1",
        port: int = 8081,
    ) -> None:
        self.controller = controller
        self.config = config
        self.host = host
        self.port = int(port)

        self._lock = threading.Lock()
        self._runs = 0
        self._refills = 0
        self._last_action = "Menunggu..."
        self._last_jpeg: bytes | None = None
        self._last_encode_at = 0.0
        self._analytics: dict[str, object] = {}
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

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

    def status_payload(self) -> dict[str, object]:
        with self._lock:
            return {
                "active": self.controller.is_active,
                "stop_requested": self.controller.stop_requested,
                "runs": self._runs,
                "refills": self._refills,
                "last_action": self._last_action,
                "max_runs": self.config.max_runs,
                "max_refills": self.config.max_token_refills,
                "allow_token_refill": self.config.allow_token_refill,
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

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._send_bytes(200, "text/html; charset=utf-8", _HTML_PAGE.encode("utf-8"))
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
                else:
                    self._send_bytes(404, "text/plain", b"Not found")

            def log_message(self, format: str, *args) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="CloudWebServer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
