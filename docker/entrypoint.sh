#!/usr/bin/env bash
set -euo pipefail

export DISPLAY="${DISPLAY:-:99}"
export SCREEN_WIDTH="${SCREEN_WIDTH:-1100}"
export SCREEN_HEIGHT="${SCREEN_HEIGHT:-1650}"
export CHROME_NO_SANDBOX=1

LISTEN_PORT="${PORT:-8080}"
PROFILE_DIR="${BROWSER_PROFILE_DIR:-/app/browser_profile}"
mkdir -p "${PROFILE_DIR}"
rm -f "${PROFILE_DIR}/Singleton"* 2>/dev/null || true

# Optional HTTP Basic Auth (recommended whenever exposed publicly)
AUTH_BLOCK=""
if [ -n "${CLOUD_PASSWORD:-}" ]; then
  CLOUD_USER="${CLOUD_USER:-ninja}"
  htpasswd -bc /etc/nginx/.htpasswd "${CLOUD_USER}" "${CLOUD_PASSWORD}" >/dev/null 2>&1
  AUTH_BLOCK='auth_basic "Ninja Saga Macro"; auth_basic_user_file /etc/nginx/.htpasswd;'
  echo "[cloud] Proteksi password aktif (user=${CLOUD_USER})."
else
  echo "[cloud] Peringatan: CLOUD_PASSWORD belum diset; set env CLOUD_PASSWORD di Railway untuk mengunci akses."
fi

cat >/etc/nginx/sites-available/default <<EOF
server {
    listen ${LISTEN_PORT} default_server;
    server_name _;

    location = /health {
        proxy_pass http://127.0.0.1:8081/health;
    }

    location = / {
        ${AUTH_BLOCK}
        proxy_pass http://127.0.0.1:8081/;
    }

    location /api/ {
        ${AUTH_BLOCK}
        proxy_pass http://127.0.0.1:8081/api/;
    }

    location /websockify {
        ${AUTH_BLOCK}
        proxy_pass http://127.0.0.1:6080;
        proxy_http_version 1.1;
        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_read_timeout 86400;
    }

    location / {
        ${AUTH_BLOCK}
        proxy_pass http://127.0.0.1:6080/;
        proxy_http_version 1.1;
        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
EOF

# Start virtual X display + lightweight WM + VNC + noVNC + nginx
Xvfb "${DISPLAY}" -screen 0 "${SCREEN_WIDTH}x${SCREEN_HEIGHT}x24" -ac -nolisten tcp &
sleep 1
fluxbox >/tmp/fluxbox.log 2>&1 &
x11vnc -display "${DISPLAY}" -forever -shared -rfbport 5900 -nopw -quiet >/tmp/x11vnc.log 2>&1 &
websockify --web=/usr/share/novnc 6080 localhost:5900 >/tmp/websockify.log 2>&1 &
nginx

echo "[cloud] Services up on port ${LISTEN_PORT} (Web Control + noVNC + Chrome CDP)."
exec python3 -u /app/run_bot.py \
  --browser-bg \
  --no-hud \
  --start-paused \
  --browser-profile-dir "${PROFILE_DIR}" \
  --web-port 8081
