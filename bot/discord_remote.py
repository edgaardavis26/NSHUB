"""Pure-stdlib Discord Bot remote control (REST polling + live screenshot capture)."""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from bot.config import (
    BotConfig,
    MANUAL_ATTACK_LABELS,
    MANUAL_ATTACK_OPTIONS,
    MISSION_MODE_LABELS,
    upsert_login_history,
)
from bot.discord_notify import _encode_jpeg
from bot.power import abort_pc_shutdown, schedule_pc_shutdown
from bot.progress import format_duration_short

if TYPE_CHECKING:
    from bot.hotkeys import MacroController

logger = logging.getLogger("ninjasaga_boss_macro")

DISCORD_API_BASE = "https://discord.com/api/v10"
USER_AGENT = "NinjaSagaSmartMacro/1.0 (https://ninjasaga.cc)"


def resolve_channel_id_from_webhook(webhook_url: str, timeout: float = 8.0) -> str:
    """Query a Discord Webhook URL to auto-discover its parent channel_id."""
    url = (webhook_url or "").strip()
    if not url:
        return ""
    try:
        req = urllib.request.Request(
            url,
            method="GET",
            headers={"User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if 200 <= int(resp.status) < 300:
                data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("channel_id", "")).strip()
    except Exception as exc:
        logger.debug("Gagal membaca channel_id dari webhook: %s", exc)
    return ""


def _build_channel_multipart(payload: dict[str, Any], image_bytes: bytes) -> tuple[bytes, str]:
    boundary = f"----AgyBotBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = [
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="payload_json"\r\n'
            "Content-Type: application/json\r\n\r\n"
            f"{json.dumps(payload, ensure_ascii=False)}\r\n"
        ).encode("utf-8"),
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="files[0]"; filename="screenshot.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode("utf-8")
        + image_bytes
        + b"\r\n",
        f"--{boundary}--\r\n".encode("utf-8"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def send_discord_channel_message(
    channel_id: str,
    bot_token: str,
    *,
    title: str,
    description: str,
    color: int = 0x38BDF8,
    frame_bgr: np.ndarray | None = None,
    timeout: float = 12.0,
) -> bool:
    """Send an embed (with optional live JPEG screenshot) to a Discord channel as Bot."""
    cid = (channel_id or "").strip()
    tok = (bot_token or "").strip()
    if not cid or not tok:
        return False

    embed: dict[str, Any] = {
        "title": title,
        "description": description,
        "color": color,
    }
    img_bytes = _encode_jpeg(frame_bgr, max_width=1000)
    payload: dict[str, Any] = {"embeds": [embed]}
    if img_bytes is not None:
        embed["image"] = {"url": "attachment://screenshot.jpg"}
        payload["attachments"] = [{"id": 0, "filename": "screenshot.jpg"}]
        body, content_type = _build_channel_multipart(payload, img_bytes)
    else:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        content_type = "application/json"

    req = urllib.request.Request(
        f"{DISCORD_API_BASE}/channels/{cid}/messages",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bot {tok}",
            "Content-Type": content_type,
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= int(resp.status) < 300
    except Exception as exc:
        logger.warning("Gagal membalas pesan ke channel Discord (%s): %s", cid, exc)
        return False


@dataclass(frozen=True)
class RemoteCommandResult:
    """Reply returned by executing a chat command from Discord."""

    title: str
    description: str
    color: int = 0x38BDF8
    frame_bgr: np.ndarray | None = None


_MISSION_ALIASES: dict[str, str] = {
    "blacksmith": "blacksmith_trouble",
    "blacksmith_trouble": "blacksmith_trouble",
    "bt": "blacksmith_trouble",
    "assassins": "assassins_plot",
    "assassin": "assassins_plot",
    "assassins_plot": "assassins_plot",
    "ap": "assassins_plot",
    "rock": "rock_village",
    "rock_village": "rock_village",
    "rockvillage": "rock_village",
    "rv": "rock_village",
    "turkey": "turkey_pumpkin",
    "turkey_pumpkin": "turkey_pumpkin",
    "pumpkin": "turkey_pumpkin",
    "labu": "turkey_pumpkin",
}


class DiscordRemoteBot:
    """Polls a Discord channel cleanly via Bot REST API and executes macro remote commands."""

    def __init__(
        self,
        config: BotConfig,
        controller: "MacroController",
        *,
        capture_frame_fn: Callable[[], np.ndarray | None],
        get_status_fn: Callable[[], dict[str, Any]],
        reload_browser_fn: Callable[[], bool],
        on_config_changed: Callable[[], None],
        on_shutdown_changed: Callable[[bool], None] | None = None,
        try_login_fn: Callable[[str, str], str] | None = None,
        poll_interval_seconds: float = 2.2,
    ) -> None:
        self.config = config
        self.controller = controller
        self.capture_frame_fn = capture_frame_fn
        self.get_status_fn = get_status_fn
        self.reload_browser_fn = reload_browser_fn
        self.on_config_changed = on_config_changed
        self.on_shutdown_changed = on_shutdown_changed
        self.try_login_fn = try_login_fn
        self.poll_interval_seconds = max(1.2, float(poll_interval_seconds))

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._bot_user_id: str | None = None
        self._active_channel_id: str | None = None
        self._last_message_id: str | None = None
        self._warned_empty_content: bool = False
        self._lock = threading.Lock()

    def _discord_get_json(self, path: str, *, timeout: float = 10.0) -> tuple[int, Any, dict[str, str]]:
        tok = self.config.discord_bot_token.strip()
        req = urllib.request.Request(
            f"{DISCORD_API_BASE}{path}",
            method="GET",
            headers={
                "Authorization": f"Bot {tok}",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                headers = {k.lower(): v for k, v in resp.headers.items()}
                body = resp.read().decode("utf-8")
                return int(resp.status), json.loads(body), headers
        except urllib.error.HTTPError as err:
            headers = {k.lower(): v for k, v in err.headers.items()} if err.headers else {}
            try:
                body_data = json.loads(err.read().decode("utf-8"))
            except Exception:
                body_data = None
            return int(err.code), body_data, headers

    def _format_status_lines(self) -> str:
        st = self.get_status_fn()
        snap = st.get("snap")
        runs = int(st.get("runs", 0))
        refills = int(st.get("refills", 0))
        last_action = str(st.get("last_action") or "-")
        active_str = "AKTIF (ON)" if self.controller.is_active else "DIJEDA (OFF)"

        lv_str = f"Lv {snap.current_level}" if (snap and snap.current_level is not None) else "Belum terbaca"
        if snap and snap.current_xp is not None and snap.max_xp is not None and snap.max_xp > 0:
            pct = (snap.current_xp / float(snap.max_xp)) * 100.0
            xp_str = f"{snap.current_xp:,} / {snap.max_xp:,} ({pct:.1f}%)"
        else:
            xp_str = "Belum terbaca"

        xp_hr = f"{int(round(snap.xp_per_hour)):,}" if (snap and snap.xp_per_hour is not None) else "--"
        g_hr = f"{int(round(snap.gold_per_hour)):,}" if (snap and snap.gold_per_hour is not None) else "--"
        avg_t = format_duration_short(snap.avg_run_seconds if snap else None)
        sess_t = format_duration_short(snap.session_elapsed_seconds if snap else None)
        tot_xp = f"{snap.total_xp_gained:,}" if snap else "0"
        tot_g = f"{snap.total_gold_gained:,}" if snap else "0"

        if self.config.target_level is not None:
            if snap and snap.missions_to_target is not None:
                eta_str = format_duration_short(snap.eta_seconds)
                target_str = f"Lv {self.config.target_level} (~{snap.missions_to_target} misi | ETA: {eta_str})"
            else:
                target_str = f"Lv {self.config.target_level} (menghitung...)"
        else:
            target_str = "OFF"

        rec_str = (
            f"ON ({self.config.recruit_mode.upper()})"
            if self.config.auto_recruit_friends
            else "OFF"
        )
        if self.config.manual_attack_override:
            atk_order = " -> ".join(MANUAL_ATTACK_LABELS.get(k, k) for k in self.config.manual_attack_order)
            atk_str = f"MANUAL ({atk_order})"
        else:
            atk_str = "SESUAI SCRIPT"
        shut_str = "ON (60d)" if self.config.auto_shutdown_on_complete else "OFF"
        if self.config.auto_login_enabled and self.config.login_username:
            login_str = f"ON (`{self.config.login_username}`)"
        elif self.config.auto_login_enabled:
            login_str = "ON (belum ada user/pass)"
        else:
            login_str = "OFF"

        return (
            f"**Status Macro:** `{active_str}` | **Aksi:** `{last_action}`\n"
            f"**Username:** `{self.config.character_name}` | **Level:** {lv_str}\n"
            f"**EXP:** {xp_str}\n"
            f"**Kecepatan:** ~{xp_hr} XP/jam | ~{g_hr} Gold/jam\n"
            f"**Sesi:** {sess_t} | **Total:** +{tot_xp} XP, +{tot_g} Gold\n"
            f"**Misi:** {self.config.mission_name} (Selesai: {runs} | Rata-rata: {avg_t} | Token: {refills})\n"
            f"**Target:** {target_str} | **Recruit:** {rec_str}\n"
            f"**Attack:** {atk_str} | **Auto-Shutdown:** {shut_str} | **Auto-Login:** {login_str}"
        )

    @staticmethod
    def _parse_slot_token(tok: str) -> str | None:
        t = tok.strip().lower().replace("-", "_")
        if t in ("attack", "biasa", "atk", "a"):
            return "attack"
        if t.startswith("slot_"):
            t = t[5:]
        elif t.startswith("slot"):
            t = t[4:]
        if t.isdigit() and 1 <= int(t) <= 8:
            return f"slot_{int(t)}"
        cand = f"slot_{t}"
        return cand if cand in MANUAL_ATTACK_OPTIONS else None

    def handle_command(self, raw_text: str) -> RemoteCommandResult | None:
        """Execute one `!command` string and return a Discord reply payload."""
        text = (raw_text or "").strip()
        if not text.startswith("!"):
            return None
        parts = text.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("!help", "!menu", "!commands"):
            return RemoteCommandResult(
                title="🤖 Perintah Remote Discord — Ninja Saga Macro",
                description=(
                    "`!ss` / `!screenshot` — Ambil screenshot layar game live\n"
                    "`!status` — Lihat Level, XP, XP/jam, Gold/jam, ETA & setting\n"
                    "`!on` / `!off` — Nyalakan atau jeda macro\n"
                    "`!refresh` — Refresh tab browser game via CDP\n"
                    "`!mission <blacksmith|assassins|rock|turkey>` — Ganti misi\n"
                    "`!recruit <on|off|smart|manual>` — Atur Auto-Recruit\n"
                    "`!attack <script|manual|8 4 attack>` — Atur Attack 1-3 (Slot 1-8 / attack)\n"
                    "`!target <level|off>` — Set Target Level auto-stop\n"
                    "`!shutdown <on|off|batal|now>` — Atur/batalkan Shutdown PC\n"
                    "`!login [user pass]` — Login otomatis / simpan akun baru\n"
                    "`!akun [user]` — Lihat riwayat akun atau ganti akun tersimpan\n"
                    "`!stop` — Hentikan program macro total"
                ),
                color=0x38BDF8,
            )

        if cmd in ("!ss", "!screenshot"):
            frame = self.capture_frame_fn()
            state = "AKTIF (ON)" if self.controller.is_active else "DIJEDA (OFF)"
            if frame is None:
                return RemoteCommandResult(
                    title="📸 Screenshot Gagal Diambil",
                    description="Browser CDP belum terhubung atau layar tidak tersedia saat ini.",
                    color=0xEF4444,
                )
            return RemoteCommandResult(
                title=f"📸 Screenshot Live — {self.config.character_name}",
                description=self._format_status_lines(),
                color=(0x22C55E if self.controller.is_active else 0xF59E0B),
                frame_bgr=frame,
            )

        if cmd in ("!status", "!info"):
            return RemoteCommandResult(
                title=f"📊 Status Karakter — {self.config.character_name}",
                description=self._format_status_lines(),
                color=(0x22C55E if self.controller.is_active else 0xF59E0B),
            )

        if cmd in ("!on", "!start", "!resume"):
            self.controller.set_active(True, "Discord !on")
            return RemoteCommandResult(
                title="▶️ Macro Dinyalakan (ON)",
                description=f"Macro aktif menjalankan **{self.config.mission_name}**.",
                color=0x22C55E,
            )

        if cmd in ("!off", "!pause"):
            self.controller.set_active(False, "Discord !off")
            return RemoteCommandResult(
                title="⏸️ Macro Dijeda (OFF)",
                description="Macro dipause. Ketik `!on` untuk melanjutkan lagi.",
                color=0xF59E0B,
            )

        if cmd in ("!refresh", "!reload"):
            ok = self.reload_browser_fn()
            return RemoteCommandResult(
                title=("🔄 Browser Di-Refresh" if ok else "⚠️ Gagal Refresh Browser"),
                description=(
                    "Tab browser di-reload via CDP. Bot akan memilih karakter dan lanjut otomatis."
                    if ok
                    else "Reload tidak tersedia (pastikan mode browser_cdp sedang aktif)."
                ),
                color=(0x06B6D4 if ok else 0xEF4444),
            )

        if cmd in ("!mission", "!misi"):
            if not args:
                return RemoteCommandResult(
                    title="ℹ️ Pilih Misi",
                    description="Contoh: `!mission blacksmith`, `!mission assassins`, `!mission rock`, atau `!mission turkey`.",
                    color=0x38BDF8,
                )
            key = _MISSION_ALIASES.get(args[0].lower())
            if not key:
                return RemoteCommandResult(
                    title="❌ Nama Misi Tidak Dikenal",
                    description="Pilihan valid: `blacksmith`, `assassins`, `rock`, `turkey`.",
                    color=0xEF4444,
                )
            self.config.mission_mode = key
            self.config.mission_name = MISSION_MODE_LABELS[key]
            self.on_config_changed()
            return RemoteCommandResult(
                title="🎯 Misi Diubah",
                description=f"Misi aktif sekarang: **{self.config.mission_name}**.",
                color=0x22C55E,
            )

        if cmd == "!recruit":
            if not args:
                return RemoteCommandResult(
                    title="ℹ️ Atur Auto-Recruit",
                    description="Contoh: `!recruit smart`, `!recruit manual`, `!recruit on`, atau `!recruit off`.",
                    color=0x38BDF8,
                )
            sub = args[0].lower()
            if sub == "on":
                self.config.auto_recruit_friends = True
            elif sub == "off":
                self.config.auto_recruit_friends = False
            elif sub in ("smart", "manual"):
                self.config.auto_recruit_friends = True
                self.config.recruit_mode = sub
            else:
                return RemoteCommandResult(
                    title="❌ Opsi Recruit Tidak Valid",
                    description="Gunakan: `on`, `off`, `smart`, atau `manual`.",
                    color=0xEF4444,
                )
            self.on_config_changed()
            state_str = f"ON ({self.config.recruit_mode.upper()})" if self.config.auto_recruit_friends else "OFF"
            return RemoteCommandResult(
                title="👥 Auto-Recruit Diperbarui",
                description=f"Status Recruit sekarang: **{state_str}**.",
                color=0x22C55E,
            )

        if cmd == "!attack":
            if not args:
                return RemoteCommandResult(
                    title="ℹ️ Atur Preferensi Attack",
                    description=(
                        "Contoh:\n"
                        "`!attack script` (ikutilogika script misi)\n"
                        "`!attack manual` (pakai slot manual tersimpan)\n"
                        "`!attack 8 4 attack` (Slot 8 -> Slot 4 -> Attack Biasa)"
                    ),
                    color=0x38BDF8,
                )
            sub = args[0].lower()
            if sub == "script":
                self.config.manual_attack_override = False
                self.on_config_changed()
                return RemoteCommandResult(
                    title="⚔️ Attack: SESUAI SCRIPT",
                    description="Prioritas attack kembali mengikuti logika script masing-masing misi.",
                    color=0x22C55E,
                )
            if sub == "manual" and len(args) == 1:
                self.config.manual_attack_override = True
                self.on_config_changed()
                order_lbl = " -> ".join(MANUAL_ATTACK_LABELS.get(k, k) for k in self.config.manual_attack_order)
                return RemoteCommandResult(
                    title="⚔️ Attack: MANUAL (Override)",
                    description=f"Urutan aktif: **{order_lbl}**.",
                    color=0xEA580C,
                )
            slot_tokens = args[1:] if sub == "manual" else args
            parsed_slots: list[str] = []
            for tok in slot_tokens[:3]:
                mapped = self._parse_slot_token(tok)
                if mapped is None:
                    return RemoteCommandResult(
                        title="❌ Pilihan Attack Tidak Valid",
                        description=f"Token `{tok}` tidak dikenal. Gunakan angka `1`..`8` (`slot_1`..`slot_8`) atau `attack`.",
                        color=0xEF4444,
                    )
                parsed_slots.append(mapped)
            while len(parsed_slots) < 3:
                parsed_slots.append("attack")
            self.config.manual_attack_override = True
            self.config.manual_attack_order = (parsed_slots[0], parsed_slots[1], parsed_slots[2])
            self.on_config_changed()
            order_lbl = " -> ".join(MANUAL_ATTACK_LABELS.get(k, k) for k in self.config.manual_attack_order)
            return RemoteCommandResult(
                title="⚔️ Attack Manual Diperbarui",
                description=f"Mode: **MANUAL (Override)**\nUrutan: **{order_lbl}**",
                color=0xEA580C,
            )

        if cmd == "!target":
            if not args:
                return RemoteCommandResult(
                    title="ℹ️ Set Target Level",
                    description="Contoh: `!target 60` atau `!target off`.",
                    color=0x38BDF8,
                )
            val = args[0].lower()
            if val in ("off", "0", "none"):
                self.config.target_level = None
                self.on_config_changed()
                return RemoteCommandResult(
                    title="🏁 Target Level Dimatikan",
                    description="Bot akan terus jalan tanpa target level.",
                    color=0x22C55E,
                )
            if not val.isdigit() or not (2 <= int(val) <= 100):
                return RemoteCommandResult(
                    title="❌ Level Tidak Valid",
                    description="Masukkan angka level antara `2` sampai `100`, atau `off`.",
                    color=0xEF4444,
                )
            self.config.target_level = int(val)
            self.on_config_changed()
            return RemoteCommandResult(
                title="🏁 Target Level Diubah",
                description=f"Macro akan berhenti otomatis saat mencapai **Lv {self.config.target_level}**.",
                color=0x22C55E,
            )

        if cmd == "!shutdown":
            if not args:
                return RemoteCommandResult(
                    title="ℹ️ Auto-Shutdown PC",
                    description="Gunakan: `!shutdown on`, `!shutdown off`, `!shutdown batal`, atau `!shutdown now`.",
                    color=0x38BDF8,
                )
            sub = args[0].lower()
            if sub == "on":
                self.config.auto_shutdown_on_complete = True
                self.on_config_changed()
                return RemoteCommandResult(
                    title="🔌 Auto-Shutdown: ON",
                    description="PC akan dijadwalkan mati (60 detik) otomatis begitu target selesai.",
                    color=0xB91C1C,
                )
            if sub == "off":
                self.config.auto_shutdown_on_complete = False
                self.on_config_changed()
                return RemoteCommandResult(
                    title="🔌 Auto-Shutdown: OFF",
                    description="Auto-Shutdown PC saat target tercapai dimatikan.",
                    color=0x22C55E,
                )
            if sub in ("batal", "cancel", "abort"):
                ok = abort_pc_shutdown()
                if self.on_shutdown_changed is not None:
                    self.on_shutdown_changed(False)
                return RemoteCommandResult(
                    title=("✅ Shutdown Dibatalkan" if ok else "ℹ️ Tidak Ada Shutdown Aktif"),
                    description="Perintah `shutdown /a` telah dijalankan.",
                    color=0x22C55E,
                )
            if sub == "now":
                ok = schedule_pc_shutdown(60, "Discord !shutdown now")
                if ok and self.on_shutdown_changed is not None:
                    self.on_shutdown_changed(True)
                return RemoteCommandResult(
                    title=("🔌 PC Akan Mati dalam 60 Detik" if ok else "❌ Gagal Menjadwalkan Shutdown"),
                    description=("Ketik `!shutdown batal` dalam 60 detik untuk membatalkan." if ok else "Periksa izin OS Windows."),
                    color=(0xEF4444 if ok else 0xF59E0B),
                )
            return RemoteCommandResult(
                title="❌ Opsi Shutdown Tidak Valid",
                description="Gunakan `on`, `off`, `batal`, atau `now`.",
                color=0xEF4444,
            )

        if cmd in ("!login", "!setlogin", "!akun", "!accounts"):
            is_account_cmd = cmd in ("!akun", "!accounts")
            if is_account_cmd and not args:
                saved = [str(item.get("username", "")).strip() for item in self.config.login_history if item.get("username")]
                active_u = self.config.login_username or "(kosong)"
                hist_str = ", ".join(f"`{u}`" for u in saved) if saved else "_(belum ada riwayat)_"
                return RemoteCommandResult(
                    title="🔐 Riwayat Akun Login",
                    description=(
                        f"**Akun Aktif:** `{active_u}` (Auto-Login: `{'ON' if self.config.auto_login_enabled else 'OFF'}`)\n"
                        f"**Riwayat Tersimpan:** {hist_str}\n"
                        "Ketik `!akun <username>` untuk pakai akun tersimpan, atau `!login <user> <pass>` untuk simpan baru & login."
                    ),
                    color=0x38BDF8,
                )

            if len(args) == 1 and args[0].lower() in ("on", "off"):
                self.config.auto_login_enabled = args[0].lower() == "on"
                self.on_config_changed()
                return RemoteCommandResult(
                    title=f"🔐 Auto-Login: {'ON' if self.config.auto_login_enabled else 'OFF'}",
                    description="Pengaturan Auto-Login berhasil disimpan.",
                    color=0x22C55E,
                )

            if len(args) == 1:
                pick = args[0].strip().lower()
                found = next(
                    (item for item in self.config.login_history if str(item.get("username", "")).strip().lower() == pick),
                    None,
                )
                if found is None:
                    return RemoteCommandResult(
                        title="❌ Akun Tidak Ditemukan di Riwayat",
                        description=f"Username `{args[0]}` belum tersimpan. Ketik `!login {args[0]} <password>` untuk menyimpan & login.",
                        color=0xEF4444,
                    )
                self.config.login_username = str(found.get("username", "")).strip()
                self.config.login_password = str(found.get("password", ""))
                self.config.login_history = upsert_login_history(
                    self.config.login_history, self.config.login_username, self.config.login_password
                )
                self.config.auto_login_enabled = True
                self.on_config_changed()
            elif len(args) >= 2:
                new_user = args[0].strip()
                new_pass = " ".join(args[1:])
                self.config.login_username = new_user
                self.config.login_password = new_pass
                self.config.login_history = upsert_login_history(
                    self.config.login_history, new_user, new_pass
                )
                self.config.auto_login_enabled = True
                self.on_config_changed()

            if self.try_login_fn is None:
                return RemoteCommandResult(
                    title="🔐 Kredensial Login Disimpan",
                    description=f"**Username:** `{self.config.login_username}` | **Password:** `••••••••`\nTersimpan di riwayat akun.",
                    color=0x22C55E,
                )

            res_login = self.try_login_fn(self.config.login_username, self.config.login_password)
            if res_login == "clicked_play_now":
                time.sleep(1.8)
                res_login = self.try_login_fn(self.config.login_username, self.config.login_password)
            status_map = {
                "submitted_login": f"Berhasil mengisi form login `{self.config.login_username}` (`••••••••`) & klik **LOGIN**!",
                "clicked_play_now": "Klik **PLAY NOW!** berhasil; halaman login sedang memuat.",
                "in_game": f"Game sudah masuk canvas! Akun aktif tersimpan: `{self.config.login_username}` (`••••••••`).",
                "login_form_no_credentials": "Form login terdeteksi tetapi username/password belum diisi. Ketik `!login <user> <pass>`.",
                "none": f"Akun `{self.config.login_username}` (`••••••••`) tersimpan & Auto-Login **ON** (form login tidak sedang tampil).",
            }
            return RemoteCommandResult(
                title="🔐 Auto-Login",
                description=status_map.get(res_login, f"Status: `{res_login}`"),
                color=(0xEF4444 if res_login == "login_form_no_credentials" else 0x22C55E),
            )

        if cmd == "!stop":
            self.controller.request_stop("Discord !stop")
            return RemoteCommandResult(
                title="🛑 Macro Dihentikan Total",
                description="Program macro berhenti atas permintaan dari Discord.",
                color=0xEF4444,
            )

        return None

    def _resolve_connection(self) -> tuple[str, str] | None:
        tok = self.config.discord_bot_token.strip()
        if not tok:
            return None

        status, me_data, _ = self._discord_get_json("/users/@me")
        if status != 200 or not isinstance(me_data, dict):
            if status in (401, 403):
                logger.error("Discord Bot Token ditolak (HTTP %s). Periksa token bot Discord.", status)
            else:
                logger.warning("Gagal menghubungkan Discord Remote Bot (HTTP %s).", status)
            return None

        bot_uid = str(me_data.get("id", "")).strip()
        bot_name = str(me_data.get("username", "DiscordBot"))

        cid = self.config.discord_channel_id.strip()
        if not cid and self.config.discord_webhook_url:
            cid = resolve_channel_id_from_webhook(self.config.discord_webhook_url)
            if cid:
                self.config.discord_channel_id = cid

        if not cid:
            logger.warning(
                "Discord Bot (@%s) terhubung tetapi Channel ID kosong — isi Channel ID atau Webhook URL.",
                bot_name,
            )
            return None

        logger.info("Discord Remote Bot aktif sebagai @%s di channel %s (ketik !help / !ss).", bot_name, cid)
        return bot_uid, cid

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self.config.discord_bot_token.strip():
                self._wake_event.wait(1.0)
                self._wake_event.clear()
                continue

            conn = self._resolve_connection()
            if conn is None:
                self._wake_event.wait(10.0)
                self._wake_event.clear()
                continue

            with self._lock:
                self._bot_user_id, self._active_channel_id = conn
                self._last_message_id = None

            # Seed latest message ID so old messages are never executed on startup
            seed_status, seed_msgs, _ = self._discord_get_json(f"/channels/{self._active_channel_id}/messages?limit=1")
            if seed_status == 200 and isinstance(seed_msgs, list) and seed_msgs:
                self._last_message_id = str(seed_msgs[0].get("id", "")) or None
            elif seed_status in (401, 403):
                logger.error(
                    "Bot Discord tidak punya izin membaca pesan di channel %s (HTTP %s). "
                    "Pastikan bot sudah di-invite & punya izin Read Message History + Send Messages.",
                    self._active_channel_id,
                    seed_status,
                )

            while not self._stop_event.is_set() and not self._wake_event.is_set():
                if not self.config.discord_bot_token.strip():
                    break
                cid = self._active_channel_id
                if not cid:
                    break
                query = f"/channels/{cid}/messages?limit=10"
                if self._last_message_id:
                    query += f"&after={self._last_message_id}"

                try:
                    status, msgs, headers = self._discord_get_json(query)
                except Exception as exc:
                    logger.debug("Error polling Discord channel: %s", exc)
                    self._wake_event.wait(5.0)
                    continue

                if status == 429:
                    retry_after = float(headers.get("retry-after", "3.0") or "3.0")
                    self._wake_event.wait(max(1.0, min(retry_after, 30.0)))
                    continue
                if status in (401, 403):
                    logger.error("Discord Remote Bot ditolak (HTTP %s). Menghentikan polling.", status)
                    self._wake_event.wait(15.0)
                    continue
                if status == 200 and isinstance(msgs, list) and msgs:
                    ordered = sorted(msgs, key=lambda m: int(m.get("id", "0") or 0))
                    for msg in ordered:
                        mid = str(msg.get("id", "")).strip()
                        if mid:
                            self._last_message_id = mid
                        author = msg.get("author") or {}
                        if author.get("bot"):
                            continue
                        uid = str(author.get("id", "")).strip()
                        if uid and uid == self._bot_user_id:
                            continue
                        if self.config.discord_allowed_user_ids and uid not in self.config.discord_allowed_user_ids:
                            continue
                        content = str(msg.get("content", "")).strip()
                        if not content:
                            if not self._warned_empty_content:
                                self._warned_empty_content = True
                                logger.warning(
                                    "Pesan Discord terbaca kosong — aktifkan 'Message Content Intent' di Discord Developer Portal!"
                                )
                            continue
                        if not content.startswith("!"):
                            continue
                        try:
                            reply = self.handle_command(content)
                        except Exception as exc:
                            logger.exception("Error menjalankan command Discord '%s': %s", content, exc)
                            reply = RemoteCommandResult(
                                title="⚠️ Error Menjalankan Command",
                                description=f"Command `{content}` gagal: `{exc}`",
                                color=0xEF4444,
                            )
                        if reply is not None:
                            send_discord_channel_message(
                                cid,
                                self.config.discord_bot_token,
                                title=reply.title,
                                description=reply.description,
                                color=reply.color,
                                frame_bgr=reply.frame_bgr,
                            )

                self._wake_event.wait(self.poll_interval_seconds)

            self._wake_event.clear()

    def reconfigure(self) -> None:
        """Wake the polling loop to apply updated token or channel settings immediately."""
        self._warned_empty_content = False
        self._wake_event.set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self.reconfigure()
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="DiscordRemoteBotThread",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
