"""Pure-stdlib Discord Bot remote control (REST polling + live screenshot capture)."""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
import socket
import ssl
import struct
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from bot.combat_script import list_combat_scripts
from bot.config import (
    BotConfig,
    EUDEMON_MONSTERS,
    MANUAL_ATTACK_OPTIONS,
    MISSION_MODE_LABELS,
    MISSION_MODES,
    THANKSGIVING_ENEMIES,
    format_manual_attack_item,
    normalize_eudemon_monster,
    normalize_thanksgiving_enemy,
    upsert_login_history,
)
from bot.discord_hud_card import render_nshub_hud_card_bgr
from bot.discord_notify import _encode_jpeg
from bot.game_catalog import get_catalog_mission_by_key, resolve_mission_label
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


def _send_or_edit_discord_message(
    url: str,
    method: str,
    bot_token: str,
    *,
    title: str,
    description: str,
    color: int = 0x38BDF8,
    frame_bgr: np.ndarray | None = None,
    fields: list[dict[str, Any]] | None = None,
    components: list[dict[str, Any]] | None = None,
    timeout: float = 12.0,
) -> str | None:
    """POST or PATCH a Discord channel message; returns the message ID on success or None."""
    tok = (bot_token or "").strip()
    if not url or not tok:
        return None

    embed: dict[str, Any] = {
        "title": title,
        "description": description,
        "color": color,
    }
    if fields:
        embed["fields"] = fields
    img_bytes = _encode_jpeg(frame_bgr, max_width=1000)
    payload: dict[str, Any] = {"embeds": [embed]}
    if components is not None:
        payload["components"] = components
    if img_bytes is not None:
        embed["image"] = {"url": "attachment://screenshot.jpg"}
        payload["attachments"] = [{"id": 0, "filename": "screenshot.jpg"}]
        body, content_type = _build_channel_multipart(payload, img_bytes)
    else:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        content_type = "application/json"

    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={
            "Authorization": f"Bot {tok}",
            "Content-Type": content_type,
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if not (200 <= int(resp.status) < 300):
                return None
            raw = resp.read().decode("utf-8", errors="ignore")
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and parsed.get("id"):
                    return str(parsed["id"])
            except Exception:
                pass
            return "ok"
    except Exception as exc:
        logger.warning("Gagal %s pesan ke Discord (%s): %s", method, url, exc)
        return None


def send_discord_channel_message(
    channel_id: str,
    bot_token: str,
    *,
    title: str,
    description: str,
    color: int = 0x38BDF8,
    frame_bgr: np.ndarray | None = None,
    fields: list[dict[str, Any]] | None = None,
    components: list[dict[str, Any]] | None = None,
    timeout: float = 12.0,
) -> bool:
    """Send an embed (with optional fields, components & JPEG screenshot) to a Discord channel."""
    cid = (channel_id or "").strip()
    if not cid or not (bot_token or "").strip():
        return False
    return (
        _send_or_edit_discord_message(
            f"{DISCORD_API_BASE}/channels/{cid}/messages",
            "POST",
            bot_token,
            title=title,
            description=description,
            color=color,
            frame_bgr=frame_bgr,
            fields=fields,
            components=components,
            timeout=timeout,
        )
        is not None
    )


def edit_discord_channel_message(
    channel_id: str,
    message_id: str,
    bot_token: str,
    *,
    title: str,
    description: str,
    color: int = 0x38BDF8,
    frame_bgr: np.ndarray | None = None,
    fields: list[dict[str, Any]] | None = None,
    components: list[dict[str, Any]] | None = None,
    timeout: float = 12.0,
) -> bool:
    """Update an existing Discord panel/live-view message in place with a fresh JPEG screenshot."""
    cid = (channel_id or "").strip()
    mid = (message_id or "").strip()
    if not cid or not mid or not (bot_token or "").strip():
        return False
    return (
        _send_or_edit_discord_message(
            f"{DISCORD_API_BASE}/channels/{cid}/messages/{mid}",
            "PATCH",
            bot_token,
            title=title,
            description=description,
            color=color,
            frame_bgr=frame_bgr,
            fields=fields,
            components=components,
            timeout=timeout,
        )
        is not None
    )


def _send_discord_interaction_callback(
    interaction_id: str,
    interaction_token: str,
    result: "RemoteCommandResult",
    *,
    callback_type: int = 7,
    timeout: float = 10.0,
) -> bool:
    """Respond to a Discord button/select interaction (type 7 = update existing panel in place)."""
    embed: dict[str, Any] = {
        "title": result.title,
        "description": result.description,
        "color": result.color,
    }
    if result.fields:
        embed["fields"] = result.fields
    data_obj: dict[str, Any] = {
        "embeds": [embed],
    }
    if result.components is not None:
        data_obj["components"] = result.components
    img_bytes = _encode_jpeg(result.frame_bgr, max_width=1000)
    if img_bytes is not None:
        embed["image"] = {"url": "attachment://screenshot.jpg"}
        data_obj["attachments"] = [{"id": 0, "filename": "screenshot.jpg"}]
        payload = {"type": callback_type, "data": data_obj}
        body, content_type = _build_channel_multipart(payload, img_bytes)
    else:
        data_obj["attachments"] = []
        payload = {"type": callback_type, "data": data_obj}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        content_type = "application/json"

    req = urllib.request.Request(
        f"{DISCORD_API_BASE}/interactions/{interaction_id}/{interaction_token}/callback",
        data=body,
        method="POST",
        headers={
            "Content-Type": content_type,
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= int(resp.status) < 300
    except Exception as exc:
        logger.warning("Gagal membalas interaksi panel Discord: %s", exc)
        return False


@dataclass(frozen=True)
class RemoteCommandResult:
    """Reply returned by executing a chat command or panel interaction from Discord."""

    title: str
    description: str
    color: int = 0x38BDF8
    frame_bgr: np.ndarray | None = None
    fields: list[dict[str, Any]] | None = None
    components: list[dict[str, Any]] | None = None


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
    "cats": "fierce_cats",
    "cat": "fierce_cats",
    "fierce": "fierce_cats",
    "fierce_cats": "fierce_cats",
    "fc": "fierce_cats",
    "temple": "save_the_temple",
    "save_the_temple": "save_the_temple",
    "stt": "save_the_temple",
    "lv70": "save_the_temple",
    "turkey": "turkey_pumpkin",
    "turkey_pumpkin": "turkey_pumpkin",
    "pumpkin": "turkey_pumpkin",
    "labu": "turkey_pumpkin",
    "eudemon": "eudemon_garden",
    "eudemon_garden": "eudemon_garden",
    "eg": "eudemon_garden",
    "hunting": "hunting_house",
    "hunting_house": "hunting_house",
    "hh": "hunting_house",
    "sweep": "hunting_house",
    "tp": "daily_tp_routine",
    "tp_routine": "daily_tp_routine",
    "daily_tp": "daily_tp_routine",
    "daily_tp_routine": "daily_tp_routine",
    "tproutine": "daily_tp_routine",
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
        on_update_app: Callable[[], Any] | None = None,
        on_restart_app: Callable[[], None] | None = None,
        on_reset_runs: Callable[[], None] | None = None,
        get_recent_logs_fn: Callable[[], list[str]] | None = None,
        get_brain_report_fn: Callable[[], str] | None = None,
        get_daily_report_fn: Callable[[], str] | None = None,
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
        self.on_update_app = on_update_app
        self.on_restart_app = on_restart_app
        self.on_reset_runs = on_reset_runs
        self.get_recent_logs_fn = get_recent_logs_fn
        self.get_brain_report_fn = get_brain_report_fn
        self.get_daily_report_fn = get_daily_report_fn
        self.base_dir = Path(__file__).resolve().parent.parent
        self.poll_interval_seconds = max(1.2, float(poll_interval_seconds))
        self._panel_tab: str = "utama"
        self._live_view_active: bool = False
        self._live_view_channel_id: str | None = None
        self._live_view_message_id: str | None = None
        self._live_view_started_at: float = 0.0
        self._live_view_last_edit_at: float = 0.0
        self._live_view_interval_seconds: float = 6.0
        self._live_view_max_seconds: float = 600.0

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._gateway_thread: threading.Thread | None = None
        self._gateway_sock: ssl.SSLSocket | None = None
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
        last_t = format_duration_short(snap.last_run_seconds if snap else None)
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
            atk_order = (
                " -> ".join(format_manual_attack_item(k) for k in self.config.manual_attack_order)
                if self.config.manual_attack_order
                else "Auto (Smart AI)"
            )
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
            f"**Misi:** {self.config.mission_name} (Selesai: {runs} | Terakhir: {last_t} | Rata-rata: {avg_t} | Token: {refills})\n"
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

    def _attack_mode_label(self) -> str:
        if self.config.manual_attack_override:
            return "MANUAL"
        if self.config.combat_skill_mode == "universal":
            return "UNIVERSAL"
        return "SCRIPT"

    def _cycle_attack_mode(self) -> str:
        if not self.config.manual_attack_override and self.config.combat_skill_mode != "universal":
            self.config.manual_attack_override = True
            self.config.combat_skill_mode = "classic"
        elif self.config.manual_attack_override:
            self.config.manual_attack_override = False
            self.config.combat_skill_mode = "universal"
        else:
            self.config.manual_attack_override = False
            self.config.combat_skill_mode = "classic"
        return self._attack_mode_label()

    def build_nshub_panel_payload(
        self,
        *,
        include_screenshot: bool = False,
        notice: str = "",
        tab: str | None = None,
    ) -> RemoteCommandResult:
        """Build an interactive Discord visual HUD card + 3-tab 5-row Component panel."""
        if tab in ("utama", "akun", "live"):
            self._panel_tab = tab
        elif include_screenshot:
            self._panel_tab = "live"
        active_tab = self._panel_tab

        st = self.get_status_fn()
        snap = st.get("snap")
        runs = int(st.get("runs", 0))
        refills = int(st.get("refills", 0))
        last_action = str(st.get("last_action") or "-")
        recent_logs = self.get_recent_logs_fn() if callable(self.get_recent_logs_fn) else []

        if self.controller.stop_requested:
            state_badge = "■ BERHENTI"
            panel_color = 0xEF4444
            toggle_btn_label = "BERHENTI"
            toggle_btn_style = 4
        elif self.controller.is_active:
            state_badge = "● AKTIF (ON)"
            panel_color = 0x16A34A
            toggle_btn_label = "MACRO: ON"
            toggle_btn_style = 3
        else:
            state_badge = "● DIJEDA (OFF)"
            panel_color = 0xD97706
            toggle_btn_label = "MACRO: OFF"
            toggle_btn_style = 2

        runs_cap = "∞" if self.config.max_runs is None else str(self.config.max_runs)
        lv_str = f"Lv {snap.current_level}" if (snap and snap.current_level is not None) else "--"
        if snap and snap.current_xp is not None and snap.max_xp is not None and snap.max_xp > 0:
            pct = (snap.current_xp / float(snap.max_xp)) * 100.0
            xp_str = f"{snap.current_xp:,} / {snap.max_xp:,} ({pct:.1f}%)"
        else:
            xp_str = "--"
        last_t = format_duration_short(snap.last_run_seconds if snap else None)
        avg_t = format_duration_short(snap.avg_run_seconds if snap else None)
        sess_t = format_duration_short(snap.session_elapsed_seconds if snap else None)
        xp_hr = f"{int(round(snap.xp_per_hour)):,}" if (snap and snap.xp_per_hour is not None) else "--"
        g_hr = f"{int(round(snap.gold_per_hour)):,}" if (snap and snap.gold_per_hour is not None) else "--"
        if self.config.target_level is not None:
            if snap and snap.missions_to_target is not None:
                eta_str = format_duration_short(snap.eta_seconds)
                target_str = f"Lv {self.config.target_level} (~{snap.missions_to_target}x | ETA {eta_str})"
            else:
                target_str = f"Lv {self.config.target_level} (menghitung...)"
        else:
            target_str = "Tanpa Target"

        if self.config.mission_mode == "turkey_pumpkin":
            sub_lbl = dict((k, l) for k, l, _t, _i in THANKSGIVING_ENEMIES).get(
                normalize_thanksgiving_enemy(self.config.thanksgiving_enemy), "2. Monster Pumpkin"
            )
            sub_desc = f"Bos: {sub_lbl}"
        elif self.config.mission_mode == "eudemon_garden":
            sub_lbl = dict((k, l) for k, l, _t, _p, _r in EUDEMON_MONSTERS).get(
                normalize_eudemon_monster(self.config.eudemon_monster), "1. Kamaitachi"
            )
            sub_desc = f"Monster: {sub_lbl}"
        else:
            sub_desc = f"Script: `{self.config.combat_script_file or 'default.md'}`"

        rec_state = "ON" if self.config.auto_recruit_friends else "OFF"
        rec_mode = self.config.recruit_mode.upper()
        atk_mode = self._attack_mode_label()
        if self.config.manual_attack_override:
            atk_detail = (
                " → ".join(format_manual_attack_item(k) for k in self.config.manual_attack_order)
                if self.config.manual_attack_order
                else "Auto (Smart AI)"
            )
        elif self.config.combat_skill_mode == "universal":
            atk_detail = " → ".join(
                dict(
                    [("B_ANY", "Auto"), ("NONE", "-"), ("attack", "Attack")]
                    + [(f"B{i}", f"AT{i}") for i in range(1, 9)]
                ).get(k, k)
                for k in self.config.universal_jutsu_priority
            )
        else:
            atk_detail = self.config.combat_script_file or "default.md"

        fields: list[dict[str, Any]] = [
            {
                "name": "Status & Sesi",
                "value": (
                    f"**State:** `{state_badge}`\n"
                    f"**Misi:** `{runs}/{runs_cap}` | **Token:** `{refills}`\n"
                    f"**Terakhir:** `{last_t}` | **Avg:** `{avg_t}` | **Sesi:** `{sess_t}`\n"
                    f"**Aksi:** `{last_action}`"
                ),
                "inline": True,
            },
            {
                "name": f"Karakter ({self.config.character_name})",
                "value": (
                    f"**Level:** `{lv_str}` | **Slot:** `#{self.config.character_slot}`\n"
                    f"**EXP:** `{xp_str}`\n"
                    f"**Rate:** ~{xp_hr} XP/j | ~{g_hr} G/j\n"
                    f"**Target:** {target_str}"
                ),
                "inline": True,
            },
            {
                "name": "Kontrol Aktif (NSHUB)",
                "value": (
                    f"**Misi:** {resolve_mission_label(self.base_dir, self.config.mission_mode, self.config.mission_name)} ({sub_desc})\n"
                    f"**Recruit:** `{rec_state} ({rec_mode})` | **Attack:** `{atk_mode}` (`{atk_detail}`)\n"
                    f"**Otomasi:** Login `{'ON' if self.config.auto_login_enabled else 'OFF'}` · "
                    f"Crop `{'ON' if self.config.auto_crop_game_area else 'OFF'}` · "
                    f"Shutdown `{'ON' if self.config.auto_shutdown_on_complete else 'OFF'}`"
                ),
                "inline": False,
            },
        ]

        live_btn_label = "📺 Live: ON" if self._live_view_active else "📸 Live View"
        live_btn_style = 3 if self._live_view_active else (1 if active_tab == "live" else 2)
        row1 = {
            "type": 1,
            "components": [
                {"type": 2, "style": toggle_btn_style, "label": toggle_btn_label, "custom_id": "nshub_toggle_macro"},
                {"type": 2, "style": (1 if active_tab == "utama" else 2), "label": "⚔️ Utama", "custom_id": "nshub_tab_utama"},
                {"type": 2, "style": (1 if active_tab == "akun" else 2), "label": "⚙️ Akun", "custom_id": "nshub_tab_akun"},
                {"type": 2, "style": live_btn_style, "label": live_btn_label, "custom_id": "nshub_toggle_live_view"},
                {"type": 2, "style": 2, "label": "🔄 Panel", "custom_id": "nshub_refresh_panel"},
            ],
        }

        if active_tab == "akun":
            slot_names = [
                f"Slot {idx}" + (" (Kiri Atas)" if idx == 1 else " (Kanan Atas)" if idx == 2 else "")
                for idx in range(1, 7)
            ]
            slot_options = [
                {"label": slot_names[i - 1], "value": str(i), "default": (i == int(self.config.character_slot))}
                for i in range(1, 7)
            ]
            lv_choices: list[tuple[str, str]] = [("off", "Tanpa Target (Auto-Stop OFF)")] + [
                (str(lv), f"Target Lv {lv}") for lv in (50, 55, 60, 65, 70, 75, 80, 85)
            ]
            if self.config.target_level is not None and str(self.config.target_level) not in {k for k, _ in lv_choices}:
                lv_choices.append((str(self.config.target_level), f"Target Lv {self.config.target_level}"))
            cur_tgt_val = "off" if self.config.target_level is None else str(self.config.target_level)
            target_options = [
                {"label": lbl[:100], "value": val_k, "default": (val_k == cur_tgt_val)}
                for val_k, lbl in lv_choices[:25]
            ]
            target_lv_lbl = "Tanpa Target" if self.config.target_level is None else f"Lv {self.config.target_level}"
            components = [
                row1,
                {
                    "type": 1,
                    "components": [
                        {
                            "type": 3,
                            "custom_id": "nshub_char_slot",
                            "placeholder": f"Slot Karakter Aktif (Slot {self.config.character_slot})...",
                            "options": slot_options,
                        }
                    ],
                },
                {
                    "type": 1,
                    "components": [
                        {
                            "type": 3,
                            "custom_id": "nshub_target_level",
                            "placeholder": f"Target Level Auto-Stop ({target_lv_lbl})...",
                            "options": target_options,
                        }
                    ],
                },
                {
                    "type": 1,
                    "components": [
                        {
                            "type": 2,
                            "style": (3 if self.config.auto_login_enabled else 2),
                            "label": f"Login: {'ON' if self.config.auto_login_enabled else 'OFF'}",
                            "custom_id": "nshub_toggle_login",
                        },
                        {
                            "type": 2,
                            "style": (3 if self.config.auto_crop_game_area else 2),
                            "label": f"Crop+Hemat: {'ON' if self.config.auto_crop_game_area else 'OFF'}",
                            "custom_id": "nshub_toggle_crop",
                        },
                        {
                            "type": 2,
                            "style": (4 if self.config.auto_shutdown_on_complete else 2),
                            "label": f"Shutdown: {'ON' if self.config.auto_shutdown_on_complete else 'OFF'}",
                            "custom_id": "nshub_toggle_shutdown",
                        },
                        {"type": 2, "style": 1, "label": "⬇ Update", "custom_id": "nshub_update_app"},
                    ],
                },
                {
                    "type": 1,
                    "components": [
                        {"type": 2, "style": 2, "label": "🔄 Refresh Web", "custom_id": "nshub_refresh_browser"},
                        {"type": 2, "style": 2, "label": "🔁 Reset Counter", "custom_id": "nshub_reset_runs"},
                        {"type": 2, "style": 4, "label": "🛑 STOP", "custom_id": "nshub_stop"},
                    ],
                },
            ]
        else:
            mission_options = [
                {
                    "label": MISSION_MODE_LABELS[k][:100],
                    "value": k,
                    "default": (k == self.config.mission_mode),
                }
                for k in MISSION_MODES
            ]
            if self.config.mission_mode not in MISSION_MODES:
                active_lbl = resolve_mission_label(
                    self.base_dir,
                    self.config.mission_mode,
                    self.config.mission_name,
                )
                mission_options.append(
                    {
                        "label": active_lbl[:100],
                        "value": self.config.mission_mode[:100],
                        "default": True,
                    }
                )

            if self.config.mission_mode == "turkey_pumpkin":
                cur_tg = normalize_thanksgiving_enemy(self.config.thanksgiving_enemy)
                sub_placeholder = "Pilih Bos Event Turkey Boss..."
                sub_options = [
                    {"label": lbl[:100], "value": f"tg:{key}", "default": (key == cur_tg)}
                    for key, lbl, _t, _i in THANKSGIVING_ENEMIES
                ]
            elif self.config.mission_mode == "eudemon_garden":
                cur_eud = normalize_eudemon_monster(self.config.eudemon_monster)
                sub_placeholder = "Pilih Monster Eudemon Garden..."
                sub_options = [
                    {"label": lbl[:100], "value": f"eud:{key}", "default": (key == cur_eud)}
                    for key, lbl, _t, _pg, _r in EUDEMON_MONSTERS
                ]
            else:
                scripts_dir = self.config.resolve_combat_scripts_dir(self.base_dir)
                scripts = list_combat_scripts(scripts_dir) or [self.config.combat_script_file or "default.md"]
                if self.config.combat_script_file and self.config.combat_script_file not in scripts:
                    scripts.insert(0, self.config.combat_script_file)
                sub_placeholder = "Pilih Preset Script (.md)..."
                sub_options = [
                    {
                        "label": f"Script: {fname}"[:100],
                        "value": f"scr:{fname}"[:100],
                        "default": (fname == self.config.combat_script_file),
                    }
                    for fname in scripts[:25]
                ]

            cap_btn_lbl = "Battle: ∞" if self.config.max_runs is None else f"Battle: {self.config.max_runs}x"
            components = [
                row1,
                {
                    "type": 1,
                    "components": [
                        {
                            "type": 3,
                            "custom_id": "nshub_mission",
                            "placeholder": "Pilih Misi Aktif...",
                            "options": mission_options,
                        }
                    ],
                },
                {
                    "type": 1,
                    "components": [
                        {
                            "type": 3,
                            "custom_id": "nshub_subtarget",
                            "placeholder": sub_placeholder,
                            "options": sub_options,
                        }
                    ],
                },
                {
                    "type": 1,
                    "components": [
                        {"type": 2, "style": 1, "label": f"Attack: {atk_mode}", "custom_id": "nshub_cycle_attack"},
                        {"type": 2, "style": 2, "label": cap_btn_lbl, "custom_id": "nshub_cycle_max_runs"},
                        {
                            "type": 2,
                            "style": (3 if self.config.auto_recruit_friends else 2),
                            "label": f"Recruit: {rec_state}",
                            "custom_id": "nshub_toggle_recruit",
                        },
                        {
                            "type": 2,
                            "style": 2,
                            "label": f"Mode: {rec_mode}",
                            "custom_id": "nshub_toggle_recruit_mode",
                        },
                        {"type": 2, "style": 4, "label": "🛑 STOP", "custom_id": "nshub_stop"},
                    ],
                },
                {
                    "type": 1,
                    "components": [
                        {
                            "type": 2,
                            "style": (3 if self.config.remaining_skills_random else 2),
                            "label": f"Random: {'ON' if self.config.remaining_skills_random else 'OFF'}",
                            "custom_id": "nshub_toggle_random",
                        },
                        {
                            "type": 2,
                            "style": (3 if self.config.universal_use_talent else 2),
                            "label": f"Talent: {'ON' if self.config.universal_use_talent else 'OFF'}",
                            "custom_id": "nshub_toggle_talent",
                        },
                        {
                            "type": 2,
                            "style": (3 if self.config.smart_hp_cp_awareness else 2),
                            "label": f"HP/CP: {'ON' if self.config.smart_hp_cp_awareness else 'OFF'}",
                            "custom_id": "nshub_toggle_hpcp",
                        },
                        {"type": 2, "style": 2, "label": "🔄 Refresh Web", "custom_id": "nshub_refresh_browser"},
                    ],
                },
            ]

        frame_bgr = self.capture_frame_fn() if (include_screenshot or active_tab == "live") else None
        if frame_bgr is None:
            frame_bgr = render_nshub_hud_card_bgr(
                self.config,
                is_active=self.controller.is_active,
                stop_requested=self.controller.stop_requested,
                runs=runs,
                refills=refills,
                last_action=last_action,
                snap=snap,
                active_tab=active_tab,
                recent_logs=recent_logs,
            )

        desc = notice.strip() or "Panel UI visual NSHUB — klik tombol/dropdown di bawah untuk mengatur bot."
        return RemoteCommandResult(
            title="🎮 NSHUB · Panel Kontrol Interaktif",
            description=desc,
            color=panel_color,
            frame_bgr=frame_bgr,
            fields=fields,
            components=components,
        )

    def handle_component_interaction(
        self,
        custom_id: str,
        values: list[str] | None = None,
    ) -> RemoteCommandResult:
        """Handle Discord button or dropdown interactions and return updated NSHUB panel."""
        cid = (custom_id or "").strip()
        val = (values[0] if values else "").strip()
        notice = ""
        include_ss = False

        if cid == "nshub_toggle_macro":
            new_state = not self.controller.is_active
            self.controller.set_active(new_state, "Discord Panel")
            notice = f"Macro diubah menjadi **{'AKTIF (ON)' if new_state else 'DIJEDA (OFF)'}**."
        elif cid == "nshub_tab_utama":
            self._panel_tab = "utama"
            notice = "Menampilkan tab **Utama & Battle**."
        elif cid == "nshub_tab_akun":
            self._panel_tab = "akun"
            notice = "Menampilkan tab **Akun & Otomasi**."
        elif cid == "nshub_screenshot":
            self._panel_tab = "live"
            include_ss = True
            notice = "Screenshot layar game live diperbarui."
        elif cid == "nshub_toggle_live_view":
            self._live_view_active = not self._live_view_active
            if self._live_view_active:
                self._panel_tab = "live"
                self._live_view_started_at = time.monotonic()
                self._live_view_last_edit_at = self._live_view_started_at
                include_ss = True
                notice = "📺 **Live View AKTIF** — layar game & statistik diperbarui otomatis tiap 6 detik (maks 10 menit)."
            else:
                self._live_view_message_id = None
                self._panel_tab = "utama"
                notice = "📺 **Live View DIMATIKAN**."
        elif cid == "nshub_refresh_browser":
            ok = self.reload_browser_fn()
            notice = "Tab browser di-reload via CDP." if ok else "Reload tidak tersedia (bukan mode browser_cdp)."
        elif cid == "nshub_refresh_panel":
            if self._panel_tab == "live":
                self._panel_tab = "utama"
            notice = "Panel NSHUB diperbarui."
        elif cid == "nshub_mission" and (val in MISSION_MODE_LABELS or val.startswith(("cat_", "custom_"))):
            self.config.mission_mode = val
            self.config.mission_name = resolve_mission_label(self.base_dir, val, self.config.mission_name)
            self.on_config_changed()
            notice = f"Misi aktif diubah ke **{self.config.mission_name}**."
        elif cid == "nshub_cycle_attack":
            lbl = self._cycle_attack_mode()
            self.on_config_changed()
            notice = f"Mode Attack diubah ke **{lbl}**."
        elif cid == "nshub_cycle_max_runs":
            cap_cycle: tuple[int | None, ...] = (None, 1, 2, 3)
            cur_cap = self.config.max_runs
            nxt_idx = (cap_cycle.index(cur_cap) + 1) % len(cap_cycle) if cur_cap in cap_cycle else 0
            self.config.max_runs = cap_cycle[nxt_idx]
            self.on_config_changed()
            cap_lbl = "∞ (Tanpa Batas)" if self.config.max_runs is None else f"{self.config.max_runs}x"
            notice = f"Batas Battle diubah ke **{cap_lbl}**."
        elif cid == "nshub_toggle_random":
            self.config.remaining_skills_random = not self.config.remaining_skills_random
            self.on_config_changed()
            notice = f"Universal Random: **{'ON' if self.config.remaining_skills_random else 'OFF'}**."
        elif cid == "nshub_toggle_talent":
            self.config.universal_use_talent = not self.config.universal_use_talent
            self.on_config_changed()
            notice = f"Universal Talent: **{'ON' if self.config.universal_use_talent else 'OFF'}**."
        elif cid == "nshub_toggle_hpcp":
            self.config.smart_hp_cp_awareness = not self.config.smart_hp_cp_awareness
            self.on_config_changed()
            notice = f"Universal HP/CP Smart: **{'ON' if self.config.smart_hp_cp_awareness else 'OFF'}**."
        elif cid == "nshub_toggle_recruit":
            self.config.auto_recruit_friends = not self.config.auto_recruit_friends
            self.on_config_changed()
            notice = f"Auto-Recruit: **{'ON' if self.config.auto_recruit_friends else 'OFF'}**."
        elif cid == "nshub_toggle_recruit_mode":
            self.config.recruit_mode = "manual" if self.config.recruit_mode == "smart" else "smart"
            self.on_config_changed()
            notice = f"Mode Recruit: **{self.config.recruit_mode.upper()}**."
        elif cid == "nshub_char_slot" and val.isdigit():
            self.config.character_slot = min(6, max(1, int(val)))
            self.on_config_changed()
            notice = f"Slot Karakter diubah ke **Slot #{self.config.character_slot}**."
        elif cid == "nshub_target_level" and val:
            if val == "off":
                self.config.target_level = None
                notice = "Target Level dimatikan (**Tanpa Target**)."
            elif val.isdigit():
                self.config.target_level = max(1, min(100, int(val)))
                notice = f"Target Level Auto-Stop diset ke **Lv {self.config.target_level}**."
            self.on_config_changed()
        elif cid == "nshub_toggle_login":
            self.config.auto_login_enabled = not self.config.auto_login_enabled
            self.on_config_changed()
            notice = f"Auto-Login: **{'ON' if self.config.auto_login_enabled else 'OFF'}**."
        elif cid == "nshub_toggle_crop":
            self.config.auto_crop_game_area = not self.config.auto_crop_game_area
            self.on_config_changed()
            notice = f"Crop+Hemat CPU: **{'ON' if self.config.auto_crop_game_area else 'OFF'}**."
        elif cid == "nshub_toggle_shutdown":
            self.config.auto_shutdown_on_complete = not self.config.auto_shutdown_on_complete
            self.on_config_changed()
            notice = f"Auto-Shutdown: **{'ON' if self.config.auto_shutdown_on_complete else 'OFF'}**."
        elif cid == "nshub_reset_runs":
            if callable(self.on_reset_runs):
                self.on_reset_runs()
            notice = "Counter putaran misi di-reset ke **0**."
        elif cid == "nshub_update_app":
            if callable(self.on_update_app):
                res = self.on_update_app()
                ok = bool(getattr(res, "ok", False))
                changed = bool(getattr(res, "changed", False))
                msg = str(getattr(res, "message", "") or "Update dicek.")
                if ok and changed and callable(self.on_restart_app):
                    notice = f"⬆️ {msg}\nNSHUB sedang restart otomatis dalam 1.5 detik..."
                    threading.Timer(1.5, self.on_restart_app).start()
                else:
                    notice = f"⬆️ {msg}"
            else:
                notice = "Fitur Update via Discord belum dihubungkan."
        elif cid == "nshub_stop":
            self.controller.request_stop("Discord Panel STOP")
            notice = "Permintaan **STOP TOTAL** dikirim."
        elif cid == "nshub_subtarget" and val:
            if val.startswith("tg:"):
                self.config.thanksgiving_enemy = normalize_thanksgiving_enemy(val[3:])
                self.on_config_changed()
                notice = f"Bos Event diubah ke **{self.config.thanksgiving_enemy}**."
            elif val.startswith("eud:"):
                self.config.eudemon_monster = normalize_eudemon_monster(val[4:])
                self.on_config_changed()
                notice = f"Monster Eudemon diubah ke **{self.config.eudemon_monster}**."
            elif val.startswith("scr:"):
                self.config.combat_script_file = val[4:]
                self.on_config_changed()
                notice = f"Preset Script diubah ke **{self.config.combat_script_file}**."

        return self.build_nshub_panel_payload(include_screenshot=include_ss, notice=notice)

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
                title="🤖 Perintah Remote Discord — NSHUB",
                description=(
                    "`!panel` / `!hud` — **Buka tampilan visual & tombol interaktif NSHUB di Discord**\n"
                    "`!live [on|off]` — **Live View auto-update screenshot & statistik tiap 6 detik**\n"
                    "`!ss` / `!screenshot` — Ambil screenshot layar game live\n"
                    "`!status` — Lihat Level, XP, XP/jam, Gold/jam, ETA & setting\n"
                    "`!roi` — Bandingkan ROI XP/jam & Gold/jam per misi/script\n"
                    "`!brain` — Lihat hasil Self-Learning (Skill, Duet Teman, Latency, Offset)\n"
                    "`!daily` — Radar Daily (Roulette, Wishing Tree, Gift Bag, Hunting House & Skill AMF)\n"
                    "`!on` / `!off` — Nyalakan atau jeda macro\n"
                    "`!refresh` — Refresh tab browser game via CDP\n"
                    "`!mission <blacksmith|assassins|rock|cats|turkey|eudemon|hunting>` — Ganti misi\n"
                    "`!recruit <on|off|smart|manual>` — Atur Auto-Recruit\n"
                    "`!attack <script|universal|manual|8 4 attack>` — Atur Attack\n"
                    "`!target <level|off>` — Set Target Level auto-stop\n"
                    "`!shutdown <on|off|batal|now>` — Atur/batalkan Shutdown PC\n"
                    "`!login [user pass]` — Login otomatis / simpan akun baru\n"
                    "`!akun [user]` — Lihat riwayat akun atau ganti akun tersimpan\n"
                    "`!stop` — Hentikan program macro total\n\n"
                    "_Credits: edgaar, emdiphi & Wyz23_"
                ),
                color=0x38BDF8,
            )

        if cmd in ("!panel", "!hud", "!nshub", "!ui"):
            with_ss = bool(args and args[0].lower() in ("ss", "screenshot", "live"))
            return self.build_nshub_panel_payload(include_screenshot=with_ss)

        if cmd in ("!live", "!liveview"):
            sub = args[0].lower() if args else "on"
            if sub in ("off", "stop", "0", "mati"):
                self._live_view_active = False
                self._live_view_message_id = None
                return self.build_nshub_panel_payload(
                    tab="utama",
                    notice="📺 **Live View DIMATIKAN**.",
                )
            self._live_view_active = True
            self._live_view_started_at = time.monotonic()
            self._live_view_last_edit_at = self._live_view_started_at
            return self.build_nshub_panel_payload(
                include_screenshot=True,
                tab="live",
                notice="📺 **Live View AKTIF** — screenshot game & statistik diperbarui otomatis tiap 6 detik (ketik `!live off` untuk berhenti).",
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

        if cmd in ("!roi", "!benchmark", "!bench"):
            st = self.get_status_fn()
            rows = st.get("roi_summary") or st.get("all_time_roi_summary") or []
            if not rows:
                return RemoteCommandResult(
                    title="📈 Benchmark ROI (XP/jam & Gold/jam)",
                    description="Belum ada putaran misi yang selesai di sesi ini untuk dihitung ROI-nya.",
                    color=0x38BDF8,
                )
            lines = []
            for idx, r in enumerate(rows[:10], start=1):
                lines.append(
                    f"**{idx}. {r.get('profile', '-')}**\n"
                    f"   • `{int(r.get('runs', 0))}x` selesai | Avg `{format_duration_short(r.get('avg_seconds'))}` | "
                    f"**{int(round(float(r.get('xp_per_hour', 0.0)))):,} XP/jam** | "
                    f"**{int(round(float(r.get('gold_per_hour', 0.0)))):,} Gold/jam**"
                )
            return RemoteCommandResult(
                title="📈 Perbandingan ROI Per Misi / Script",
                description="\n".join(lines),
                color=0x22C55E,
            )

        if cmd in ("!brain", "!learn", "!ai"):
            report = ""
            if callable(self.get_brain_report_fn):
                report = str(self.get_brain_report_fn() or "").strip()
            if not report:
                from bot.self_learning import SelfLearningBrain

                report = SelfLearningBrain(self.base_dir, persist=False).format_brain_report()
            return RemoteCommandResult(
                title="🧠 NSHUB Self-Learning Brain",
                description=report or "Belum ada data pembelajaran.",
                color=0xA855F7,
            )

        if cmd in ("!daily", "!amf", "!hunting", "!skills"):
            report = ""
            if callable(self.get_daily_report_fn):
                report = str(self.get_daily_report_fn() or "").strip()
            return RemoteCommandResult(
                title="📡 NSHUB Live AMF Radar (Daily, Hunting & Skill)",
                description=report or "Belum ada data AMF tertangkap (refresh/buka menu game dulu).",
                color=0x06B6D4,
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
                    description=(
                        "Contoh: `!mission blacksmith`, `!mission assassins`, `!mission rock`, "
                        "`!mission cats`, `!mission turkey`, `!mission eudemon`, `!mission hh`, "
                        "`!mission tp`, atau `!mission msn170` / `cat_msn170`."
                    ),
                    color=0x38BDF8,
                )
            raw_arg = args[0].strip()
            low_arg = raw_arg.lower()
            key = _MISSION_ALIASES.get(low_arg)
            if not key:
                if low_arg.startswith("custom_"):
                    key = raw_arg
                elif low_arg.startswith(("cat_", "msn")):
                    cm = get_catalog_mission_by_key(self.base_dir, low_arg)
                    if cm is not None:
                        key = cm.key
            if not key:
                return RemoteCommandResult(
                    title="❌ Nama Misi Tidak Dikenal",
                    description="Pilihan valid: `blacksmith`, `assassins`, `rock`, `cats`, `turkey`, `eudemon`, `hunting`, `tp`, atau kode katalog seperti `msn170`.",
                    color=0xEF4444,
                )
            self.config.mission_mode = key
            self.config.mission_name = resolve_mission_label(self.base_dir, key, key)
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
                order_lbl = (
                    " -> ".join(format_manual_attack_item(k) for k in self.config.manual_attack_order)
                    if self.config.manual_attack_order
                    else "Auto (Smart AI)"
                )
                return RemoteCommandResult(
                    title="⚔️ Attack: MANUAL (Override)",
                    description=f"Urutan aktif: **{order_lbl}**.",
                    color=0xEA580C,
                )
            slot_tokens = args[1:] if sub == "manual" else args
            parsed_slots: list[str] = []
            for tok in slot_tokens[:8]:
                mapped = self._parse_slot_token(tok)
                if mapped is None:
                    return RemoteCommandResult(
                        title="❌ Pilihan Attack Tidak Valid",
                        description=f"Token `{tok}` tidak dikenal. Gunakan angka `1`..`8` (`slot_1`..`slot_8`) atau `attack`.",
                        color=0xEF4444,
                    )
                parsed_slots.append(mapped)
            self.config.manual_attack_override = True
            self.config.manual_attack_order = tuple(parsed_slots)
            self.on_config_changed()
            order_lbl = (
                " -> ".join(format_manual_attack_item(k) for k in self.config.manual_attack_order)
                if self.config.manual_attack_order
                else "Auto (Smart AI)"
            )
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
                            sent_id = _send_or_edit_discord_message(
                                f"{DISCORD_API_BASE}/channels/{cid}/messages",
                                "POST",
                                self.config.discord_bot_token,
                                title=reply.title,
                                description=reply.description,
                                color=reply.color,
                                frame_bgr=reply.frame_bgr,
                                fields=reply.fields,
                                components=reply.components,
                            )
                            if sent_id and sent_id != "ok" and self._live_view_active and content.lower().startswith(("!live", "!panel", "!hud")):
                                self._live_view_channel_id = cid
                                self._live_view_message_id = sent_id
                                self._live_view_last_edit_at = time.monotonic()

                # Periodic Discord Live View auto-edit (every ~6s while active, max 10 min)
                if (
                    self._live_view_active
                    and self._live_view_channel_id
                    and self._live_view_message_id
                ):
                    now_lv = time.monotonic()
                    if (now_lv - self._live_view_started_at) >= self._live_view_max_seconds:
                        self._live_view_active = False
                        self._live_view_message_id = None
                    elif (now_lv - self._live_view_last_edit_at) >= self._live_view_interval_seconds:
                        self._live_view_last_edit_at = now_lv
                        try:
                            lv_payload = self.build_nshub_panel_payload(
                                include_screenshot=True,
                                tab="live",
                                notice=f"📺 **Live View AKTIF** (diperbarui {time.strftime('%H:%M:%S')}) — klik `📺 Live: ON` untuk berhenti.",
                            )
                            ok_edit = edit_discord_channel_message(
                                self._live_view_channel_id,
                                self._live_view_message_id,
                                self.config.discord_bot_token,
                                title=lv_payload.title,
                                description=lv_payload.description,
                                color=lv_payload.color,
                                frame_bgr=lv_payload.frame_bgr,
                                fields=lv_payload.fields,
                                components=lv_payload.components,
                            )
                            if not ok_edit:
                                self._live_view_active = False
                                self._live_view_message_id = None
                        except Exception as exc:
                            logger.debug("Discord Live View refresh gagal: %s", exc)

                self._wake_event.wait(self.poll_interval_seconds)

            self._wake_event.clear()

    @staticmethod
    def _ws_recv_exact(sock: ssl.SSLSocket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("WebSocket closed")
            buf.extend(chunk)
        return bytes(buf)

    @classmethod
    def _ws_read_frame(cls, sock: ssl.SSLSocket) -> tuple[int, bytes]:
        while True:
            b1, b2 = cls._ws_recv_exact(sock, 2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack(">H", cls._ws_recv_exact(sock, 2))[0]
            elif length == 127:
                length = struct.unpack(">Q", cls._ws_recv_exact(sock, 8))[0]
            mask_key = cls._ws_recv_exact(sock, 4) if masked else b""
            payload = bytearray(cls._ws_recv_exact(sock, length))
            if masked:
                for i in range(length):
                    payload[i] ^= mask_key[i % 4]
            data = bytes(payload)
            if opcode == 0x9:  # Ping -> send Pong
                cls._ws_send_frame(sock, 0xA, data)
                continue
            if fin:
                return opcode, data
            acc = bytearray(data)
            while True:
                nb1, nb2 = cls._ws_recv_exact(sock, 2)
                nfin = (nb1 & 0x80) != 0
                nop = nb1 & 0x0F
                nmasked = (nb2 & 0x80) != 0
                nlen = nb2 & 0x7F
                if nlen == 126:
                    nlen = struct.unpack(">H", cls._ws_recv_exact(sock, 2))[0]
                elif nlen == 127:
                    nlen = struct.unpack(">Q", cls._ws_recv_exact(sock, 8))[0]
                nmask = cls._ws_recv_exact(sock, 4) if nmasked else b""
                ndata = bytearray(cls._ws_recv_exact(sock, nlen))
                if nmasked:
                    for i in range(nlen):
                        ndata[i] ^= nmask[i % 4]
                if nop == 0x9:
                    cls._ws_send_frame(sock, 0xA, bytes(ndata))
                    continue
                acc.extend(ndata)
                if nfin:
                    return opcode, bytes(acc)

    @staticmethod
    def _ws_send_frame(sock: ssl.SSLSocket, opcode: int, data: bytes) -> None:
        header = bytearray([0x80 | (opcode & 0x0F)])
        n = len(data)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", n))
        mask = os.urandom(4)
        header.extend(mask)
        masked_payload = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        sock.sendall(bytes(header) + masked_payload)

    @staticmethod
    def _ws_send_json(sock: ssl.SSLSocket, obj: dict[str, Any]) -> None:
        DiscordRemoteBot._ws_send_frame(sock, 0x1, json.dumps(obj).encode("utf-8"))

    def _connect_gateway_ws(self) -> ssl.SSLSocket:
        raw_sock = socket.create_connection(("gateway.discord.gg", 443), timeout=15.0)
        ctx = ssl.create_default_context()
        tls_sock = ctx.wrap_socket(raw_sock, server_hostname="gateway.discord.gg")
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            "GET /?v=10&encoding=json HTTP/1.1\r\n"
            "Host: gateway.discord.gg\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            f"User-Agent: {USER_AGENT}\r\n\r\n"
        )
        tls_sock.sendall(handshake.encode("ascii"))
        resp_buf = bytearray()
        while b"\r\n\r\n" not in resp_buf:
            chunk = tls_sock.recv(1024)
            if not chunk:
                raise ConnectionError("Gateway handshake EOF")
            resp_buf.extend(chunk)
        status_line = resp_buf.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
        if "101" not in status_line:
            raise ConnectionError(f"Gateway handshake failed: {status_line}")
        tls_sock.settimeout(90.0)
        return tls_sock

    def _gateway_loop(self) -> None:
        """Pure-stdlib Discord Gateway listener solely for live !panel Button/Dropdown clicks."""
        while not self._stop_event.is_set():
            tok = self.config.discord_bot_token.strip()
            if not tok:
                time.sleep(2.0)
                continue

            sock: ssl.SSLSocket | None = None
            hb_stop = threading.Event()
            try:
                sock = self._connect_gateway_ws()
                self._gateway_sock = sock

                op_hello, raw_hello = self._ws_read_frame(sock)
                if op_hello != 0x1:
                    raise ConnectionError("Unexpected initial frame from Gateway")
                hello_pkt = json.loads(raw_hello.decode("utf-8"))
                hb_sec = max(5.0, float(hello_pkt.get("d", {}).get("heartbeat_interval", 41250)) / 1000.0)
                seq_box: dict[str, int | None] = {"s": None}
                ws_lock = threading.Lock()

                def _heartbeat() -> None:
                    while not hb_stop.wait(hb_sec) and not self._stop_event.is_set():
                        try:
                            with ws_lock:
                                self._ws_send_json(sock, {"op": 1, "d": seq_box["s"]})
                        except Exception:
                            break

                threading.Thread(target=_heartbeat, name="DiscordGatewayHB", daemon=True).start()

                with ws_lock:
                    self._ws_send_json(
                        sock,
                        {
                            "op": 2,
                            "d": {
                                "token": tok,
                                "intents": 0,
                                "properties": {"os": "windows", "browser": "nshub", "device": "nshub"},
                            },
                        },
                    )

                while not self._stop_event.is_set():
                    if self.config.discord_bot_token.strip() != tok:
                        break
                    opcode, raw_data = self._ws_read_frame(sock)
                    if opcode == 0x8:
                        break
                    if opcode != 0x1:
                        continue
                    pkt = json.loads(raw_data.decode("utf-8"))
                    if pkt.get("s") is not None:
                        seq_box["s"] = int(pkt["s"])
                    op = pkt.get("op")
                    if op in (7, 9):
                        break
                    if op == 1:
                        with ws_lock:
                            self._ws_send_json(sock, {"op": 1, "d": seq_box["s"]})
                        continue
                    if op == 0 and pkt.get("t") == "INTERACTION_CREATE":
                        d = pkt.get("d") or {}
                        if d.get("type") != 3:
                            continue
                        user_obj = (d.get("member") or {}).get("user") or d.get("user") or {}
                        uid = str(user_obj.get("id", "")).strip()
                        if self.config.discord_allowed_user_ids and uid not in self.config.discord_allowed_user_ids:
                            continue
                        iid = str(d.get("id", "")).strip()
                        itok = str(d.get("token", "")).strip()
                        data_block = d.get("data") or {}
                        cid = str(data_block.get("custom_id", "")).strip()
                        vals = data_block.get("values") or []
                        msg_obj = d.get("message") or {}
                        inter_ch = str(d.get("channel_id") or msg_obj.get("channel_id") or "").strip()
                        inter_mid = str(msg_obj.get("id") or "").strip()
                        res = self.handle_component_interaction(cid, vals)
                        if cid == "nshub_toggle_live_view" and self._live_view_active and inter_ch and inter_mid:
                            self._live_view_channel_id = inter_ch
                            self._live_view_message_id = inter_mid
                            self._live_view_last_edit_at = time.monotonic()
                        if iid and itok:
                            _send_discord_interaction_callback(iid, itok, res, callback_type=7)
            except Exception as exc:
                logger.debug("Discord Gateway listener reconnect: %s", exc)
            finally:
                hb_stop.set()
                self._gateway_sock = None
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
            if not self._stop_event.is_set():
                time.sleep(5.0)

    def reconfigure(self) -> None:
        """Wake the polling loop to apply updated token or channel settings immediately."""
        self._warned_empty_content = False
        self._wake_event.set()
        if self._gateway_sock is not None:
            try:
                self._gateway_sock.close()
            except Exception:
                pass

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
        self._gateway_thread = threading.Thread(
            target=self._gateway_loop,
            name="DiscordGatewayThread",
            daemon=True,
        )
        self._gateway_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._gateway_sock is not None:
            try:
                self._gateway_sock.close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._gateway_thread is not None and self._gateway_thread.is_alive():
            self._gateway_thread.join(timeout=2.0)
