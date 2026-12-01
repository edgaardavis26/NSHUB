"""Render a visual dark-navy NSHUB HUD card image matching the desktop UI for Discord panels."""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot.config import (
    BotConfig,
    EUDEMON_MONSTERS,
    MISSION_MODE_LABELS,
    THANKSGIVING_ENEMIES,
    format_manual_attack_item,
    normalize_eudemon_monster,
    normalize_thanksgiving_enemy,
)
from bot.progress import ProgressSnapshot, format_duration_short

CARD_WIDTH = 540
CARD_HEIGHT = 470

_BG_DARK = "#0b1120"
_BG_CARD = "#111827"
_BG_SUB = "#1e293b"
_BG_LOG = "#020617"
_BORDER = "#283548"
_FG_PRIMARY = "#f8fafc"
_FG_MUTED = "#94a3b8"
_FG_GOLD = "#fbbf24"
_FG_CYAN = "#38bdf8"


def _load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.ImageFont:
    if mono:
        candidates = ("consolab.ttf" if bold else "consola.ttf", "DejaVuSansMono.ttf", "cour.ttf")
    else:
        candidates = (
            ("segoeuib.ttf" if bold else "segoeui.ttf"),
            ("arialbd.ttf" if bold else "arial.ttf"),
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        )
    for name in candidates:
        for prefix in ("", r"C:\Windows\Fonts\\"):
            try:
                return ImageFont.truetype(f"{prefix}{name}", size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _truncate(text: str, max_chars: int) -> str:
    s = (text or "").replace("\n", " ").strip()
    if len(s) <= max_chars:
        return s
    return s[: max(1, max_chars - 1)] + "…"


def render_nshub_hud_card_bgr(
    config: BotConfig,
    *,
    is_active: bool,
    stop_requested: bool,
    runs: int = 0,
    refills: int = 0,
    last_action: str = "-",
    snap: ProgressSnapshot | None = None,
    active_tab: str = "utama",
    recent_logs: Sequence[str] = (),
) -> np.ndarray:
    """Render a crisp 540x470 dark-navy NSHUB HUD visual card as a contiguous BGR ndarray."""
    img = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), _BG_DARK)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(13, bold=True)
    f_sub = _load_font(15, bold=True)
    f_banner = _load_font(14, bold=True)
    f_tab = _load_font(12, bold=True)
    f_label = _load_font(12, bold=True)
    f_val = _load_font(12, bold=False)
    f_stat = _load_font(11, bold=False)
    f_mono = _load_font(10, mono=True)

    # 1. Header line + Status pill
    draw.text((14, 10), "NSHUB  ·  by edgaar, emdiphi & Wyz23", fill=_FG_GOLD, font=f_title)
    if stop_requested:
        pill_bg, pill_txt = "#dc2626", "■ STOP"
        banner_bg, banner_txt = "#dc2626", "BERHENTI (STOPPED)"
    elif is_active:
        pill_bg, pill_txt = "#16a34a", "● AKTIF"
        banner_bg, banner_txt = "#16a34a", "MACRO: ON  (Klik tombol untuk OFF)"
    else:
        pill_bg, pill_txt = "#d97706", "● PAUSE"
        banner_bg, banner_txt = "#d97706", "MACRO: OFF  (Klik tombol untuk ON)"

    draw.rounded_rectangle((444, 8, 526, 30), radius=6, fill=pill_bg)
    draw.text((485, 19), pill_txt, fill="#ffffff", font=f_tab, anchor="mm")

    # 2. Mission title + large status bar
    mission_title = MISSION_MODE_LABELS.get(config.mission_mode, config.mission_name)
    draw.text((14, 34), _truncate(mission_title, 54), fill=_FG_PRIMARY, font=f_sub)
    draw.rounded_rectangle((14, 58, 526, 92), radius=6, fill=banner_bg)
    draw.text((270, 75), banner_txt, fill="#ffffff", font=f_banner, anchor="mm")

    # 3. 3-Tab strip mirroring desktop UI
    tabs = [
        ("utama", "Utama & Battle", 14, 180),
        ("akun", "Akun & Otomasi", 184, 354),
        ("live", "Live Monitor", 358, 526),
    ]
    norm_tab = active_tab if active_tab in ("utama", "akun", "live") else "utama"
    for t_key, t_lbl, x0, x1 in tabs:
        is_sel = norm_tab == t_key
        t_bg = _BG_CARD if is_sel else _BG_SUB
        t_fg = _FG_GOLD if is_sel else _FG_MUTED
        draw.rounded_rectangle((x0, 102, x1, 128), radius=6, fill=t_bg, outline=_BORDER)
        if is_sel:
            draw.line((x0 + 8, 126, x1 - 8, 126), fill=_FG_GOLD, width=2)
        draw.text(((x0 + x1) // 2, 115), t_lbl, fill=t_fg, font=f_tab, anchor="mm")

    # 4. Contextual main tab card (y=129..264)
    draw.rounded_rectangle((14, 129, 526, 264), radius=6, fill=_BG_CARD, outline=_BORDER)

    if config.mission_mode == "turkey_pumpkin":
        sub_lbl = dict((k, lbl) for k, lbl, _t, _i in THANKSGIVING_ENEMIES).get(
            normalize_thanksgiving_enemy(config.thanksgiving_enemy), "2. Monster Pumpkin"
        )
        sub_row_lbl = ("Bos Event:", sub_lbl)
    elif config.mission_mode == "eudemon_garden":
        sub_lbl = dict((k, lbl) for k, lbl, _t, _p, _r in EUDEMON_MONSTERS).get(
            normalize_eudemon_monster(config.eudemon_monster), "1. Kamaitachi"
        )
        sub_row_lbl = ("Monster:", sub_lbl)
    else:
        sub_row_lbl = ("Script:", config.combat_script_file or "default.md")

    runs_cap = "∞" if config.max_runs is None else f"{config.max_runs}x"
    target_lv_str = f"Lv {config.target_level}" if config.target_level is not None else "Tanpa Target"

    if config.manual_attack_override:
        atk_badge = "#ea580c"
        mode_tag = "By Nama" if config.manual_attack_mode == "name" else "By Slot"
        atk_title = f"Attack: MANUAL ({mode_tag} · 8 Slot)"
        atk_detail = (
            " → ".join(format_manual_attack_item(k) for k in config.manual_attack_order)
            if config.manual_attack_order
            else "Auto (Smart AI)"
        )
    elif config.combat_skill_mode == "universal":
        atk_badge = "#0d9488"
        atk_title = "Attack: UNIVERSAL (8 Jutsu + 8 Talent)"
        atk_detail = (
            f"Random={'ON' if config.remaining_skills_random else 'OFF'} · "
            f"Talent={'ON' if config.universal_use_talent else 'OFF'} · "
            f"HP/CP={'ON' if config.smart_hp_cp_awareness else 'OFF'}"
        )
    else:
        atk_badge = "#334155"
        atk_title = f"Attack: SESUAI SCRIPT ({config.combat_script_file or 'default.md'})"
        atk_detail = f"{sub_row_lbl[0]} {sub_row_lbl[1]}"

    if norm_tab == "akun":
        login_str = (
            f"ON ({config.login_username})" if (config.auto_login_enabled and config.login_username)
            else ("ON (belum isi user)" if config.auto_login_enabled else "OFF")
        )
        switch_str = (
            f"ON (Lv {config.auto_switch_at_level} → {MISSION_MODE_LABELS.get(config.auto_switch_to_mission, config.auto_switch_to_mission)})"
            if config.auto_switch_mission_enabled else "OFF"
        )
        rows = [
            ("Login:", login_str, _FG_CYAN),
            ("Slot Char:", f"Slot {config.character_slot} · Monitor: {config.browser_prefer_monitor}", _FG_PRIMARY),
            ("Timer:", f"Ref={config.auto_refresh_minutes:g}m  |  Stop={config.max_session_minutes or 0:g}m  |  Stuck={config.auto_recover_stuck_seconds:g}s", _FG_PRIMARY),
            ("Auto-Switch:", switch_str, _FG_PRIMARY),
            ("Otomasi:", f"Crop+Hemat={'ON' if config.auto_crop_game_area else 'OFF'}  |  Shutdown={'ON' if config.auto_shutdown_on_complete else 'OFF'}", _FG_GOLD),
        ]
        for idx, (k_lbl, v_lbl, v_col) in enumerate(rows):
            ry = 142 + idx * 23
            draw.text((26, ry), k_lbl, fill=_FG_CYAN, font=f_label)
            draw.text((120, ry), _truncate(v_lbl, 52), fill=v_col, font=f_val)
    else:
        rec_state = "ON" if config.auto_recruit_friends else "OFF"
        rec_mode = config.recruit_mode.upper()
        friends_txt = ", ".join(config.recruit_friends[:2]) if config.recruit_friends else "(Otomatis)"
        draw.text((26, 140), "Misi:", fill=_FG_CYAN, font=f_label)
        draw.text((100, 140), _truncate(mission_title, 46), fill=_FG_PRIMARY, font=f_val)

        draw.text((26, 162), "Battle:", fill=_FG_CYAN, font=f_label)
        draw.rounded_rectangle((100, 160, 178, 179), radius=4, fill="#0284c7")
        draw.text((139, 170), f"Cap: {runs_cap}", fill="#ffffff", font=f_stat, anchor="mm")
        draw.text((192, 162), f"Target Lv: {target_lv_str}   |   Token: {refills}", fill=_FG_PRIMARY, font=f_val)

        draw.text((26, 185), "Recruit:", fill=_FG_CYAN, font=f_label)
        rec_bg = "#0284c7" if config.auto_recruit_friends else "#475569"
        draw.rounded_rectangle((100, 183, 186, 202), radius=4, fill=rec_bg)
        draw.text((143, 193), f"{rec_state} · {rec_mode}", fill="#ffffff", font=f_stat, anchor="mm")
        draw.text((196, 185), _truncate(f"Teman: {friends_txt}", 38), fill=_FG_PRIMARY, font=f_val)

        draw.rounded_rectangle((24, 209, 514, 232), radius=4, fill=atk_badge)
        draw.text((269, 221), _truncate(atk_title, 54), fill="#ffffff", font=f_tab, anchor="mm")
        draw.text((26, 239), _truncate(atk_detail, 64), fill=_FG_MUTED, font=f_val)

    # 5. Stats & XP progress card (y=272..374)
    draw.rounded_rectangle((14, 272, 526, 374), radius=6, fill=_BG_CARD, outline=_BORDER)
    avg_t = format_duration_short(snap.avg_run_seconds if snap else None)
    last_t = format_duration_short(snap.last_run_seconds if snap else None)
    sess_t = format_duration_short(snap.session_elapsed_seconds if snap else None)
    xp_hr = f"{int(round(snap.xp_per_hour)):,}" if (snap and snap.xp_per_hour is not None) else "--"
    g_hr = f"{int(round(snap.gold_per_hour)):,}" if (snap and snap.gold_per_hour is not None) else "--"
    st_lbl = "AKTIF" if is_active else ("STOP" if stop_requested else "PAUSE")

    draw.text((26, 280), _truncate(f"Status: {st_lbl}  |  Misi: {runs}/{runs_cap}  |  Sesi: {sess_t}", 64), fill=_FG_PRIMARY, font=f_stat)
    draw.text((26, 297), _truncate(f"Waktu: {last_t} (Avg {avg_t})  |  {xp_hr} XP/j  |  ~{g_hr} G/j", 64), fill=_FG_CYAN, font=f_stat)

    # XP Progress bar
    lv_val = snap.current_level if (snap and snap.current_level is not None) else None
    cur_xp = snap.current_xp if (snap and snap.current_xp is not None) else None
    max_xp = snap.max_xp if (snap and snap.max_xp is not None) else None
    pct = 0.0
    if cur_xp is not None and max_xp is not None and max_xp > 0:
        pct = max(0.0, min(1.0, float(cur_xp) / float(max_xp)))
        xp_line = f"Lv {lv_val or '?'}  ({cur_xp:,} / {max_xp:,} XP · {pct * 100.0:.1f}%)  |  Aksi: {last_action}"
    else:
        xp_line = f"Lv {lv_val or '--'}  |  Aksi: {last_action}"

    draw.text((26, 315), _truncate(xp_line, 66), fill=_FG_PRIMARY, font=f_stat)
    bar_x0, bar_y0, bar_x1, bar_y1 = 26, 333, 514, 347
    draw.rounded_rectangle((bar_x0, bar_y0, bar_x1, bar_y1), radius=5, fill=_BG_SUB, outline=_BORDER)
    fill_w = int(round((bar_x1 - bar_x0 - 2) * pct))
    if fill_w >= 4:
        draw.rounded_rectangle((bar_x0 + 1, bar_y0 + 1, bar_x0 + 1 + fill_w, bar_y1 - 1), radius=4, fill="#22c55e")

    if config.target_level is not None:
        if snap and snap.missions_to_target is not None:
            eta_s = format_duration_short(snap.eta_seconds)
            tgt_line = f"Target Lv {config.target_level}: ~{snap.missions_to_target} misi  |  ETA: {eta_s}"
        else:
            tgt_line = f"Target Lv {config.target_level}: menghitung estimasi…"
    else:
        tgt_line = "Target Level: Tidak diset (Tanpa Target)"
    draw.text((26, 353), _truncate(tgt_line, 64), fill=_FG_GOLD, font=f_stat)

    # 6. Mini console log box (y=382..458)
    draw.rounded_rectangle((14, 382, 526, 458), radius=6, fill=_BG_LOG, outline=_BORDER)
    log_lines = [str(x).strip() for x in recent_logs if str(x).strip()][-3:]
    if not log_lines:
        log_lines = [
            f"Karakter: {config.character_name}  |  Aksi terakhir: {last_action}",
            "Gunakan tombol/dropdown di bawah untuk kontrol penuh via Discord.",
        ]
    for idx, line in enumerate(log_lines):
        draw.text((24, 391 + idx * 20), _truncate(line, 68), fill="#cbd5e1", font=f_mono)

    rgb = np.asarray(img, dtype=np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
