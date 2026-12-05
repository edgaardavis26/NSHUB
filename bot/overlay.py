"""Always-on-top Modern Gaming HUD with Unified Mission, Target Box, Monitor, Char Slot, Universal Combat & Discord controls."""

from __future__ import annotations

import queue
from pathlib import Path
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import TYPE_CHECKING, Callable

from bot.combat_script import (
    ensure_default_combat_scripts,
    format_script_preview,
    list_combat_scripts,
    parse_combat_script,
    sanitize_script_filename,
    save_combat_script_file,
)

from bot.config import (
    AI_TARGET_PRIORITY_CHOICES,
    DEFAULT_MANUAL_ATTACK_ORDER,
    DEFAULT_PRIORITY_SKILLS,
    DEFAULT_UNIVERSAL_JUTSU_PRIORITY,
    DEFAULT_UNIVERSAL_TALENT_PRIORITY,
    EUDEMON_MONSTERS,
    MANUAL_ATTACK_LABELS,
    MANUAL_ATTACK_MAX_STEPS,
    MANUAL_ATTACK_OPTIONS,
    MISSION_MODE_LABELS,
    MISSION_MODES,
    PRIORITY_SKILL_CHOICES,
    THANKSGIVING_ENEMIES,
    UNIVERSAL_JUTSU_CHOICES,
    UNIVERSAL_TALENT_CHOICES,
    VALID_AI_TARGET_PRIORITIES,
    VALID_MANUAL_ATTACK_MODES,
    format_manual_attack_item,
    normalize_eudemon_monster,
    normalize_priority_skill,
    normalize_thanksgiving_enemy,
)
from bot.custom_missions import CustomMissionSpec, make_custom_mission_key
from bot.game_catalog import (
    CatalogMission,
    get_skill_name,
    list_all_catalog_skill_entries,
    list_catalog_missions,
)
from bot.git_sync import (
    AppVersionInfo,
    GitSyncResult,
    UpdateCheckResult,
    UpdatePreviewResult,
    get_app_version_info,
    inspect_update_preview,
)
from bot.changelog import (
    format_release_note_text,
    get_latest_release_note,
    load_release_notes,
    mark_release_seen,
    should_show_release_popup,
)
from bot.progress import (
    FriendCard,
    ProgressSnapshot,
    format_duration_short,
    strip_level_suffix,
)

if TYPE_CHECKING:
    from bot.hotkeys import MacroController

PLACEHOLDER_F1 = "-- Pilih Teman 1 --"
PLACEHOLDER_F2 = "-- Pilih Teman 2 --"

_BG_ROOT = "#090e1a"
_BG_CARD = "#111a2e"
_BG_SUB = "#18233c"
_BORDER_CARD = "#243456"
_FG_PRIMARY = "#f1f5f9"
_FG_MUTED = "#94a3b8"
_FG_GOLD = "#fbbf24"
_FG_CYAN = "#38bdf8"


class MacroToggleHUD:
    """Compact always-on-top Modern Gaming HUD unifying NSHUB + Thanksgiving + Eudemon features."""

    def __init__(
        self,
        controller: "MacroController",
        *,
        mission_name: str,
        max_runs: int | None,
        max_refills: int | None,
        allow_token_refill: bool,
        auto_recruit_friends: bool = True,
        recruit_mode: str = "smart",
        recruit_friends: tuple[str, ...] = (),
        eligible_friends: list[FriendCard] | None = None,
        on_toggle_recruit: Callable[[bool], None] | None = None,
        on_toggle_recruit_mode: Callable[[str], None] | None = None,
        on_change_friends: Callable[[tuple[str, ...]], None] | None = None,
        on_scan_friends: Callable[[], tuple[int | None, list[FriendCard]]] | None = None,
        mission_mode: str = "turkey_pumpkin",
        on_toggle_mission: Callable[[str], None] | None = None,
        catalog_missions: list[CatalogMission] | None = None,
        custom_missions: list[CustomMissionSpec] | None = None,
        on_create_custom_mission: Callable[[CustomMissionSpec], None] | None = None,
        thanksgiving_enemy: str = "pumpkin",
        eudemon_monster: str = "kamaitachi",
        on_select_thanksgiving_enemy: Callable[[str], None] | None = None,
        on_select_eudemon_monster: Callable[[str], None] | None = None,
        on_select_max_runs: Callable[[int | None], None] | None = None,
        on_reset_runs: Callable[[], None] | None = None,
        monitor_choices: list[tuple[int, str]] | None = None,
        selected_monitor_index: int = 0,
        browser_maximized: bool = False,
        on_select_monitor: Callable[[int, bool], None] | None = None,
        on_fit_browser: Callable[[], str] | None = None,
        character_slot: int = 1,
        on_select_character_slot: Callable[[int], None] | None = None,
        target_level: int | None = None,
        on_change_target_level: Callable[[int | None], None] | None = None,
        discord_webhook_url: str = "",
        discord_report_minutes: float = 5.0,
        on_change_webhook: Callable[[str, float], None] | None = None,
        on_test_webhook: Callable[[str], None] | None = None,
        auto_refresh_minutes: float = 120.0,
        max_session_minutes: float | None = None,
        auto_recover_stuck_seconds: float = 150.0,
        auto_crop_game_area: bool = True,
        low_resource_browser_mode: bool = True,
        auto_switch_mission_enabled: bool = False,
        auto_switch_at_level: int = 56,
        auto_switch_to_mission: str = "assassins_plot",
        on_change_automation: Callable[[float, float | None, float], None] | None = None,
        on_change_auto_switch: Callable[[bool, int, str], None] | None = None,
        on_toggle_resource_opt: Callable[[bool], None] | None = None,
        manual_attack_override: bool = False,
        manual_attack_mode: str = "slot",
        manual_attack_order: tuple[str, ...] = DEFAULT_MANUAL_ATTACK_ORDER,
        on_change_manual_attack: Callable[..., None] | None = None,
        base_dir: Path | None = None,
        combat_script_file: str = "default.md",
        combat_scripts_dir: Path | None = None,
        on_change_combat_script: Callable[[str], None] | None = None,
        combat_skill_mode: str = "classic",
        ai_target_priority: str = "smart",
        priority_skills: tuple[str, str, str] = DEFAULT_PRIORITY_SKILLS,
        universal_use_jutsu: bool = True,
        universal_use_talent: bool = True,
        universal_jutsu_priority: tuple[str, str, str] = DEFAULT_UNIVERSAL_JUTSU_PRIORITY,
        universal_talent_priority: tuple[str, str, str] = DEFAULT_UNIVERSAL_TALENT_PRIORITY,
        remaining_skills_random: bool = True,
        interleave_talent_basic: bool = True,
        smart_hp_cp_awareness: bool = True,
        on_change_universal_combat: Callable[[dict[str, object]], None] | None = None,
        auto_shutdown_on_complete: bool = False,
        on_toggle_auto_shutdown: Callable[[bool], None] | None = None,
        on_abort_shutdown: Callable[[], bool] | None = None,
        discord_bot_token: str = "",
        discord_channel_id: str = "",
        on_change_discord_bot: Callable[[str, str], None] | None = None,
        auto_login_enabled: bool = True,
        login_username: str = "",
        login_password: str = "",
        login_history: list[dict[str, str]] | None = None,
        on_change_login: Callable[[bool, str, str], None] | None = None,
        on_git_update: Callable[..., GitSyncResult] | None = None,
        on_git_upload: Callable[[str], GitSyncResult] | None = None,
        on_check_update: Callable[[], UpdateCheckResult] | None = None,
        on_inspect_update: Callable[[], UpdatePreviewResult] | None = None,
        on_restart_app: Callable[[], None] | None = None,
        career_autopilot_enabled: bool = False,
        fleet_char_slots: tuple[int, ...] = (),
        on_toggle_autopilot: Callable[[bool], None] | None = None,
        on_change_fleet: Callable[[tuple[int, ...]], None] | None = None,
        on_sync_hive: Callable[[], dict[str, int]] | None = None,
        shadow_teach_enabled: bool = False,
        on_toggle_shadow_teach: Callable[..., str] | None = None,
        on_export_debug_bundle: Callable[[], Path | str] | None = None,
        on_show_calibration: Callable[[], tuple[Any, str] | None] | None = None,
        on_capture_live_frame: Callable[[], Any | None] | None = None,
        on_open_web_live: Callable[[], str | None] | None = None,
        require_friend_selection: bool = False,
        position: str = "+24+120",
    ) -> None:
        self.controller = controller
        self.max_runs = max_runs
        self.max_refills = max_refills
        self.allow_token_refill = allow_token_refill
        self.auto_recruit_friends = auto_recruit_friends
        self.recruit_mode = recruit_mode if recruit_mode in ("smart", "manual") else "smart"
        self.recruit_friends = recruit_friends
        self.on_toggle_recruit = on_toggle_recruit
        self.on_toggle_recruit_mode = on_toggle_recruit_mode
        self.on_change_friends = on_change_friends
        self.on_scan_friends = on_scan_friends
        self.mission_mode = mission_mode
        self.on_toggle_mission = on_toggle_mission
        if catalog_missions is None:
            try:
                catalog_missions = list_catalog_missions(include_builtins=False)
            except Exception:
                catalog_missions = []
        self._catalog_missions: list[CatalogMission] = list(catalog_missions)
        try:
            self._all_catalog_missions: list[CatalogMission] = list_catalog_missions(include_builtins=True)
        except Exception:
            self._all_catalog_missions = []
        self._custom_missions: list[CustomMissionSpec] = list(custom_missions or ())
        self.on_create_custom_mission = on_create_custom_mission
        self.thanksgiving_enemy = normalize_thanksgiving_enemy(thanksgiving_enemy)
        self.eudemon_monster = normalize_eudemon_monster(eudemon_monster)
        self.on_select_thanksgiving_enemy = on_select_thanksgiving_enemy
        self.on_select_eudemon_monster = on_select_eudemon_monster
        self.on_select_max_runs = on_select_max_runs
        self.on_reset_runs = on_reset_runs
        self._monitor_choices = list(monitor_choices) if monitor_choices else [(0, "Layar 1 (Utama)")]
        self._selected_monitor_index = max(0, min(int(selected_monitor_index), len(self._monitor_choices) - 1))
        self._browser_maximized = bool(browser_maximized)
        self.on_select_monitor = on_select_monitor
        self.on_fit_browser = on_fit_browser
        self._character_slot = min(6, max(1, int(character_slot)))
        self.on_select_character_slot = on_select_character_slot
        self.target_level = target_level
        self.on_change_target_level = on_change_target_level
        self.discord_webhook_url = discord_webhook_url
        self.discord_report_minutes = discord_report_minutes
        self.on_change_webhook = on_change_webhook
        self.on_test_webhook = on_test_webhook
        self.auto_refresh_minutes = max(0.0, float(auto_refresh_minutes))
        self.max_session_minutes = max_session_minutes
        self.auto_recover_stuck_seconds = max(0.0, float(auto_recover_stuck_seconds))
        self.auto_crop_game_area = bool(auto_crop_game_area)
        self.low_resource_browser_mode = bool(low_resource_browser_mode)
        self.auto_switch_mission_enabled = bool(auto_switch_mission_enabled)
        self.auto_switch_at_level = int(auto_switch_at_level)
        raw_sw = str(auto_switch_to_mission or "").strip()
        self.auto_switch_to_mission = (
            raw_sw if (raw_sw in MISSION_MODES or raw_sw.startswith(("cat_", "custom_"))) else "assassins_plot"
        )
        self.on_change_automation = on_change_automation
        self.on_change_auto_switch = on_change_auto_switch
        self.on_toggle_resource_opt = on_toggle_resource_opt
        self.manual_attack_override = bool(manual_attack_override)
        norm_man_mode = str(manual_attack_mode or "slot").strip().lower()
        self.manual_attack_mode = norm_man_mode if norm_man_mode in VALID_MANUAL_ATTACK_MODES else "slot"
        cleaned_man = [str(x).strip() for x in (manual_attack_order or ()) if str(x).strip()][:MANUAL_ATTACK_MAX_STEPS]
        while cleaned_man and cleaned_man[-1] == "auto":
            cleaned_man.pop()
        self.manual_attack_order: tuple[str, ...] = tuple(cleaned_man)
        self.on_change_manual_attack = on_change_manual_attack
        self.base_dir: Path | None = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
        self._equipped_skill_ids: tuple[str, ...] = ()
        self._equipped_bloodline_ids: tuple[str, ...] = ()
        self._equipped_senjutsu_ids: tuple[str, ...] = ()
        self._last_learning_summary: str = ""
        self.combat_scripts_dir: Path = (
            Path(combat_scripts_dir)
            if combat_scripts_dir is not None
            else (Path(__file__).resolve().parent.parent / "combat_scripts")
        )
        ensure_default_combat_scripts(self.combat_scripts_dir)
        self.combat_script_file = (combat_script_file or "default.md").strip() or "default.md"
        self.on_change_combat_script = on_change_combat_script
        self._script_editor_win: tk.Toplevel | None = None
        self._script_preview_after_id: str | None = None
        self.combat_skill_mode = combat_skill_mode if combat_skill_mode in ("classic", "universal", "smart_ai") else "classic"
        norm_ai_tgt = str(ai_target_priority or "smart").strip().lower()
        self.ai_target_priority = norm_ai_tgt if norm_ai_tgt in VALID_AI_TARGET_PRIORITIES else "smart"
        norm_prios = [normalize_priority_skill(c) for c in tuple(priority_skills)[:3]]
        while len(norm_prios) < 3:
            norm_prios.append(DEFAULT_PRIORITY_SKILLS[len(norm_prios)])
        self.priority_skills: tuple[str, str, str] = (norm_prios[0], norm_prios[1], norm_prios[2])
        self.universal_use_jutsu = bool(universal_use_jutsu)
        self.universal_use_talent = bool(universal_use_talent)
        j_prios = [normalize_priority_skill(c) for c in tuple(universal_jutsu_priority)[:3]]
        while len(j_prios) < 3:
            j_prios.append(DEFAULT_UNIVERSAL_JUTSU_PRIORITY[len(j_prios)])
        self.universal_jutsu_priority: tuple[str, str, str] = (j_prios[0], j_prios[1], j_prios[2])
        t_prios = [normalize_priority_skill(c) for c in tuple(universal_talent_priority)[:3]]
        while len(t_prios) < 3:
            t_prios.append(DEFAULT_UNIVERSAL_TALENT_PRIORITY[len(t_prios)])
        self.universal_talent_priority: tuple[str, str, str] = (t_prios[0], t_prios[1], t_prios[2])
        self.remaining_skills_random = bool(remaining_skills_random)
        self.interleave_talent_basic = bool(interleave_talent_basic)
        self.smart_hp_cp_awareness = bool(smart_hp_cp_awareness)
        self.on_change_universal_combat = on_change_universal_combat
        self.auto_shutdown_on_complete = bool(auto_shutdown_on_complete)
        self.on_toggle_auto_shutdown = on_toggle_auto_shutdown
        self.on_abort_shutdown = on_abort_shutdown
        self._shutdown_pending: bool = False
        self.discord_bot_token = discord_bot_token
        self.discord_channel_id = discord_channel_id
        self.on_change_discord_bot = on_change_discord_bot
        self.auto_login_enabled = bool(auto_login_enabled)
        self.login_username = login_username.strip()
        self.login_password = login_password
        self.login_history: list[dict[str, str]] = [
            {"username": str(item.get("username", "")).strip(), "password": str(item.get("password", ""))}
            for item in (login_history or [])
            if isinstance(item, dict) and str(item.get("username", "")).strip()
        ]
        self.on_change_login = on_change_login
        self.on_git_update = on_git_update
        self.on_git_upload = on_git_upload
        self.on_check_update = on_check_update
        self.on_inspect_update = on_inspect_update
        self.on_restart_app = on_restart_app
        self.career_autopilot_enabled = bool(career_autopilot_enabled)
        self.fleet_char_slots: tuple[int, ...] = tuple(int(s) for s in fleet_char_slots if 1 <= int(s) <= 6)
        self.on_toggle_autopilot = on_toggle_autopilot
        self.on_change_fleet = on_change_fleet
        self.on_sync_hive = on_sync_hive
        self.shadow_teach_enabled = bool(shadow_teach_enabled)
        self.on_toggle_shadow_teach = on_toggle_shadow_teach
        self.on_export_debug_bundle = on_export_debug_bundle
        self.on_show_calibration = on_show_calibration
        self.on_capture_live_frame = on_capture_live_frame
        self.on_open_web_live = on_open_web_live
        self._live_view_win: tk.Toplevel | None = None
        self._live_view_after_id: str | None = None
        self._live_view_photo: Any = None
        self._live_view_lbl: tk.Label | None = None
        self._live_view_meta_lbl: tk.Label | None = None
        self._git_busy: bool = False
        self._update_available: bool = False
        self._update_behind_count: int = 0
        self._update_latest_commit: str = ""
        self._update_check_running: bool = False
        self._password_visible: bool = False
        self.require_friend_selection = require_friend_selection

        self._version_info: AppVersionInfo = self._load_version_info_safe()
        title_rev = (
            f"V{self._version_info.app_version} (Update #{self._version_info.update_number})"
            if self._version_info.update_number is not None
            else f"V{self._version_info.app_version}"
        )
        self.root = tk.Tk()
        self.root.title(f"NSHUB {title_rev}")
        self.root.attributes("-topmost", True)
        self.root.resizable(False, True)
        self.root.geometry(position)
        self.root.configure(bg=_BG_ROOT)
        self.root.protocol("WM_DELETE_WINDOW", self._on_stop)

        self._configure_ttk_styles()

        self._last_runs = 0
        self._last_refills = 0
        self._last_action = "Menunggu..."
        self._last_enemy_summary = ""
        self._error_msg = ""
        self._progress = ProgressSnapshot(target_level=target_level)
        self._eligible_cards: list[FriendCard] = list(eligible_friends or [])
        self._log_queue: queue.Queue[str] = queue.Queue(maxsize=400)

        # Gold top accent bar
        tk.Frame(self.root, bg=_FG_GOLD, height=3).pack(fill=tk.X)

        # Header + live badge
        header_row = tk.Frame(self.root, bg=_BG_ROOT)
        header_row.pack(fill=tk.X, padx=10, pady=(6, 0))
        tk.Label(
            header_row,
            text="NSHUB  ·  by edgaar, emdiphi & Wyz23",
            bg=_BG_ROOT,
            fg=_FG_GOLD,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)
        self.live_badge = tk.Label(
            header_row,
            text="● DIJEDA",
            bg=_BG_SUB,
            fg=_FG_GOLD,
            font=("Segoe UI", 7, "bold"),
            padx=6,
            pady=1,
        )
        self.live_badge.pack(side=tk.RIGHT)

        version_row = tk.Frame(self.root, bg=_BG_ROOT)
        version_row.pack(fill=tk.X, padx=10, pady=(0, 2))
        self.version_lbl = tk.Label(
            version_row,
            text=f"Versi: {self._version_info.display_label}",
            bg=_BG_ROOT,
            fg="#94a3b8",
            font=("Segoe UI", 7, "bold"),
            anchor=tk.W,
        )
        self.version_lbl.pack(side=tk.LEFT)

        self.header_lbl = tk.Label(
            self.root,
            text=mission_name,
            bg=_BG_ROOT,
            fg=_FG_PRIMARY,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=1,
            anchor=tk.W,
        )
        self.header_lbl.pack(fill=tk.X)

        self.update_banner_btn = tk.Button(
            self.root,
            text="",
            command=self._on_git_update_clicked,
            bg="#78350f",
            activebackground="#92400e",
            fg="#fde68a",
            activeforeground="#fef3c7",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=8,
            pady=3,
        )

        self.toggle_btn = tk.Button(
            self.root,
            text="",
            command=self._on_toggle,
            font=("Segoe UI", 10, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=10,
            pady=6,
            width=36,
        )
        self.toggle_btn.pack(fill=tk.X, padx=10, pady=(4, 2))

        self.error_lbl = tk.Label(
            self.root,
            text="",
            bg=_BG_ROOT,
            fg="#f87171",
            font=("Segoe UI", 8, "bold"),
            wraplength=360,
            justify=tk.LEFT,
        )
        self.error_lbl.pack(fill=tk.X, padx=10, pady=(0, 2))

        # --- Bottom bar & live Status/Log pinned first so laptops (768p) NEVER clip controls ---
        self._initial_position = position
        bottom = tk.Frame(self.root, bg=_BG_ROOT)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 8))
        tk.Label(
            bottom, text="Alt+X / F8 | Ctrl+Alt+Q", bg=_BG_ROOT, fg=_FG_MUTED, font=("Segoe UI", 8)
        ).pack(side=tk.LEFT)
        tk.Button(
            bottom,
            text="STOP",
            command=self._on_stop,
            bg="#dc2626",
            activebackground="#b91c1c",
            fg="#ffffff",
            activeforeground="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=8,
            pady=2,
        ).pack(side=tk.RIGHT)

        self.live_view_btn = tk.Button(
            bottom,
            text="📺 Live",
            command=self.open_live_view_window,
            bg="#0d9488",
            activebackground="#0f766e",
            fg="#ffffff",
            activeforeground="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=7,
            pady=2,
        )
        self.live_view_btn.pack(side=tk.RIGHT, padx=(0, 5))

        self.git_upload_btn = tk.Button(
            bottom,
            text="⬆ Upload",
            command=self._on_git_upload_clicked,
            bg="#4f46e5",
            activebackground="#4338ca",
            fg="#ffffff",
            activeforeground="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=7,
            pady=2,
        )
        self.git_upload_btn.pack(side=tk.RIGHT, padx=(0, 5))

        self.git_update_btn = tk.Button(
            bottom,
            text="⬇ Update",
            command=self._on_git_update_clicked,
            bg="#0284c7",
            activebackground="#0369a1",
            fg="#ffffff",
            activeforeground="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=7,
            pady=2,
        )
        self.git_update_btn.pack(side=tk.RIGHT, padx=(0, 5))

        self.info_changelog_btn = tk.Button(
            bottom,
            text="📋 Info",
            command=lambda: self.show_release_notes_popup(only_if_unseen=False),
            bg="#334155",
            activebackground="#475569",
            fg="#e2e8f0",
            activeforeground="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
        )
        self.info_changelog_btn.pack(side=tk.RIGHT, padx=(0, 5))

        log_frame = tk.Frame(self.root, bg=_BG_ROOT)
        log_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 4))
        self.log_text = tk.Text(
            log_frame,
            height=4,
            width=46,
            bg="#040710",
            fg="#cbd5e1",
            insertbackground="#cbd5e1",
            font=("Consolas", 8),
            relief=tk.FLAT,
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        self.log_text.tag_configure("WARN", foreground="#fbbf24")
        self.log_text.tag_configure("ERR", foreground="#f87171")
        self.log_text.tag_configure("OK", foreground="#4ade80")
        log_scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.status_lbl = tk.Label(
            self.root,
            text="",
            bg=_BG_CARD,
            fg=_FG_PRIMARY,
            font=("Segoe UI", 8),
            padx=10,
            pady=5,
            justify=tk.LEFT,
            anchor=tk.W,
            highlightthickness=1,
            highlightbackground=_BORDER_CARD,
        )
        self.status_lbl.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(2, 4))

        self.learn_lbl = tk.Label(
            self.root,
            text="Auto-Learn: Aktif otomatis tiap misi & turn",
            bg="#0b1526",
            fg="#67e8f9",
            font=("Segoe UI", 7, "bold"),
            padx=8,
            pady=2,
            justify=tk.LEFT,
            anchor=tk.W,
        )
        self.learn_lbl.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 2))

        # --- Scrollable middle container for the 3-Tab Notebook ---
        self._body_wrap = tk.Frame(self.root, bg=_BG_ROOT)
        self._body_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(2, 2))
        self._body_canvas = tk.Canvas(
            self._body_wrap,
            bg=_BG_ROOT,
            highlightthickness=0,
            bd=0,
        )
        self._body_scroll = ttk.Scrollbar(self._body_wrap, orient=tk.VERTICAL, command=self._body_canvas.yview)
        self._body_canvas.configure(yscrollcommand=self._body_scroll.set)
        self._body_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._body_inner = tk.Frame(self._body_canvas, bg=_BG_ROOT)
        self._body_win_id = self._body_canvas.create_window((0, 0), window=self._body_inner, anchor=tk.NW)

        def _sync_body_canvas(_event: tk.Event | None = None) -> None:
            try:
                req_w = self._body_inner.winfo_reqwidth()
                req_h = self._body_inner.winfo_reqheight()
                if self._body_canvas.winfo_width() != req_w and req_w > 40:
                    self._body_canvas.configure(width=req_w)
                self._body_canvas.configure(scrollregion=(0, 0, req_w, req_h))
                vis_h = self._body_canvas.winfo_height()
                if vis_h > 10 and req_h > vis_h + 2:
                    if not self._body_scroll.winfo_ismapped():
                        self._body_scroll.pack(side=tk.RIGHT, fill=tk.Y)
                else:
                    if self._body_scroll.winfo_ismapped():
                        self._body_scroll.pack_forget()
            except tk.TclError:
                pass

        self._body_inner.bind("<Configure>", _sync_body_canvas)
        self._body_canvas.bind("<Configure>", _sync_body_canvas)

        def _on_mousewheel(event: tk.Event) -> None:
            try:
                if event.widget is self.log_text:
                    return
                if not self._body_scroll.winfo_ismapped():
                    return
                delta = -1 if event.delta > 0 else 1
                self._body_canvas.yview_scroll(delta * 2, "units")
            except tk.TclError:
                pass

        self._body_canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # --- Compact 3-Tab Notebook ---
        self.notebook = ttk.Notebook(self._body_inner, style="Nshub.TNotebook")
        self.notebook.pack(fill=tk.X, expand=True)

        tab_main = tk.Frame(self.notebook, bg=_BG_CARD, padx=8, pady=6)
        tab_auto = tk.Frame(self.notebook, bg=_BG_CARD, padx=8, pady=6)
        tab_discord = tk.Frame(self.notebook, bg=_BG_CARD, padx=8, pady=6)
        self.notebook.add(tab_main, text="  Utama & Battle  ")
        self.notebook.add(tab_auto, text="  Akun & Otomasi  ")
        self.notebook.add(tab_discord, text="  Discord  ")

        # ==================== TAB 1: UTAMA & BATTLE ====================
        # 1. Unified Mission Category + Mission dropdown (Grade C, B, A, Special, Daily, TP, Event)
        self._mission_category_choices: tuple[tuple[str, str], ...] = (
            ("all", "Semua Misi"),
            ("grade_a", "Grade A"),
            ("grade_b", "Grade B"),
            ("grade_c", "Grade C"),
            ("special", "Special"),
            ("daily", "Daily"),
            ("tp", "TP Training"),
            ("event", "Event"),
        )
        self._cat_label_to_key: dict[str, str] = {lbl: key for key, lbl in self._mission_category_choices}
        self._cat_key_to_label: dict[str, str] = {key: lbl for key, lbl in self._mission_category_choices}

        row_cat = tk.Frame(tab_main, bg=_BG_CARD)
        row_cat.pack(fill=tk.X, pady=(0, 3))
        tk.Label(
            row_cat, text="Kategori:", bg=_BG_CARD, fg=_FG_GOLD, font=("Segoe UI", 8, "bold"), width=8, anchor=tk.W
        ).pack(side=tk.LEFT)
        self.mission_category_var = tk.StringVar(value=self._cat_key_to_label["all"])
        self.mission_category_combo = ttk.Combobox(
            row_cat,
            textvariable=self.mission_category_var,
            values=[lbl for _k, lbl in self._mission_category_choices],
            state="readonly",
            width=25,
        )
        self.mission_category_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.mission_category_combo.bind("<<ComboboxSelected>>", self._on_mission_category_selected)

        row_mission = tk.Frame(tab_main, bg=_BG_CARD)
        row_mission.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            row_mission, text="Misi:", bg=_BG_CARD, fg=_FG_CYAN, font=("Segoe UI", 8, "bold"), width=8, anchor=tk.W
        ).pack(side=tk.LEFT)
        self._mode_label_to_key: dict[str, str] = {MISSION_MODE_LABELS[k]: k for k in MISSION_MODES}
        self._mode_key_to_label: dict[str, str] = {k: MISSION_MODE_LABELS[k] for k in MISSION_MODES}
        for cm in self._catalog_missions:
            self._mode_label_to_key[cm.dropdown_label] = cm.key
            self._mode_key_to_label[cm.key] = cm.dropdown_label
        for spec in self._custom_missions:
            self._mode_label_to_key[spec.label] = spec.key
            self._mode_key_to_label[spec.key] = spec.label
        mission_values = self._build_mission_dropdown_values("all")
        self.mission_var = tk.StringVar(
            value=self._mode_key_to_label.get(mission_mode, MISSION_MODE_LABELS["turkey_pumpkin"])
        )
        self.mission_combo = ttk.Combobox(
            row_mission,
            textvariable=self.mission_var,
            values=mission_values,
            state="readonly",
            width=25,
            height=18,
        )
        self.mission_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.mission_combo.bind("<<ComboboxSelected>>", self._on_mission_selected)

        # 1a-teach. Record & Learn button (no Antigravity required)
        row_teach = tk.Frame(tab_main, bg=_BG_CARD)
        row_teach.pack(fill=tk.X, pady=(0, 4))
        self.shadow_teach_btn = tk.Button(
            row_teach,
            text="",
            command=self._on_shadow_teach_clicked,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
        )
        self.shadow_teach_btn.pack(fill=tk.X)

        # 1b. Contextual Sub-Target (Thanksgiving 5 bosses OR Eudemon 10 monsters)
        self.row_subtarget = tk.Frame(tab_main, bg=_BG_CARD)
        self.subtarget_lbl = tk.Label(
            self.row_subtarget, text="Bos:", bg=_BG_CARD, fg=_FG_GOLD, font=("Segoe UI", 8, "bold"), width=8, anchor=tk.W
        )
        self.subtarget_lbl.pack(side=tk.LEFT)
        self._tg_label_to_key = {lbl: key for key, lbl, _t, _idx in THANKSGIVING_ENEMIES}
        self._tg_key_to_label = {key: lbl for key, lbl, _t, _idx in THANKSGIVING_ENEMIES}
        self._eud_label_to_key = {lbl: key for key, lbl, _t, _pg, _r in EUDEMON_MONSTERS}
        self._eud_key_to_label = {key: lbl for key, lbl, _t, _pg, _r in EUDEMON_MONSTERS}
        self.subtarget_var = tk.StringVar()
        self.subtarget_combo = ttk.Combobox(
            self.row_subtarget,
            textvariable=self.subtarget_var,
            state="readonly",
            width=30,
        )
        self.subtarget_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.subtarget_combo.bind("<<ComboboxSelected>>", self._on_subtarget_selected)

        # 1c. Kotak Battle (1x / 2x / 3x / ∞) + 3 Progress Boxes + Reset
        row_runs = tk.Frame(tab_main, bg=_BG_CARD)
        row_runs.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            row_runs, text="Battle:", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold"), width=8, anchor=tk.W
        ).pack(side=tk.LEFT)
        self.run_cap_btns: dict[int | None, tk.Button] = {}
        for cap_val, cap_lbl in ((1, "1x"), (2, "2x"), (3, "3x"), (None, "∞")):
            btn = tk.Button(
                row_runs,
                text=cap_lbl,
                command=(lambda v=cap_val: self._on_select_run_cap(v)),
                font=("Segoe UI", 7, "bold"),
                fg="#ffffff",
                relief=tk.FLAT,
                cursor="hand2",
                padx=5,
                pady=1,
            )
            btn.pack(side=tk.LEFT, padx=(0, 2))
            self.run_cap_btns[cap_val] = btn

        self.run_boxes: list[tk.Label] = []
        for idx in range(1, 4):
            box = tk.Label(
                row_runs,
                text=str(idx),
                bg=_BG_SUB,
                fg=_FG_MUTED,
                font=("Segoe UI", 7, "bold"),
                width=2,
                pady=1,
                relief=tk.SOLID,
                bd=1,
            )
            box.pack(side=tk.LEFT, padx=(3 if idx == 1 else 2, 0))
            self.run_boxes.append(box)

        tk.Button(
            row_runs,
            text="Reset",
            command=self._on_reset_runs_clicked,
            bg="#334155",
            activebackground="#475569",
            fg="#e2e8f0",
            font=("Segoe UI", 7, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=5,
            pady=1,
        ).pack(side=tk.RIGHT)

        # 2. Target Level (Auto-Stop)
        row_level = tk.Frame(tab_main, bg=_BG_CARD)
        row_level.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            row_level, text="Target Lv:", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold"), width=8, anchor=tk.W
        ).pack(side=tk.LEFT)
        level_choices = ["Tanpa Target"] + [f"Lv {lv}" for lv in range(45, 86)]
        self.target_lv_var = tk.StringVar(
            value=f"Lv {target_level}" if target_level is not None else "Tanpa Target"
        )
        self.target_lv_combo = ttk.Combobox(
            row_level, textvariable=self.target_lv_var, values=level_choices, state="normal", width=13
        )
        self.target_lv_combo.pack(side=tk.LEFT, padx=(0, 6))
        self.target_lv_combo.bind("<<ComboboxSelected>>", self._on_target_level_changed)
        self.target_lv_combo.bind("<Return>", self._on_target_level_changed)
        self.target_lv_combo.bind("<FocusOut>", self._on_target_level_changed)
        tk.Label(
            row_level, text="(Auto-Stop saat capai)", bg=_BG_CARD, fg=_FG_MUTED, font=("Segoe UI", 7)
        ).pack(side=tk.LEFT)

        # 3. Auto-Recruit ON/OFF + Smart/Manual + Scan + Teman 1/2
        row_rec_hdr = tk.Frame(tab_main, bg=_BG_CARD)
        row_rec_hdr.pack(fill=tk.X, pady=(0, 3))
        self.recruit_btn = tk.Button(
            row_rec_hdr,
            text="",
            command=self._on_toggle_recruit,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=5,
            pady=2,
            width=11,
        )
        self.recruit_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.recruit_mode_btn = tk.Button(
            row_rec_hdr,
            text="",
            command=self._on_toggle_recruit_mode,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=5,
            pady=2,
            width=17,
        )
        self.recruit_mode_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.scan_btn = tk.Button(
            row_rec_hdr,
            text="Scan",
            command=self._on_scan_friends_clicked,
            bg="#334155",
            activebackground="#475569",
            fg="#f8fafc",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
        )
        self.scan_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)

        default_choices = self._build_friend_dropdown_values()
        f1_init = PLACEHOLDER_F1 if require_friend_selection else (recruit_friends[0] if len(recruit_friends) >= 1 else PLACEHOLDER_F1)
        f2_init = PLACEHOLDER_F2 if require_friend_selection else (recruit_friends[1] if len(recruit_friends) >= 2 else PLACEHOLDER_F2)

        row_friends = tk.Frame(tab_main, bg=_BG_CARD)
        row_friends.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            row_friends, text="Teman:", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold"), width=8, anchor=tk.W
        ).pack(side=tk.LEFT)
        self.friend1_var = tk.StringVar(value=f1_init)
        self.friend1_combo = ttk.Combobox(
            row_friends, textvariable=self.friend1_var, values=default_choices, state="normal", width=12
        )
        self.friend1_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.friend1_combo.bind("<<ComboboxSelected>>", self._on_friends_changed)
        self.friend1_combo.bind("<Return>", self._on_friends_changed)
        self.friend1_combo.bind("<FocusOut>", self._on_friends_changed)

        self.friend2_var = tk.StringVar(value=f2_init)
        self.friend2_combo = ttk.Combobox(
            row_friends, textvariable=self.friend2_var, values=default_choices, state="normal", width=12
        )
        self.friend2_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.friend2_combo.bind("<<ComboboxSelected>>", self._on_friends_changed)
        self.friend2_combo.bind("<Return>", self._on_friends_changed)
        self.friend2_combo.bind("<FocusOut>", self._on_friends_changed)

        # 4. Attack / Skill Mode (SCRIPT vs MANUAL Slot 1-8 vs UNIVERSAL 8 Basic + 3 Talent)
        row_atk_hdr = tk.Frame(tab_main, bg=_BG_CARD)
        row_atk_hdr.pack(fill=tk.X, pady=(0, 3))
        self.attack_mode_btn = tk.Button(
            row_atk_hdr,
            text="",
            command=self._on_cycle_attack_mode,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
            width=34,
        )
        self.attack_mode_btn.pack(fill=tk.X)

        # Attack contextual detail container (SCRIPT preset vs MANUAL vs UNIVERSAL)
        self.atk_detail_holder = tk.Frame(tab_main, bg=_BG_CARD)
        self.atk_detail_holder.pack(fill=tk.X)

        # Script Preset (.md) selector + Edit Script button
        self.row_atk_script = tk.Frame(self.atk_detail_holder, bg=_BG_CARD)
        tk.Label(
            self.row_atk_script, text="Script:", bg=_BG_CARD, fg=_FG_CYAN, font=("Segoe UI", 8, "bold"), width=8, anchor=tk.W
        ).pack(side=tk.LEFT)
        script_choices = list_combat_scripts(self.combat_scripts_dir) or [self.combat_script_file]
        if self.combat_script_file not in script_choices:
            script_choices.insert(0, self.combat_script_file)
        self.script_var = tk.StringVar(value=self.combat_script_file)
        self.script_combo = ttk.Combobox(
            self.row_atk_script, textvariable=self.script_var, values=script_choices, state="readonly", width=18
        )
        self.script_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.script_combo.bind("<<ComboboxSelected>>", self._on_script_selected)
        self.edit_script_btn = tk.Button(
            self.row_atk_script,
            text="Edit Script",
            command=self._open_script_editor,
            bg="#0284c7",
            activebackground="#0369a1",
            fg="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=7,
            pady=1,
        )
        self.edit_script_btn.pack(side=tk.RIGHT)

        # Manual 8-Step row (By Slot 1-8 / Talent / Special Class / Weapon / Charge OR By Nama Jutsu)
        self.row_atk_manual = tk.Frame(self.atk_detail_holder, bg=_BG_CARD)
        self._manual_slot_choices: list[tuple[str, str]] = [
            (k, MANUAL_ATTACK_LABELS[k]) for k in MANUAL_ATTACK_OPTIONS
        ]
        self._manual_name_choices: list[tuple[str, str]] = []
        self._atk_label_to_key: dict[str, str] = {}
        self._atk_key_to_label: dict[str, str] = {}
        self._manual_name_labels: list[str] = []
        self._rebuild_manual_choices()

        row_man_hdr = tk.Frame(self.row_atk_manual, bg=_BG_CARD)
        row_man_hdr.pack(fill=tk.X, pady=(0, 3))
        self.manual_mode_btn = tk.Button(
            row_man_hdr,
            text="",
            command=self._on_toggle_manual_attack_mode,
            bg="#1d4ed8",
            activebackground="#1e40af",
            fg="#ffffff",
            font=("Segoe UI", 7, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=1,
        )
        self.manual_mode_btn.pack(side=tk.LEFT)
        tk.Button(
            row_man_hdr,
            text="Reset Auto",
            command=self._on_reset_manual_attack,
            bg="#334155",
            activebackground="#475569",
            fg="#e2e8f0",
            font=("Segoe UI", 7, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=5,
            pady=1,
        ).pack(side=tk.LEFT, padx=(4, 0))
        tk.Label(
            row_man_hdr,
            text="Kosong = Auto AI",
            bg=_BG_CARD,
            fg=_FG_MUTED,
            font=("Segoe UI", 7),
        ).pack(side=tk.RIGHT)

        grid_man = tk.Frame(self.row_atk_manual, bg=_BG_CARD)
        grid_man.pack(fill=tk.X)
        grid_man.columnconfigure(1, weight=1)
        grid_man.columnconfigure(3, weight=1)
        self.atk_vars: list[tk.StringVar] = []
        self.atk_combos: list[ttk.Combobox] = []
        init_choices = self._active_manual_display_values()
        for idx in range(MANUAL_ATTACK_MAX_STEPS):
            r = idx // 2
            c = (idx % 2) * 2
            tk.Label(
                grid_man,
                text=f"{idx + 1}.",
                bg=_BG_CARD,
                fg=_FG_MUTED,
                font=("Segoe UI", 7, "bold"),
                width=2,
                anchor=tk.E,
            ).grid(row=r, column=c, sticky="e", padx=(0 if c == 0 else 4, 2), pady=1)
            init_tok = self.manual_attack_order[idx] if idx < len(self.manual_attack_order) else "auto"
            var = tk.StringVar(value=self._manual_token_to_display(init_tok))
            combo = ttk.Combobox(
                grid_man,
                textvariable=var,
                values=init_choices,
                state=("normal" if self.manual_attack_mode == "name" else "readonly"),
                width=13,
            )
            combo.grid(row=r, column=c + 1, sticky="ew", pady=1)
            combo.bind("<<ComboboxSelected>>", self._on_manual_attack_changed)
            combo.bind("<Return>", self._on_manual_attack_changed)
            combo.bind("<FocusOut>", self._on_manual_attack_changed)
            combo.bind("<KeyRelease>", lambda ev, cb=combo, v=var: self._on_manual_combo_keyrelease(cb, v, ev))
            self.atk_vars.append(var)
            self.atk_combos.append(combo)

        # Universal 8 Jutsu (AT1-AT8 / Attack Biasa) + Random / Talent / HP-CP Smart checkboxes
        self.row_atk_universal = tk.Frame(self.atk_detail_holder, bg=_BG_CARD)
        self._univ_j_label_to_code = {lbl: code for code, lbl in UNIVERSAL_JUTSU_CHOICES}
        self._univ_j_code_to_label = {code: lbl for code, lbl in UNIVERSAL_JUTSU_CHOICES}
        j_labels = [lbl for _code, lbl in UNIVERSAL_JUTSU_CHOICES]

        row_univ_j = tk.Frame(self.row_atk_universal, bg=_BG_CARD)
        row_univ_j.pack(fill=tk.X, pady=(0, 3))
        self.univ_use_jutsu_var = tk.BooleanVar(value=self.universal_use_jutsu)
        tk.Checkbutton(
            row_univ_j,
            text="Jutsu:",
            variable=self.univ_use_jutsu_var,
            command=self._on_universal_combat_changed,
            bg=_BG_CARD,
            fg=_FG_CYAN,
            selectcolor=_BG_SUB,
            activebackground=_BG_CARD,
            activeforeground=_FG_CYAN,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            width=7,
            anchor=tk.W,
        ).pack(side=tk.LEFT)
        self.univ_j_vars: list[tk.StringVar] = []
        self.univ_j_combos: list[ttk.Combobox] = []
        for idx in range(3):
            code = self.universal_jutsu_priority[idx]
            var = tk.StringVar(
                value=self._univ_j_code_to_label.get(
                    code, self._univ_j_code_to_label.get("B_ANY", "Auto (AT1-AT8)")
                )
            )
            combo = ttk.Combobox(
                row_univ_j, textvariable=var, values=j_labels, state="readonly", width=7
            )
            combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2 if idx > 0 else 0, 0))
            combo.bind("<<ComboboxSelected>>", self._on_universal_combat_changed)
            self.univ_j_vars.append(var)
            self.univ_j_combos.append(combo)

        row_univ_opts = tk.Frame(self.row_atk_universal, bg=_BG_CARD)
        row_univ_opts.pack(fill=tk.X)
        self.univ_random_var = tk.BooleanVar(value=self.remaining_skills_random)
        self.univ_use_talent_var = tk.BooleanVar(value=self.universal_use_talent)
        self.univ_hpcp_var = tk.BooleanVar(value=self.smart_hp_cp_awareness)
        for text_lbl, bvar in (
            ("Random", self.univ_random_var),
            ("Talent", self.univ_use_talent_var),
            ("HP/CP Smart", self.univ_hpcp_var),
        ):
            tk.Checkbutton(
                row_univ_opts,
                text=text_lbl,
                variable=bvar,
                command=self._on_universal_combat_changed,
                bg=_BG_CARD,
                fg=_FG_PRIMARY,
                selectcolor=_BG_SUB,
                activebackground=_BG_CARD,
                activeforeground=_FG_PRIMARY,
                font=("Segoe UI", 7, "bold"),
                cursor="hand2",
            ).pack(side=tk.LEFT, padx=(0, 6))

        # Smart AI (ML: HP, CP, Cooldown, Damage, Effect + Multi-Enemy Target Selection)
        self.row_atk_smart_ai = tk.Frame(self.atk_detail_holder, bg=_BG_CARD)
        self._ai_tgt_label_to_code = {lbl: code for code, lbl in AI_TARGET_PRIORITY_CHOICES}
        self._ai_tgt_code_to_label = {code: lbl for code, lbl in AI_TARGET_PRIORITY_CHOICES}

        row_ai_tgt = tk.Frame(self.row_atk_smart_ai, bg=_BG_CARD)
        row_ai_tgt.pack(fill=tk.X, pady=(0, 3))
        tk.Label(
            row_ai_tgt, text="Target AI:", bg=_BG_CARD, fg="#c084fc", font=("Segoe UI", 8, "bold"), width=8, anchor=tk.W
        ).pack(side=tk.LEFT)
        self.ai_target_var = tk.StringVar(
            value=self._ai_tgt_code_to_label.get(self.ai_target_priority, "Smart AI (Otomatis)")
        )
        self.ai_target_combo = ttk.Combobox(
            row_ai_tgt,
            textvariable=self.ai_target_var,
            values=[lbl for _c, lbl in AI_TARGET_PRIORITY_CHOICES],
            state="readonly",
            width=22,
        )
        self.ai_target_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.ai_target_combo.bind("<<ComboboxSelected>>", self._on_universal_combat_changed)

        row_ai_opts = tk.Frame(self.row_atk_smart_ai, bg=_BG_CARD)
        row_ai_opts.pack(fill=tk.X)
        for text_lbl, bvar in (
            ("Talent", self.univ_use_talent_var),
            ("Auto Charge CP", self.univ_hpcp_var),
        ):
            tk.Checkbutton(
                row_ai_opts,
                text=text_lbl,
                variable=bvar,
                command=self._on_universal_combat_changed,
                bg=_BG_CARD,
                fg=_FG_PRIMARY,
                selectcolor=_BG_SUB,
                activebackground=_BG_CARD,
                activeforeground=_FG_PRIMARY,
                font=("Segoe UI", 7, "bold"),
                cursor="hand2",
            ).pack(side=tk.LEFT, padx=(0, 4))
        tk.Label(
            row_ai_opts, text="(ML: HP/CP/CD/DMG/Efek)", bg=_BG_CARD, fg=_FG_MUTED, font=("Segoe UI", 7)
        ).pack(side=tk.RIGHT)

        # 5. Monitor Browser & Maximized
        row_mon = tk.Frame(tab_main, bg=_BG_CARD)
        row_mon.pack(fill=tk.X, pady=(4, 0))
        tk.Label(
            row_mon, text="Monitor:", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold"), width=8, anchor=tk.W
        ).pack(side=tk.LEFT)
        mon_labels = [lbl for _idx, lbl in self._monitor_choices]
        self.monitor_var = tk.StringVar(value=mon_labels[self._selected_monitor_index])
        self.monitor_combo = ttk.Combobox(
            row_mon, textvariable=self.monitor_var, values=mon_labels, state="readonly", width=21
        )
        self.monitor_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.monitor_combo.bind("<<ComboboxSelected>>", self._on_monitor_changed)

        self.max_browser_var = tk.BooleanVar(value=self._browser_maximized)
        tk.Checkbutton(
            row_mon,
            text="Max",
            variable=self.max_browser_var,
            command=self._on_monitor_changed,
            bg=_BG_CARD,
            fg=_FG_CYAN,
            selectcolor=_BG_SUB,
            activebackground=_BG_CARD,
            activeforeground=_FG_CYAN,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        ).pack(side=tk.RIGHT)
        if self.on_fit_browser is not None:
            tk.Button(
                row_mon,
                text="Fit",
                command=self._on_fit_browser_clicked,
                bg="#2563EB",
                fg="#FFFFFF",
                activebackground="#1D4ED8",
                activeforeground="#FFFFFF",
                relief=tk.FLAT,
                font=("Segoe UI", 7, "bold"),
                padx=5,
                pady=1,
                cursor="hand2",
            ).pack(side=tk.RIGHT, padx=(0, 3))

        # ==================== TAB 2: AKUN & OTOMASI ====================
        # Auto-Login + Riwayat + Show/Hide Password + Simpan
        row_login1 = tk.Frame(tab_auto, bg=_BG_CARD)
        row_login1.pack(fill=tk.X, pady=(0, 4))
        self.login_btn = tk.Button(
            row_login1,
            text="",
            command=self._on_toggle_auto_login,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=4,
            pady=2,
            width=9,
        )
        self.login_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.login_user_var = tk.StringVar(value=self.login_username)
        self.login_user_combo = ttk.Combobox(
            row_login1,
            textvariable=self.login_user_var,
            values=[item["username"] for item in self.login_history],
            state="normal",
            width=10,
        )
        self.login_user_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.login_user_combo.bind("<<ComboboxSelected>>", self._on_login_history_selected)

        self.login_pass_var = tk.StringVar(value=self.login_password)
        self.login_pass_entry = ttk.Entry(row_login1, textvariable=self.login_pass_var, show="*", width=9)
        self.login_pass_entry.pack(side=tk.LEFT, padx=(0, 2))
        self.login_pass_entry.bind("<Return>", self._on_save_login_clicked)

        self.eye_btn = tk.Button(
            row_login1,
            text="👁",
            command=self._on_toggle_password_visibility,
            bg=_BG_SUB,
            activebackground="#243456",
            fg=_FG_PRIMARY,
            font=("Segoe UI", 7),
            relief=tk.FLAT,
            cursor="hand2",
            padx=3,
            pady=1,
        )
        self.eye_btn.pack(side=tk.LEFT, padx=(0, 4))

        tk.Button(
            row_login1,
            text="Simpan",
            command=self._on_save_login_clicked,
            bg="#16a34a",
            activebackground="#15803d",
            fg="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
        ).pack(side=tk.RIGHT)

        # Character Slot 1-6 selector
        row_char = tk.Frame(tab_auto, bg=_BG_CARD)
        row_char.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            row_char, text="Slot Char:", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold"), width=9, anchor=tk.W
        ).pack(side=tk.LEFT)
        self._char_choices: list[tuple[int, str]] = [
            (1, "1 · Kiri Atas"),
            (2, "2 · Kanan Atas"),
            (3, "3 · Kiri Tengah"),
            (4, "4 · Kanan Tengah"),
            (5, "5 · Kiri Bawah"),
            (6, "6 · Kanan Bawah"),
        ]
        self._char_label_to_slot = {lbl: num for num, lbl in self._char_choices}
        self._char_slot_to_label = {num: lbl for num, lbl in self._char_choices}
        self.char_slot_var = tk.StringVar(value=self._char_slot_to_label[self._character_slot])
        self.char_slot_combo = ttk.Combobox(
            row_char,
            textvariable=self.char_slot_var,
            values=[lbl for _n, lbl in self._char_choices],
            state="readonly",
            width=22,
        )
        self.char_slot_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.char_slot_combo.bind("<<ComboboxSelected>>", self._on_char_slot_selected)

        # Auto-Refresh, Auto-Stop, Stuck Recovery, Auto-Shutdown
        row_auto = tk.Frame(tab_auto, bg=_BG_CARD)
        row_auto.pack(fill=tk.X, pady=(0, 4))
        tk.Label(row_auto, text="Ref(m):", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT)
        self.refresh_min_var = tk.StringVar(value=str(int(round(self.auto_refresh_minutes))))
        self.refresh_spin = ttk.Spinbox(
            row_auto, from_=0, to=720, width=4, textvariable=self.refresh_min_var, command=self._on_automation_changed
        )
        self.refresh_spin.pack(side=tk.LEFT, padx=(2, 6))
        self.refresh_spin.bind("<Return>", self._on_automation_changed)
        self.refresh_spin.bind("<FocusOut>", self._on_automation_changed)

        tk.Label(row_auto, text="Stop(m):", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT)
        init_stop_m = int(round(self.max_session_minutes)) if (self.max_session_minutes and self.max_session_minutes > 0) else 0
        self.session_min_var = tk.StringVar(value=str(init_stop_m))
        self.session_spin = ttk.Spinbox(
            row_auto, from_=0, to=1440, width=4, textvariable=self.session_min_var, command=self._on_automation_changed
        )
        self.session_spin.pack(side=tk.LEFT, padx=(2, 6))
        self.session_spin.bind("<Return>", self._on_automation_changed)
        self.session_spin.bind("<FocusOut>", self._on_automation_changed)

        tk.Label(row_auto, text="Stuck(d):", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT)
        self.recover_sec_var = tk.StringVar(value=str(int(round(self.auto_recover_stuck_seconds))))
        self.recover_spin = ttk.Spinbox(
            row_auto, from_=0, to=600, width=4, textvariable=self.recover_sec_var, command=self._on_automation_changed
        )
        self.recover_spin.pack(side=tk.LEFT, padx=(2, 0))
        self.recover_spin.bind("<Return>", self._on_automation_changed)
        self.recover_spin.bind("<FocusOut>", self._on_automation_changed)

        # Auto-Switch Misi by Level
        row_sw = tk.Frame(tab_auto, bg=_BG_CARD)
        row_sw.pack(fill=tk.X, pady=(0, 4))
        self.switch_btn = tk.Button(
            row_sw,
            text="",
            command=self._on_toggle_auto_switch,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=5,
            pady=2,
            width=10,
        )
        self.switch_btn.pack(side=tk.LEFT, padx=(0, 4))
        tk.Label(row_sw, text="Lv", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self.switch_lv_var = tk.StringVar(value=str(self.auto_switch_at_level))
        self.switch_lv_spin = ttk.Spinbox(
            row_sw, from_=45, to=95, width=3, textvariable=self.switch_lv_var, command=self._on_auto_switch_changed
        )
        self.switch_lv_spin.pack(side=tk.LEFT, padx=(2, 4))
        self.switch_lv_spin.bind("<Return>", self._on_auto_switch_changed)
        self.switch_lv_spin.bind("<FocusOut>", self._on_auto_switch_changed)

        tk.Label(row_sw, text="→", bg=_BG_CARD, fg=_FG_CYAN, font=("Segoe UI", 8, "bold")).pack(
            side=tk.LEFT, padx=(0, 3)
        )

        self.switch_mission_var = tk.StringVar(
            value=self._mode_key_to_label.get(
                self.auto_switch_to_mission,
                MISSION_MODE_LABELS.get(self.auto_switch_to_mission, MISSION_MODE_LABELS["assassins_plot"]),
            )
        )
        self.switch_mission_combo = ttk.Combobox(
            row_sw,
            textvariable=self.switch_mission_var,
            values=self._build_mission_dropdown_values("all"),
            state="readonly",
            width=20,
        )
        self.switch_mission_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.switch_mission_combo.bind("<<ComboboxSelected>>", self._on_auto_switch_changed)

        # Crop+Hemat & Auto-Shutdown PC
        row_power = tk.Frame(tab_auto, bg=_BG_CARD)
        row_power.pack(fill=tk.X, pady=(2, 0))
        self.crop_opt_btn = tk.Button(
            row_power,
            text="",
            command=self._on_toggle_resource_clicked,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
            width=18,
        )
        self.crop_opt_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.shutdown_btn = tk.Button(
            row_power,
            text="",
            command=self._on_shutdown_btn_clicked,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
            width=18,
        )
        self.shutdown_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # Career Auto-Pilot, Multi-Char Fleet Slots & Hive-Mind Sync
        row_ein = tk.Frame(tab_auto, bg=_BG_CARD)
        row_ein.pack(fill=tk.X, pady=(4, 0))
        self.autopilot_btn = tk.Button(
            row_ein,
            text="",
            command=self._on_toggle_autopilot_clicked,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=5,
            pady=2,
            width=12,
        )
        self.autopilot_btn.pack(side=tk.LEFT, padx=(0, 4))
        tk.Label(row_ein, text="Fleet:", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self.fleet_var = tk.StringVar(value=",".join(str(s) for s in self.fleet_char_slots))
        self.fleet_entry = ttk.Entry(row_ein, textvariable=self.fleet_var, width=8)
        self.fleet_entry.pack(side=tk.LEFT, padx=(2, 3))
        self.fleet_entry.bind("<Return>", self._on_fleet_saved)
        tk.Button(
            row_ein,
            text="Set",
            command=self._on_fleet_saved,
            bg="#0284c7",
            activebackground="#0369a1",
            fg="#ffffff",
            font=("Segoe UI", 7, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=5,
            pady=2,
        ).pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(
            row_ein,
            text="🧠 Sync Hive",
            command=self._on_sync_hive_clicked,
            bg="#7c3aed",
            activebackground="#6d28d9",
            fg="#ffffff",
            font=("Segoe UI", 7, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
        ).pack(side=tk.RIGHT)

        # One-click Debug Bundle & Visual Calibration Check
        row_ein2 = tk.Frame(tab_auto, bg=_BG_CARD)
        row_ein2.pack(fill=tk.X, pady=(4, 0))
        tk.Button(
            row_ein2,
            text="📦 Debug Zip (Tanpa Password)",
            command=self._on_export_debug_clicked,
            bg="#0369a1",
            activebackground="#075985",
            fg="#ffffff",
            font=("Segoe UI", 7, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            row_ein2,
            text="📐 Cek Kalibrasi Layar",
            command=self._on_show_calibration_clicked,
            bg="#0f766e",
            activebackground="#115e59",
            fg="#ffffff",
            font=("Segoe UI", 7, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # ==================== TAB 3: DISCORD ====================
        row_wh = tk.Frame(tab_discord, bg=_BG_CARD)
        row_wh.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            row_wh, text="Webhook:", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold"), width=9, anchor=tk.W
        ).pack(side=tk.LEFT)
        self.webhook_var = tk.StringVar(value=discord_webhook_url)
        self.webhook_entry = ttk.Entry(row_wh, textvariable=self.webhook_var, width=28)
        self.webhook_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.webhook_entry.bind("<Return>", self._on_webhook_changed)
        self.webhook_entry.bind("<FocusOut>", self._on_webhook_changed)

        row_wh2 = tk.Frame(tab_discord, bg=_BG_CARD)
        row_wh2.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            row_wh2, text="Interval:", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold"), width=9, anchor=tk.W
        ).pack(side=tk.LEFT)
        init_min = int(round(discord_report_minutes)) if discord_report_minutes > 0 else 0
        self.report_min_var = tk.StringVar(value=str(init_min))
        self.report_min_spin = ttk.Spinbox(
            row_wh2, from_=0, to=180, width=5, textvariable=self.report_min_var, command=self._on_webhook_changed
        )
        self.report_min_spin.pack(side=tk.LEFT)
        self.report_min_spin.bind("<Return>", self._on_webhook_changed)
        self.report_min_spin.bind("<FocusOut>", self._on_webhook_changed)
        tk.Label(row_wh2, text="menit (0=OFF)", bg=_BG_CARD, fg=_FG_MUTED, font=("Segoe UI", 8)).pack(
            side=tk.LEFT, padx=(4, 8)
        )
        tk.Button(
            row_wh2,
            text="Test Webhook",
            command=self._on_test_webhook_clicked,
            bg="#4f46e5",
            activebackground="#4338ca",
            fg="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=8,
            pady=2,
        ).pack(side=tk.RIGHT)

        row_bot = tk.Frame(tab_discord, bg=_BG_CARD)
        row_bot.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            row_bot, text="Bot Token:", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold"), width=9, anchor=tk.W
        ).pack(side=tk.LEFT)
        self.bot_token_var = tk.StringVar(value=discord_bot_token)
        self.bot_token_entry = ttk.Entry(row_bot, textvariable=self.bot_token_var, show="*", width=26)
        self.bot_token_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.bot_token_entry.bind("<Return>", self._on_discord_bot_changed)
        self.bot_token_entry.bind("<FocusOut>", self._on_discord_bot_changed)

        row_ch = tk.Frame(tab_discord, bg=_BG_CARD)
        row_ch.pack(fill=tk.X, pady=(0, 2))
        tk.Label(
            row_ch, text="Channel:", bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold"), width=9, anchor=tk.W
        ).pack(side=tk.LEFT)
        self.bot_channel_var = tk.StringVar(value=discord_channel_id)
        self.bot_channel_entry = ttk.Entry(row_ch, textvariable=self.bot_channel_var, width=26)
        self.bot_channel_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.bot_channel_entry.bind("<Return>", self._on_discord_bot_changed)
        self.bot_channel_entry.bind("<FocusOut>", self._on_discord_bot_changed)

        self.controller.add_listener(lambda _a, _s: self._schedule_refresh())
        self._refresh_ui()
        self._fit_window_to_screen()

    def _fit_window_to_screen(self) -> None:
        """Clamp HUD height & coordinates inside the visible screen so laptops (768p) never clip controls."""
        try:
            self.root.update_idletasks()
            req_w = max(390, self.root.winfo_reqwidth())
            inner_h = self._body_inner.winfo_reqheight()
            non_body_h = (
                self.root.winfo_reqheight() - self._body_canvas.winfo_reqheight()
            )
            desired_h = max(360, non_body_h + inner_h + 6)
            screen_w = max(800, self.root.winfo_screenwidth())
            screen_h = max(600, self.root.winfo_screenheight())
            max_h = max(440, screen_h - 68)
            final_h = min(desired_h, max_h)
            canvas_h = max(160, final_h - max(120, non_body_h))
            self._body_canvas.configure(width=max(360, self._body_inner.winfo_reqwidth()), height=canvas_h)
            self.root.update_idletasks()

            cur_x = self.root.winfo_x()
            cur_y = self.root.winfo_y()
            safe_x = cur_x if cur_x >= screen_w else max(8, min(cur_x, max(8, screen_w - req_w - 16)))
            safe_y = max(8, min(cur_y, max(8, screen_h - final_h - 48)))
            self.root.geometry(f"{req_w}x{final_h}+{safe_x}+{safe_y}")
        except tk.TclError:
            pass

    def _configure_ttk_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Nshub.TNotebook", background=_BG_ROOT, borderwidth=0)
        style.configure(
            "Nshub.TNotebook.Tab",
            background=_BG_SUB,
            foreground=_FG_MUTED,
            padding=(6, 3),
            font=("Segoe UI", 8, "bold"),
        )
        style.map(
            "Nshub.TNotebook.Tab",
            background=[("selected", _BG_CARD)],
            foreground=[("selected", _FG_GOLD)],
        )

    def _build_friend_dropdown_values(self) -> list[str]:
        if self._eligible_cards:
            return [c.dropdown_label for c in self._eligible_cards]
        return ["Wyz", "emdiphi", "Mr.DNG", "siim"]

    def _selected_friend_pair(self) -> tuple[str, ...]:
        raw1 = strip_level_suffix(self.friend1_var.get())
        raw2 = strip_level_suffix(self.friend2_var.get())
        out: list[str] = []
        for raw, ph in ((raw1, PLACEHOLDER_F1), (raw2, PLACEHOLDER_F2)):
            if not raw or raw == ph or raw.startswith("--"):
                continue
            if raw.lower() not in {x.lower() for x in out}:
                out.append(raw)
        return tuple(out)

    def _validate_before_start(self) -> bool:
        self._error_msg = ""
        if self.auto_recruit_friends and self.recruit_mode == "manual":
            pair = self._selected_friend_pair()
            self.recruit_friends = pair
            if self.on_change_friends is not None:
                self.on_change_friends(pair)
        return True

    def _on_toggle(self) -> None:
        if not self.controller.is_active:
            if not self._validate_before_start():
                return
        self.controller.toggle(source="HUD")

    def _mission_entry_category(self, key: str) -> str:
        if key == "turkey_pumpkin":
            return "event"
        if key == "daily_tp_routine":
            return "tp"
        if key in ("hunting_house", "eudemon_garden"):
            return "daily"
        if key in ("senior_tutor_weight", "senior_tutor_red_orb", "senior_tutor_pipe"):
            return "special"
        if key in ("rock_village", "blacksmith_trouble", "assassins_plot", "fierce_cats", "save_the_temple", "the_legendary_weapon"):
            return "grade_a"
        for cm in self._catalog_missions:
            if cm.key == key:
                return cm.category
        for spec in self._custom_missions:
            if spec.key == key:
                return "daily" if spec.category == "hunting_house" else spec.category
        return "grade_a"

    def _on_mission_category_selected(self, _event: tk.Event | None = None) -> None:
        cat_key = self._cat_label_to_key.get(self.mission_category_var.get(), "all")
        vals = self._build_mission_dropdown_values(cat_key)
        self.mission_combo.configure(values=vals)
        if vals and self.mission_var.get() not in vals:
            self.mission_var.set(vals[0])
            self._on_mission_selected()

    def _on_mission_selected(self, _event: tk.Event | None = None) -> None:
        label = self.mission_var.get()
        mode = self._mode_label_to_key.get(label, "turkey_pumpkin")
        if mode != self.mission_mode:
            self.mission_mode = mode
            if self.on_toggle_mission is not None:
                self.on_toggle_mission(mode)
            self._refresh_ui()

    def _on_subtarget_selected(self, _event: tk.Event | None = None) -> None:
        lbl = self.subtarget_var.get()
        if self.mission_mode == "turkey_pumpkin":
            key = self._tg_label_to_key.get(lbl)
            if key and key != self.thanksgiving_enemy:
                self.thanksgiving_enemy = key
                if self.on_select_thanksgiving_enemy is not None:
                    self.on_select_thanksgiving_enemy(key)
        elif self.mission_mode == "eudemon_garden":
            key = self._eud_label_to_key.get(lbl)
            if key and key != self.eudemon_monster:
                self.eudemon_monster = key
                if self.on_select_eudemon_monster is not None:
                    self.on_select_eudemon_monster(key)
        self._refresh_ui()

    def _on_select_run_cap(self, cap_val: int | None) -> None:
        self.max_runs = cap_val
        if self.on_select_max_runs is not None:
            self.on_select_max_runs(cap_val)
        self._refresh_ui()

    def _on_reset_runs_clicked(self) -> None:
        self._last_runs = 0
        if self.on_reset_runs is not None:
            self.on_reset_runs()
        self._refresh_ui()

    def _on_monitor_changed(self, _event: tk.Event | None = None) -> None:
        lbl = self.monitor_var.get()
        idx = next((i for i, text in self._monitor_choices if text == lbl), self._selected_monitor_index)
        self._selected_monitor_index = idx
        self._browser_maximized = bool(self.max_browser_var.get())
        if self.on_select_monitor is not None:
            self.on_select_monitor(idx, self._browser_maximized)
        self._refresh_ui()

    def _on_fit_browser_clicked(self) -> None:
        if self.on_fit_browser is None:
            return
        self.append_log("Menyesuaikan zoom & ukuran game agar Fit ke layar...")

        def _worker() -> None:
            try:
                msg = self.on_fit_browser()
            except Exception as exc:
                msg = f"Fit gagal: {exc}"
            if msg:
                self.append_log(msg)

        threading.Thread(target=_worker, name="FitBrowserThread", daemon=True).start()

    def _on_char_slot_selected(self, _event: tk.Event | None = None) -> None:
        slot = self._char_label_to_slot.get(self.char_slot_var.get(), self._character_slot)
        self._character_slot = min(6, max(1, int(slot)))
        if self.on_select_character_slot is not None:
            self.on_select_character_slot(self._character_slot)
        self._refresh_ui()

    def _on_toggle_password_visibility(self) -> None:
        self._password_visible = not self._password_visible
        self.login_pass_entry.configure(show="" if self._password_visible else "*")
        self.eye_btn.configure(text="🙈" if self._password_visible else "👁")

    def _on_toggle_recruit(self) -> None:
        self.auto_recruit_friends = not self.auto_recruit_friends
        if not self.auto_recruit_friends:
            self._error_msg = ""
        if self.on_toggle_recruit is not None:
            self.on_toggle_recruit(self.auto_recruit_friends)
        self._refresh_ui()

    def _on_toggle_recruit_mode(self) -> None:
        self.recruit_mode = "manual" if self.recruit_mode == "smart" else "smart"
        self._error_msg = ""
        if self.on_toggle_recruit_mode is not None:
            self.on_toggle_recruit_mode(self.recruit_mode)
        self._refresh_ui()

    def _on_friends_changed(self, _event: tk.Event | None = None) -> None:
        pair = self._selected_friend_pair()
        self._error_msg = ""
        self.recruit_friends = pair
        if self.on_change_friends is not None:
            self.on_change_friends(pair)
        self._refresh_ui()

    def _on_scan_friends_clicked(self) -> None:
        if self.on_scan_friends is None:
            return
        try:
            my_lv, eligible = self.on_scan_friends()
        except Exception:
            self._error_msg = "Gagal scan layar. Pastikan game berada di Main Menu desa."
            self._refresh_ui()
            return
        self.update_eligible_friends(eligible, my_level=my_lv)

    def update_eligible_friends(
        self,
        eligible: list[FriendCard],
        *,
        my_level: int | None = None,
    ) -> None:
        self._eligible_cards = list(eligible)
        vals = self._build_friend_dropdown_values()
        self.friend1_combo.configure(values=vals)
        self.friend2_combo.configure(values=vals)
        if eligible:
            lv_txt = f"Lv <= {my_level}" if my_level is not None else "terdeteksi"
            self._error_msg = ""
            if any(c.name.startswith("Teman #") for c in eligible):
                self._last_action = (
                    f"Ditemukan {len(eligible)} teman ({lv_txt}) — Refresh game (F5) sekali lalu Scan lagi "
                    "agar nama 100% dari AMF!"
                )
            else:
                self._last_action = f"Ditemukan {len(eligible)} teman ({lv_txt})"
        else:
            self._error_msg = "Tidak ada teman Lv <= levelmu terlihat di bar bawah."
        self._refresh_ui()

    def _on_target_level_changed(self, _event: tk.Event | None = None) -> None:
        raw = self.target_lv_var.get().strip()
        digits = "".join(ch for ch in raw if ch.isdigit())
        new_lv: int | None = int(digits) if digits else None
        if new_lv is not None and (new_lv < 2 or new_lv > 100):
            new_lv = None
        if new_lv != self.target_level:
            self.target_level = new_lv
            self._progress.target_level = new_lv
            if self.on_change_target_level is not None:
                self.on_change_target_level(new_lv)
            self._refresh_ui()

    def _on_webhook_changed(self, _event: tk.Event | None = None) -> None:
        url = self.webhook_var.get().strip()
        raw_min = self.report_min_var.get().strip()
        try:
            mins = max(0.0, float(raw_min)) if raw_min else 0.0
        except ValueError:
            mins = self.discord_report_minutes
        if url != self.discord_webhook_url or abs(mins - self.discord_report_minutes) > 1e-6:
            self.discord_webhook_url = url
            self.discord_report_minutes = mins
            if self.on_change_webhook is not None:
                self.on_change_webhook(url, mins)

    def _on_test_webhook_clicked(self) -> None:
        self._on_webhook_changed()
        url = self.webhook_var.get().strip()
        if not url:
            self._error_msg = "Masukkan link Discord Webhook dulu sebelum Test Webhook!"
            self._refresh_ui()
            return
        self._error_msg = ""
        self._refresh_ui()
        if self.on_test_webhook is not None:
            self.on_test_webhook(url)

    def _on_automation_changed(self, _event: tk.Event | None = None) -> None:
        try:
            ref_min = max(0.0, float(self.refresh_min_var.get().strip() or "0"))
        except ValueError:
            ref_min = self.auto_refresh_minutes
        try:
            raw_stop = float(self.session_min_var.get().strip() or "0")
            stop_min: float | None = raw_stop if raw_stop > 0 else None
        except ValueError:
            stop_min = self.max_session_minutes
        try:
            stuck_sec = max(0.0, float(self.recover_sec_var.get().strip() or "0"))
        except ValueError:
            stuck_sec = self.auto_recover_stuck_seconds

        self.auto_refresh_minutes = ref_min
        self.max_session_minutes = stop_min
        self.auto_recover_stuck_seconds = stuck_sec
        if self.on_change_automation is not None:
            self.on_change_automation(ref_min, stop_min, stuck_sec)
        self._refresh_ui()

    def _on_toggle_auto_switch(self) -> None:
        self.auto_switch_mission_enabled = not self.auto_switch_mission_enabled
        self._on_auto_switch_changed()

    def _on_auto_switch_changed(self, _event: tk.Event | None = None) -> None:
        try:
            lv = max(1, min(100, int(self.switch_lv_var.get().strip() or str(self.auto_switch_at_level))))
        except ValueError:
            lv = self.auto_switch_at_level
        label = self.switch_mission_var.get()
        target_mode = self._mode_label_to_key.get(label, self.auto_switch_to_mission)
        self.auto_switch_at_level = lv
        self.auto_switch_to_mission = target_mode
        if self.on_change_auto_switch is not None:
            self.on_change_auto_switch(self.auto_switch_mission_enabled, lv, target_mode)
        self._refresh_ui()

    def _on_toggle_resource_clicked(self) -> None:
        self.auto_crop_game_area = not self.auto_crop_game_area
        if self.on_toggle_resource_opt is not None:
            self.on_toggle_resource_opt(self.auto_crop_game_area)
        self._refresh_ui()

    def _rebuild_manual_choices(self) -> None:
        self._atk_label_to_key = {lbl: tok for tok, lbl in self._manual_slot_choices}
        self._atk_key_to_label = {tok: lbl for tok, lbl in self._manual_slot_choices}
        name_choices: list[tuple[str, str]] = [
            ("auto", MANUAL_ATTACK_LABELS["auto"]),
            ("attack", MANUAL_ATTACK_LABELS["attack"]),
            ("charge", MANUAL_ATTACK_LABELS["charge"]),
            ("class_skill", MANUAL_ATTACK_LABELS["class_skill"]),
        ]
        seen_tokens: set[str] = {tok for tok, _ in name_choices}
        for idx, sid in enumerate(self._equipped_skill_ids[:8], start=1):
            nm = get_skill_name(sid, self.base_dir)
            tok = f"name:{nm}"
            lbl = f"★ [S{idx}] {nm}"
            self._atk_label_to_key[lbl] = tok
            self._atk_label_to_key[nm] = tok
            if tok not in seen_tokens:
                name_choices.append((tok, lbl))
                self._atk_key_to_label[tok] = lbl
                seen_tokens.add(tok)
        eq_talents = [*self._equipped_bloodline_ids, *self._equipped_senjutsu_ids][:8]
        for idx, sid in enumerate(eq_talents, start=1):
            nm = get_skill_name(sid, self.base_dir)
            tok = f"talent_name:{nm}"
            lbl = f"★ [T{idx}] {nm}"
            self._atk_label_to_key[lbl] = tok
            self._atk_label_to_key[f"[Talent] {nm}"] = tok
            if tok not in seen_tokens:
                name_choices.append((tok, lbl))
                self._atk_key_to_label[tok] = lbl
                seen_tokens.add(tok)
        try:
            catalog_entries = list_all_catalog_skill_entries(self.base_dir)
        except Exception:
            catalog_entries = {}
        for _sid, nm in catalog_entries.get("skills", ()):
            tok = f"name:{nm}"
            self._atk_label_to_key[nm] = tok
            if tok not in seen_tokens:
                name_choices.append((tok, nm))
                self._atk_key_to_label.setdefault(tok, nm)
                seen_tokens.add(tok)
        for _sid, nm in catalog_entries.get("bloodline", ()):
            tok = f"talent_name:{nm}"
            lbl = f"[Talent] {nm}"
            self._atk_label_to_key[lbl] = tok
            if tok not in seen_tokens:
                name_choices.append((tok, lbl))
                self._atk_key_to_label.setdefault(tok, lbl)
                seen_tokens.add(tok)
        for _sid, nm in catalog_entries.get("senjutsu", ()):
            tok = f"talent_name:{nm}"
            lbl = f"[Senjutsu] {nm}"
            self._atk_label_to_key[lbl] = tok
            if tok not in seen_tokens:
                name_choices.append((tok, lbl))
                self._atk_key_to_label.setdefault(tok, lbl)
                seen_tokens.add(tok)
        self._manual_name_choices = name_choices
        self._manual_name_labels = [lbl for _tok, lbl in name_choices]

    def _active_manual_display_values(self) -> list[str]:
        if self.manual_attack_mode == "name":
            return list(self._manual_name_labels)
        return [lbl for _tok, lbl in self._manual_slot_choices]

    def _manual_token_to_display(self, token: str) -> str:
        tok = str(token or "auto").strip() or "auto"
        if tok in self._atk_key_to_label:
            return self._atk_key_to_label[tok]
        return format_manual_attack_item(tok)

    def _manual_display_to_token(self, text: str) -> str:
        raw = str(text or "").strip()
        if not raw:
            return "auto"
        if raw in self._atk_label_to_key:
            return self._atk_label_to_key[raw]
        low = raw.lower()
        for lbl, tok in self._atk_label_to_key.items():
            if lbl.lower() == low:
                return tok
        for tok, lbl in self._manual_name_choices:
            if low in lbl.lower() and tok != "auto":
                return tok
        return f"name:{raw}"

    def _emit_manual_attack(self) -> None:
        if self.on_change_manual_attack is None:
            return
        try:
            self.on_change_manual_attack(
                self.manual_attack_override,
                self.manual_attack_order,
                self.manual_attack_mode,
            )
        except TypeError:
            self.on_change_manual_attack(self.manual_attack_override, self.manual_attack_order)

    def update_equipped_skills(
        self,
        equipped_ids: tuple[str, ...],
        bloodline_ids: tuple[str, ...] = (),
        senjutsu_ids: tuple[str, ...] = (),
    ) -> None:
        """Thread-safe refresh of ★ equipped skills pinned at top of By Nama dropdowns."""
        new_sig = (tuple(equipped_ids), tuple(bloodline_ids), tuple(senjutsu_ids))
        cur_sig = (self._equipped_skill_ids, self._equipped_bloodline_ids, self._equipped_senjutsu_ids)
        if new_sig == cur_sig:
            return

        def _apply() -> None:
            self._equipped_skill_ids = tuple(equipped_ids)
            self._equipped_bloodline_ids = tuple(bloodline_ids)
            self._equipped_senjutsu_ids = tuple(senjutsu_ids)
            self._rebuild_manual_choices()
            self._refresh_ui()

        try:
            self.root.after(0, _apply)
        except tk.TclError:
            pass

    def _on_toggle_manual_attack_mode(self) -> None:
        self.manual_attack_mode = "name" if self.manual_attack_mode == "slot" else "slot"
        self._emit_manual_attack()
        self._refresh_ui()

    def _on_reset_manual_attack(self) -> None:
        self.manual_attack_order = ()
        auto_lbl = MANUAL_ATTACK_LABELS["auto"]
        for var in self.atk_vars:
            var.set(auto_lbl)
        self._emit_manual_attack()
        self._refresh_ui()

    def _on_manual_combo_keyrelease(self, combo: ttk.Combobox, var: tk.StringVar, event: tk.Event) -> None:
        if self.manual_attack_mode != "name":
            return
        if event.keysym in ("Return", "Tab", "Escape", "Up", "Down", "Left", "Right"):
            return
        q = var.get().strip().lower()
        if not q:
            combo.configure(values=self._manual_name_labels)
            return
        filtered = [lbl for lbl in self._manual_name_labels if q in lbl.lower()]
        if filtered:
            combo.configure(values=filtered[:120])

    def _on_cycle_attack_mode(self) -> None:
        """Cycle between SCRIPT -> SMART AI -> UNIVERSAL -> MANUAL (8 Slot)."""
        if not self.manual_attack_override and self.combat_skill_mode == "classic":
            self.manual_attack_override = False
            self.combat_skill_mode = "smart_ai"
        elif not self.manual_attack_override and self.combat_skill_mode == "smart_ai":
            self.manual_attack_override = False
            self.combat_skill_mode = "universal"
        elif not self.manual_attack_override and self.combat_skill_mode == "universal":
            self.manual_attack_override = True
            self.combat_skill_mode = "classic"
        else:
            self.manual_attack_override = False
            self.combat_skill_mode = "classic"
        self._emit_manual_attack()
        self._emit_universal_combat()
        self._refresh_ui()

    def _on_manual_attack_changed(self, _event: tk.Event | None = None) -> None:
        picked = [self._manual_display_to_token(v.get()) for v in self.atk_vars]
        while picked and picked[-1] == "auto":
            picked.pop()
        self.manual_attack_order = tuple(picked[:MANUAL_ATTACK_MAX_STEPS])
        self._emit_manual_attack()
        self._refresh_ui()

    def _emit_universal_combat(self) -> None:
        self.universal_use_jutsu = bool(self.univ_use_jutsu_var.get())
        self.universal_use_talent = bool(self.univ_use_talent_var.get())
        picked_j = tuple(
            self._univ_j_label_to_code.get(v.get(), DEFAULT_UNIVERSAL_JUTSU_PRIORITY[i])
            for i, v in enumerate(self.univ_j_vars)
        )
        self.universal_jutsu_priority = (picked_j[0], picked_j[1], picked_j[2])
        self.ai_target_priority = self._ai_tgt_label_to_code.get(self.ai_target_var.get(), self.ai_target_priority)
        self.remaining_skills_random = bool(self.univ_random_var.get())
        self.interleave_talent_basic = False
        self.smart_hp_cp_awareness = bool(self.univ_hpcp_var.get())
        if self.on_change_universal_combat is not None:
            self.on_change_universal_combat(
                {
                    "combat_skill_mode": self.combat_skill_mode,
                    "ai_target_priority": self.ai_target_priority,
                    "priority_skills": self.priority_skills,
                    "universal_use_jutsu": self.universal_use_jutsu,
                    "universal_use_talent": self.universal_use_talent,
                    "universal_jutsu_priority": self.universal_jutsu_priority,
                    "universal_talent_priority": self.universal_talent_priority,
                    "remaining_skills_random": self.remaining_skills_random,
                    "interleave_talent_basic": self.interleave_talent_basic,
                    "smart_hp_cp_awareness": self.smart_hp_cp_awareness,
                }
            )

    def _on_universal_combat_changed(self, _event: tk.Event | None = None) -> None:
        self._emit_universal_combat()
        self._refresh_ui()

    def _reload_script_choices(self, select_name: str | None = None) -> None:
        choices = list_combat_scripts(self.combat_scripts_dir)
        target = select_name or self.combat_script_file
        if target and target not in choices:
            choices.insert(0, target)
        if not choices:
            choices = ["default.md"]
        self.script_combo.configure(values=choices)
        if target:
            self.combat_script_file = target
            self.script_var.set(target)

    def _on_script_selected(self, _event: tk.Event | None = None) -> None:
        picked = (self.script_var.get() or "").strip()
        if not picked:
            return
        self.combat_script_file = picked
        if self.on_change_combat_script is not None:
            self.on_change_combat_script(picked)
        self._last_action = f"Script aktif: {picked}"
        self._refresh_ui()

    def _open_script_editor(self) -> None:
        """Open a natural-language Markdown preset editor with live rule-understanding preview."""
        if self._script_editor_win is not None and self._script_editor_win.winfo_exists():
            self._script_editor_win.lift()
            self._script_editor_win.focus_force()
            return

        ensure_default_combat_scripts(self.combat_scripts_dir)
        win = tk.Toplevel(self.root)
        win.title("Editor Script Attack (.md) — Bahasa Natural")
        win.geometry("600x520")
        win.configure(bg=_BG_ROOT)
        win.attributes("-topmost", True)
        self._script_editor_win = win

        top_bar = tk.Frame(win, bg=_BG_CARD, padx=10, pady=8)
        top_bar.pack(fill=tk.X, padx=10, pady=(10, 6))
        tk.Label(top_bar, text="Preset:", bg=_BG_CARD, fg=_FG_CYAN, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)

        ed_choices = list_combat_scripts(self.combat_scripts_dir) or ["default.md"]
        cur_name = self.combat_script_file if self.combat_script_file in ed_choices else ed_choices[0]
        ed_file_var = tk.StringVar(value=cur_name)
        ed_combo = ttk.Combobox(top_bar, textvariable=ed_file_var, values=ed_choices, state="readonly", width=24)
        ed_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 8))

        hint_lbl = tk.Label(
            win,
            text="Tulis bebas pakai kata-kata (contoh: 'Turn 1 pakai slot 8', 'Jika CP di bawah 25% charge dulu', 'Sisanya pakai semua talent lalu slot 1-8', 'Kalau semua cooldown attack biasa').",
            bg=_BG_ROOT,
            fg=_FG_MUTED,
            font=("Segoe UI", 8),
            wraplength=575,
            justify=tk.LEFT,
        )
        hint_lbl.pack(fill=tk.X, padx=12, pady=(0, 6))

        tk.Label(
            win, text="Isi File Markdown (.md):", bg=_BG_ROOT, fg=_FG_GOLD, font=("Segoe UI", 8, "bold"), anchor=tk.W
        ).pack(fill=tk.X, padx=12)
        editor_txt = tk.Text(
            win,
            height=11,
            bg="#0b1222",
            fg=_FG_PRIMARY,
            insertbackground=_FG_GOLD,
            font=("Consolas", 9),
            relief=tk.FLAT,
            padx=8,
            pady=6,
            wrap=tk.WORD,
        )
        editor_txt.pack(fill=tk.BOTH, expand=True, padx=12, pady=(2, 8))

        tk.Label(
            win, text="Pemahaman Bot (Preview Live):", bg=_BG_ROOT, fg=_FG_CYAN, font=("Segoe UI", 8, "bold"), anchor=tk.W
        ).pack(fill=tk.X, padx=12)
        preview_txt = tk.Text(
            win,
            height=8,
            bg="#0f172a",
            fg="#a7f3d0",
            font=("Segoe UI", 8),
            relief=tk.FLAT,
            padx=8,
            pady=6,
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        preview_txt.pack(fill=tk.BOTH, expand=False, padx=12, pady=(2, 10))

        def _update_preview_now() -> None:
            self._script_preview_after_id = None
            if not win.winfo_exists():
                return
            fname = ed_file_var.get().strip() or "default.md"
            raw = editor_txt.get("1.0", tk.END)
            parsed = parse_combat_script(raw, name=fname)
            summary = format_script_preview(parsed)
            preview_txt.configure(state=tk.NORMAL)
            preview_txt.delete("1.0", tk.END)
            preview_txt.insert("1.0", summary)
            preview_txt.configure(state=tk.DISABLED)

        def _schedule_preview(_ev: tk.Event | None = None) -> None:
            if self._script_preview_after_id is not None:
                try:
                    win.after_cancel(self._script_preview_after_id)
                except tk.TclError:
                    pass
            self._script_preview_after_id = win.after(180, _update_preview_now)

        def _load_into_editor(fname: str) -> None:
            target = self.combat_scripts_dir / Path(fname).name
            content = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
            editor_txt.delete("1.0", tk.END)
            editor_txt.insert("1.0", content)
            _update_preview_now()

        def _on_ed_combo_selected(_ev: tk.Event | None = None) -> None:
            fname = ed_file_var.get().strip()
            if fname:
                _load_into_editor(fname)

        def _on_new_preset() -> None:
            raw_name = simpledialog.askstring(
                "Preset Script Baru",
                "Masukkan nama preset (contoh: raid_boss):",
                parent=win,
            )
            if not raw_name or not raw_name.strip():
                return
            new_fname = sanitize_script_filename(raw_name)
            starter = (
                f"# {Path(new_fname).stem}\n"
                "- Jika CP di bawah 20%, charge dulu\n"
                "- Pakai semua talent dulu, lalu slot 1-8\n"
                "- Kalau semua cooldown, attack biasa\n"
            )
            target = self.combat_scripts_dir / new_fname
            if not target.exists():
                save_combat_script_file(self.combat_scripts_dir, new_fname, starter)
            choices = list_combat_scripts(self.combat_scripts_dir)
            ed_combo.configure(values=choices)
            ed_file_var.set(new_fname)
            _load_into_editor(new_fname)

        def _on_save_and_apply() -> None:
            fname = ed_file_var.get().strip() or "default.md"
            raw = editor_txt.get("1.0", tk.END)
            saved_path = save_combat_script_file(self.combat_scripts_dir, fname, raw)
            final_name = saved_path.name
            choices = list_combat_scripts(self.combat_scripts_dir)
            ed_combo.configure(values=choices)
            ed_file_var.set(final_name)
            self._reload_script_choices(final_name)
            if self.on_change_combat_script is not None:
                self.on_change_combat_script(final_name)
            self._last_action = f"Script disimpan: {final_name}"
            self._refresh_ui()
            _update_preview_now()

        tk.Button(
            top_bar,
            text="+ Baru",
            command=_on_new_preset,
            bg="#475569",
            activebackground="#334155",
            fg="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=8,
            pady=2,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            top_bar,
            text="Simpan & Pakai",
            command=_on_save_and_apply,
            bg="#16a34a",
            activebackground="#15803d",
            fg="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=10,
            pady=2,
        ).pack(side=tk.RIGHT)

        ed_combo.bind("<<ComboboxSelected>>", _on_ed_combo_selected)
        editor_txt.bind("<KeyRelease>", _schedule_preview)
        _load_into_editor(cur_name)

    def _set_mission_dropdown_selection(self, mode: str) -> None:
        """Select `mode` in the HUD dropdown, widening the category filter if needed."""
        lbl = self._mode_key_to_label.get(mode, MISSION_MODE_LABELS.get(mode, mode))
        cur_vals = list(self.mission_combo.cget("values") or ())
        if lbl not in cur_vals:
            cat_key = self._mission_entry_category(mode)
            new_vals = self._build_mission_dropdown_values(cat_key)
            if lbl not in new_vals:
                cat_key = "all"
                new_vals = self._build_mission_dropdown_values("all")
            self.mission_category_var.set(self._cat_key_to_label.get(cat_key, self._cat_key_to_label["all"]))
            self.mission_combo.configure(values=new_vals)
        self.mission_var.set(lbl)

    def sync_mission_mode(self, mode: str) -> None:
        """Thread-safe sync of active mission dropdown when auto-switch triggers."""
        def _apply() -> None:
            self.mission_mode = mode
            self._set_mission_dropdown_selection(mode)
            self._refresh_ui()
        try:
            self.root.after(0, _apply)
        except tk.TclError:
            pass

    def _build_mission_dropdown_values(self, category: str = "all") -> list[str]:
        entries: list[tuple[str, str]] = (
            [(self._mission_entry_category(k), MISSION_MODE_LABELS[k]) for k in MISSION_MODES]
            + [(cm.category, cm.dropdown_label) for cm in self._catalog_missions]
            + [(("daily" if s.category == "hunting_house" else s.category), s.label) for s in self._custom_missions]
        )
        cat = str(category or "all").strip().lower()
        if cat != "all":
            return [lbl for entry_cat, lbl in entries if entry_cat == cat]
        order = {"event": 0, "daily": 1, "grade_a": 2, "grade_b": 3, "grade_c": 4, "special": 5, "tp": 6}
        ranked = sorted(enumerate(entries), key=lambda item: (order.get(item[1][0], 7), item[0]))
        return [item[1][1] for item in ranked]

    def _open_create_mission_dialog(self) -> None:
        """Open compact modal builder to add a new custom mission (+ Misi) cleanly."""
        if self.on_create_custom_mission is None:
            return
        dlg = tk.Toplevel(self.root)
        dlg.title("NSHUB · Buat Misi Custom (+ Misi)")
        dlg.configure(bg=_BG_ROOT)
        dlg.resizable(False, False)
        dlg.attributes("-topmost", True)
        dlg.grab_set()

        frm = tk.Frame(dlg, bg=_BG_CARD, padx=12, pady=10, highlightthickness=1, highlightbackground=_BORDER_CARD)
        frm.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        tk.Label(
            frm,
            text="Tambah Misi Baru (Pilih dari Katalog Game atau Custom)",
            bg=_BG_CARD,
            fg=_FG_GOLD,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W, pady=(0, 8))

        def _row_lbl(parent: tk.Frame, txt: str) -> None:
            tk.Label(parent, text=txt, bg=_BG_CARD, fg=_FG_PRIMARY, font=("Segoe UI", 8, "bold"), width=14, anchor=tk.W).pack(side=tk.LEFT)

        name_var = tk.StringVar(value="Grade A Baru")
        cat_var = tk.StringVar(value="Grade A Mission")
        page_var = tk.IntVar(value=1)
        row_var = tk.IntVar(value=1)

        if self._all_catalog_missions:
            r0 = tk.Frame(frm, bg=_BG_CARD)
            r0.pack(fill=tk.X, pady=3)
            _row_lbl(r0, "Katalog Game:")
            cat_by_lbl = {cm.dropdown_label: cm for cm in self._all_catalog_missions}
            picker_var = tk.StringVar(value=f"(Pilih cepat {len(self._all_catalog_missions)} misi resmi...)")
            picker = ttk.Combobox(
                r0,
                textvariable=picker_var,
                values=[cm.dropdown_label for cm in self._all_catalog_missions],
                state="readonly",
                width=34,
                height=16,
            )
            picker.pack(side=tk.LEFT, fill=tk.X, expand=True)

            def _on_pick_catalog(_evt: tk.Event | None = None) -> None:
                cm = cat_by_lbl.get(picker_var.get())
                if cm is None:
                    return
                name_var.set(f"{cm.name} (Lv {cm.level})")
                cat_lbl_map = {
                    "grade_a": "Grade A Mission",
                    "grade_b": "Grade B Mission",
                    "grade_c": "Grade C Mission",
                    "special": "Special Event",
                    "daily": "Daily Mission",
                    "tp": "TP Training",
                    "hunting_house": "Hunting House",
                }
                cat_var.set(cat_lbl_map.get(cm.category, "Grade A Mission"))
                page_var.set(cm.page)
                row_var.set(cm.row)
                walk_var.set(bool(cm.has_forest_walk))

            picker.bind("<<ComboboxSelected>>", _on_pick_catalog)

        r1 = tk.Frame(frm, bg=_BG_CARD)
        r1.pack(fill=tk.X, pady=3)
        _row_lbl(r1, "Nama Misi:")
        tk.Entry(r1, textvariable=name_var, bg=_BG_SUB, fg=_FG_PRIMARY, insertbackground="#fff", relief=tk.FLAT, width=28).pack(side=tk.LEFT, fill=tk.X, expand=True)

        r2 = tk.Frame(frm, bg=_BG_CARD)
        r2.pack(fill=tk.X, pady=3)
        _row_lbl(r2, "Kategori:")
        ttk.Combobox(
            r2,
            textvariable=cat_var,
            values=[
                "Grade A Mission",
                "Grade B Mission",
                "Grade C Mission",
                "Special Event",
                "Daily Mission",
                "TP Training",
                "Hunting House",
            ],
            state="readonly",
            width=25,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        r3 = tk.Frame(frm, bg=_BG_CARD)
        r3.pack(fill=tk.X, pady=3)
        _row_lbl(r3, "Halaman / Baris:")
        tk.Label(r3, text="Hal:", bg=_BG_CARD, fg=_FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        tk.Spinbox(r3, from_=1, to=25, textvariable=page_var, width=4, bg=_BG_SUB, fg=_FG_PRIMARY, relief=tk.FLAT).pack(side=tk.LEFT, padx=(2, 10))
        tk.Label(r3, text="Baris (1-3):", bg=_BG_CARD, fg=_FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        tk.Spinbox(r3, from_=1, to=3, textvariable=row_var, width=4, bg=_BG_SUB, fg=_FG_PRIMARY, relief=tk.FLAT).pack(side=tk.LEFT, padx=(2, 0))

        r4 = tk.Frame(frm, bg=_BG_CARD)
        r4.pack(fill=tk.X, pady=3)
        walk_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            r4,
            text="Otomatis jalan ke kanan (hutan) jika belum masuk battle",
            variable=walk_var,
            bg=_BG_CARD,
            fg=_FG_CYAN,
            selectcolor=_BG_SUB,
            activebackground=_BG_CARD,
            activeforeground=_FG_CYAN,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)

        r5 = tk.Frame(frm, bg=_BG_CARD)
        r5.pack(fill=tk.X, pady=3)
        _row_lbl(r5, "Script (.md):")
        scripts = ["(Gunakan Script Aktif)"] + list_combat_scripts(self.combat_scripts_dir)
        scr_var = tk.StringVar(value=scripts[0])
        ttk.Combobox(r5, textvariable=scr_var, values=scripts, state="readonly", width=25).pack(side=tk.LEFT, fill=tk.X, expand=True)

        btns = tk.Frame(frm, bg=_BG_CARD)
        btns.pack(fill=tk.X, pady=(10, 0))

        def _save_and_close() -> None:
            raw_lbl = name_var.get().strip()
            if not raw_lbl:
                messagebox.showwarning("Nama Kosong", "Isi Nama Misi terlebih dahulu.", parent=dlg)
                return
            cat_txt = cat_var.get().lower()
            if "hunting" in cat_txt:
                cat = "hunting_house"
            elif "special" in cat_txt:
                cat = "special"
            elif "daily" in cat_txt:
                cat = "daily"
            elif "tp" in cat_txt:
                cat = "tp"
            elif "grade b" in cat_txt:
                cat = "grade_b"
            elif "grade c" in cat_txt:
                cat = "grade_c"
            else:
                cat = "grade_a"
            chosen_scr = "" if scr_var.get().startswith("(") else scr_var.get().strip()
            spec = CustomMissionSpec(
                key=make_custom_mission_key(raw_lbl),
                label=raw_lbl,
                category=cat,
                page=max(1, min(25, int(page_var.get() or 1))),
                row=max(1, min(3, int(row_var.get() or 1))),
                has_forest_walk=bool(walk_var.get()),
                combat_script_file=chosen_scr,
            )
            self._custom_missions = [s for s in self._custom_missions if s.key != spec.key] + [spec]
            self._mode_label_to_key[spec.label] = spec.key
            self._mode_key_to_label[spec.key] = spec.label
            cur_cat = self._cat_label_to_key.get(self.mission_category_var.get(), "all")
            self.mission_combo.configure(values=self._build_mission_dropdown_values(cur_cat))
            self.switch_mission_combo.configure(values=self._build_mission_dropdown_values("all"))
            self.mission_mode = spec.key
            self._set_mission_dropdown_selection(spec.key)
            assert self.on_create_custom_mission is not None
            self.on_create_custom_mission(spec)
            self._refresh_ui()
            dlg.destroy()

        tk.Button(btns, text="Simpan & Pilih Misi", command=_save_and_close, bg="#16A34A", fg="#fff", font=("Segoe UI", 8, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2").pack(side=tk.LEFT)
        tk.Button(btns, text="Batal", command=dlg.destroy, bg="#334155", fg="#e2e8f0", font=("Segoe UI", 8, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2").pack(side=tk.RIGHT)

    def _on_discord_bot_changed(self, _event: tk.Event | None = None) -> None:
        tok = self.bot_token_var.get().strip()
        cid = self.bot_channel_var.get().strip()
        if tok != self.discord_bot_token or cid != self.discord_channel_id:
            self.discord_bot_token = tok
            self.discord_channel_id = cid
            if self.on_change_discord_bot is not None:
                self.on_change_discord_bot(tok, cid)

    def sync_remote_settings(
        self,
        *,
        mission_mode: str,
        auto_recruit_friends: bool,
        recruit_mode: str,
        target_level: int | None,
        manual_attack_override: bool,
        manual_attack_order: tuple[str, ...],
        auto_shutdown_on_complete: bool,
        manual_attack_mode: str | None = None,
        combat_skill_mode: str | None = None,
        remaining_skills_random: bool | None = None,
        universal_use_talent: bool | None = None,
        smart_hp_cp_awareness: bool | None = None,
        thanksgiving_enemy: str | None = None,
        eudemon_monster: str | None = None,
        combat_script_file: str | None = None,
        auto_login_enabled: bool | None = None,
        login_username: str | None = None,
        login_password: str | None = None,
        login_history: list[dict[str, str]] | None = None,
    ) -> None:
        """Thread-safe HUD sync when settings are changed remotely from Discord."""
        def _apply() -> None:
            self.mission_mode = mission_mode
            self._set_mission_dropdown_selection(mission_mode)
            self.auto_recruit_friends = bool(auto_recruit_friends)
            self.recruit_mode = recruit_mode if recruit_mode in ("smart", "manual") else "smart"
            self.target_level = target_level
            self._progress.target_level = target_level
            self.target_lv_var.set(f"Lv {target_level}" if target_level is not None else "Tanpa Target")
            self.manual_attack_override = bool(manual_attack_override)
            if manual_attack_mode in VALID_MANUAL_ATTACK_MODES:
                self.manual_attack_mode = manual_attack_mode
            cleaned = [str(x).strip() for x in (manual_attack_order or ()) if str(x).strip()][:MANUAL_ATTACK_MAX_STEPS]
            while cleaned and cleaned[-1] == "auto":
                cleaned.pop()
            self.manual_attack_order = tuple(cleaned)
            for i, var in enumerate(self.atk_vars):
                tok = self.manual_attack_order[i] if i < len(self.manual_attack_order) else "auto"
                var.set(self._manual_token_to_display(tok))
            self.auto_shutdown_on_complete = bool(auto_shutdown_on_complete)
            if combat_skill_mode in ("classic", "universal", "smart_ai"):
                self.combat_skill_mode = combat_skill_mode
            if remaining_skills_random is not None:
                self.remaining_skills_random = bool(remaining_skills_random)
                self.univ_random_var.set(self.remaining_skills_random)
            if universal_use_talent is not None:
                self.universal_use_talent = bool(universal_use_talent)
                self.univ_use_talent_var.set(self.universal_use_talent)
            if smart_hp_cp_awareness is not None:
                self.smart_hp_cp_awareness = bool(smart_hp_cp_awareness)
                self.univ_hpcp_var.set(self.smart_hp_cp_awareness)
            if thanksgiving_enemy is not None:
                self.thanksgiving_enemy = normalize_thanksgiving_enemy(thanksgiving_enemy)
            if eudemon_monster is not None:
                self.eudemon_monster = normalize_eudemon_monster(eudemon_monster)
            if combat_script_file is not None:
                self._reload_script_choices(combat_script_file)
            if auto_login_enabled is not None:
                self.auto_login_enabled = bool(auto_login_enabled)
            if login_history is not None:
                self.login_history = [dict(x) for x in login_history]
                self.login_user_combo.configure(values=[x["username"] for x in self.login_history])
            if login_username is not None:
                self.login_username = login_username
                self.login_user_var.set(login_username)
            if login_password is not None:
                self.login_password = login_password
                self.login_pass_var.set(login_password)
            self._refresh_ui()

        try:
            self.root.after(0, _apply)
        except tk.TclError:
            pass

    def _on_toggle_auto_login(self) -> None:
        self.auto_login_enabled = not self.auto_login_enabled
        self._on_save_login_clicked()

    def _on_login_history_selected(self, _event: tk.Event | None = None) -> None:
        selected = self.login_user_var.get().strip().lower()
        for item in self.login_history:
            if item.get("username", "").strip().lower() == selected:
                self.login_pass_var.set(item.get("password", ""))
                break
        self._on_save_login_clicked()

    def _on_save_login_clicked(self, _event: tk.Event | None = None) -> None:
        user = self.login_user_var.get().strip()
        pwd = self.login_pass_var.get()
        self.login_username = user
        self.login_password = pwd
        if user:
            key = user.lower()
            cleaned = [x for x in self.login_history if x.get("username", "").strip().lower() != key]
            self.login_history = [{"username": user, "password": pwd}, *cleaned][:10]
            self.login_user_combo.configure(values=[x["username"] for x in self.login_history])
        if self.on_change_login is not None:
            self.on_change_login(self.auto_login_enabled, user, pwd)
        self._refresh_ui()

    def _on_stop(self) -> None:
        self.controller.request_stop(source="HUD")
        self.root.after(50, self.close)

    def _load_version_info_safe(self) -> AppVersionInfo:
        try:
            return get_app_version_info(self.base_dir)
        except Exception:
            return AppVersionInfo(
                app_version="2.3",
                update_number=None,
                short_sha="",
                branch="main",
                display_label="V2.3",
            )

    def _refresh_version_badge(self) -> None:
        self._version_info = self._load_version_info_safe()
        title_rev = (
            f"V{self._version_info.app_version} (Update #{self._version_info.update_number})"
            if self._version_info.update_number is not None
            else f"V{self._version_info.app_version}"
        )
        try:
            self.root.title(f"NSHUB {title_rev}")
            self.version_lbl.configure(text=f"Versi: {self._version_info.display_label}")
        except tk.TclError:
            pass

    def _set_git_busy(self, busy: bool, notice: str = "") -> None:
        self._git_busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        try:
            self.git_update_btn.configure(state=state)
            self.git_upload_btn.configure(state=state)
        except tk.TclError:
            pass
        if notice:
            self._error_msg = notice
            self._schedule_refresh()

    def _run_git_update_mode(self, mode: str) -> None:
        if self._git_busy or self.on_git_update is None:
            return
        mode_lbl = (
            "Menggabungkan update GitHub dengan perubahan lokal..."
            if mode == "merge"
            else "Mengunduh update terakhir dari GitHub..."
        )
        self._set_git_busy(True, mode_lbl)

        def _worker() -> None:
            try:
                assert self.on_git_update is not None
                try:
                    res = self.on_git_update(mode)
                except TypeError:
                    res = self.on_git_update()
            except Exception as exc:
                res = GitSyncResult(ok=False, changed=False, message=f"Error update GitHub: {exc}")

            def _finish() -> None:
                self._set_git_busy(False)
                self._refresh_version_badge()
                if res.ok and res.changed:
                    self._apply_update_status(UpdateCheckResult(available=False))
                    self._error_msg = f"Update selesai ({res.commit_line or 'baru'}). Restart untuk menerapkan."
                    self._refresh_ui()
                    latest_note = get_latest_release_note(self.base_dir)
                    note_hint = f"\n\nApa yang Baru:\n{latest_note.title}" if latest_note is not None else ""
                    ask = messagebox.askyesno(
                        "Update Berhasil",
                        f"{res.message}\nVersi sekarang: {self._version_info.display_label}\nCommit: {res.commit_line}{note_hint}\n\nRestart aplikasi sekarang agar perubahan aktif?",
                        parent=self.root,
                    )
                    if ask and self.on_restart_app is not None:
                        self.on_restart_app()
                elif res.ok:
                    self._apply_update_status(UpdateCheckResult(available=False))
                    self._error_msg = ""
                    self._refresh_ui()
                    extra = f"\nCommit: {res.commit_line}" if res.commit_line else ""
                    messagebox.showinfo(
                        "Info Update GitHub",
                        f"{res.message}\nVersi sekarang: {self._version_info.display_label}{extra}",
                        parent=self.root,
                    )
                else:
                    self._error_msg = "Update dibatalkan / gagal — perubahan lokal tetap aman." if res.conflicts else "Update GitHub gagal — lihat pesan detail."
                    self._refresh_ui()
                    title = "Konflik Terdeteksi (Merge Dibatalkan Aman)" if res.conflicts else "Update GitHub Gagal"
                    messagebox.showwarning(title, res.message, parent=self.root) if res.conflicts else messagebox.showerror(title, res.message, parent=self.root)

            try:
                self.root.after(0, _finish)
            except tk.TclError:
                pass

        threading.Thread(target=_worker, daemon=True, name="hud-git-update").start()

    def _show_update_options_dialog(self, preview: UpdatePreviewResult) -> None:
        win = tk.Toplevel(self.root)
        win.title("Pilihan Update NSHUB")
        win.configure(bg=_BG_ROOT)
        win.resizable(False, False)
        win.transient(self.root)
        win.grab_set()
        win.attributes("-topmost", True)

        body = tk.Frame(win, bg=_BG_ROOT, padx=14, pady=12)
        body.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            body,
            text="Pilih Metode Update dari GitHub",
            bg=_BG_ROOT,
            fg=_FG_GOLD,
            font=("Segoe UI", 10, "bold"),
            anchor=tk.W,
        ).pack(fill=tk.X, pady=(0, 6))

        info_card = tk.Frame(
            body,
            bg=_BG_CARD,
            padx=10,
            pady=8,
            highlightthickness=1,
            highlightbackground=_BORDER_CARD,
        )
        info_card.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            info_card,
            text=f"Versi Lokal: {preview.local_version_label}",
            bg=_BG_CARD,
            fg="#e2e8f0",
            font=("Segoe UI", 8, "bold"),
            anchor=tk.W,
            justify=tk.LEFT,
        ).pack(fill=tk.X)

        if preview.behind_count > 0:
            remote_txt = f"Update GitHub ({preview.branch}): +{preview.behind_count} commit baru"
            if preview.incoming_commits:
                commits_preview = "\n".join(f"  • {c[:66]}" for c in preview.incoming_commits[:4])
                remote_txt += f"\n{commits_preview}"
            remote_fg = "#38bdf8"
        else:
            remote_txt = f"GitHub ({preview.branch}): Sudah tidak ada commit baru (0 tertinggal)."
            remote_fg = "#4ade80"
        tk.Label(
            info_card,
            text=remote_txt,
            bg=_BG_CARD,
            fg=remote_fg,
            font=("Consolas", 8),
            anchor=tk.W,
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(4, 0))

        local_parts: list[str] = []
        if preview.ahead_count > 0:
            local_parts.append(f"{preview.ahead_count} commit lokal belum di-upload")
        if preview.local_modified_files:
            sample = ", ".join(preview.local_modified_files[:4])
            more = f" (+{len(preview.local_modified_files) - 4} lainnya)" if len(preview.local_modified_files) > 4 else ""
            local_parts.append(f"{len(preview.local_modified_files)} file diubah lokal: {sample}{more}")
        if local_parts:
            tk.Label(
                info_card,
                text="Perubahan Lokal:\n  • " + "\n  • ".join(local_parts),
                bg=_BG_CARD,
                fg="#fbbf24",
                font=("Segoe UI", 8),
                anchor=tk.W,
                justify=tk.LEFT,
                wraplength=420,
            ).pack(fill=tk.X, pady=(5, 0))

        # Conflict preview banner
        risk_files = preview.conflict_files or preview.overlapping_files
        if not preview.has_git:
            status_bg, status_fg = "#1e293b", "#cbd5e1"
            status_txt = "Mode Tanpa Git (HTTP): Update akan mengunduh versi terbaru GitHub (config.json tetap aman)."
        elif preview.conflict_files:
            status_bg, status_fg = "#451a03", "#fca5a5"
            flist = "\n".join(f"  • {f}" for f in preview.conflict_files[:6])
            more_c = f"\n  ... (+{len(preview.conflict_files) - 6} file lainnya)" if len(preview.conflict_files) > 6 else ""
            status_txt = (
                f"⚠ Potensi KONFLIK terdeteksi pada {len(preview.conflict_files)} file:\n"
                f"{flist}{more_c}\n"
                "Jika memilih Gabungkan, merge akan batal aman bila konflik tidak bisa digabung otomatis."
            )
        elif preview.overlapping_files:
            status_bg, status_fg = "#422006", "#fde047"
            flist = ", ".join(preview.overlapping_files[:5])
            status_txt = (
                f"ℹ File sama-sama diubah (tidak konflik secara otomatis): {flist}\n"
                "Aman dicoba digabungkan dengan Merge Aman."
            )
        else:
            status_bg, status_fg = "#052e16", "#86efac"
            status_txt = "✅ Aman digabungkan — tidak ada konflik file terdeteksi."

        tk.Label(
            body,
            text=status_txt,
            bg=status_bg,
            fg=status_fg,
            font=("Segoe UI", 8),
            padx=10,
            pady=7,
            anchor=tk.W,
            justify=tk.LEFT,
            wraplength=430,
        ).pack(fill=tk.X, pady=(0, 10))

        def _choose_merge() -> None:
            if risk_files:
                file_lines = "\n".join(f"• {f}" for f in risk_files[:8])
                ok_go = messagebox.askyesno(
                    "Konfirmasi Gabungkan Update",
                    "Ditemukan file yang sama-sama diubah / berpotensi konflik:\n"
                    f"{file_lines}\n\n"
                    "Bot akan mencoba menggabungkan (merge) secara aman.\n"
                    "Jika terjadi konflik isi, proses otomatis dibatalkan sehingga perubahan lokal Anda TIDAK tertimpa.\n\n"
                    "Apakah ingin teruskan?",
                    parent=win,
                )
                if not ok_go:
                    return
            win.destroy()
            self._run_git_update_mode("merge")

        def _choose_latest() -> None:
            if preview.ahead_count > 0 or preview.local_modified_files:
                warn_lines: list[str] = []
                if preview.ahead_count > 0:
                    warn_lines.append(f"• {preview.ahead_count} commit lokal akan diganti ke versi terbaru GitHub")
                if preview.local_modified_files:
                    warn_lines.append(
                        f"• {len(preview.local_modified_files)} file diubah lokal akan dicadangkan ke git stash & diganti versi GitHub"
                    )
                ok_go = messagebox.askyesno(
                    "Konfirmasi Update Terakhir (Timpa Lokal)",
                    "Peringatan: Anda memiliki perubahan lokal:\n"
                    + "\n".join(warn_lines)
                    + "\n\nFile config.json Anda tetap aman tidak tertimpa.\n"
                    "Yakin ingin meneruskan Ambil Update Terakhir GitHub?",
                    parent=win,
                )
                if not ok_go:
                    return
            win.destroy()
            self._run_git_update_mode("latest")

        btn_row = tk.Frame(body, bg=_BG_ROOT)
        btn_row.pack(fill=tk.X)

        if preview.has_git:
            tk.Button(
                btn_row,
                text="🔀 Gabungkan dengan Update Lokal",
                command=_choose_merge,
                bg="#15803d",
                activebackground="#166534",
                fg="#ffffff",
                activeforeground="#ffffff",
                font=("Segoe UI", 8, "bold"),
                relief=tk.FLAT,
                cursor="hand2",
                padx=10,
                pady=6,
            ).pack(fill=tk.X, pady=(0, 5))

        tk.Button(
            btn_row,
            text="⬇ Ambil Update Terakhir (GitHub)",
            command=_choose_latest,
            bg="#0284c7",
            activebackground="#0369a1",
            fg="#ffffff",
            activeforeground="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=10,
            pady=6,
        ).pack(fill=tk.X, pady=(0, 5))

        tk.Button(
            btn_row,
            text="✖ Batal",
            command=win.destroy,
            bg="#334155",
            activebackground="#475569",
            fg="#e2e8f0",
            activeforeground="#ffffff",
            font=("Segoe UI", 8),
            relief=tk.FLAT,
            cursor="hand2",
            padx=10,
            pady=4,
        ).pack(fill=tk.X)

    def _on_git_update_clicked(self) -> None:
        if self._git_busy or self.on_git_update is None:
            return
        self._set_git_busy(True, "Mengecek versi & potensi konflik GitHub...")

        def _preview_worker() -> None:
            try:
                if self.on_inspect_update is not None:
                    preview = self.on_inspect_update()
                else:
                    preview = inspect_update_preview(self.base_dir)
            except Exception as exc:
                preview = UpdatePreviewResult(
                    ok=False,
                    has_git=False,
                    branch="main",
                    local_version_label=self._version_info.display_label,
                    local_commit="",
                    error=str(exc),
                )

            def _open_dialog() -> None:
                self._set_git_busy(False)
                self._refresh_version_badge()
                if not preview.ok:
                    self._error_msg = "Gagal mengecek update GitHub."
                    self._refresh_ui()
                    messagebox.showerror(
                        "Gagal Cek Update GitHub",
                        f"Tidak bisa mengecek update dari GitHub:\n{preview.error}",
                        parent=self.root,
                    )
                    return
                self._show_update_options_dialog(preview)

            try:
                self.root.after(0, _open_dialog)
            except tk.TclError:
                pass

        threading.Thread(target=_preview_worker, daemon=True, name="hud-git-preview").start()

    def _on_git_upload_clicked(self) -> None:
        if self._git_busy or self.on_git_upload is None:
            return
        note = simpledialog.askstring(
            "Upload Update ke GitHub",
            "Catatan perubahan (Enter = default 'Update macro'):",
            initialvalue="Update macro",
            parent=self.root,
        )
        if note is None:
            return
        self._set_git_busy(True, "Mengupload perubahan ke GitHub...")

        def _worker() -> None:
            try:
                assert self.on_git_upload is not None
                res = self.on_git_upload(note)
            except Exception as exc:
                res = GitSyncResult(ok=False, changed=False, message=f"Error upload GitHub: {exc}")

            def _finish() -> None:
                self._set_git_busy(False)
                self._refresh_version_badge()
                if res.ok:
                    self._error_msg = f"Upload GitHub sukses ({res.commit_line})." if res.changed else ""
                    self._refresh_ui()
                    extra = f"\nCommit: {res.commit_line}" if res.commit_line else ""
                    messagebox.showinfo("Upload GitHub", f"{res.message}{extra}", parent=self.root)
                else:
                    self._error_msg = "Upload GitHub gagal — lihat pesan detail."
                    self._refresh_ui()
                    messagebox.showerror("Upload GitHub Gagal", res.message, parent=self.root)

            try:
                self.root.after(0, _finish)
            except tk.TclError:
                pass

        threading.Thread(target=_worker, daemon=True, name="hud-git-upload").start()

    def _apply_update_status(self, res: UpdateCheckResult) -> None:
        self._update_available = bool(res.available)
        self._update_behind_count = max(0, int(res.behind_count))
        self._update_latest_commit = res.latest_commit or ""
        try:
            if self._update_available:
                cnt = max(1, self._update_behind_count)
                commit_hint = ""
                if self._update_latest_commit:
                    short_msg = self._update_latest_commit[:34]
                    commit_hint = f" ({short_msg})"
                self.update_banner_btn.configure(
                    text=f"🔔 Update Available (+{cnt}){commit_hint} — Klik untuk Update"
                )
                if not self.update_banner_btn.winfo_ismapped():
                    self.update_banner_btn.pack(before=self.toggle_btn, fill=tk.X, padx=10, pady=(2, 2))
                self.git_update_btn.configure(
                    text=f"● Update (+{cnt})",
                    bg="#d97706",
                    activebackground="#b45309",
                )
            else:
                if self.update_banner_btn.winfo_ismapped():
                    self.update_banner_btn.pack_forget()
                self.git_update_btn.configure(
                    text="⬇ Update",
                    bg="#0284c7",
                    activebackground="#0369a1",
                )
        except tk.TclError:
            pass

    def _trigger_update_check_async(self) -> None:
        if self.on_check_update is None or self._update_check_running or self._git_busy:
            return
        self._update_check_running = True

        def _worker() -> None:
            try:
                assert self.on_check_update is not None
                res = self.on_check_update()
            except Exception as exc:
                res = UpdateCheckResult(available=False, error=str(exc))

            def _done() -> None:
                self._update_check_running = False
                if not res.error:
                    self._apply_update_status(res)

            try:
                self.root.after(0, _done)
            except tk.TclError:
                self._update_check_running = False

        threading.Thread(target=_worker, daemon=True, name="hud-git-check-update").start()

    def _schedule_periodic_update_check(self) -> None:
        if self.controller.stop_requested:
            return
        self._trigger_update_check_async()
        try:
            self.root.after(600_000, self._schedule_periodic_update_check)
        except tk.TclError:
            pass

    def update_progress(
        self,
        runs: int,
        refills: int,
        action: str,
        progress: ProgressSnapshot | None = None,
        enemy_summary: str | None = None,
        learning_summary: str | None = None,
    ) -> None:
        self._last_runs = runs
        self._last_refills = refills
        self._last_action = action
        if progress is not None:
            self._progress = progress
        if enemy_summary is not None:
            self._last_enemy_summary = enemy_summary
        if learning_summary is not None and learning_summary.strip():
            self._last_learning_summary = learning_summary.strip()

    def _schedule_refresh(self) -> None:
        try:
            self.root.after(0, self._refresh_ui)
        except tk.TclError:
            pass

    def set_notice(self, message: str) -> None:
        """Thread-safe notice/warning banner in the floating HUD."""
        self._error_msg = message
        self._schedule_refresh()

    def set_shutdown_pending(self, pending: bool) -> None:
        """Toggle pending shutdown banner/abort state in HUD safely from worker thread."""
        self._shutdown_pending = bool(pending)
        self._schedule_refresh()

    def _on_toggle_autopilot_clicked(self) -> None:
        self.career_autopilot_enabled = not self.career_autopilot_enabled
        if self.on_toggle_autopilot is not None:
            self.on_toggle_autopilot(self.career_autopilot_enabled)
        self._refresh_ui()

    def _on_fleet_saved(self, _event=None) -> None:
        from bot.autopilot import parse_fleet_slots

        parsed = parse_fleet_slots(self.fleet_var.get())
        self.fleet_char_slots = parsed
        self.fleet_var.set(",".join(str(s) for s in parsed))
        if self.on_change_fleet is not None:
            self.on_change_fleet(parsed)
        self._refresh_ui()

    def _on_sync_hive_clicked(self) -> None:
        if self.on_sync_hive is None:
            return
        try:
            res = self.on_sync_hive() or {}
            msg = (
                "Sinkronisasi Hive-Mind selesai (data/community_brain.json, tanpa info pribadi)!\n\n"
                f"Skill digabung: {res.get('skills', 0)} | Misi: {res.get('missions', 0)} | "
                f"Scene: {res.get('scenes', 0)} | Transisi: {res.get('transitions', 0)}\n\n"
                "Klik '⬆ Upload' di HUD untuk membagikan ilmu komunitas ke temanmu."
            )
            messagebox.showinfo("Hive-Mind Sync", msg, parent=self.root)
        except Exception as exc:
            messagebox.showerror("Hive-Mind Sync Gagal", str(exc), parent=self.root)

    def _on_shadow_teach_clicked(self) -> None:
        if not self.shadow_teach_enabled:
            self._open_record_mission_dialog()
            return

        self.shadow_teach_enabled = False
        summary_msg = "Sesi belajar manual disimpan."
        if self.on_toggle_shadow_teach is not None:
            try:
                summary_msg = str(self.on_toggle_shadow_teach(False) or summary_msg)
            except Exception as exc:
                messagebox.showerror("Simpan Pembelajaran Gagal", str(exc), parent=self.root)
        self._refresh_ui()
        messagebox.showinfo("Belajar Misi Selesai", summary_msg, parent=self.root)

    def _open_record_mission_dialog(self) -> None:
        """Ask whether to record a brand-new Mission/Event Boss entry or refine the selected mission."""
        dlg = tk.Toplevel(self.root)
        dlg.title("Rekam & Pelajari Misi / Event Baru")
        dlg.configure(bg=_BG_ROOT)
        dlg.resizable(False, False)
        dlg.attributes("-topmost", True)
        dlg.grab_set()

        frm = tk.Frame(dlg, bg=_BG_CARD, padx=12, pady=10, highlightthickness=1, highlightbackground=_BORDER_CARD)
        frm.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        tk.Label(
            frm,
            text="Pilih Target Pembelajaran Manual:",
            bg=_BG_CARD,
            fg=_FG_GOLD,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W, pady=(0, 6))

        cur_lbl = self.mission_var.get() or self.mission_mode
        mode_var = tk.StringVar(value="append" if cur_lbl.startswith("[Belajar]") else "new")
        new_name_var = tk.StringVar(value="Event Natal - Bos 1")

        tk.Radiobutton(
            frm,
            text=f"➕ Tambah Langkah ke Misi Aktif ({cur_lbl[:30]}) — mis. Claim Reward / OK",
            variable=mode_var,
            value="append",
            bg=_BG_CARD,
            fg=_FG_PRIMARY,
            selectcolor=_BG_SUB,
            activebackground=_BG_CARD,
            activeforeground=_FG_PRIMARY,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor=tk.W, pady=(0, 4))

        tk.Radiobutton(
            frm,
            text="🆕 Buat Misi / Bos Baru di Dropdown (Event / Bos Baru)",
            variable=mode_var,
            value="new",
            bg=_BG_CARD,
            fg=_FG_PRIMARY,
            selectcolor=_BG_SUB,
            activebackground=_BG_CARD,
            activeforeground=_FG_PRIMARY,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor=tk.W)

        row_name = tk.Frame(frm, bg=_BG_CARD)
        row_name.pack(fill=tk.X, padx=(18, 0), pady=(2, 6))
        tk.Label(row_name, text="Nama:", bg=_BG_CARD, fg=_FG_CYAN, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=(0, 6))
        name_entry = ttk.Entry(row_name, textvariable=new_name_var, width=28)
        name_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        name_entry.focus_set()
        name_entry.selection_range(0, tk.END)

        tk.Radiobutton(
            frm,
            text=f"🔄 Rekam Ulang dari Awal (Timpa: {cur_lbl[:30]})",
            variable=mode_var,
            value="overwrite",
            bg=_BG_CARD,
            fg=_FG_MUTED,
            selectcolor=_BG_SUB,
            activebackground=_BG_CARD,
            activeforeground=_FG_PRIMARY,
            font=("Segoe UI", 8),
        ).pack(anchor=tk.W, pady=(0, 8))

        def _start_now(_event=None) -> None:
            choice = mode_var.get()
            if choice == "new":
                raw_name = new_name_var.get().strip()
                if not raw_name:
                    messagebox.showwarning("Nama Kosong", "Isi nama misi atau bos baru (mis: Event Natal - Bos 1).", parent=dlg)
                    return
                label = raw_name if raw_name.startswith("[Belajar]") else f"[Belajar] {raw_name}"
                spec = CustomMissionSpec(
                    key=make_custom_mission_key(raw_name),
                    label=label,
                    category="event",
                    page=1,
                    row=1,
                    has_forest_walk=False,
                    combat_script_file="",
                )
                self._custom_missions = [s for s in self._custom_missions if s.key != spec.key] + [spec]
                self._mode_label_to_key[spec.label] = spec.key
                self._mode_key_to_label[spec.key] = spec.label
                self.mission_category_var.set(self._cat_key_to_label.get("all", "Semua Misi"))
                self.mission_combo.configure(values=self._build_mission_dropdown_values("all"))
                self.mission_mode = spec.key
                self.mission_var.set(spec.label)
                if self.on_create_custom_mission is not None:
                    self.on_create_custom_mission(spec)
            if self.controller.is_active:
                self.controller.set_active(False, "shadow_teach_record")
            self.shadow_teach_enabled = True
            if self.on_toggle_shadow_teach is not None:
                try:
                    try:
                        self.on_toggle_shadow_teach(True, append=(choice == "append"))
                    except TypeError:
                        self.on_toggle_shadow_teach(True)
                except Exception as exc:
                    messagebox.showerror("Belajar Manual Gagal", str(exc), parent=dlg)
                    self.shadow_teach_enabled = False
            dlg.destroy()
            self._refresh_ui()

        name_entry.bind("<Return>", _start_now)
        btns = tk.Frame(frm, bg=_BG_CARD)
        btns.pack(fill=tk.X)
        tk.Button(btns, text="Mulai Rekam Sekarang", command=_start_now, bg="#0d9488", fg="#ffffff", font=("Segoe UI", 8, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2").pack(side=tk.LEFT)
        tk.Button(btns, text="Batal", command=dlg.destroy, bg="#334155", fg="#e2e8f0", font=("Segoe UI", 8, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2").pack(side=tk.RIGHT)

    def _on_export_debug_clicked(self) -> None:
        if self.on_export_debug_bundle is None:
            return
        try:
            out_path = self.on_export_debug_bundle()
            messagebox.showinfo(
                "Debug Bundle Siap",
                f"File debug aman (tanpa password/token/config pribadi) tersimpan di:\n{out_path}\n\n"
                "File ZIP ini bisa langsung dikirim ke pembuat/teman untuk cek error di PC mana pun.",
                parent=self.root,
            )
        except Exception as exc:
            messagebox.showerror("Export Debug Gagal", str(exc), parent=self.root)

    def _on_show_calibration_clicked(self) -> None:
        if self.on_show_calibration is None:
            return
        try:
            res = self.on_show_calibration()
            if not res:
                messagebox.showwarning("Kalibrasi", "Belum bisa mengambil frame browser CDP.", parent=self.root)
                return
            frame_bgr, info_txt = res
            from PIL import Image, ImageTk
            import cv2

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            scale = min(1.0, 680.0 / float(max(1, w)))
            if scale < 0.99:
                rgb = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
            pil_img = Image.fromarray(rgb)
            photo = ImageTk.PhotoImage(pil_img)
            win = tk.Toplevel(self.root)
            win.title("Cek Kalibrasi Area Game NSHUB")
            win.configure(bg=_BG_ROOT)
            win.attributes("-topmost", True)
            lbl = tk.Label(win, image=photo, bg=_BG_ROOT)
            lbl.image = photo  # type: ignore[attr-defined]
            lbl.pack(padx=8, pady=(8, 4))
            tk.Label(win, text=info_txt, bg=_BG_ROOT, fg=_FG_CYAN, font=("Segoe UI", 9, "bold")).pack(pady=(0, 6))
            tk.Button(
                win,
                text="Tutup",
                command=win.destroy,
                bg="#0284c7",
                fg="#ffffff",
                font=("Segoe UI", 8, "bold"),
                relief=tk.FLAT,
                padx=14,
                pady=4,
            ).pack(pady=(0, 8))
        except Exception as exc:
            messagebox.showerror("Cek Kalibrasi Gagal", str(exc), parent=self.root)

    def _on_shutdown_btn_clicked(self) -> None:
        if self._shutdown_pending:
            if self.on_abort_shutdown is not None:
                self.on_abort_shutdown()
            self._shutdown_pending = False
            self._error_msg = "Auto-Shutdown PC dibatalkan."
            self._refresh_ui()
            return
        self.auto_shutdown_on_complete = not self.auto_shutdown_on_complete
        if self.on_toggle_auto_shutdown is not None:
            self.on_toggle_auto_shutdown(self.auto_shutdown_on_complete)
        self._refresh_ui()

    def _refresh_subtarget_row(self) -> None:
        if self.mission_mode == "turkey_pumpkin":
            self.subtarget_lbl.configure(text="Bos:")
            self.subtarget_combo.configure(values=[lbl for _k, lbl, _t, _i in THANKSGIVING_ENEMIES])
            self.subtarget_var.set(self._tg_key_to_label.get(self.thanksgiving_enemy, THANKSGIVING_ENEMIES[1][1]))
            if not self.row_subtarget.winfo_ismapped():
                self.row_subtarget.pack(fill=tk.X, pady=(0, 4))
        elif self.mission_mode == "eudemon_garden":
            self.subtarget_lbl.configure(text="Monster:")
            self.subtarget_combo.configure(values=[lbl for _k, lbl, _t, _p, _r in EUDEMON_MONSTERS])
            self.subtarget_var.set(self._eud_key_to_label.get(self.eudemon_monster, EUDEMON_MONSTERS[0][1]))
            if not self.row_subtarget.winfo_ismapped():
                self.row_subtarget.pack(fill=tk.X, pady=(0, 4))
        else:
            if self.row_subtarget.winfo_ismapped():
                self.row_subtarget.pack_forget()

    def _refresh_ui(self) -> None:
        runs_cap = "∞" if self.max_runs is None else str(self.max_runs)
        self.header_lbl.configure(
            text=self._mode_key_to_label.get(
                self.mission_mode,
                MISSION_MODE_LABELS.get(self.mission_mode, self.mission_mode),
            )
        )
        self.error_lbl.configure(text=self._error_msg)
        self._refresh_subtarget_row()

        # Run cap pills & 3 visual boxes
        for cap_val, btn in self.run_cap_btns.items():
            selected = self.max_runs == cap_val
            btn.configure(
                bg="#0284c7" if selected else "#334155",
                activebackground="#0369a1" if selected else "#475569",
            )
        for idx, box in enumerate(self.run_boxes, start=1):
            done = self._last_runs >= idx
            within_cap = self.max_runs is None or idx <= self.max_runs
            if done:
                box.configure(bg="#16a34a", fg="#ffffff")
            elif within_cap:
                box.configure(bg=_BG_SUB, fg=_FG_CYAN)
            else:
                box.configure(bg="#0b1222", fg="#475569")

        if self.controller.stop_requested:
            self.toggle_btn.configure(
                text="BERHENTI", bg="#475569", activebackground="#475569", state=tk.DISABLED
            )
            self.live_badge.configure(text="■ BERHENTI", fg="#f87171")
            self.status_lbl.configure(text=f"Misi: {self._last_runs}/{runs_cap} | Status: Selesai/Berhenti")
            return

        if self.controller.is_active:
            self.toggle_btn.configure(
                text="MACRO: ON  (Klik untuk OFF)", bg="#16a34a", activebackground="#15803d"
            )
            self.live_badge.configure(text="● AKTIF", fg="#4ade80")
            state_txt = "AKTIF"
        else:
            self.toggle_btn.configure(
                text="MACRO: OFF  (Klik untuk ON)", bg="#d97706", activebackground="#b45309"
            )
            self.live_badge.configure(text="● DIJEDA", fg=_FG_GOLD)
            state_txt = "DIJEDA (OFF)"

        if self.auto_recruit_friends:
            self.recruit_btn.configure(text="Recruit: ON", bg="#0284c7", activebackground="#0369a1")
        else:
            self.recruit_btn.configure(text="Recruit: OFF", bg="#475569", activebackground="#334155")

        if self.recruit_mode == "smart":
            self.recruit_mode_btn.configure(text="Mode: SMART (Lv<=Aku)", bg="#0d9488", activebackground="#0f766e")
            self.friend1_combo.configure(state=tk.DISABLED)
            self.friend2_combo.configure(state=tk.DISABLED)
        else:
            self.recruit_mode_btn.configure(text="Mode: MANUAL", bg="#7c3aed", activebackground="#6d28d9")
            combo_state = "normal" if self.auto_recruit_friends else tk.DISABLED
            self.friend1_combo.configure(state=combo_state)
            self.friend2_combo.configure(state=combo_state)

        # Attack mode contextual panel
        if self.manual_attack_override:
            mode_tag = "By Nama" if self.manual_attack_mode == "name" else "By Slot"
            self.attack_mode_btn.configure(
                text=f"Attack: MANUAL ({mode_tag} · 8 Slot)", bg="#ea580c", activebackground="#c2410c"
            )
            self.manual_mode_btn.configure(
                text=("Urut: By Nama Jutsu" if self.manual_attack_mode == "name" else "Urut: By Slot (1-8)"),
                bg=("#0d9488" if self.manual_attack_mode == "name" else "#1d4ed8"),
                activebackground=("#0f766e" if self.manual_attack_mode == "name" else "#1e40af"),
            )
            self.row_atk_script.pack_forget()
            self.row_atk_universal.pack_forget()
            self.row_atk_smart_ai.pack_forget()
            if not self.row_atk_manual.winfo_ismapped():
                self.row_atk_manual.pack(fill=tk.X, pady=(0, 2))
            man_vals = self._active_manual_display_values()
            man_state = "normal" if self.manual_attack_mode == "name" else "readonly"
            for idx_cb, combo in enumerate(self.atk_combos):
                combo.configure(values=man_vals, state=man_state)
                try:
                    focused_w = combo.focus_get()
                except Exception:
                    focused_w = None
                if focused_w is not combo:
                    tok = self.manual_attack_order[idx_cb] if idx_cb < len(self.manual_attack_order) else "auto"
                    self.atk_vars[idx_cb].set(self._manual_token_to_display(tok))
        elif self.combat_skill_mode == "smart_ai":
            self.attack_mode_btn.configure(
                text="Attack: SMART AI (ML + Auto Target)", bg="#7c3aed", activebackground="#6d28d9"
            )
            self.row_atk_script.pack_forget()
            self.row_atk_manual.pack_forget()
            self.row_atk_universal.pack_forget()
            if not self.row_atk_smart_ai.winfo_ismapped():
                self.row_atk_smart_ai.pack(fill=tk.X, pady=(0, 2))
        elif self.combat_skill_mode == "universal":
            self.attack_mode_btn.configure(
                text="Attack: UNIVERSAL (8 Jutsu + 8 Talent)", bg="#0d9488", activebackground="#0f766e"
            )
            self.row_atk_script.pack_forget()
            self.row_atk_manual.pack_forget()
            self.row_atk_smart_ai.pack_forget()
            if not self.row_atk_universal.winfo_ismapped():
                self.row_atk_universal.pack(fill=tk.X, pady=(0, 2))
            j_state = "readonly" if self.universal_use_jutsu else tk.DISABLED
            for combo in self.univ_j_combos:
                combo.configure(state=j_state)
        else:
            self.attack_mode_btn.configure(
                text="Attack: SESUAI SCRIPT", bg="#334155", activebackground="#475569"
            )
            self.row_atk_manual.pack_forget()
            self.row_atk_universal.pack_forget()
            self.row_atk_smart_ai.pack_forget()
            if not self.row_atk_script.winfo_ismapped():
                self.row_atk_script.pack(fill=tk.X, pady=(0, 2))

        if self.auto_switch_mission_enabled:
            self.switch_btn.configure(text="Switch: ON", bg="#9333ea", activebackground="#7e22ce")
            self.switch_lv_spin.configure(state=tk.NORMAL)
            self.switch_mission_combo.configure(state="readonly")
        else:
            self.switch_btn.configure(text="Switch: OFF", bg="#475569", activebackground="#334155")
            self.switch_lv_spin.configure(state=tk.DISABLED)
            self.switch_mission_combo.configure(state=tk.DISABLED)

        if self.auto_crop_game_area:
            self.crop_opt_btn.configure(text="Crop+Hemat: ON", bg="#0d9488", activebackground="#0f766e")
        else:
            self.crop_opt_btn.configure(text="Crop+Hemat: OFF", bg="#475569", activebackground="#334155")

        if self._shutdown_pending:
            self.shutdown_btn.configure(text="BATAL SHUTDOWN", bg="#f59e0b", activebackground="#d97706")
        elif self.auto_shutdown_on_complete:
            self.shutdown_btn.configure(text="Shutdown: ON", bg="#b91c1c", activebackground="#991b1b")
        else:
            self.shutdown_btn.configure(text="Shutdown: OFF", bg="#475569", activebackground="#334155")

        if self.auto_login_enabled:
            self.login_btn.configure(text="Login: ON", bg="#0284c7", activebackground="#0369a1")
        else:
            self.login_btn.configure(text="Login: OFF", bg="#475569", activebackground="#334155")

        if self.career_autopilot_enabled:
            self.autopilot_btn.configure(text="Auto-Pilot: ON", bg="#16a34a", activebackground="#15803d")
        else:
            self.autopilot_btn.configure(text="Auto-Pilot: OFF", bg="#475569", activebackground="#334155")

        if self.shadow_teach_enabled:
            self.shadow_teach_btn.configure(
                text="⏹ Selesai & Simpan Misi (Sedang Merekam Klik Manual...)",
                bg="#dc2626",
                activebackground="#b91c1c",
            )
        else:
            self.shadow_teach_btn.configure(
                text="🎓 Rekam & Pelajari Misi (Mainkan Manual 1x)",
                bg="#0d9488",
                activebackground="#0f766e",
            )

        p = self._progress
        last_t = format_duration_short(p.last_run_seconds)
        avg_t = format_duration_short(p.avg_run_seconds)
        sess_t = format_duration_short(p.session_elapsed_seconds)
        if self.max_session_minutes and self.max_session_minutes > 0:
            sess_cap_t = format_duration_short(self.max_session_minutes * 60.0)
            sess_str = f"{sess_t}/{sess_cap_t}"
        else:
            sess_str = sess_t

        xp_hr_txt = f"{int(round(p.xp_per_hour)):,}" if p.xp_per_hour is not None else "--"
        g_hr_txt = f"{int(round(p.gold_per_hour)):,}" if p.gold_per_hour is not None else "--"

        if p.current_level is not None and p.current_xp is not None and p.max_xp is not None:
            lv_line = f"Lv {p.current_level} ({p.current_xp:,} / {p.max_xp:,} XP)"
        else:
            lv_line = "Lv/XP: Membaca bar karakter..."

        if self.target_level is not None:
            if p.missions_to_target is not None:
                eta_str = format_duration_short(p.eta_seconds)
                target_line = f"Target Lv {self.target_level}: ~{p.missions_to_target} misi | ETA: {eta_str}"
            else:
                target_line = f"Target Lv {self.target_level}: menunggu baca XP..."
        else:
            target_line = "Target Level: Tidak diset (jalan terus)"

        enemy_line = f"\nMusuh: {self._last_enemy_summary}" if self._last_enemy_summary else ""
        self.status_lbl.configure(
            text=(
                f"Status: {state_txt} | Misi: {self._last_runs}/{runs_cap} | Sesi: {sess_str}\n"
                f"Waktu: {last_t} (Avg {avg_t}) | {xp_hr_txt} XP/j | ~{g_hr_txt} G/j\n"
                f"{lv_line} | Aksi: {self._last_action}\n"
                f"{target_line}{enemy_line}"
            )
        )

    def open_live_view_window(self) -> None:
        """Open a lightweight floating Live View window streaming the game canvas at ~4 FPS."""
        if self._live_view_win is not None and self._live_view_win.winfo_exists():
            try:
                self._live_view_win.lift()
                self._live_view_win.focus_force()
            except tk.TclError:
                pass
            return

        win = tk.Toplevel(self.root)
        win.title("📺 NSHUB Live View — Ninja Saga")
        win.configure(bg=_BG_ROOT)
        win.geometry("760x500")
        win.minsize(480, 320)
        self._live_view_win = win

        top_bar = tk.Frame(win, bg=_BG_CARD, padx=10, pady=6)
        top_bar.pack(fill=tk.X)
        meta_lbl = tk.Label(
            top_bar,
            text="Memuat Live View...",
            bg=_BG_CARD,
            fg=_FG_CYAN,
            font=("Segoe UI", 8, "bold"),
            anchor=tk.W,
            justify=tk.LEFT,
        )
        meta_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._live_view_meta_lbl = meta_lbl

        btn_row = tk.Frame(top_bar, bg=_BG_CARD)
        btn_row.pack(side=tk.RIGHT)
        tk.Button(
            btn_row,
            text="⏯ Pause/Play",
            command=self._on_toggle,
            bg="#0284c7",
            activebackground="#0369a1",
            fg="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=8,
            pady=2,
        ).pack(side=tk.LEFT, padx=(4, 0))

        if self.on_open_web_live is not None:
            def _open_web() -> None:
                try:
                    url = self.on_open_web_live() if self.on_open_web_live is not None else None
                    if url:
                        import webbrowser
                        webbrowser.open(url)
                except Exception:
                    pass

            tk.Button(
                btn_row,
                text="🌐 Web Live",
                command=_open_web,
                bg="#4f46e5",
                activebackground="#4338ca",
                fg="#ffffff",
                font=("Segoe UI", 8, "bold"),
                relief=tk.FLAT,
                cursor="hand2",
                padx=8,
                pady=2,
            ).pack(side=tk.LEFT, padx=(4, 0))

        img_lbl = tk.Label(
            win,
            text="Menunggu frame layar game...",
            bg="#020617",
            fg=_FG_MUTED,
            font=("Segoe UI", 10),
        )
        img_lbl.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self._live_view_lbl = img_lbl

        def _close_live() -> None:
            if self._live_view_after_id is not None:
                try:
                    win.after_cancel(self._live_view_after_id)
                except tk.TclError:
                    pass
                self._live_view_after_id = None
            self._live_view_win = None
            self._live_view_lbl = None
            self._live_view_meta_lbl = None
            self._live_view_photo = None
            try:
                win.destroy()
            except tk.TclError:
                pass

        win.protocol("WM_DELETE_WINDOW", _close_live)

        def _tick_live() -> None:
            if self._live_view_win is None or not win.winfo_exists():
                return
            try:
                p = self._progress
                lv_s = (
                    f"Lv {p.current_level} ({p.current_xp:,}/{p.max_xp:,})"
                    if (p.current_level is not None and p.current_xp is not None and p.max_xp is not None)
                    else (f"Lv {p.current_level}" if p.current_level is not None else "Lv --")
                )
                xph_s = f"{int(round(p.xp_per_hour)):,} XP/j" if p.xp_per_hour is not None else "-- XP/j"
                last_s = format_duration_short(p.last_run_seconds)
                avg_s = format_duration_short(p.avg_run_seconds)
                eta_s = format_duration_short(p.eta_seconds)
                st_s = "ON" if self.controller.is_active else "OFF"
                if self._live_view_meta_lbl is not None:
                    self._live_view_meta_lbl.configure(
                        text=f"[{st_s}] {lv_s} · {xph_s} · Terakhir {last_s} / Avg {avg_s} · ETA {eta_s} · Aksi: {self._last_action}"
                    )
                if self.on_capture_live_frame is not None and self._live_view_lbl is not None:
                    frame_bgr = self.on_capture_live_frame()
                    if frame_bgr is not None and getattr(frame_bgr, "size", 0) > 0:
                        import cv2
                        from PIL import Image, ImageTk

                        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        fh, fw = rgb.shape[:2]
                        avail_w = max(320, self._live_view_lbl.winfo_width() - 8)
                        avail_h = max(200, self._live_view_lbl.winfo_height() - 8)
                        scale = min(avail_w / float(fw), avail_h / float(fh))
                        nw = max(64, int(round(fw * scale)))
                        nh = max(64, int(round(fh * scale)))
                        pil_img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
                        photo = ImageTk.PhotoImage(pil_img)
                        self._live_view_photo = photo
                        self._live_view_lbl.configure(image=photo, text="")
            except Exception:
                pass
            if win.winfo_exists():
                self._live_view_after_id = win.after(250, _tick_live)

        self._live_view_after_id = win.after(80, _tick_live)
        if self._last_learning_summary:
            self.learn_lbl.configure(text=self._last_learning_summary, fg="#4ade80")
        else:
            self.learn_lbl.configure(text="Auto-Learn: Aktif menghitung tiap misi & turn...", fg="#67e8f9")

    def append_log(self, line: str) -> None:
        """Thread-safe log enqueue for display inside the HUD log box."""
        try:
            self._log_queue.put_nowait(line)
        except queue.Full:
            try:
                self._log_queue.get_nowait()
                self._log_queue.put_nowait(line)
            except queue.Empty:
                pass

    def _drain_logs(self) -> None:
        lines: list[str] = []
        while True:
            try:
                lines.append(self._log_queue.get_nowait())
            except queue.Empty:
                break
        if not lines:
            return
        try:
            self.log_text.configure(state=tk.NORMAL)
            for line in lines:
                tag = None
                upper = line.upper()
                if "[ERROR]" in upper or "GAGAL" in upper or "BERHENTI" in upper:
                    tag = "ERR"
                elif "[WARN" in upper or "PERINGATAN" in upper:
                    tag = "WARN"
                elif "SELESAI" in upper or "BERHASIL" in upper or "TERHUBUNG" in upper:
                    tag = "OK"
                if tag:
                    self.log_text.insert(tk.END, line + "\n", tag)
                else:
                    self.log_text.insert(tk.END, line + "\n")
            total_lines = int(self.log_text.index("end-1c").split(".")[0])
            if total_lines > 220:
                self.log_text.delete("1.0", f"{total_lines - 200}.0")
            self.log_text.see(tk.END)
            self.log_text.configure(state=tk.DISABLED)
        except tk.TclError:
            pass

    def _poll_loop(self) -> None:
        if self.controller.stop_requested:
            self.close()
            return
        self._drain_logs()
        self._refresh_ui()
        self.root.after(200, self._poll_loop)

    def show_release_notes_popup(self, *, only_if_unseen: bool = False) -> bool:
        """Show update changelog & usage guide popup (automatically once per new version)."""
        if only_if_unseen:
            unseen = should_show_release_popup(self.base_dir)
            if unseen is None:
                return False
            notes = load_release_notes(self.base_dir) or [unseen]
            latest_ver = unseen.version
        else:
            notes = load_release_notes(self.base_dir)
            if not notes:
                messagebox.showinfo("Info Update NSHUB", "Belum ada catatan versi tersimpan.", parent=self.root)
                return False
            latest_ver = notes[0].version

        body_txt = format_release_note_text(notes).strip()
        if not body_txt:
            return False

        try:
            existing = getattr(self, "_release_popup_win", None)
            if existing is not None and existing.winfo_exists():
                existing.lift()
                return True
        except tk.TclError:
            pass

        win = tk.Toplevel(self.root)
        self._release_popup_win = win
        win.title(f"NSHUB V{latest_ver} — Catatan Update & Cara Pakai")
        win.configure(bg=_BG_ROOT)
        win.geometry("560x480")
        win.attributes("-topmost", True)

        hdr = tk.Frame(win, bg=_BG_CARD, padx=12, pady=8)
        hdr.pack(fill=tk.X)
        tk.Label(
            hdr,
            text=f"✨ {notes[0].title}",
            bg=_BG_CARD,
            fg=_FG_GOLD,
            font=("Segoe UI", 10, "bold"),
            anchor=tk.W,
        ).pack(fill=tk.X)

        txt_wrap = tk.Frame(win, bg=_BG_ROOT, padx=10, pady=8)
        txt_wrap.pack(fill=tk.BOTH, expand=True)
        txt = tk.Text(
            txt_wrap,
            bg="#060b16",
            fg="#e2e8f0",
            font=("Segoe UI", 9),
            wrap=tk.WORD,
            relief=tk.FLAT,
            padx=10,
            pady=8,
        )
        sb = ttk.Scrollbar(txt_wrap, orient=tk.VERTICAL, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        txt.insert("1.0", body_txt)
        txt.configure(state=tk.DISABLED)

        def _dismiss() -> None:
            mark_release_seen(self.base_dir, latest_ver)
            try:
                win.destroy()
            except tk.TclError:
                pass

        win.protocol("WM_DELETE_WINDOW", _dismiss)
        ft = tk.Frame(win, bg=_BG_ROOT, padx=10, pady=8)
        ft.pack(fill=tk.X)
        tk.Button(
            ft,
            text="Mengerti / Tutup",
            command=_dismiss,
            bg="#16a34a",
            activebackground="#15803d",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=14,
            pady=4,
        ).pack(side=tk.RIGHT)
        return True

    def run(self) -> None:
        self.root.after(200, self._poll_loop)
        self.root.after(700, lambda: self.show_release_notes_popup(only_if_unseen=True))
        if self.on_check_update is not None:
            self.root.after(2000, self._schedule_periodic_update_check)
        self.root.mainloop()

    def close(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass
