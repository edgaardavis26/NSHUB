"""Always-on-top floating ON/OFF toggle HUD with Mission, Level-Filtered 2-Friend Recruit, and Target-Level dropdowns."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import TYPE_CHECKING, Callable

from bot.config import (
    DEFAULT_MANUAL_ATTACK_ORDER,
    MANUAL_ATTACK_LABELS,
    MANUAL_ATTACK_OPTIONS,
    MISSION_MODE_LABELS,
    MISSION_MODES,
)
from bot.git_sync import GitSyncResult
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


class MacroToggleHUD:
    """Compact always-on-top floating control panel with live dropdowns, validation & ETA stats."""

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
        manual_attack_order: tuple[str, str, str] = DEFAULT_MANUAL_ATTACK_ORDER,
        on_change_manual_attack: Callable[[bool, tuple[str, str, str]], None] | None = None,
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
        on_git_update: Callable[[], GitSyncResult] | None = None,
        on_git_upload: Callable[[str], GitSyncResult] | None = None,
        on_restart_app: Callable[[], None] | None = None,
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
        self.auto_switch_to_mission = (
            auto_switch_to_mission if auto_switch_to_mission in MISSION_MODES else "assassins_plot"
        )
        self.on_change_automation = on_change_automation
        self.on_change_auto_switch = on_change_auto_switch
        self.on_toggle_resource_opt = on_toggle_resource_opt
        self.manual_attack_override = bool(manual_attack_override)
        self.manual_attack_order = (
            manual_attack_order if len(manual_attack_order) == 3 else DEFAULT_MANUAL_ATTACK_ORDER
        )
        self.on_change_manual_attack = on_change_manual_attack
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
        self.on_restart_app = on_restart_app
        self._git_busy: bool = False
        self.require_friend_selection = require_friend_selection

        self.root = tk.Tk()
        self.root.title("Ninja Saga Smart Macro")
        self.root.attributes("-topmost", True)
        self.root.resizable(False, False)
        self.root.geometry(position)
        self.root.configure(bg="#0f172a")
        self.root.protocol("WM_DELETE_WINDOW", self._on_stop)

        self._last_runs = 0
        self._last_refills = 0
        self._last_action = "Menunggu..."
        self._error_msg = ""
        self._progress = ProgressSnapshot(target_level=target_level)
        self._eligible_cards: list[FriendCard] = list(eligible_friends or [])
        self._log_queue: queue.Queue[str] = queue.Queue(maxsize=400)

        self.header_lbl = tk.Label(
            self.root,
            text=mission_name,
            bg="#0f172a",
            fg="#e2e8f0",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=4,
        )
        self.header_lbl.pack(fill=tk.X)

        self.toggle_btn = tk.Button(
            self.root,
            text="",
            command=self._on_toggle,
            font=("Segoe UI", 11, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=12,
            pady=7,
            width=34,
        )
        self.toggle_btn.pack(padx=10, pady=(2, 4))

        self.error_lbl = tk.Label(
            self.root,
            text="",
            bg="#0f172a",
            fg="#f87171",
            font=("Segoe UI", 8, "bold"),
            wraplength=330,
            justify=tk.LEFT,
        )
        self.error_lbl.pack(fill=tk.X, padx=10, pady=(0, 2))

        # --- Row 1: Dropdown Pilihan Misi (Extensible) ---
        row_mission = tk.Frame(self.root, bg="#0f172a")
        row_mission.pack(fill=tk.X, padx=10, pady=(0, 4))
        tk.Label(
            row_mission,
            text="Misi:",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
            width=8,
            anchor=tk.W,
        ).pack(side=tk.LEFT)
        self._mode_label_to_key = {MISSION_MODE_LABELS[k]: k for k in MISSION_MODES}
        self.mission_var = tk.StringVar(
            value=MISSION_MODE_LABELS.get(mission_mode, MISSION_MODE_LABELS["turkey_pumpkin"])
        )
        self.mission_combo = ttk.Combobox(
            row_mission,
            textvariable=self.mission_var,
            values=[MISSION_MODE_LABELS[k] for k in MISSION_MODES],
            state="readonly",
            width=31,
        )
        self.mission_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.mission_combo.bind("<<ComboboxSelected>>", self._on_mission_selected)

        # --- Row 2: Auto-Recruit ON/OFF + Smart/Manual Mode + Scan Teman ---
        row_rec_hdr = tk.Frame(self.root, bg="#0f172a")
        row_rec_hdr.pack(fill=tk.X, padx=10, pady=(2, 3))
        self.recruit_btn = tk.Button(
            row_rec_hdr,
            text="",
            command=self._on_toggle_recruit,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
            width=12,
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
            padx=6,
            pady=2,
            width=16,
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

        # --- Row 2b & 2c: 2 Dropdown Pilihan Nama Teman (Filter Level <= Levelku) ---
        default_choices = self._build_friend_dropdown_values()
        f1_init = PLACEHOLDER_F1 if require_friend_selection else (recruit_friends[0] if len(recruit_friends) >= 1 else PLACEHOLDER_F1)
        f2_init = PLACEHOLDER_F2 if require_friend_selection else (recruit_friends[1] if len(recruit_friends) >= 2 else PLACEHOLDER_F2)

        row_f1 = tk.Frame(self.root, bg="#0f172a")
        row_f1.pack(fill=tk.X, padx=10, pady=(0, 3))
        tk.Label(
            row_f1,
            text="Teman 1:",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
            width=8,
            anchor=tk.W,
        ).pack(side=tk.LEFT)
        self.friend1_var = tk.StringVar(value=f1_init)
        self.friend1_combo = ttk.Combobox(
            row_f1,
            textvariable=self.friend1_var,
            values=default_choices,
            state="normal",
            width=31,
        )
        self.friend1_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.friend1_combo.bind("<<ComboboxSelected>>", self._on_friends_changed)
        self.friend1_combo.bind("<Return>", self._on_friends_changed)
        self.friend1_combo.bind("<FocusOut>", self._on_friends_changed)

        row_f2 = tk.Frame(self.root, bg="#0f172a")
        row_f2.pack(fill=tk.X, padx=10, pady=(0, 4))
        tk.Label(
            row_f2,
            text="Teman 2:",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
            width=8,
            anchor=tk.W,
        ).pack(side=tk.LEFT)
        self.friend2_var = tk.StringVar(value=f2_init)
        self.friend2_combo = ttk.Combobox(
            row_f2,
            textvariable=self.friend2_var,
            values=default_choices,
            state="normal",
            width=31,
        )
        self.friend2_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.friend2_combo.bind("<<ComboboxSelected>>", self._on_friends_changed)
        self.friend2_combo.bind("<Return>", self._on_friends_changed)
        self.friend2_combo.bind("<FocusOut>", self._on_friends_changed)

        # --- Row 3: Dropdown Target Level (Auto-Stop) ---
        row_level = tk.Frame(self.root, bg="#0f172a")
        row_level.pack(fill=tk.X, padx=10, pady=(0, 6))
        tk.Label(
            row_level,
            text="Target:",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
            width=8,
            anchor=tk.W,
        ).pack(side=tk.LEFT)
        level_choices = ["Tanpa Target"] + [f"Lv {lv}" for lv in range(45, 86)]
        self.target_lv_var = tk.StringVar(
            value=f"Lv {target_level}" if target_level is not None else "Tanpa Target"
        )
        self.target_lv_combo = ttk.Combobox(
            row_level,
            textvariable=self.target_lv_var,
            values=level_choices,
            state="normal",
            width=15,
        )
        self.target_lv_combo.pack(side=tk.LEFT, padx=(0, 6))
        self.target_lv_combo.bind("<<ComboboxSelected>>", self._on_target_level_changed)
        self.target_lv_combo.bind("<Return>", self._on_target_level_changed)
        self.target_lv_combo.bind("<FocusOut>", self._on_target_level_changed)

        tk.Label(
            row_level,
            text="(Auto-Stop saat tercapai)",
            bg="#0f172a",
            fg="#94a3b8",
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT)

        # --- Row 3b & 3c: Toggle Preferensi Attack (Sesuai Script vs Manual Slot 1-8 / Attack Biasa) ---
        row_atk_hdr = tk.Frame(self.root, bg="#0f172a")
        row_atk_hdr.pack(fill=tk.X, padx=10, pady=(0, 3))
        self.attack_mode_btn = tk.Button(
            row_atk_hdr,
            text="",
            command=self._on_toggle_attack_mode,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=6,
            pady=2,
            width=26,
        )
        self.attack_mode_btn.pack(side=tk.LEFT, padx=(0, 6))
        tk.Label(
            row_atk_hdr,
            text="(Urutan 1 -> 2 -> 3)",
            bg="#0f172a",
            fg="#94a3b8",
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT)

        row_atk_picks = tk.Frame(self.root, bg="#0f172a")
        row_atk_picks.pack(fill=tk.X, padx=10, pady=(0, 6))
        self._atk_label_to_key = {MANUAL_ATTACK_LABELS[k]: k for k in MANUAL_ATTACK_OPTIONS}
        atk_choices = [MANUAL_ATTACK_LABELS[k] for k in MANUAL_ATTACK_OPTIONS]
        self.atk_vars: list[tk.StringVar] = []
        self.atk_combos: list[ttk.Combobox] = []
        for idx in range(3):
            tk.Label(
                row_atk_picks,
                text=f"A{idx + 1}:",
                bg="#0f172a",
                fg="#cbd5e1",
                font=("Segoe UI", 8, "bold"),
            ).pack(side=tk.LEFT, padx=(0 if idx == 0 else 4, 2))
            init_key = self.manual_attack_order[idx]
            var = tk.StringVar(value=MANUAL_ATTACK_LABELS.get(init_key, "Attack Biasa"))
            combo = ttk.Combobox(
                row_atk_picks,
                textvariable=var,
                values=atk_choices,
                state="readonly",
                width=10,
            )
            combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
            combo.bind("<<ComboboxSelected>>", self._on_manual_attack_changed)
            self.atk_vars.append(var)
            self.atk_combos.append(combo)

        # --- Row 4a & 4b: Discord Webhook URL, Interval (Menit), & Test Webhook ---
        row_wh = tk.Frame(self.root, bg="#0f172a")
        row_wh.pack(fill=tk.X, padx=10, pady=(0, 3))
        tk.Label(
            row_wh,
            text="Webhook:",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
            width=8,
            anchor=tk.W,
        ).pack(side=tk.LEFT)
        self.webhook_var = tk.StringVar(value=discord_webhook_url)
        self.webhook_entry = ttk.Entry(row_wh, textvariable=self.webhook_var, width=32)
        self.webhook_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.webhook_entry.bind("<Return>", self._on_webhook_changed)
        self.webhook_entry.bind("<FocusOut>", self._on_webhook_changed)

        row_wh2 = tk.Frame(self.root, bg="#0f172a")
        row_wh2.pack(fill=tk.X, padx=10, pady=(0, 6))
        tk.Label(
            row_wh2,
            text="Interval:",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
            width=8,
            anchor=tk.W,
        ).pack(side=tk.LEFT)
        init_min = int(round(discord_report_minutes)) if discord_report_minutes > 0 else 0
        self.report_min_var = tk.StringVar(value=str(init_min))
        self.report_min_spin = ttk.Spinbox(
            row_wh2,
            from_=0,
            to=180,
            width=5,
            textvariable=self.report_min_var,
            command=self._on_webhook_changed,
        )
        self.report_min_spin.pack(side=tk.LEFT)
        self.report_min_spin.bind("<Return>", self._on_webhook_changed)
        self.report_min_spin.bind("<FocusOut>", self._on_webhook_changed)
        tk.Label(
            row_wh2,
            text="menit (0=OFF)",
            bg="#0f172a",
            fg="#94a3b8",
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT, padx=(4, 8))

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

        # --- Row 4c: Discord Remote Bot Token & Channel ID (Auto dari Webhook bila kosong) ---
        row_bot = tk.Frame(self.root, bg="#0f172a")
        row_bot.pack(fill=tk.X, padx=10, pady=(0, 5))
        tk.Label(
            row_bot,
            text="Bot Token:",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
            width=8,
            anchor=tk.W,
        ).pack(side=tk.LEFT)
        self.bot_token_var = tk.StringVar(value=discord_bot_token)
        self.bot_token_entry = ttk.Entry(row_bot, textvariable=self.bot_token_var, show="*", width=18)
        self.bot_token_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.bot_token_entry.bind("<Return>", self._on_discord_bot_changed)
        self.bot_token_entry.bind("<FocusOut>", self._on_discord_bot_changed)

        tk.Label(
            row_bot,
            text="Ch:",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)
        self.bot_channel_var = tk.StringVar(value=discord_channel_id)
        self.bot_channel_entry = ttk.Entry(row_bot, textvariable=self.bot_channel_var, width=11)
        self.bot_channel_entry.pack(side=tk.LEFT, padx=(2, 0))
        self.bot_channel_entry.bind("<Return>", self._on_discord_bot_changed)
        self.bot_channel_entry.bind("<FocusOut>", self._on_discord_bot_changed)

        # --- Row 4d: Auto-Login Akun (Toggle + User Dropdown Riwayat + Password + Simpan) ---
        row_login = tk.Frame(self.root, bg="#0f172a")
        row_login.pack(fill=tk.X, padx=10, pady=(0, 5))
        self.login_btn = tk.Button(
            row_login,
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
            row_login,
            textvariable=self.login_user_var,
            values=[item["username"] for item in self.login_history],
            state="normal",
            width=11,
        )
        self.login_user_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.login_user_combo.bind("<<ComboboxSelected>>", self._on_login_history_selected)

        self.login_pass_var = tk.StringVar(value=self.login_password)
        self.login_pass_entry = ttk.Entry(row_login, textvariable=self.login_pass_var, show="*", width=9)
        self.login_pass_entry.pack(side=tk.LEFT, padx=(0, 4))
        self.login_pass_entry.bind("<Return>", self._on_save_login_clicked)

        tk.Button(
            row_login,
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

        # --- Row 5a: Auto-Refresh (menit), Auto-Stop (menit), & Stuck Auto-Recovery (detik) ---
        row_auto = tk.Frame(self.root, bg="#0f172a")
        row_auto.pack(fill=tk.X, padx=10, pady=(0, 3))
        tk.Label(
            row_auto,
            text="Ref(m):",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)
        self.refresh_min_var = tk.StringVar(value=str(int(round(self.auto_refresh_minutes))))
        self.refresh_spin = ttk.Spinbox(
            row_auto,
            from_=0,
            to=720,
            width=4,
            textvariable=self.refresh_min_var,
            command=self._on_automation_changed,
        )
        self.refresh_spin.pack(side=tk.LEFT, padx=(2, 6))
        self.refresh_spin.bind("<Return>", self._on_automation_changed)
        self.refresh_spin.bind("<FocusOut>", self._on_automation_changed)

        tk.Label(
            row_auto,
            text="Stop(m):",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)
        init_stop_m = int(round(self.max_session_minutes)) if (self.max_session_minutes and self.max_session_minutes > 0) else 0
        self.session_min_var = tk.StringVar(value=str(init_stop_m))
        self.session_spin = ttk.Spinbox(
            row_auto,
            from_=0,
            to=1440,
            width=4,
            textvariable=self.session_min_var,
            command=self._on_automation_changed,
        )
        self.session_spin.pack(side=tk.LEFT, padx=(2, 6))
        self.session_spin.bind("<Return>", self._on_automation_changed)
        self.session_spin.bind("<FocusOut>", self._on_automation_changed)

        tk.Label(
            row_auto,
            text="Stuck(d):",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)
        self.recover_sec_var = tk.StringVar(value=str(int(round(self.auto_recover_stuck_seconds))))
        self.recover_spin = ttk.Spinbox(
            row_auto,
            from_=0,
            to=600,
            width=4,
            textvariable=self.recover_sec_var,
            command=self._on_automation_changed,
        )
        self.recover_spin.pack(side=tk.LEFT, padx=(2, 4))
        self.recover_spin.bind("<Return>", self._on_automation_changed)
        self.recover_spin.bind("<FocusOut>", self._on_automation_changed)

        self.shutdown_btn = tk.Button(
            row_auto,
            text="",
            command=self._on_shutdown_btn_clicked,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=5,
            pady=2,
            width=13,
        )
        self.shutdown_btn.pack(side=tk.RIGHT)

        # --- Row 5b: Auto-Switch Misi by Level + Crop & Mode Hemat ---
        row_sw = tk.Frame(self.root, bg="#0f172a")
        row_sw.pack(fill=tk.X, padx=10, pady=(0, 6))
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

        tk.Label(
            row_sw,
            text="Lv",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT)
        self.switch_lv_var = tk.StringVar(value=str(self.auto_switch_at_level))
        self.switch_lv_spin = ttk.Spinbox(
            row_sw,
            from_=45,
            to=95,
            width=3,
            textvariable=self.switch_lv_var,
            command=self._on_auto_switch_changed,
        )
        self.switch_lv_spin.pack(side=tk.LEFT, padx=(2, 4))
        self.switch_lv_spin.bind("<Return>", self._on_auto_switch_changed)
        self.switch_lv_spin.bind("<FocusOut>", self._on_auto_switch_changed)

        self.switch_mission_var = tk.StringVar(
            value=MISSION_MODE_LABELS.get(self.auto_switch_to_mission, MISSION_MODE_LABELS["assassins_plot"])
        )
        self.switch_mission_combo = ttk.Combobox(
            row_sw,
            textvariable=self.switch_mission_var,
            values=[MISSION_MODE_LABELS[k] for k in MISSION_MODES],
            state="readonly",
            width=14,
        )
        self.switch_mission_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.switch_mission_combo.bind("<<ComboboxSelected>>", self._on_auto_switch_changed)

        self.crop_opt_btn = tk.Button(
            row_sw,
            text="",
            command=self._on_toggle_resource_clicked,
            font=("Segoe UI", 8, "bold"),
            fg="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=5,
            pady=2,
            width=13,
        )
        self.crop_opt_btn.pack(side=tk.RIGHT)

        # --- Live Status, Timing & Target-Level ETA Panel ---
        self.status_lbl = tk.Label(
            self.root,
            text="",
            bg="#1e293b",
            fg="#e2e8f0",
            font=("Segoe UI", 8),
            padx=10,
            pady=6,
            justify=tk.LEFT,
            anchor=tk.W,
        )
        self.status_lbl.pack(fill=tk.X, padx=10, pady=(0, 6))

        # --- Built-in Live Log Box (pengganti CMD) ---
        log_frame = tk.Frame(self.root, bg="#0f172a")
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 6))
        self.log_text = tk.Text(
            log_frame,
            height=6,
            width=46,
            bg="#020617",
            fg="#cbd5e1",
            insertbackground="#cbd5e1",
            font=("Consolas", 8),
            relief=tk.FLAT,
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        log_scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        bottom = tk.Frame(self.root, bg="#0f172a")
        bottom.pack(fill=tk.X, padx=10, pady=(0, 8))

        tk.Label(
            bottom,
            text="Alt+X / F8 | Ctrl+Alt+Q",
            bg="#0f172a",
            fg="#94a3b8",
            font=("Segoe UI", 8),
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

        self.controller.add_listener(lambda _a, _s: self._schedule_refresh())
        self._refresh_ui()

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

    def _on_mission_selected(self, _event: tk.Event | None = None) -> None:
        label = self.mission_var.get()
        mode = self._mode_label_to_key.get(label, "turkey_pumpkin")
        if mode != self.mission_mode:
            self.mission_mode = mode
            if self.on_toggle_mission is not None:
                self.on_toggle_mission(mode)
            self._refresh_ui()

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

    def _on_toggle_attack_mode(self) -> None:
        self.manual_attack_override = not self.manual_attack_override
        self._on_manual_attack_changed()

    def _on_manual_attack_changed(self, _event: tk.Event | None = None) -> None:
        picked = tuple(
            self._atk_label_to_key.get(v.get(), DEFAULT_MANUAL_ATTACK_ORDER[i])
            for i, v in enumerate(self.atk_vars)
        )
        self.manual_attack_order = (picked[0], picked[1], picked[2])
        if self.on_change_manual_attack is not None:
            self.on_change_manual_attack(self.manual_attack_override, self.manual_attack_order)
        self._refresh_ui()

    def sync_mission_mode(self, mode: str) -> None:
        """Thread-safe sync of active mission dropdown when auto-switch triggers."""
        def _apply() -> None:
            self.mission_mode = mode
            self.mission_var.set(MISSION_MODE_LABELS.get(mode, mode))
            self._refresh_ui()
        try:
            self.root.after(0, _apply)
        except tk.TclError:
            pass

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
        manual_attack_order: tuple[str, str, str],
        auto_shutdown_on_complete: bool,
        auto_login_enabled: bool | None = None,
        login_username: str | None = None,
        login_password: str | None = None,
        login_history: list[dict[str, str]] | None = None,
    ) -> None:
        """Thread-safe HUD sync when settings are changed remotely from Discord."""
        def _apply() -> None:
            self.mission_mode = mission_mode
            self.mission_var.set(MISSION_MODE_LABELS.get(mission_mode, mission_mode))
            self.auto_recruit_friends = bool(auto_recruit_friends)
            self.recruit_mode = recruit_mode if recruit_mode in ("smart", "manual") else "smart"
            self.target_level = target_level
            self._progress.target_level = target_level
            self.target_lv_var.set(f"Lv {target_level}" if target_level is not None else "Tanpa Target")
            self.manual_attack_override = bool(manual_attack_override)
            self.manual_attack_order = manual_attack_order
            for i, var in enumerate(self.atk_vars):
                var.set(MANUAL_ATTACK_LABELS.get(manual_attack_order[i], "Attack Biasa"))
            self.auto_shutdown_on_complete = bool(auto_shutdown_on_complete)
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

    def _on_git_update_clicked(self) -> None:
        if self._git_busy or self.on_git_update is None:
            return
        self._set_git_busy(True, "Mengecek update dari GitHub...")

        def _worker() -> None:
            try:
                assert self.on_git_update is not None
                res = self.on_git_update()
            except Exception as exc:
                res = GitSyncResult(ok=False, changed=False, message=f"Error update GitHub: {exc}")

            def _finish() -> None:
                self._set_git_busy(False)
                if res.ok and res.changed:
                    self._error_msg = f"Update selesai ({res.commit_line or 'baru'}). Restart untuk menerapkan."
                    self._refresh_ui()
                    ask = messagebox.askyesno(
                        "Update Berhasil",
                        f"{res.message}\nCommit: {res.commit_line}\n\nRestart aplikasi sekarang agar perubahan aktif?",
                        parent=self.root,
                    )
                    if ask and self.on_restart_app is not None:
                        self.on_restart_app()
                elif res.ok:
                    self._error_msg = ""
                    self._refresh_ui()
                    extra = f"\nCommit: {res.commit_line}" if res.commit_line else ""
                    messagebox.showinfo("Info Update GitHub", f"{res.message}{extra}", parent=self.root)
                else:
                    self._error_msg = "Update GitHub gagal — lihat pesan detail."
                    self._refresh_ui()
                    messagebox.showerror("Update GitHub Gagal", res.message, parent=self.root)

            try:
                self.root.after(0, _finish)
            except tk.TclError:
                pass

        threading.Thread(target=_worker, daemon=True, name="hud-git-update").start()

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

    def update_progress(
        self,
        runs: int,
        refills: int,
        action: str,
        progress: ProgressSnapshot | None = None,
    ) -> None:
        self._last_runs = runs
        self._last_refills = refills
        self._last_action = action
        if progress is not None:
            self._progress = progress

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

    def _refresh_ui(self) -> None:
        runs_cap = "∞" if self.max_runs is None else str(self.max_runs)
        refills_cap = "∞" if self.max_refills is None else str(self.max_refills)
        self.header_lbl.configure(
            text=MISSION_MODE_LABELS.get(self.mission_mode, self.mission_mode)
        )
        self.error_lbl.configure(text=self._error_msg)

        if self.controller.stop_requested:
            self.toggle_btn.configure(
                text="BERHENTI",
                bg="#475569",
                activebackground="#475569",
                state=tk.DISABLED,
            )
            self.status_lbl.configure(
                text=f"Misi: {self._last_runs}/{runs_cap} | Status: Selesai/Berhenti"
            )
            return

        if self.controller.is_active:
            self.toggle_btn.configure(
                text="MACRO: ON  (Klik untuk OFF)",
                bg="#16a34a",
                activebackground="#15803d",
            )
            state_txt = "AKTIF"
        else:
            self.toggle_btn.configure(
                text="MACRO: OFF  (Klik untuk ON)",
                bg="#d97706",
                activebackground="#b45309",
            )
            state_txt = "DIJEDA (OFF)"

        if self.auto_recruit_friends:
            self.recruit_btn.configure(
                text="Recruit: ON",
                bg="#0284c7",
                activebackground="#0369a1",
            )
        else:
            self.recruit_btn.configure(
                text="Recruit: OFF",
                bg="#475569",
                activebackground="#334155",
            )

        if self.recruit_mode == "smart":
            self.recruit_mode_btn.configure(
                text="Mode: SMART (Lv<=Aku)",
                bg="#0d9488",
                activebackground="#0f766e",
            )
            self.friend1_combo.configure(state=tk.DISABLED)
            self.friend2_combo.configure(state=tk.DISABLED)
        else:
            self.recruit_mode_btn.configure(
                text="Mode: MANUAL",
                bg="#7c3aed",
                activebackground="#6d28d9",
            )
            combo_state = "normal" if self.auto_recruit_friends else tk.DISABLED
            self.friend1_combo.configure(state=combo_state)
            self.friend2_combo.configure(state=combo_state)

        if self.auto_switch_mission_enabled:
            self.switch_btn.configure(
                text="Switch: ON",
                bg="#9333ea",
                activebackground="#7e22ce",
            )
            self.switch_lv_spin.configure(state=tk.NORMAL)
            self.switch_mission_combo.configure(state="readonly")
        else:
            self.switch_btn.configure(
                text="Switch: OFF",
                bg="#475569",
                activebackground="#334155",
            )
            self.switch_lv_spin.configure(state=tk.DISABLED)
            self.switch_mission_combo.configure(state=tk.DISABLED)

        if self.manual_attack_override:
            self.attack_mode_btn.configure(
                text="Attack: MANUAL (Override)",
                bg="#ea580c",
                activebackground="#c2410c",
            )
            for combo in self.atk_combos:
                combo.configure(state="readonly")
        else:
            self.attack_mode_btn.configure(
                text="Attack: SESUAI SCRIPT",
                bg="#334155",
                activebackground="#475569",
            )
            for combo in self.atk_combos:
                combo.configure(state=tk.DISABLED)

        if self.auto_crop_game_area:
            self.crop_opt_btn.configure(
                text="Crop+Hemat: ON",
                bg="#0d9488",
                activebackground="#0f766e",
            )
        else:
            self.crop_opt_btn.configure(
                text="Crop+Hemat: OFF",
                bg="#475569",
                activebackground="#334155",
            )

        if self._shutdown_pending:
            self.shutdown_btn.configure(
                text="BATAL SHUTDOWN",
                bg="#f59e0b",
                activebackground="#d97706",
            )
        elif self.auto_shutdown_on_complete:
            self.shutdown_btn.configure(
                text="Shutdown: ON",
                bg="#b91c1c",
                activebackground="#991b1b",
            )
        else:
            self.shutdown_btn.configure(
                text="Shutdown: OFF",
                bg="#475569",
                activebackground="#334155",
            )

        if self.auto_login_enabled:
            self.login_btn.configure(
                text="Login: ON",
                bg="#0284c7",
                activebackground="#0369a1",
            )
        else:
            self.login_btn.configure(
                text="Login: OFF",
                bg="#475569",
                activebackground="#334155",
            )

        tok_txt = f"{self._last_refills}/{refills_cap}" if self.allow_token_refill else "OFF"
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

        self.status_lbl.configure(
            text=(
                f"Status: {state_txt} | Misi: {self._last_runs}/{runs_cap} | Sesi: {sess_str}\n"
                f"Waktu: {last_t} (Avg {avg_t}) | {xp_hr_txt} XP/j | ~{g_hr_txt} G/j\n"
                f"{lv_line} | Aksi: {self._last_action}\n"
                f"{target_line}"
            )
        )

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

    def run(self) -> None:
        self.root.after(200, self._poll_loop)
        self.root.mainloop()

    def close(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass
