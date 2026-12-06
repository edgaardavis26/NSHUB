"""CLI & Floating-HUD entrypoint for Ninja Saga Event Boss Smart Macro & Recorder."""

from __future__ import annotations

import argparse
from collections import deque
import logging
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Sequence

BASE_DIR = Path(__file__).resolve().parent


def build_restart_argv(argv: Sequence[str], *, was_active: bool) -> list[str]:
    """Build argv for post-update restart, auto-resuming ON when macro was active."""
    items = list(argv)
    if not was_active:
        return items
    out: list[str] = []
    skip_next = False
    for idx, arg in enumerate(items):
        if skip_next:
            skip_next = False
            continue
        if idx == 0:
            out.append(arg)
            continue
        if arg == "--start-paused":
            continue
        if arg == "--countdown":
            skip_next = True
            continue
        if arg.startswith("--countdown="):
            continue
        out.append(arg)
    out.extend(["--countdown", "0"])
    return out
_STARTED_HEADLESS_STDIO = (
    sys.stderr is None
    or sys.stdout is None
    or ("pythonw" in str(sys.executable).lower())
)


def _show_startup_error(
    title: str,
    message: str,
    *,
    tb: str = "",
    force_dialog: bool = False,
) -> None:
    """Persist startup error to debug/macro.log and show a visible Windows popup under pythonw."""
    log_path = BASE_DIR / "debug" / "macro.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n[STARTUP ERROR] {title}: {message}\n")
            if tb:
                fh.write(tb.rstrip() + "\n")
    except Exception:
        pass

    full_msg = f"{message}\n\nDetail log tersimpan di:\n{log_path}"
    if not (_STARTED_HEADLESS_STDIO or force_dialog):
        target_err = sys.stderr
        if target_err is not None:
            try:
                print(f"\n[!] {title}\n{full_msg}", file=target_err)
                if tb:
                    print(tb, file=target_err)
            except Exception:
                pass
        return

    shown = False
    try:
        import tkinter as _tk
        from tkinter import messagebox as _mb

        root = _tk.Tk()
        root.withdraw()
        _mb.showerror(title, full_msg, parent=root)
        root.destroy()
        shown = True
    except Exception:
        shown = False

    if not shown and os.name == "nt":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, full_msg, title, 0x10)
        except Exception:
            pass


try:
    from bot.amf_reader import format_daily_and_amf_report, resolve_friend_cards_with_amf
    from bot.autopilot import parse_fleet_slots
    from bot.custom_missions import CustomMissionSpec, load_custom_missions, save_custom_mission
    from bot.game_catalog import get_catalog_mission_by_key, list_catalog_missions
    from bot.hive_sync import export_anonymous_hive_brain, merge_community_hive_brain
    from bot.browser_cdp import (
        CdpBrowserSession,
        CdpInputBackend,
        CdpScreenBackend,
        find_monitor_index,
        list_monitor_choices,
        pick_target_monitor,
    )
    from bot.combat_script import ensure_default_combat_scripts
    from bot.config import (
        DEFAULT_COMBAT_PRIORITY,
        MISSION_MODE_LABELS,
        MISSION_MODES,
        RECRUIT_MODES,
        find_missing_heart_templates,
        find_missing_required_templates,
        format_manual_attack_item,
        load_config,
        save_config,
        upsert_login_history,
    )
    from bot.discord_notify import send_discord_webhook, send_discord_webhook_async
    from bot.discord_remote import DiscordRemoteBot
    from bot.dpi import enable_dpi_awareness, is_emergency_stop_triggered
    from bot.git_sync import (
        check_update_available,
        inspect_update_preview,
        pull_latest_from_github,
        push_changes_to_github,
    )
    from bot.hotkeys import GlobalHotkeyListener, MacroController
    from bot.overlay import MacroToggleHUD
    from bot.power import abort_pc_shutdown, schedule_pc_shutdown
    from bot.progress import (
        FriendCard,
        MissionProgressTracker,
        filter_eligible_friends,
        format_duration_short,
        read_hud_xp_and_level,
        scan_friendlist_cards,
    )
    from bot.runner import (
        BossMissionRunner,
        MssScreenBackend,
        PyAutoGuiInputBackend,
        StopReason,
    )
    from bot.vision import TemplateMatcher, load_templates
except Exception as _import_exc:
    if __name__ == "__main__":
        _show_startup_error(
            "NSHUB - Gagal Memuat Library",
            (
                f"Gagal memuat modul/library NSHUB:\n{_import_exc}\n\n"
                "Solusi: jalankan Install.bat (atau tools\\UPDATE_TERBARU.bat) lalu buka NSHUB.bat lagi."
            ),
            tb=traceback.format_exc(),
            force_dialog=True,
        )
        sys.exit(1)
    raise


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = []
    if sys.stdout is not None:
        handlers.append(logging.StreamHandler(sys.stdout))
    from logging.handlers import RotatingFileHandler

    log_dir = BASE_DIR / "debug"
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers.append(
        RotatingFileHandler(
            log_dir / "macro.log",
            maxBytes=3 * 1024 * 1024,
            backupCount=2,
            encoding="utf-8",
        )
    )
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


class _HudLogHandler(logging.Handler):
    """Routes Python log records directly into the MacroToggleHUD log panel."""

    def __init__(self, hud: MacroToggleHUD) -> None:
        super().__init__()
        self._hud = hud
        self.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._hud.append_log(self.format(record))
        except Exception:
            pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart Macro & Mouse Recorder untuk Event Boss Ninja Saga (Turkey -> Labu)."
    )
    parser.add_argument("--config", type=Path, default=BASE_DIR / "config.json")
    parser.add_argument(
        "--mode",
        choices=("smart", "record", "replay"),
        default="smart",
        help="smart = deteksi layar 10-step, record = rekam mouse/klik, replay = putar ulang rekaman",
    )
    parser.add_argument("--runs", type=int, default=None, help="Target jumlah putaran misi (0 = tanpa batas)")
    parser.add_argument("--target-level", type=int, default=None, help="Auto-stop saat mencapai level ini (0 = tanpa target)")
    parser.add_argument("--dry-run", action="store_true", help="Deteksi saja tanpa mengklik mouse")
    parser.add_argument("--duration", type=float, default=None, help="Batas waktu jalan dalam detik")
    parser.add_argument("--no-token-refill", action="store_true", help="Jangan beli Heart pakai 30 Token")
    parser.add_argument(
        "--mission",
        choices=MISSION_MODES,
        default=None,
        help="Pilih misi: turkey_pumpkin, eudemon_garden, assassins_plot, blacksmith_trouble, rock_village, atau fierce_cats",
    )
    parser.add_argument("--auto-recruit", dest="auto_recruit", action="store_true", default=None, help="Aktifkan Auto Recruit teman sebelum misi")
    parser.add_argument("--no-auto-recruit", dest="auto_recruit", action="store_false", help="Matikan Auto Recruit teman sebelum misi")
    parser.add_argument(
        "--recruit-mode",
        choices=RECRUIT_MODES,
        default=None,
        help="smart = otomatis pilih 2 teman level terdekat <= levelmu, manual = pakai daftar dropdown",
    )
    parser.add_argument(
        "--max-refills",
        type=int,
        default=None,
        help="Batas maksimal beli ulang Heart 30 Token/x (-1 = tanpa batas)",
    )
    parser.add_argument(
        "--priority",
        choices=("all_jutsus_attack_charge", "jutsu_attack_charge", "jutsu_charge"),
        default=None,
        help="Urutan aksi saat bertarung",
    )
    parser.add_argument("--target-mode", choices=("auto", "click_enemy"), default=None)
    parser.add_argument("--start-paused", action="store_true", help="Mulai dalam status OFF sampai ditoggle ON")
    parser.add_argument("--no-hud", action="store_true", help="Jalankan tanpa jendela floating ON/OFF")
    parser.add_argument(
        "--browser-bg",
        action="store_true",
        help="Mode monitor kanan tanpa mengganggu kursor (klik langsung via Chrome/Edge CDP)",
    )
    parser.add_argument(
        "--input-mode",
        choices=("desktop", "browser_cdp"),
        default=None,
        help="desktop = klik mouse Windows, browser_cdp = klik langsung di browser via CDP",
    )
    parser.add_argument("--cdp-port", type=int, default=None, help="Port Chrome/Edge CDP (default 9222)")
    parser.add_argument("--browser-url", type=str, default=None, help="URL Ninja Saga untuk mode browser_cdp")
    parser.add_argument(
        "--browser-profile-dir",
        type=str,
        default=None,
        help="Folder profil Chrome/Edge terpisah (default browser_profile)",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=None,
        help="Port web panel kontrol & healthcheck untuk deploy cloud/Docker",
    )
    parser.add_argument("--macro-file", type=Path, default=None, help="File JSON rekaman mouse")
    parser.add_argument("--speed", type=float, default=1.0, help="Kecepatan replay rekaman (default 1.0)")
    parser.add_argument("--debug-frames", action="store_true", help="Simpan screenshot debug jika timeout")
    parser.add_argument("--countdown", type=int, default=3, help="Hitung mundur sebelum mulai (detik)")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _countdown(seconds: int, hint: str) -> None:
    for sec in range(max(0, seconds), 0, -1):
        print(f"Mulai dalam {sec}... ({hint})", flush=True)
        time.sleep(1.0)


def _run_record(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    rec_dir = config.resolve_recordings_dir(BASE_DIR)
    macro_path = args.macro_file or (rec_dir / "last_macro.json")

    print("=" * 64)
    print("MODE REKAM GERAKAN & KLIK MOUSE")
    print(f"Area Scan : {config.game_region.to_dict() if config.game_region else 'Full monitor utama'}")
    print("Instruksi : Mainkan 1 putaran misi di browser seperti biasa.")
    print("Berhenti  : Tekan tombol F9 (atau F8) di keyboard kapan saja.")
    print("=" * 64)
    _countdown(args.countdown, "arahkan ke jendela browser Ninja Saga")

    from bot.recorder import MouseMacroRecorder

    screen = MssScreenBackend()
    recorder = MouseMacroRecorder(screen, rec_dir, game_region=config.game_region)

    def on_click(ev, idx: int) -> None:
        print(f"  [Rekam #{idx}] Klik di ({ev.x}, {ev.y}) | crop={ev.crop_file}", flush=True)

    try:
        print("MEREKAM... Silakan mainkan di browser. Tekan F9 setelah selesai.", flush=True)
        macro = recorder.record(
            name="turkey_pumpkin_recorded",
            max_seconds=args.duration,
            on_click=on_click,
        )
    finally:
        screen.close()

    macro.save(macro_path)
    print(f"\nRekaman disimpan ke: {macro_path}")
    print(f"Total event: {len(macro.events)} | Total klik tersimpan: {len(macro.click_events)}")
    print("Buka setup_wizard.py untuk memakai hasil crop klik sebagai template Smart Macro.")
    return 0


def _run_replay(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    rec_dir = config.resolve_recordings_dir(BASE_DIR)
    macro_path = args.macro_file or (rec_dir / "last_macro.json")
    if not macro_path.exists():
        print(f"\n[!] File rekaman tidak ditemukan: {macro_path}")
        print("Rekam dulu dengan: .venv\\Scripts\\python.exe run_bot.py --mode record\n")
        return 1

    from bot.recorder import MacroReplayer, RecordedMacro

    macro = RecordedMacro.load(macro_path)
    runs = args.runs or config.max_runs
    print("=" * 64)
    print(f"MODE REPLAY REKAMAN — {macro.name}")
    print(f"Total Klik/Move : {len(macro.click_events)} klik / {len(macro.events)} event")
    print(f"Target Putaran  : {runs}x | Kecepatan: {args.speed:.2f}x")
    print("Berhenti Cepat  : Tekan F8, geser mouse ke pojok (0, 0), atau Ctrl+C")
    print("=" * 64)
    _countdown(args.countdown, "pastikan browser berada di posisi awal menu yang sama")

    inputs = PyAutoGuiInputBackend(emergency_stop_fn=is_emergency_stop_triggered)
    replayer = MacroReplayer(inputs, emergency_stop_fn=is_emergency_stop_triggered)
    done = replayer.replay(macro, runs=runs, speed=args.speed)
    print(f"\nSelesai replay. Putaran tuntas: {done}/{runs}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)
    enable_dpi_awareness()

    if args.mode == "record":
        return _run_record(args)
    if args.mode == "replay":
        return _run_replay(args)

    config = load_config(args.config)
    if args.runs is not None:
        config.max_runs = None if args.runs <= 0 else args.runs
    if args.target_level is not None:
        config.target_level = None if args.target_level <= 0 else args.target_level
    if args.no_token_refill:
        config.allow_token_refill = False
    if args.mission is not None:
        config.mission_mode = args.mission
        config.mission_name = MISSION_MODE_LABELS.get(args.mission, config.mission_name)
    if args.auto_recruit is not None:
        config.auto_recruit_friends = bool(args.auto_recruit)
    if args.recruit_mode is not None:
        config.recruit_mode = args.recruit_mode
    if args.max_refills is not None:
        config.max_token_refills = None if args.max_refills < 0 else args.max_refills
    if args.priority == "all_jutsus_attack_charge":
        config.combat_priority = DEFAULT_COMBAT_PRIORITY
    elif args.priority == "jutsu_charge":
        config.combat_priority = ("jutsu_purple", "charge")
    elif args.priority == "jutsu_attack_charge":
        config.combat_priority = ("jutsu_purple", "attack", "charge")
    if args.target_mode is not None:
        config.target_select_mode = args.target_mode
    if args.browser_bg:
        config.input_mode = "browser_cdp"
    elif args.input_mode is not None:
        config.input_mode = args.input_mode
    if args.cdp_port is not None:
        config.browser_cdp_port = max(1024, args.cdp_port)
    if args.browser_url is not None:
        config.browser_url = args.browser_url
    if args.browser_profile_dir is not None:
        config.browser_profile_dir = args.browser_profile_dir

    use_cdp = config.input_mode == "browser_cdp"
    monitor_items = list_monitor_choices()
    monitor_choices = [(idx, label) for idx, _mon, label in monitor_items]
    if config.browser_monitor_index is not None and not (0 <= config.browser_monitor_index < len(monitor_items)):
        logging.getLogger("ninjasaga_boss_macro").info(
            "Monitor index %s tidak tersedia di PC ini (%d monitor terdeteksi) — reset ke pemilihan otomatis.",
            config.browser_monitor_index,
            len(monitor_items),
        )
        config.browser_monitor_index = None
    target_mon = (
        pick_target_monitor(config.browser_prefer_monitor, config.browser_monitor_index)
        if use_cdp
        else pick_target_monitor(config.browser_prefer_monitor, config.browser_monitor_index)
    )
    selected_monitor_idx = (
        config.browser_monitor_index
        if config.browser_monitor_index is not None and 0 <= config.browser_monitor_index < len(monitor_items)
        else find_monitor_index([m for _i, m, _l in monitor_items], target_mon)
    )

    missing = find_missing_required_templates(config, BASE_DIR)
    if missing:
        missing_lines = "\n".join(f"  - {item.name}.png : {item.title}" for item in missing[:8])
        print("\n[!] Template wajib berikut belum ada di folder templates/:")
        for item in missing:
            print(f"    - {item.name}.png : {item.title}")
        if not args.dry_run:
            logging.getLogger("ninjasaga_boss_macro").error(
                "Template wajib tidak lengkap (%d file):\n%s", len(missing), missing_lines
            )
            if not args.no_hud or _STARTED_HEADLESS_STDIO:
                _show_startup_error(
                    "NSHUB - Template Kurang",
                    (
                        f"Ada {len(missing)} file template wajib di folder templates/ belum tersedia:\n"
                        f"{missing_lines}\n\n"
                        "Jalankan tools\\UPDATE_TERBARU.bat untuk melengkapi file, atau setup_wizard.py."
                    ),
                )
            print("\nJalankan wizard setup/rekam dulu:")
            print("    .venv\\Scripts\\python.exe setup_wizard.py\n")
            return 1
        print("[DRY-RUN] Tetap lanjut mendeteksi template yang sudah ada...\n")

    missing_heart = find_missing_heart_templates(config, BASE_DIR)
    if missing_heart:
        print("\n[Peringatan] Template Step 3 (isi ulang Heart 30 Token) belum lengkap:")
        for name in missing_heart:
            print(f"    - {name}.png")
        print("Bot tetap bisa jalan saat Heart masih ada, tapi belum bisa auto-beli saat Heart 0.")
        print("Ambil lewat setup_wizard.py agar Step 3 aktif otomatis.\n")

    templates = load_templates(config, BASE_DIR)
    print("=" * 64)
    print(f"Ninja Saga Smart Macro — {config.mission_name}")
    print(f"Mode           : {'DRY-RUN (tidak mengklik)' if args.dry_run else 'AKTIF (otomatis klik)'}")
    runs_txt = "Tanpa batas (∞)" if config.max_runs is None else f"{config.max_runs} putaran"
    refill_limit_txt = "tanpa batas (∞)" if config.max_token_refills is None else f"maks {config.max_token_refills}x"
    print(f"Target Misi    : {runs_txt}")
    print(f"Auto 30 Token  : {'AKTIF (' + refill_limit_txt + ')' if config.allow_token_refill else 'NONAKTIF'}")
    recruit_names = ", ".join(config.recruit_friends)
    print(f"Auto Recruit   : {'AKTIF (' + recruit_names + ')' if config.auto_recruit_friends else 'NONAKTIF'}")
    print(f"Prioritas Skill: {' -> '.join(config.combat_priority)}")
    if use_cdp and target_mon is not None:
        print(
            f"Mode Kontrol   : BROWSER CDP (Tanpa ganggu kursor! Port {config.browser_cdp_port}) | "
            f"Target Monitor: {target_mon.width}x{target_mon.height} di ({target_mon.left}, {target_mon.top})"
        )
        print(f"Profil Browser : {config.resolve_browser_profile_dir(BASE_DIR)}")
        print("Toggle ON/OFF  : Klik tombol HUD | Tekan Alt+X | Ctrl+Alt+M | F8 (Pojok 0,0 nonaktif agar aman)")
    else:
        print(f"Mode Kontrol   : DESKTOP MOUSE | Area Scan: {config.game_region.to_dict() if config.game_region else 'Full monitor utama'}")
        print("Toggle ON/OFF  : Klik tombol HUD | Tekan Alt+X | Ctrl+Alt+M | F8 | Pojok (0,0)")
    print("Stop Total     : Tombol STOP di HUD | Tekan Ctrl+Alt+Q | Ctrl+C")
    print("=" * 64)

    cdp_session: CdpBrowserSession | None = None
    if use_cdp:
        cdp_session = CdpBrowserSession(
            port=config.browser_cdp_port,
            profile_dir=config.resolve_browser_profile_dir(BASE_DIR),
            target_url=config.browser_url,
            prefer_monitor=config.browser_prefer_monitor,
            monitor_index=config.browser_monitor_index,
            maximized=config.browser_maximized,
            auto_launch=True,
            auto_crop_game_area=config.auto_crop_game_area,
            low_resource_browser_mode=config.low_resource_browser_mode,
            enable_amf_listener=True,
            base_dir=BASE_DIR,
        )
        try:
            cdp_session.ensure_connected(wait_seconds=25.0)
        except Exception as exc:
            logging.getLogger("ninjasaga_boss_macro").error(
                "Gagal membuka/terhubung ke browser CDP: %s", exc
            )
            if not args.no_hud or _STARTED_HEADLESS_STDIO:
                _show_startup_error(
                    "NSHUB - Gagal Membuka Browser",
                    (
                        f"Tidak dapat terhubung ke Google Chrome / Edge:\n{exc}\n\n"
                        "Tips perbaikan cepat:\n"
                        "1. Pastikan Google Chrome atau Microsoft Edge sudah terinstall.\n"
                        "2. Jika masih ada jendela Chrome/Edge NSHUB terbuka, tutup dulu semuanya.\n"
                        "3. Coba jalankan NSHUB.bat lagi."
                    ),
                    tb=traceback.format_exc(),
                )
            print(f"\n[!] Gagal membuka/terhubung ke browser CDP: {exc}")
            return 1
        print(
            "Browser Ninja Saga siap di monitor kanan. Silakan login/buka menu game di jendela itu,\n"
            "lalu klik MACRO: ON di HUD (atau tekan Alt+X / F8). Kursormu tetap bebas di layar utama!\n"
        )

    if not args.start_paused and args.countdown > 0:
        _countdown(args.countdown, "pastikan Ninja Saga terlihat di browser")

    controller = MacroController(start_active=not args.start_paused)
    hotkey_listener = GlobalHotkeyListener(controller, enable_corner_failsafe=not use_cdp)
    hotkey_listener.start()

    debug_dir = (BASE_DIR / "debug") if args.debug_frames else None
    result_box: dict[str, object] = {
        "reason": StopReason.USER_INTERRUPTED,
        "runs": 0,
        "refills": 0,
    }
    def _on_toggle_recruit(enabled: bool) -> None:
        config.auto_recruit_friends = enabled
        logging.getLogger("ninjasaga_boss_macro").info(
            "Auto Recruit teman diubah ke: %s (%s)",
            "ON" if enabled else "OFF",
            config.recruit_mode.upper(),
        )

    def _on_toggle_recruit_mode(mode: str) -> None:
        config.recruit_mode = mode
        try:
            save_config(config, args.config)
        except Exception:
            pass
        logging.getLogger("ninjasaga_boss_macro").info(
            "Mode Recruit diubah ke: %s",
            "SMART (level terdekat <= aku)" if mode == "smart" else f"MANUAL ({', '.join(config.recruit_friends) or 'kosong'})",
        )

    def _on_change_friends(friends: tuple[str, ...]) -> None:
        config.recruit_friends = friends
        logging.getLogger("ninjasaga_boss_macro").info(
            "Daftar teman Auto Recruit diubah ke: %s",
            ", ".join(friends),
        )

    def _on_toggle_mission(mode: str) -> None:
        config.mission_mode = mode
        custom_map = {s.key: s for s in load_custom_missions(BASE_DIR)}
        if mode in custom_map:
            spec = custom_map[mode]
            config.mission_name = spec.label
            if spec.combat_script_file:
                config.combat_script_file = spec.combat_script_file
                config.manual_attack_override = False
                if active_runner_box.get("runner") is not None:
                    active_runner_box["runner"]._cached_combat_script = None
        else:
            cat_m = get_catalog_mission_by_key(BASE_DIR, mode)
            if cat_m is not None:
                config.mission_name = cat_m.dropdown_label
            else:
                config.mission_name = MISSION_MODE_LABELS.get(mode, mode)
        logging.getLogger("ninjasaga_boss_macro").info(
            "Mode Misi diubah ke: %s (%s)",
            config.mission_name,
            mode,
        )

    def _on_create_custom_mission(spec: CustomMissionSpec) -> None:
        save_custom_mission(BASE_DIR, spec)
        config.mission_mode = spec.key
        config.mission_name = spec.label
        if spec.combat_script_file:
            config.combat_script_file = spec.combat_script_file
            config.manual_attack_override = False
        try:
            save_config(config, args.config)
        except Exception:
            pass
        if active_runner_box.get("runner") is not None:
            active_runner_box["runner"].reload_custom_missions()
            active_runner_box["runner"]._cached_combat_script = None
        logging.getLogger("ninjasaga_boss_macro").info(
            "Misi Custom baru disimpan & dipilih: %s (Hal %d, Baris %d, Auto-Walk=%s)",
            spec.label,
            spec.page,
            spec.row,
            "ON" if spec.has_forest_walk else "OFF",
        )

    def _on_change_target_level(lv: int | None) -> None:
        config.target_level = lv
        logging.getLogger("ninjasaga_boss_macro").info(
            "Target Level diubah ke: %s",
            f"Lv {lv}" if lv is not None else "Tanpa Target",
        )

    def _on_scan_friends():
        amf_friends = []
        amf_stats = None
        if use_cdp and cdp_session is not None:
            frame = cdp_session.capture_frame_bgr()
            ox, oy = 0, 0
            amf_friends = cdp_session.get_amf_friends()
            amf_stats = cdp_session.get_amf_player_stats()
        else:
            tmp_screen = MssScreenBackend()
            try:
                frame, ox, oy = tmp_screen.grab(config.game_region)
            finally:
                tmp_screen.close()
        matcher = TemplateMatcher()
        stats = read_hud_xp_and_level(frame, ox, oy, matcher, templates.get("hud_cp_icon"))
        my_lv = stats.level if stats is not None else None
        if my_lv is None and amf_stats is not None and amf_stats.level is not None:
            my_lv = amf_stats.level
        if amf_friends:
            cards = [
                FriendCard(name=af.name, level=af.level, recruit_box=(0, 0, 0, 0))
                for af in amf_friends
            ]
            scan_source = "AMF"
        else:
            cards = scan_friendlist_cards(frame, ox, oy, templates.get("btn_recruit"), templates)
            scan_source = "OCR Visual"
        eligible = filter_eligible_friends(cards, my_lv)
        logging.getLogger("ninjasaga_boss_macro").info(
            "Scan friendlist (%s): Levelku=%s | Total=%d | AMF=%d | Memenuhi syarat (Lv <= aku)=%s",
            scan_source,
            my_lv,
            len(cards),
            len(amf_friends),
            [c.dropdown_label for c in eligible],
        )
        return my_lv, eligible

    def _on_fit_browser() -> str:
        if not (use_cdp and cdp_session is not None):
            return "Fit Layar hanya tersedia di mode Browser CDP."
        res = cdp_session.fit_game_to_viewport()
        if not res.get("ok"):
            return f"Fit Layar gagal: {res.get('reason') or 'kanvas tidak ditemukan'}"
        pct = int(round(float(res.get("zoom") or 1.0) * 100))
        return f"Fit Layar selesai: Zoom {pct}% | Kalibrasi 960px aktif!"

    latest_progress_box: dict[str, object] = {
        "snap": None,
        "runs": 0,
        "refills": 0,
        "last_action": "-",
        "roi_summary": [],
    }
    recent_logs: deque[str] = deque(maxlen=8)

    class _RecentLogBufferHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))

        def emit(self, record: logging.LogRecord) -> None:
            try:
                recent_logs.append(self.format(record))
            except Exception:
                pass

    logging.getLogger().addHandler(_RecentLogBufferHandler())

    def _on_change_webhook(url: str, minutes: float) -> None:
        config.discord_webhook_url = url
        config.discord_report_interval_seconds = max(0.0, minutes * 60.0)
        try:
            save_config(config, args.config)
        except Exception:
            pass
        if remote_bot is not None:
            remote_bot.reconfigure()
        logging.getLogger("ninjasaga_boss_macro").info(
            "Webhook disimpan (interval laporan: %s).",
            f"{minutes:g} menit" if minutes > 0 else "OFF",
        )

    def _on_test_webhook(url: str) -> None:
        def _send() -> None:
            log = logging.getLogger("ninjasaga_boss_macro")
            log.info("Mengirim Test Webhook info karakter ke Discord...")
            snap = latest_progress_box.get("snap")
            frame = None
            try:
                if use_cdp and cdp_session is not None:
                    frame, ox, oy = cdp_session.capture_frame_with_offset()
                else:
                    tmp_s = MssScreenBackend()
                    try:
                        frame, ox, oy = tmp_s.grab(config.game_region)
                    finally:
                        tmp_s.close()
                stats = read_hud_xp_and_level(frame, ox, oy, TemplateMatcher(), templates.get("hud_cp_icon"))
                if stats is not None:
                    tracker = MissionProgressTracker(
                        mission_mode=config.mission_mode,
                        target_level=config.target_level,
                    )
                    tracker.update_hud_stats(stats)
                    if snap is not None and getattr(snap, "avg_run_seconds", None):
                        tracker.record_run_duration(float(snap.avg_run_seconds))
                    snap = tracker.snapshot()
            except Exception:
                pass

            lv_str = f"Lv {snap.current_level}" if (snap and snap.current_level is not None) else "Belum terbaca"
            if snap and snap.current_xp is not None and snap.max_xp is not None and snap.max_xp > 0:
                pct = (snap.current_xp / float(snap.max_xp)) * 100.0
                xp_str = f"{snap.current_xp:,} / {snap.max_xp:,} ({pct:.1f}%)"
            else:
                xp_str = "Belum terbaca"
            if config.target_level is not None:
                if snap and snap.missions_to_target is not None:
                    eta_str = format_duration_short(snap.eta_seconds)
                    target_str = f"Lv {config.target_level} — ~{snap.missions_to_target} misi lagi (ETA: {eta_str})"
                else:
                    target_str = f"Lv {config.target_level} (menghitung...)"
            else:
                target_str = "Tidak diset"
            avg_str = format_duration_short(snap.avg_run_seconds if snap else None)
            xp_hr_str = f"{int(round(snap.xp_per_hour)):,}" if (snap and snap.xp_per_hour is not None) else "--"
            gold_hr_str = f"{int(round(snap.gold_per_hour)):,}" if (snap and snap.gold_per_hour is not None) else "--"
            ok = send_discord_webhook(
                url,
                title="🧪 Test Webhook — Info Karakter Ninja Saga",
                description=(
                    f"**Username:** `{config.character_name}`\n"
                    f"**Level:** {lv_str}\n"
                    f"**EXP:** {xp_str}\n"
                    f"**Kecepatan:** ~{xp_hr_str} XP/jam | ~{gold_hr_str} Gold/jam\n"
                    f"**Target Level:** {target_str}\n"
                    f"**Misi:** {config.mission_name} (Selesai: {latest_progress_box['runs']} | Rata-rata: {avg_str})"
                ),
                color=0x22C55E,
            )
            if ok:
                log.info("Test Webhook berhasil terkirim ke Discord!")
            else:
                log.warning("Test Webhook gagal terkirim. Periksa URL webhook & koneksi internet.")

        threading.Thread(target=_send, name="TestWebhookThread", daemon=True).start()

    def _on_change_automation(ref_min: float, stop_min: float | None, stuck_sec: float) -> None:
        config.auto_refresh_minutes = max(0.0, float(ref_min))
        config.max_session_minutes = stop_min
        config.auto_recover_stuck_seconds = max(0.0, float(stuck_sec))
        try:
            save_config(config, args.config)
        except Exception:
            pass
        logging.getLogger("ninjasaga_boss_macro").info(
            "Otomasi diperbarui: Auto-Refresh=%s | Auto-Stop=%s | Stuck Recovery=%s",
            f"{config.auto_refresh_minutes:g}m" if config.auto_refresh_minutes > 0 else "OFF",
            f"{config.max_session_minutes:g}m" if config.max_session_minutes else "OFF",
            f"{config.auto_recover_stuck_seconds:g}d" if config.auto_recover_stuck_seconds > 0 else "OFF",
        )

    def _on_change_auto_switch(enabled: bool, at_level: int, to_mission: str) -> None:
        config.auto_switch_mission_enabled = bool(enabled)
        config.auto_switch_at_level = max(1, min(100, int(at_level)))
        if to_mission in MISSION_MODE_LABELS:
            config.auto_switch_to_mission = to_mission
        try:
            save_config(config, args.config)
        except Exception:
            pass
        logging.getLogger("ninjasaga_boss_macro").info(
            "Auto-Switch Misi: %s (saat Lv >= %d -> %s)",
            "ON" if config.auto_switch_mission_enabled else "OFF",
            config.auto_switch_at_level,
            MISSION_MODE_LABELS.get(config.auto_switch_to_mission, config.auto_switch_to_mission),
        )

    def _on_toggle_resource_opt(enabled: bool) -> None:
        config.auto_crop_game_area = bool(enabled)
        config.low_resource_browser_mode = bool(enabled)
        if use_cdp and cdp_session is not None:
            cdp_session.low_resource_browser_mode = bool(enabled)
            cdp_session.set_auto_crop(config.auto_crop_game_area)
        try:
            save_config(config, args.config)
        except Exception:
            pass
        logging.getLogger("ninjasaga_boss_macro").info(
            "Crop+Hemat Browser: %s",
            "ON (area game di-crop + mute/hemat)" if enabled else "OFF (full viewport)",
        )

    def _on_change_manual_attack(
        override: bool,
        order: tuple[str, ...],
        mode: str | None = None,
    ) -> None:
        config.manual_attack_override = bool(override)
        config.manual_attack_order = tuple(order)
        if mode in ("slot", "name"):
            config.manual_attack_mode = mode
        try:
            save_config(config, args.config)
        except Exception:
            pass
        order_lbl = (
            " -> ".join(format_manual_attack_item(k) for k in order)
            if order
            else "Auto (Smart AI)"
        )
        logging.getLogger("ninjasaga_boss_macro").info(
            "Preferensi Attack diubah: %s",
            f"MANUAL [{config.manual_attack_mode}] ({order_lbl})"
            if override
            else f"SESUAI SCRIPT ({config.combat_script_file or 'klasik'})",
        )

    combat_scripts_dir = config.resolve_combat_scripts_dir(BASE_DIR)
    ensure_default_combat_scripts(combat_scripts_dir)

    def _on_change_combat_script(script_name: str) -> None:
        config.combat_script_file = script_name.strip() or "default.md"
        if active_runner_box.get("runner") is not None:
            active_runner_box["runner"]._cached_combat_script = None
        try:
            save_config(config, args.config)
        except Exception:
            pass
        logging.getLogger("ninjasaga_boss_macro").info(
            "Preset Script Attack diubah ke: %s",
            config.combat_script_file,
        )

    def _on_toggle_auto_shutdown(enabled: bool) -> None:
        config.auto_shutdown_on_complete = bool(enabled)
        try:
            save_config(config, args.config)
        except Exception:
            pass
        logging.getLogger("ninjasaga_boss_macro").info(
            "Auto-Shutdown PC saat target tercapai: %s",
            "ON (countdown 60 detik)" if enabled else "OFF",
        )

    def _on_abort_shutdown() -> bool:
        ok = abort_pc_shutdown()
        if ok:
            logging.getLogger("ninjasaga_boss_macro").info("Auto-Shutdown PC dibatalkan melalui HUD.")
        return ok

    remote_bot: DiscordRemoteBot | None = None
    hud: MacroToggleHUD | None = None

    def _on_restart_app() -> None:
        was_active = bool(controller.is_active)
        logging.getLogger("ninjasaga_boss_macro").info(
            "Memulai ulang aplikasi setelah update GitHub (auto_resume=%s)...",
            "ON" if was_active else "OFF",
        )
        controller.request_stop(source="HUD Update")
        if remote_bot is not None:
            try:
                remote_bot.stop()
            except Exception:
                pass
        try:
            hotkey_listener.stop()
        except Exception:
            pass
        if use_cdp and cdp_session is not None:
            try:
                cdp_session.close()
            except Exception:
                pass
        if hud is not None:
            try:
                hud.root.after(0, hud.close)
            except Exception:
                pass
        time.sleep(0.25)
        try:
            restart_argv = build_restart_argv(sys.argv, was_active=was_active)
            popen_kwargs: dict[str, object] = {"cwd": str(BASE_DIR)}
            if os.name == "nt":
                popen_kwargs["creationflags"] = (
                    getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
                    | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                )
            subprocess.Popen([sys.executable, *restart_argv], **popen_kwargs)
        except Exception as exc:
            logging.getLogger("ninjasaga_boss_macro").warning("Gagal restart otomatis: %s", exc)

    active_runner_box: dict[str, BossMissionRunner | None] = {"runner": None}

    def _on_select_thanksgiving_enemy(enemy_key: str) -> None:
        config.thanksgiving_enemy = enemy_key
        try:
            save_config(config, args.config)
        except Exception:
            pass
        if active_runner_box.get("runner") is not None:
            active_runner_box["runner"].pumpkin_selected_this_round = False
        logging.getLogger("ninjasaga_boss_macro").info("Target Bos Thanksgiving diubah ke: %s", enemy_key)

    def _on_select_eudemon_monster(monster_key: str) -> None:
        config.eudemon_monster = monster_key
        try:
            save_config(config, args.config)
        except Exception:
            pass
        if active_runner_box.get("runner") is not None:
            active_runner_box["runner"].monster_selected_this_round = False
        logging.getLogger("ninjasaga_boss_macro").info("Target Monster Eudemon diubah ke: %s", monster_key)

    def _on_select_max_runs(cap_val: int | None) -> None:
        config.max_runs = cap_val
        try:
            save_config(config, args.config)
        except Exception:
            pass
        logging.getLogger("ninjasaga_boss_macro").info(
            "Target jumlah battle diubah ke: %s", f"{cap_val}x" if cap_val is not None else "∞ (Tanpa Batas)"
        )

    def _on_reset_runs() -> None:
        if active_runner_box.get("runner") is not None:
            active_runner_box["runner"].reset_run_counter()
        logging.getLogger("ninjasaga_boss_macro").info("Counter putaran misi di-reset ke 0.")

    def _on_select_monitor(mon_idx: int, maximized: bool) -> None:
        config.browser_monitor_index = mon_idx
        config.browser_maximized = bool(maximized)
        if 0 <= mon_idx < len(monitor_items):
            mon_bounds = monitor_items[mon_idx][1]
            config.browser_prefer_monitor = "primary" if mon_bounds.is_primary else "secondary"
            if use_cdp and cdp_session is not None:
                try:
                    cdp_session.apply_monitor_bounds(
                        mon_bounds, maximized=config.browser_maximized, monitor_index=mon_idx
                    )
                except Exception as exc:
                    logging.getLogger("ninjasaga_boss_macro").warning("Gagal pindah monitor CDP: %s", exc)
        try:
            save_config(config, args.config)
        except Exception:
            pass

    def _on_select_character_slot(slot_num: int) -> None:
        config.character_slot = min(6, max(1, int(slot_num)))
        try:
            save_config(config, args.config)
        except Exception:
            pass
        logging.getLogger("ninjasaga_boss_macro").info("Slot Karakter Select Character diubah ke: #%d", config.character_slot)

    def _on_change_universal_combat(opts: dict[str, object]) -> None:
        mode = str(opts.get("combat_skill_mode", config.combat_skill_mode))
        if mode in ("classic", "universal", "smart_ai"):
            config.combat_skill_mode = mode
        if "ai_target_priority" in opts:
            ai_tgt = str(opts.get("ai_target_priority") or "smart").strip().lower()
            if ai_tgt in ("smart", "lowest_hp", "highest_hp"):
                config.ai_target_priority = ai_tgt
        prios = opts.get("priority_skills")
        if isinstance(prios, (list, tuple)) and len(prios) == 3:
            config.priority_skills = (str(prios[0]), str(prios[1]), str(prios[2]))
        if "universal_use_jutsu" in opts:
            config.universal_use_jutsu = bool(opts["universal_use_jutsu"])
        if "universal_use_talent" in opts:
            config.universal_use_talent = bool(opts["universal_use_talent"])
        j_prios = opts.get("universal_jutsu_priority")
        if isinstance(j_prios, (list, tuple)) and len(j_prios) == 3:
            config.universal_jutsu_priority = (str(j_prios[0]), str(j_prios[1]), str(j_prios[2]))
        t_prios = opts.get("universal_talent_priority")
        if isinstance(t_prios, (list, tuple)) and len(t_prios) == 3:
            config.universal_talent_priority = (str(t_prios[0]), str(t_prios[1]), str(t_prios[2]))
        if "remaining_skills_random" in opts:
            config.remaining_skills_random = bool(opts["remaining_skills_random"])
        if "interleave_talent_basic" in opts:
            config.interleave_talent_basic = bool(opts["interleave_talent_basic"])
        if "smart_hp_cp_awareness" in opts:
            config.smart_hp_cp_awareness = bool(opts["smart_hp_cp_awareness"])
        try:
            save_config(config, args.config)
        except Exception:
            pass
        if config.combat_skill_mode == "smart_ai":
            logging.getLogger("ninjasaga_boss_macro").info(
                "Mode Skill diperbarui: SMART AI (Target=%s | Talent=%s | Auto-Charge=%s)",
                config.ai_target_priority.upper(),
                "ON" if config.universal_use_talent else "OFF",
                "ON" if config.smart_hp_cp_awareness else "OFF",
            )
        else:
            logging.getLogger("ninjasaga_boss_macro").info(
                "Mode Skill diperbarui: %s (Jutsu[%s]: %s | Talent[%s]: %s)",
                config.combat_skill_mode.upper(),
                "ON" if config.universal_use_jutsu else "OFF",
                "->".join(config.universal_jutsu_priority),
                "ON" if config.universal_use_talent else "OFF",
                "->".join(config.universal_talent_priority),
            )

    def _on_change_login(enabled: bool, username: str, password: str) -> None:
        config.auto_login_enabled = bool(enabled)
        config.login_username = username.strip()
        config.login_password = password
        if config.login_username:
            config.login_history = upsert_login_history(
                config.login_history,
                config.login_username,
                config.login_password,
            )
        try:
            save_config(config, args.config)
        except Exception:
            pass
        logging.getLogger("ninjasaga_boss_macro").info(
            "Auto-Login diperbarui: %s (akun: '%s', riwayat tersimpan: %d).",
            "ON" if config.auto_login_enabled else "OFF",
            config.login_username or "-",
            len(config.login_history),
        )

    def _on_change_discord_bot(token: str, channel_id: str) -> None:
        nonlocal remote_bot
        config.discord_bot_token = token.strip()
        config.discord_channel_id = channel_id.strip()
        try:
            save_config(config, args.config)
        except Exception:
            pass
        if remote_bot is not None:
            if config.discord_bot_token:
                remote_bot.start()
            else:
                remote_bot.reconfigure()
        logging.getLogger("ninjasaga_boss_macro").info(
            "Discord Remote Bot %s.",
            "disimpan & diaktifkan (ketik !help / !ss di Discord)"
            if config.discord_bot_token
            else "dinonaktifkan (token kosong)",
        )

    def _on_toggle_autopilot(enabled: bool) -> None:
        config.career_autopilot_enabled = bool(enabled)
        try:
            save_config(config, args.config)
        except Exception:
            pass
        logging.getLogger("ninjasaga_boss_macro").info(
            "Career Auto-Pilot: %s",
            "ON (otomatis pilih misi XP/jam terbaik & Daily TP)" if enabled else "OFF",
        )

    def _on_change_fleet(slots: tuple[int, ...]) -> None:
        config.fleet_char_slots = parse_fleet_slots(slots)
        if active_runner_box.get("runner") is not None:
            active_runner_box["runner"].fleet_scheduler.configure(
                config.fleet_char_slots,
                current_slot=config.character_slot,
            )
        try:
            save_config(config, args.config)
        except Exception:
            pass
        logging.getLogger("ninjasaga_boss_macro").info(
            "Fleet Mode Slots diubah ke: %s",
            ",".join(str(s) for s in config.fleet_char_slots) if config.fleet_char_slots else "OFF",
        )

    def _on_sync_hive() -> dict[str, int]:
        export_anonymous_hive_brain(BASE_DIR)
        r_obj = active_runner_box.get("runner")
        brain_obj = r_obj.brain if r_obj is not None else None
        scene_obj = r_obj.scene_engine if r_obj is not None else None
        counts = merge_community_hive_brain(BASE_DIR, brain_obj, scene_obj)
        logging.getLogger("ninjasaga_boss_macro").info("Hive-Mind Sync selesai: %s", counts)
        return counts

    def _on_toggle_shadow_teach(enabled: bool, append: bool = False) -> str:
        config.shadow_teach_enabled = bool(enabled)
        r_obj = active_runner_box.get("runner")
        if enabled:
            if r_obj is not None:
                r_obj.start_mission_recording(config.mission_mode, config.mission_name, append=bool(append))
            return "Rekaman belajar manual (tambah langkah) aktif." if append else "Rekaman belajar manual aktif."
        msg = "Belajar manual dihentikan."
        if r_obj is not None:
            prof = r_obj.stop_and_learn_mission()
            msg = r_obj.shadow_teacher.format_compile_summary(prof)
        try:
            save_config(config, args.config)
        except Exception:
            pass
        return msg

    def _on_export_debug_bundle():
        from bot.debug_bundle import export_debug_bundle as _export_zip

        r_obj = active_runner_box.get("runner")
        if r_obj is not None:
            return r_obj.export_debug_bundle()
        diag = cdp_session.get_diagnostics_snapshot() if (use_cdp and cdp_session is not None) else {}
        return _export_zip(BASE_DIR, diagnostics=diag)

    def _on_show_calibration():
        from bot.debug_bundle import render_calibration_overlay

        if use_cdp and cdp_session is not None:
            frame, _ox, _oy = cdp_session.capture_frame_with_offset()
            stage_rect = cdp_session.get_stage_rect_in_frame()
            diag = cdp_session.get_diagnostics_snapshot()
        else:
            tmp_s = MssScreenBackend()
            try:
                frame, _ox, _oy = tmp_s.grab(config.game_region)
            finally:
                tmp_s.close()
            stage_rect = None
            diag = {}
        annotated = render_calibration_overlay(frame, stage_rect, diagnostics=diag)
        info = f"Frame: {frame.shape[1]}x{frame.shape[0]} | Stage: {stage_rect} | VP={diag.get('viewport')} | Scroll={diag.get('crop_scroll')}"
        return annotated, info

    custom_missions_list = load_custom_missions(BASE_DIR)
    if not args.no_hud:
        hud_pos = "+24+120"
        if use_cdp and target_mon is not None:
            hud_pos = f"+{target_mon.left + 20}+{target_mon.top + 20}"
        hud = MacroToggleHUD(
            controller,
            mission_name=config.mission_name,
            max_runs=config.max_runs,
            max_refills=config.max_token_refills,
            allow_token_refill=config.allow_token_refill,
            auto_recruit_friends=config.auto_recruit_friends,
            recruit_mode=config.recruit_mode,
            recruit_friends=config.recruit_friends,
            on_toggle_recruit=_on_toggle_recruit,
            on_toggle_recruit_mode=_on_toggle_recruit_mode,
            on_change_friends=_on_change_friends,
            on_scan_friends=_on_scan_friends,
            mission_mode=config.mission_mode,
            on_toggle_mission=_on_toggle_mission,
            catalog_missions=list_catalog_missions(BASE_DIR, include_builtins=False),
            custom_missions=custom_missions_list,
            on_create_custom_mission=_on_create_custom_mission,
            thanksgiving_enemy=config.thanksgiving_enemy,
            eudemon_monster=config.eudemon_monster,
            on_select_thanksgiving_enemy=_on_select_thanksgiving_enemy,
            on_select_eudemon_monster=_on_select_eudemon_monster,
            on_select_max_runs=_on_select_max_runs,
            on_reset_runs=_on_reset_runs,
            monitor_choices=monitor_choices,
            selected_monitor_index=selected_monitor_idx,
            browser_maximized=config.browser_maximized,
            on_select_monitor=_on_select_monitor,
            on_fit_browser=_on_fit_browser,
            character_slot=config.character_slot,
            on_select_character_slot=_on_select_character_slot,
            target_level=config.target_level,
            on_change_target_level=_on_change_target_level,
            discord_webhook_url=config.discord_webhook_url,
            discord_report_minutes=(config.discord_report_interval_seconds / 60.0),
            on_change_webhook=_on_change_webhook,
            on_test_webhook=_on_test_webhook,
            auto_refresh_minutes=config.auto_refresh_minutes,
            max_session_minutes=config.max_session_minutes,
            auto_recover_stuck_seconds=config.auto_recover_stuck_seconds,
            auto_crop_game_area=config.auto_crop_game_area,
            low_resource_browser_mode=config.low_resource_browser_mode,
            auto_switch_mission_enabled=config.auto_switch_mission_enabled,
            auto_switch_at_level=config.auto_switch_at_level,
            auto_switch_to_mission=config.auto_switch_to_mission,
            on_change_automation=_on_change_automation,
            on_change_auto_switch=_on_change_auto_switch,
            on_toggle_resource_opt=_on_toggle_resource_opt,
            manual_attack_override=config.manual_attack_override,
            manual_attack_mode=config.manual_attack_mode,
            manual_attack_order=config.manual_attack_order,
            on_change_manual_attack=_on_change_manual_attack,
            base_dir=BASE_DIR,
            combat_script_file=config.combat_script_file,
            combat_scripts_dir=combat_scripts_dir,
            on_change_combat_script=_on_change_combat_script,
            combat_skill_mode=config.combat_skill_mode,
            ai_target_priority=config.ai_target_priority,
            priority_skills=config.priority_skills,
            universal_use_jutsu=config.universal_use_jutsu,
            universal_use_talent=config.universal_use_talent,
            universal_jutsu_priority=config.universal_jutsu_priority,
            universal_talent_priority=config.universal_talent_priority,
            remaining_skills_random=config.remaining_skills_random,
            interleave_talent_basic=config.interleave_talent_basic,
            smart_hp_cp_awareness=config.smart_hp_cp_awareness,
            on_change_universal_combat=_on_change_universal_combat,
            auto_shutdown_on_complete=config.auto_shutdown_on_complete,
            on_toggle_auto_shutdown=_on_toggle_auto_shutdown,
            on_abort_shutdown=_on_abort_shutdown,
            discord_bot_token=config.discord_bot_token,
            discord_channel_id=config.discord_channel_id,
            on_change_discord_bot=_on_change_discord_bot,
            auto_login_enabled=config.auto_login_enabled,
            login_username=config.login_username,
            login_password=config.login_password,
            login_history=config.login_history,
            on_change_login=_on_change_login,
            on_git_update=(lambda mode="rebase": pull_latest_from_github(BASE_DIR, install_requirements=True, mode=mode)),
            on_git_upload=(lambda msg: push_changes_to_github(BASE_DIR, commit_message=msg)),
            on_check_update=(lambda: check_update_available(BASE_DIR)),
            on_inspect_update=(lambda: inspect_update_preview(BASE_DIR)),
            on_restart_app=_on_restart_app,
            career_autopilot_enabled=config.career_autopilot_enabled,
            fleet_char_slots=config.fleet_char_slots,
            on_toggle_autopilot=_on_toggle_autopilot,
            on_change_fleet=_on_change_fleet,
            on_sync_hive=_on_sync_hive,
            shadow_teach_enabled=config.shadow_teach_enabled,
            on_toggle_shadow_teach=_on_toggle_shadow_teach,
            on_export_debug_bundle=_on_export_debug_bundle,
            on_show_calibration=_on_show_calibration,
            on_capture_live_frame=(lambda: _capture_live_view_frame()),
            on_open_web_live=(lambda: _ensure_local_web_live_url()),
            require_friend_selection=False,
            position=hud_pos,
        )
        hud_log_handler = _HudLogHandler(hud)
        logging.getLogger().addHandler(hud_log_handler)
        hud.append_log("Macro siap! Pilih Misi & Mode Recruit (Smart/Manual/OFF), lalu klik MACRO: ON.")

    def _capture_remote_frame():
        try:
            r_obj = active_runner_box.get("runner")
            if r_obj is not None:
                ctx = getattr(r_obj, "_last_frame_ctx", None)
                if ctx is not None and ctx[0] is not None and controller.is_active:
                    return ctx[0]
            if use_cdp and cdp_session is not None:
                return cdp_session.capture_frame_with_offset()[0]
            tmp_s = MssScreenBackend()
            try:
                f, _ox, _oy = tmp_s.grab(config.game_region)
                return f
            finally:
                tmp_s.close()
        except Exception as exc:
            logging.getLogger("ninjasaga_boss_macro").warning("Gagal ambil screenshot untuk Discord: %s", exc)
            return None

    def _capture_live_view_frame():
        r_obj = active_runner_box.get("runner")
        if r_obj is not None:
            ctx = getattr(r_obj, "_last_frame_ctx", None)
            if ctx is not None and ctx[0] is not None and controller.is_active:
                return ctx[0]
        return _capture_remote_frame()

    web_server_box: dict[str, Any] = {"server": None}

    def _web_switch_mission(mode: str) -> bool:
        try:
            config.mission_mode = mode
            config.mission_name = MISSION_MODE_LABELS.get(mode, mode)
            r_obj = active_runner_box.get("runner")
            if r_obj is not None:
                r_obj.config.mission_mode = mode
                r_obj.config.mission_name = config.mission_name
                r_obj.progress.mission_mode = mode
            save_config(config, config_path)
            return True
        except Exception:
            return False

    def _web_reload_tab() -> bool:
        try:
            r_obj = active_runner_box.get("runner")
            if r_obj is not None and hasattr(r_obj.screen, "reload"):
                return bool(r_obj.screen.reload())
            if cdp_session is not None:
                return bool(cdp_session.reload())
        except Exception:
            pass
        return False

    def _web_update_settings(payload: dict[str, object]) -> dict[str, object]:
        updated: dict[str, object] = {}
        for key in ("auto_sage_mode_enabled", "smart_finisher_enabled", "proactive_antilag_refresh"):
            if key in payload and hasattr(config, key):
                val = bool(payload[key])
                setattr(config, key, val)
                r_obj = active_runner_box.get("runner")
                if r_obj is not None and hasattr(r_obj.config, key):
                    setattr(r_obj.config, key, val)
                updated[key] = val
        if updated:
            try:
                save_config(config, config_path)
            except Exception:
                pass
        return updated

    def _ensure_local_web_live_url() -> str | None:
        srv = web_server_box.get("server")
        if srv is not None:
            return f"http://127.0.0.1:{srv.port}/"
        try:
            from bot.cloud_web import CloudWebServer

            port = int(args.web_port) if args.web_port is not None else 8081
            srv = CloudWebServer(
                controller,
                config,
                host="0.0.0.0",
                port=port,
                on_switch_mission=_web_switch_mission,
                on_reload_tab=_web_reload_tab,
                on_update_settings=_web_update_settings,
            )
            srv.start()
            web_server_box["server"] = srv
            fr = _capture_live_view_frame()
            if fr is not None:
                srv.update_preview_frame(fr)
            return f"http://127.0.0.1:{port}/"
        except Exception as exc:
            logging.getLogger("ninjasaga_boss_macro").warning("Gagal membuka Web Live View: %s", exc)
            return None

    def _reload_remote_browser() -> bool:
        if use_cdp and cdp_session is not None:
            ok = cdp_session.reload()
            if ok and active_runner_box.get("runner") is not None:
                active_runner_box["runner"].notify_external_reload()
            return ok
        return False

    def _try_remote_login(username: str, password: str) -> str:
        if use_cdp and cdp_session is not None:
            return cdp_session.try_web_auto_login(username, password)
        return "none"

    def _on_remote_config_changed() -> None:
        try:
            save_config(config, args.config)
        except Exception:
            pass
        if hud is not None:
            hud.sync_remote_settings(
                mission_mode=config.mission_mode,
                auto_recruit_friends=config.auto_recruit_friends,
                recruit_mode=config.recruit_mode,
                target_level=config.target_level,
                manual_attack_override=config.manual_attack_override,
                manual_attack_mode=config.manual_attack_mode,
                manual_attack_order=config.manual_attack_order,
                auto_shutdown_on_complete=config.auto_shutdown_on_complete,
                combat_skill_mode=config.combat_skill_mode,
                remaining_skills_random=config.remaining_skills_random,
                universal_use_talent=config.universal_use_talent,
                smart_hp_cp_awareness=config.smart_hp_cp_awareness,
                thanksgiving_enemy=config.thanksgiving_enemy,
                eudemon_monster=config.eudemon_monster,
                combat_script_file=config.combat_script_file,
                auto_login_enabled=config.auto_login_enabled,
                login_username=config.login_username,
                login_password=config.login_password,
                login_history=config.login_history,
            )

    remote_bot = DiscordRemoteBot(
        config,
        controller,
        capture_frame_fn=_capture_remote_frame,
        get_status_fn=lambda: dict(latest_progress_box),
        reload_browser_fn=_reload_remote_browser,
        on_config_changed=_on_remote_config_changed,
        on_shutdown_changed=(lambda pending: hud.set_shutdown_pending(pending) if hud is not None else None),
        try_login_fn=_try_remote_login,
        on_update_app=(lambda: pull_latest_from_github(BASE_DIR, install_requirements=True)),
        on_restart_app=_on_restart_app,
        on_reset_runs=_on_reset_runs,
        get_recent_logs_fn=lambda: list(recent_logs),
        get_brain_report_fn=(
            lambda: "\n\n".join(
                part
                for part in (
                    active_runner_box["runner"].brain.format_brain_report(),
                    active_runner_box["runner"].scene_engine.format_scene_report(),
                )
                if part
            )
            if active_runner_box.get("runner") is not None
            else ""
        ),
        get_daily_report_fn=(
            lambda: format_daily_and_amf_report(cdp_session.get_amf_snapshot())
            if (use_cdp and cdp_session is not None)
            else ""
        ),
    )
    if config.discord_bot_token:
        remote_bot.start()

    if args.web_port is not None:
        from bot.cloud_web import CloudWebServer

        web_server = CloudWebServer(
            controller,
            config,
            host="0.0.0.0",
            port=args.web_port,
            on_switch_mission=_web_switch_mission,
            on_reload_tab=_web_reload_tab,
            on_update_settings=_web_update_settings,
        )
        web_server.start()
        web_server_box["server"] = web_server
        if use_cdp and cdp_session is not None:
            try:
                web_server.update_preview_frame(cdp_session.capture_frame_bgr())
            except Exception:
                pass

    consecutive_errors = 0

    def _on_step(outcome, runs: int, refills: int, progress=None) -> None:
        nonlocal consecutive_errors
        if outcome.clicked_template:
            consecutive_errors = 0
        latest_progress_box["runs"] = runs
        latest_progress_box["refills"] = refills
        action_label = outcome.clicked_template or outcome.action
        latest_progress_box["last_action"] = action_label
        if progress is not None:
            latest_progress_box["snap"] = progress
        if active_runner_box.get("runner") is not None:
            latest_progress_box["roi_summary"] = active_runner_box["runner"].progress.get_roi_summary()
            latest_progress_box["all_time_roi_summary"] = active_runner_box["runner"].brain.get_all_time_roi_summary()
        if hud is not None:
            r_obj = active_runner_box.get("runner")
            enemy_txt = r_obj.last_enemy_summary if r_obj is not None else ""
            learn_txt = getattr(r_obj, "_last_learning_summary", "") if r_obj is not None else ""
            hud.update_progress(
                runs,
                refills,
                action_label,
                progress=progress,
                enemy_summary=enemy_txt,
                learning_summary=learn_txt,
            )
            if use_cdp and cdp_session is not None:
                try:
                    snap_fn = getattr(cdp_session, "get_amf_snapshot", None)
                    if callable(snap_fn):
                        amf_s = snap_fn()
                        if amf_s and amf_s.skill_loadout:
                            sl = amf_s.skill_loadout
                            hud.update_equipped_skills(
                                tuple(sl.equipped_skill_ids or ()),
                                tuple(sl.bloodline_skill_ids or ()),
                                tuple(sl.senjutsu_skill_ids or ()),
                            )
                except Exception:
                    pass
        srv = web_server_box.get("server")
        if srv is not None:
            srv.update_progress(runs, refills, action_label)
            r_obj = active_runner_box.get("runner")
            if r_obj is not None:
                try:
                    ana = r_obj.get_analytics_snapshot()
                    if progress is not None:
                        ana["current_xp"] = progress.current_xp
                        ana["max_xp"] = progress.max_xp
                        ana["last_duration"] = progress.last_run_seconds
                        ana["eta_text"] = (
                            f"Lv {progress.target_level} (~{progress.missions_to_target}x · {format_duration_short(progress.eta_seconds)})"
                            if (progress.target_level is not None and progress.missions_to_target is not None)
                            else "--"
                        )
                    srv.update_analytics(ana)
                except Exception:
                    pass

    def _runner_worker() -> None:
        nonlocal consecutive_errors
        worker_started_at = time.monotonic()
        if use_cdp:
            assert cdp_session is not None
            raw_screen = CdpScreenBackend(cdp_session)
            inputs = CdpInputBackend(cdp_session, controller=controller)
        else:
            raw_screen = MssScreenBackend()
            inputs = PyAutoGuiInputBackend(controller=controller)

        class _PreviewScreenProxy:
            def grab(self, region=None):
                frame, ox, oy = raw_screen.grab(region)
                srv = web_server_box.get("server")
                if srv is not None:
                    srv.update_preview_frame(frame)
                return frame, ox, oy

            def reload(self) -> bool:
                rel = getattr(raw_screen, "reload", None)
                return bool(rel()) if callable(rel) else False

            def try_auto_login(self, username: str, password: str) -> str:
                fn = getattr(raw_screen, "try_auto_login", None)
                return str(fn(username, password)) if callable(fn) else "none"

            def get_amf_friends(self):
                fn = getattr(raw_screen, "get_amf_friends", None)
                return fn() if callable(fn) else []

            def get_amf_player_stats(self):
                fn = getattr(raw_screen, "get_amf_player_stats", None)
                return fn() if callable(fn) else None

            def get_amf_snapshot(self):
                fn = getattr(raw_screen, "get_amf_snapshot", None)
                return fn() if callable(fn) else None

            @property
            def session(self):
                return getattr(raw_screen, "session", None)

            def get_stage_rect_in_frame(self):
                fn = getattr(raw_screen, "get_stage_rect_in_frame", None)
                return fn() if callable(fn) else None

            def force_recalibrate(self) -> None:
                fn = getattr(raw_screen, "force_recalibrate", None)
                if callable(fn):
                    fn()

            def close(self) -> None:
                raw_screen.close()

        screen = _PreviewScreenProxy()
        runner = BossMissionRunner(
            config,
            templates,
            screen,
            inputs,
            dry_run=args.dry_run,
            debug_dir=debug_dir,
            base_dir=BASE_DIR,
            controller=controller,
            on_step=_on_step,
            on_mission_switched=(lambda mode, _name: hud.sync_mission_mode(mode) if hud is not None else None),
        )
        active_runner_box["runner"] = runner
        try:
            while not controller.stop_requested:
                remaining_sec: float | None = None
                if args.duration is not None:
                    remaining_sec = max(0.0, args.duration - (time.monotonic() - worker_started_at))
                    if remaining_sec <= 0.0:
                        result_box["reason"] = StopReason.USER_INTERRUPTED
                        break
                try:
                    reason = runner.run_forever(max_seconds=remaining_sec)
                    result_box["reason"] = reason
                    result_box["runs"] = runner.runs_completed
                    result_box["refills"] = runner.token_refills_used
                    target_completed = reason in (
                        StopReason.TARGET_LEVEL_REACHED,
                        StopReason.MAX_RUNS_REACHED,
                        StopReason.SESSION_TIME_REACHED,
                    )
                    shutdown_scheduled = False
                    if target_completed and config.auto_shutdown_on_complete and not args.dry_run:
                        shutdown_scheduled = schedule_pc_shutdown(delay_seconds=60, reason=reason.value)
                        if shutdown_scheduled:
                            logging.getLogger("ninjasaga_boss_macro").warning(
                                "Target (%s) tercapai — PC akan mati otomatis dalam 60 detik! "
                                "Tekan BATAL SHUTDOWN di HUD atau jalankan 'shutdown /a' untuk membatalkan.",
                                reason.value,
                            )
                            if config.discord_webhook_url:
                                send_discord_webhook_async(
                                    config.discord_webhook_url,
                                    title="🔌 Auto-Shutdown PC (60 detik)",
                                    description=(
                                        f"**Alasan Selesai:** `{reason.value}`\n"
                                        f"**Misi Selesai:** {runner.runs_completed}\n"
                                        "**Status:** PC akan mati otomatis dalam 60 detik."
                                    ),
                                    color=0xEF4444,
                                )
                            if hud is not None:
                                hud.set_shutdown_pending(True)
                    if (
                        (web_server_box.get("server") is not None or hud is not None)
                        and not controller.stop_requested
                        and (shutdown_scheduled or reason != StopReason.MAX_RUNS_REACHED or hud is not None)
                    ):
                        controller.set_active(False, reason.value)
                        msg = (
                            f"Target tercapai ({reason.value})! PC mati dalam 60d — klik BATAL SHUTDOWN untuk batalkan."
                            if shutdown_scheduled
                            else f"Macro berhenti otomatis ({reason.value}) — cek log di bawah. Ubah pengaturan lalu klik ON lagi."
                        )
                        if hud is not None:
                            hud.set_notice(msg)
                            hud.update_progress(
                                runner.runs_completed,
                                runner.token_refills_used,
                                f"Dijeda ({reason.value})",
                                progress=runner.progress.snapshot(),
                            )
                        srv_stop = web_server_box.get("server")
                        if srv_stop is not None:
                            srv_stop.update_progress(
                                runner.runs_completed,
                                runner.token_refills_used,
                                f"Dijeda ({reason.value}) - cek noVNC & klik ON lagi",
                            )
                        runner.stop_reason = None
                        runner.unknown_since = None
                        runner._reset_battle_state()
                        runner.session_started_at = runner.clock()
                        continue
                    break
                except Exception as exc:
                    consecutive_errors += 1
                    logging.getLogger("ninjasaga_boss_macro").exception(
                        "Error sementara saat menjalankan macro (#%d): %s",
                        consecutive_errors,
                        exc,
                    )
                    if use_cdp and cdp_session is not None:
                        cdp_session.close()
                    if consecutive_errors >= 25 or controller.stop_requested:
                        result_box["reason"] = StopReason.USER_INTERRUPTED
                        break
                    runner.stop_reason = None
                    runner.unknown_since = None
                    controller.sleep_interruptible(1.5)
        finally:
            result_box["runs"] = runner.runs_completed
            result_box["refills"] = runner.token_refills_used
            screen.close()
            controller.request_stop("runner_selesai")

    try:
        if hud is not None:
            worker = threading.Thread(target=_runner_worker, name="MacroRunnerThread", daemon=True)
            worker.start()
            try:
                hud.run()
            except KeyboardInterrupt:
                controller.request_stop("Ctrl+C")
            worker.join(timeout=3.0)
        else:
            try:
                _runner_worker()
            except KeyboardInterrupt:
                controller.request_stop("Ctrl+C")
    finally:
        if remote_bot is not None:
            remote_bot.stop()
        hotkey_listener.stop()
        srv_final = web_server_box.get("server")
        if srv_final is not None:
            srv_final.stop()

    reason = result_box["reason"]
    print(
        f"\nSelesai. Misi tuntas: {result_box['runs']} | "
        f"Refill 30 Token: {result_box['refills']}x | Alasan: {reason.value}"
    )
    return (
        0
        if reason
        in (
            StopReason.MAX_RUNS_REACHED,
            StopReason.TARGET_LEVEL_REACHED,
            StopReason.SESSION_TIME_REACHED,
            StopReason.USER_INTERRUPTED,
        )
        else 2
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as _fatal_exc:
        _tb = traceback.format_exc()
        _show_startup_error(
            "NSHUB Error",
            f"NSHUB gagal dibuka:\n{_fatal_exc}",
            tb=_tb,
            force_dialog=_STARTED_HEADLESS_STDIO,
        )
        sys.exit(1)
