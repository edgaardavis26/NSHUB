"""Build a sanitized, credential-free ZIP archive ready to share with friends."""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

from bot.config import BotConfig, default_templates_dict
from bot.git_sync import VERSION_FILE_NAME, _resolve_git_binary

FRIEND_EXCLUDED_TEMPLATES: frozenset[str] = frozenset(
    {
        "char_edgaar.png",
        "friend_emdiphi.png",
        "friend_hfsif.png",
        "friend_mrdng.png",
        "friend_recruit_emdiphi.png",
        "friend_recruit_wyz.png",
        "friend_siim.png",
        "friend_wyz.png",
        "popup_emdiphi_joined.png",
        "popup_wyz_joined.png",
        "btn_recruit_candidate_0.png",
        "btn_recruit_candidate_1.png",
        "btn_recruit_candidate_2.png",
        "btn_recruit_candidate_3.png",
    }
)

ROOT_EXPORT_FILES: tuple[str, ...] = (
    "run_bot.py",
    "requirements.txt",
    "README.md",
    "Install.bat",
    "NSHUB.bat",
    "config.example.json",
    "tools/UPDATE_TERBARU.bat",
    "tools/UPLOAD_UPDATE.bat",
)

CARA_PAKAI_TEMAN_TEXT = """============================================================
  NSHUB - Panduan Cepat (Ringan & Portable)
  Credits: edgaar, emdiphi & Wyz23
============================================================

1. INSTALL OTOMATIS (Cukup Sekali)
   - Pastikan Google Chrome atau Microsoft Edge sudah terinstall.
   - Klik 2x file: Install.bat
     (Otomatis install Python via WinGet jika belum terpasang, lalu
      menyiapkan library ringan di folder .venv lokal).
   - Tunggu sampai muncul tulisan "SELESAI! Macro siap digunakan."

2. CARA MENJALANKAN (Tanpa Mengganggu Kursor)
   - Klik 2x file: NSHUB.bat
     (Browser game + jendela kontrol NSHUB terbuka otomatis dengan mode
      hemat RAM/CPU & skala otomatis 960px / 1.0x di semua layar).
   - Login ke akun Ninja Saga kamu di browser, ATAU isi User & Pass
     di tab "Akun & Otomasi" pada HUD NSHUB lalu klik "Simpan".
   - Pilih Misi, Slot Karakter, dan Combat Script / Mode Manual
     lalu klik tombol "ON".
   - Di Discord, ketik !panel untuk kontrol visual atau !brain untuk
     melihat hasil belajar AI (Smart Self-Learning).

3. UPDATE OTOMATIS TANPA INSTALL GIT
   - Di HUD bagian bawah ada tombol "⬇ Update" (atau jalankan
     tools\\UPDATE_TERBARU.bat).
   - Update langsung diunduh dari GitHub publik tanpa perlu install Git!
   - File config.json, nshub_brain.json, dan templates_local milikmu
     TIDAK akan pernah tertimpa saat update.
"""


def build_sanitized_friend_config_dict() -> dict[str, object]:
    """Return a clean, credential-free BotConfig JSON dict tuned for a new user."""
    cfg = BotConfig(
        mission_name="Grade A (Lv 52) - Blacksmith's Trouble",
        mission_mode="blacksmith_trouble",
        game_region=None,
        auto_recruit_friends=True,
        recruit_mode="smart",
        recruit_friends=(),
        manual_attack_override=True,
        manual_attack_order=("slot_8", "slot_4", "attack"),
        input_mode="browser_cdp",
        browser_prefer_monitor="primary",
        discord_webhook_url="",
        discord_bot_token="",
        discord_channel_id="",
        discord_allowed_user_ids=(),
        character_name="Player",
        auto_refresh_minutes=120.0,
        auto_recover_stuck_seconds=150.0,
        auto_crop_game_area=False,
        low_resource_browser_mode=True,
        auto_switch_mission_enabled=False,
        target_level=None,
        auto_shutdown_on_complete=False,
        auto_login_enabled=True,
        login_username="",
        login_password="",
        login_history=[],
        templates=default_templates_dict(),
    )
    return {
        "mission_name": cfg.mission_name,
        "mission_mode": cfg.mission_mode,
        "templates_dir": cfg.templates_dir,
        "recordings_dir": cfg.recordings_dir,
        "game_region": None,
        "match_threshold": cfg.match_threshold,
        "brightness_tolerance": cfg.brightness_tolerance,
        "check_color": cfg.check_color,
        "max_runs": cfg.max_runs,
        "target_level": cfg.target_level,
        "allow_token_refill": cfg.allow_token_refill,
        "max_token_refills": cfg.max_token_refills,
        "auto_recruit_friends": cfg.auto_recruit_friends,
        "recruit_mode": cfg.recruit_mode,
        "recruit_friends": list(cfg.recruit_friends),
        "low_cp_charge_ratio": cfg.low_cp_charge_ratio,
        "combat_priority": list(cfg.combat_priority),
        "manual_attack_override": cfg.manual_attack_override,
        "manual_attack_order": list(cfg.manual_attack_order),
        "poll_interval_seconds": cfg.poll_interval_seconds,
        "click_delay_range": [cfg.click_delay_range[0], cfg.click_delay_range[1]],
        "post_action_wait_seconds": cfg.post_action_wait_seconds,
        "turn_action_retry_seconds": cfg.turn_action_retry_seconds,
        "max_battle_seconds": cfg.max_battle_seconds,
        "max_unknown_seconds": cfg.max_unknown_seconds,
        "target_select_mode": cfg.target_select_mode,
        "enemy_click_point": None,
        "input_mode": cfg.input_mode,
        "browser_cdp_port": cfg.browser_cdp_port,
        "browser_profile_dir": cfg.browser_profile_dir,
        "browser_url": cfg.browser_url,
        "browser_prefer_monitor": cfg.browser_prefer_monitor,
        "discord_webhook_url": cfg.discord_webhook_url,
        "discord_inactivity_seconds": cfg.discord_inactivity_seconds,
        "discord_report_interval_seconds": cfg.discord_report_interval_seconds,
        "discord_bot_token": cfg.discord_bot_token,
        "discord_channel_id": cfg.discord_channel_id,
        "discord_allowed_user_ids": list(cfg.discord_allowed_user_ids),
        "character_name": cfg.character_name,
        "auto_refresh_minutes": cfg.auto_refresh_minutes,
        "auto_recover_stuck_seconds": cfg.auto_recover_stuck_seconds,
        "max_session_minutes": cfg.max_session_minutes,
        "auto_crop_game_area": cfg.auto_crop_game_area,
        "low_resource_browser_mode": cfg.low_resource_browser_mode,
        "auto_switch_mission_enabled": cfg.auto_switch_mission_enabled,
        "auto_switch_at_level": cfg.auto_switch_at_level,
        "auto_switch_to_mission": cfg.auto_switch_to_mission,
        "auto_shutdown_on_complete": cfg.auto_shutdown_on_complete,
        "auto_login_enabled": cfg.auto_login_enabled,
        "login_username": cfg.login_username,
        "login_password": cfg.login_password,
        "login_history": [],
        "thanksgiving_enemy": cfg.thanksgiving_enemy,
        "eudemon_monster": cfg.eudemon_monster,
        "combat_skill_mode": cfg.combat_skill_mode,
        "priority_skills": list(cfg.priority_skills),
        "universal_use_jutsu": cfg.universal_use_jutsu,
        "universal_use_talent": cfg.universal_use_talent,
        "universal_jutsu_priority": list(cfg.universal_jutsu_priority),
        "universal_talent_priority": list(cfg.universal_talent_priority),
        "remaining_skills_random": cfg.remaining_skills_random,
        "interleave_talent_basic": cfg.interleave_talent_basic,
        "smart_hp_cp_awareness": cfg.smart_hp_cp_awareness,
        "low_cp_threshold": cfg.low_cp_threshold,
        "low_hp_threshold": cfg.low_hp_threshold,
        "browser_monitor_index": cfg.browser_monitor_index,
        "browser_maximized": cfg.browser_maximized,
        "character_slot": cfg.character_slot,
        "combat_scripts_dir": cfg.combat_scripts_dir,
        "combat_script_file": cfg.combat_script_file,
        "templates": {
            name: {
                "filename": spec.filename,
                "threshold": spec.threshold,
                "brightness_tolerance": spec.brightness_tolerance,
                "check_color": spec.check_color,
            }
            for name, spec in cfg.templates.items()
        },
    }


def build_friend_zip(base_dir: Path, output_zip: Path) -> tuple[Path, int]:
    """Package a sanitized NSHUB_UntukTeman.zip and return (path, file_count)."""
    base_dir = Path(base_dir)
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    prefix = "NSHUB"
    count = 0

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_name in ROOT_EXPORT_FILES:
            src = base_dir / rel_name
            if src.is_file():
                zf.write(src, f"{prefix}/{rel_name}")
                count += 1

        bot_dir = base_dir / "bot"
        if bot_dir.is_dir():
            for py_file in sorted(bot_dir.glob("*.py")):
                zf.write(py_file, f"{prefix}/bot/{py_file.name}")
                count += 1

        templates_dir = base_dir / "templates"
        if templates_dir.is_dir():
            for png_file in sorted(templates_dir.glob("*.png")):
                if png_file.name in FRIEND_EXCLUDED_TEMPLATES:
                    continue
                zf.write(png_file, f"{prefix}/templates/{png_file.name}")
                count += 1

        scripts_dir = base_dir / "combat_scripts"
        if scripts_dir.is_dir():
            for md_file in sorted(scripts_dir.glob("*.md")):
                zf.write(md_file, f"{prefix}/combat_scripts/{md_file.name}")
                count += 1

        data_dir = base_dir / "data"
        if data_dir.is_dir():
            for json_file in sorted(data_dir.glob("*.json")):
                zf.write(json_file, f"{prefix}/data/{json_file.name}")
                count += 1

        sanitized_cfg = json.dumps(build_sanitized_friend_config_dict(), indent=2, ensure_ascii=False) + "\n"
        zf.writestr(f"{prefix}/config.json", sanitized_cfg.encode("utf-8"))
        count += 1

        zf.writestr(f"{prefix}/CARA_PAKAI_TEMAN.txt", CARA_PAKAI_TEMAN_TEXT.encode("utf-8"))
        count += 1

        try:
            git_bin = _resolve_git_binary()
            sha_res = subprocess.run(
                [git_bin, "rev-parse", "HEAD"],
                cwd=str(base_dir),
                capture_output=True,
                text=True,
                timeout=8.0,
            )
            log_res = subprocess.run(
                [git_bin, "log", "-1", "--oneline"],
                cwd=str(base_dir),
                capture_output=True,
                text=True,
                timeout=8.0,
            )
            sha = sha_res.stdout.strip() if sha_res.returncode == 0 else ""
            commit_line = log_res.stdout.strip() if log_res.returncode == 0 else ""
            if sha:
                ver_json = json.dumps({"sha": sha, "commit": commit_line}, indent=2, ensure_ascii=False) + "\n"
                zf.writestr(f"{prefix}/{VERSION_FILE_NAME}", ver_json.encode("utf-8"))
                count += 1
        except Exception:
            pass

    return output_zip, count


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    out_zip, count = build_friend_zip(base_dir, base_dir / "NSHUB_UntukTeman.zip")
    size_kb = out_zip.stat().st_size / 1024.0
    print(f"Paket bersih berhasil dibuat: {out_zip} ({count} file, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
