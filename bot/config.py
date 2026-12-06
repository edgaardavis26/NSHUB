"""Configuration loader, template catalog, and safety bounds for Event Boss macro."""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TemplateCatalogItem:
    """Metadata describing a UI template and capture instructions."""

    name: str
    title: str
    required: bool
    instruction: str
    default_threshold: float = 0.85
    default_brightness_tolerance: float = 0.25
    default_check_color: bool = True


TEMPLATE_CATALOG: tuple[TemplateCatalogItem, ...] = (
    TemplateCatalogItem(
        name="char_edgaar",
        title="00a. Kartu Karakter 'edgaar' (Select Character)",
        required=False,
        instruction="Teks nama karakter 'edgaar' di layar Select Character (tanpa angka level agar tetap cocok saat naik level).",
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="char_slot_level",
        title="00a2. Kartu Karakter Umum ('Level' — Semua Akun)",
        required=False,
        instruction="Label oranye 'Level' pada kartu karakter terisi di layar Select Character agar semua akun bisa auto-pilih karakter pertama.",
        default_threshold=0.84,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_char_play",
        title="00b. Tombol 'Play' Hijau (Select Character)",
        required=False,
        instruction="Tombol 'Play' hijau di pojok kanan bawah setelah karakter 'edgaar' dipilih (menguning).",
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="friend_wyz",
        title="0a. Nama Teman 'Wyz' (Auto-Recruit)",
        required=False,
        instruction="Teks nama kuning 'Wyz' tepat di atas tombol Recruit pada bar teman di Main Menu.",
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="friend_emdiphi",
        title="0b. Nama Teman 'emdiphi' (Auto-Recruit)",
        required=False,
        instruction="Teks nama kuning 'emdiphi' tepat di atas tombol Recruit pada bar teman di Main Menu.",
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="friend_mrdng",
        title="0b2. Nama Teman 'Mr.DNG / bangdanz' (Auto-Recruit)",
        required=False,
        instruction="Teks username kuning 'bangdanz' (Mr.DNG) tepat di atas tombol Recruit.",
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="friend_siim",
        title="0b3. Nama Teman 'siim / opang67' (Auto-Recruit)",
        required=False,
        instruction="Teks username kuning 'opang67' (siim) tepat di atas tombol Recruit.",
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="friend_hfsif",
        title="0b4. Nama Teman 'hfsif' (Auto-Recruit)",
        required=False,
        instruction="Teks username kuning 'hfsif' tepat di atas tombol Recruit.",
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_recruit",
        title="0c. Tombol 'Recruit' Oranye (Auto-Recruit)",
        required=False,
        instruction="Tombol oranye 'Recruit' di bawah nama teman (hanya dicari tepat di bawah Wyz / emdiphi).",
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="banner_joined_party",
        title="0d. Banner 'joined your party!'",
        required=False,
        instruction="Notifikasi atas '... joined your party!' saat teman berhasil di-invite ke party.",
        default_threshold=0.80,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="popup_cannot_recruit",
        title="0e. Popup 'You cannot recruit new teammate...'",
        required=False,
        instruction="Popup error jika sudah berada di dalam party teman/NPC; bot akan klik centang hijau dan langsung lanjut misi.",
        default_threshold=0.82,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="popup_max_friends",
        title="0e2. Popup 'You cannot recruit more than 2 friends...'",
        required=False,
        instruction="Popup peringatan saat party sudah 2 teman ('You cannot recruit more than 2 friends at the same time.'); klik centang hijau lalu lanjut misi.",
        default_threshold=0.80,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="btn_recruit_error_ok",
        title="0f. Centang Hijau Popup Error Recruit",
        required=False,
        instruction="Tombol centang hijau di popup 'You cannot recruit new teammate while you are in team with friends or NPC.'",
        default_threshold=0.84,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="team_badge",
        title="0g. Ikon Team (0/2 .. 2/2)",
        required=False,
        instruction="Ikon lingkaran Team di kiri atas HUD untuk memantau jumlah party 0/2 -> 2/2.",
        default_threshold=0.76,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="team_badge_0_2",
        title="0g1. Angka Team 0/2",
        required=False,
        instruction="Teks angka 0/2 di dalam ikon Team saat belum ada teman di party.",
        default_threshold=0.80,
        default_brightness_tolerance=0.40,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="team_badge_1_2",
        title="0g2. Angka Team 1/2",
        required=False,
        instruction="Teks angka 1/2 di dalam ikon Team saat 1 teman sudah masuk party.",
        default_threshold=0.80,
        default_brightness_tolerance=0.40,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="team_badge_2_2",
        title="0g3. Angka Team 2/2",
        required=False,
        instruction="Teks angka 2/2 di dalam ikon Team saat party penuh (2 teman).",
        default_threshold=0.80,
        default_brightness_tolerance=0.40,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="btn_event_turkey",
        title="1. Ikon Event Turkey (Menu Kiri)",
        required=True,
        instruction="Ikon misi gambar Turkey di sebelah kiri menu desa.",
        default_threshold=0.78,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_battle_orange",
        title="2. Tombol Battle Oranye",
        required=True,
        instruction="Tombol 'Battle' berwarna oranye setelah membuka menu Turkey.",
        default_threshold=0.84,
        default_brightness_tolerance=0.26,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="heart_filled",
        title="3a. Penanda Heart Terisi (Merah)",
        required=False,
        instruction=(
            "PENTING untuk Step 3: Satu ikon Heart merah kecil di dalam bar Heart. "
            "Jika ikon ini masih ada di kiri tombol '+', artinya Heart masih tersisa; jika hilang semua, berarti Heart = 0."
        ),
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="heart_empty",
        title="3a-alt. Penanda Heart Kosong 0 (Opsional)",
        required=False,
        instruction=(
            "Opsional tambahan jika ingin mendeteksi pola kosong secara eksplisit "
            "(sudah otomatis terwakili jika heart_filled tidak ditemukan)."
        ),
        default_threshold=0.90,
        default_brightness_tolerance=0.22,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_heart_plus",
        title="3b. Tombol '+' Tambah Heart",
        required=False,
        instruction="PENTING untuk Step 3: Tombol tanda '+' di sebelah bar Heart.",
        default_threshold=0.85,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="popup_token_confirm",
        title="3c-text. Teks Popup Konfirmasi 30 Token",
        required=False,
        instruction=(
            "Teks 'Are you sure to use30Token to fill full heart?' agar bot yakin yang diklik benar-benar popup beli Heart."
        ),
        default_threshold=0.84,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_token_ok",
        title="3c. Tombol Centang Hijau (Beli 30 Token)",
        required=False,
        instruction=(
            "PENTING untuk Step 3: Tombol centang hijau di popup konfirmasi beli Heart pakai 30 Token."
        ),
        default_threshold=0.85,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="enemy_pumpkin",
        title="4. Kartu Musuh Labu (Pumpkin)",
        required=True,
        instruction="Gambar kartu bos Labu (Pumpkin) di layar pemilihan musuh.",
        default_threshold=0.80,
        default_brightness_tolerance=0.30,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_battle_green",
        title="5. Tombol Battle Hijau",
        required=True,
        instruction="Tombol 'Battle' berwarna hijau untuk masuk bertarung melawan Labu.",
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_jutsu_purple",
        title="6. Jutsu 1: Advanced Toad Skill (Slot 8)",
        required=True,
        instruction=(
            "Advanced Toad Skill kondisi TERANG/SIAP (700 dmg + 500 Toad dmg/5 turns + Stun). "
            "Dipakai paling pertama jika tidak cooldown/restriction."
        ),
        default_threshold=0.74,
        default_brightness_tolerance=0.22,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_jutsu_2",
        title="6b. Jutsu 2: Kinjutsu: Hell Fire III (Slot 4)",
        required=False,
        instruction="Dipakai otomatis tepat setelah Advanced Toad Skill (492 dmg + Burn).",
        default_threshold=0.76,
        default_brightness_tolerance=0.22,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_jutsu_3",
        title="6c. Jutsu 3: Martial Fire Combo (Slot 1)",
        required=False,
        instruction="Dipakai otomatis jika Toad & Hellfire tidak tersedia (540 dmg).",
        default_threshold=0.78,
        default_brightness_tolerance=0.18,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_jutsu_4",
        title="6d. Jutsu 4: Dual Fire Wave (Slot 2)",
        required=False,
        instruction="Dipakai otomatis jika Jutsu sebelumnya tidak tersedia (516 dmg).",
        default_threshold=0.78,
        default_brightness_tolerance=0.18,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_jutsu_5",
        title="6e. Jutsu 5: Bursted Lightning Slash (Slot 5)",
        required=False,
        instruction="Dipakai otomatis jika Jutsu sebelumnya tidak tersedia (495 dmg).",
        default_threshold=0.78,
        default_brightness_tolerance=0.18,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_jutsu_6",
        title="6f. Jutsu 6: Starfire Explosion (Slot 3)",
        required=False,
        instruction="Dipakai otomatis jika Jutsu sebelumnya tidak tersedia (492 dmg).",
        default_threshold=0.78,
        default_brightness_tolerance=0.18,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_jutsu_7",
        title="6g. Jutsu 7: Lightning Energy Burst (Slot 6)",
        required=False,
        instruction="Dipakai otomatis jika Jutsu sebelumnya tidak tersedia (473 dmg).",
        default_threshold=0.78,
        default_brightness_tolerance=0.18,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_jutsu_8",
        title="6h. Jutsu 8: Lightning Flash Cry (Slot 7)",
        required=False,
        instruction="Dipakai otomatis sebelum jatuh ke Attack biasa (451 dmg).",
        default_threshold=0.78,
        default_brightness_tolerance=0.18,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_attack",
        title="7a. Tombol Attack Biasa (Prioritas 2)",
        required=True,
        instruction="Tombol Attack senjata/dasar saat kondisi aktif (dipakai jika Jutsu tidak bisa).",
        default_threshold=0.84,
        default_brightness_tolerance=0.18,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_charge",
        title="7b. Tombol Charge (Prioritas 3)",
        required=True,
        instruction=(
            "WAJIB DICAPTURE: Tombol Charge di bar pertarungan "
            "(dipakai saat kena restriction dan tidak bisa Jutsu/Attack)."
        ),
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_class_sensor",
        title="7b-1. Skill Class Sensor (Dispel Status / Stun)",
        required=False,
        instruction="Ikon skill kelas Sensor Lv60 untuk menghapus status negatif seperti Stun/Restriction.",
        default_threshold=0.74,
        default_brightness_tolerance=0.22,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_class_offense",
        title="7b-1b. Skill Class Offense / Heavy Attack (+150% Damage, 7 Chakra Ball)",
        required=False,
        instruction=(
            "Ikon skill kelas Offense / Heavy Attack (7 Chakra Ball) — aktif 1x per battle setelah "
            "mengumpulkan 7 bola Chakra (1 bola per turn) untuk +150% Attack Damage selama 1 turn."
        ),
        default_threshold=0.80,
        default_brightness_tolerance=0.22,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_dodge",
        title="7b-2. Tombol Dodge (Saat Stun / Class Skill Cooldown)",
        required=False,
        instruction="Tombol Dodge yang muncul saat terkena Stun jika Skill Class sedang cooldown atau dihemat.",
        default_threshold=0.74,
        default_brightness_tolerance=0.26,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="banner_restriction",
        title="7c. Tulisan 'You cannot use skills when afflicted by Restriction'",
        required=False,
        instruction="Jika tulisan ini muncul, semua Jutsu langsung dilewati dan mencoba Attack biasa (lalu Charge jika masih tidak bisa).",
        default_threshold=0.76,
        default_brightness_tolerance=0.45,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="banner_cannot_act",
        title="7d. Tulisan Awal 'You cannot' (Tidak Bisa Aksi)",
        required=False,
        instruction="Teks awal peringatan 'You cannot' untuk mendeteksi jika Attack biasa juga tidak bisa dipakai.",
        default_threshold=0.80,
        default_brightness_tolerance=0.45,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="btn_win_close",
        title="9. Tombol X Merah (Tutup Menang)",
        required=True,
        instruction="Tombol silang (X) merah yang diklik saat menang untuk kembali ke menu.",
        default_threshold=0.84,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_jutsu_menu",
        title="Opsional: Tombol Buka Panel Jutsu",
        required=False,
        instruction="Isi hanya jika Jutsu Ungu tidak langsung muncul dan harus buka menu Jutsu dulu.",
        default_threshold=0.85,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_jutsu_close",
        title="Opsional: Tombol Tutup Panel Jutsu",
        required=False,
        instruction="Isi hanya jika panel Jutsu menutupi tombol Attack/Charge.",
        default_threshold=0.85,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_level_up_ok",
        title="9b. Tombol Centang Hijau Level Up",
        required=False,
        instruction="Tombol centang hijau saat naik level (akan diklik terus sampai kembali ke menu).",
        default_threshold=0.84,
        default_brightness_tolerance=0.30,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="level_up_banner",
        title="9c. Banner Teks 'Level Up!'",
        required=False,
        instruction="Tulisan 'Level Up!' yang muncul setelah menang; diklik jika tombol centang belum muncul.",
        default_threshold=0.78,
        default_brightness_tolerance=0.32,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_victory_claim",
        title="Opsional: Tombol Claim/Next Sebelum X",
        required=False,
        instruction="Isi hanya jika sebelum tombol X ada tombol Claim/OK/Next hadiah.",
        default_threshold=0.85,
        default_brightness_tolerance=0.30,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="enemy_target",
        title="Opsional: Target Musuh (Jika Perlu Klik Bos)",
        required=False,
        instruction="Isi hanya jika setelah memilih skill kamu harus klik tubuh bos Labu.",
        default_threshold=0.80,
        default_brightness_tolerance=0.35,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="popup_defeat",
        title="Opsional: Penanda Kalah (Defeat)",
        required=False,
        instruction="Penanda layar kalah supaya bot berhenti otomatis.",
        default_threshold=0.85,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="popup_captcha",
        title="Opsional: Penanda CAPTCHA / Verifikasi",
        required=False,
        instruction="Jika verifikasi manusia/CAPTCHA muncul, bot akan berhenti langsung.",
        default_threshold=0.85,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    # --- Grade A Mission: The Assassins' Plot ---
    TemplateCatalogItem(
        name="btn_mission_room",
        title="A1. Gedung 'Mission Room' (Desa Utama)",
        required=False,
        instruction="Papan nama 'Mission Room' di desa utama untuk membuka daftar misi Grade A.",
        default_threshold=0.78,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_grade_a_mission",
        title="A2. Tombol 'Grade A Mission'",
        required=False,
        instruction="Gulungan biru 'Grade A Mission' di dalam Mission Room.",
        default_threshold=0.84,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_mission_next_page",
        title="A3. Panah Kanan Daftar Misi (>)",
        required=False,
        instruction="Panah abu-abu mengarah ke kanan di daftar Grade A Mission untuk pindah ke halaman berikutnya.",
        default_threshold=0.76,
        default_brightness_tolerance=0.45,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="mission_assassins_plot",
        title="A4. Misi 'The Assassins' Plot' (Halaman 3)",
        required=False,
        instruction="Baris misi 'The Assassins' Plot' pada halaman 3/7 Grade A Mission.",
        default_threshold=0.82,
        default_brightness_tolerance=0.30,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="mission_assassins_confirm",
        title="A5a. Detail Misi 'The Assassins' Plot'",
        required=False,
        instruction="Teks detail 'Catch the assassins before they mess up the village!' di popup konfirmasi misi.",
        default_threshold=0.82,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="btn_mission_confirm_ok",
        title="A5b. Centang Hijau Mulai Misi",
        required=False,
        instruction="Tombol centang putih dalam lingkaran hijau untuk memulai misi 'The Assassins' Plot'.",
        default_threshold=0.84,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="banner_click_continue",
        title="A6. Tulisan 'click anywhere to continue'",
        required=False,
        instruction="Teks 'click anywhere to continue' pada layar cerita awal & akhir misi.",
        default_threshold=0.78,
        default_brightness_tolerance=0.65,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="enemy_ninja_assassin",
        title="A7. Musuh Babak Awal 'Ninja Assassin'",
        required=False,
        instruction="Label nama 'Ninja Assassin' pada babak awal (HP sedikit -> serang pakai Attack biasa saja).",
        default_threshold=0.78,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="mission_victory_banner",
        title="A8a. Kotak 'Victory!' Misi Grade A",
        required=False,
        instruction="Judul 'Victory!' pada kotak kemenangan setiap babak misi Grade A.",
        default_threshold=0.82,
        default_brightness_tolerance=0.30,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_mission_victory_ok",
        title="A8b. Centang Hijau Kotak Victory!",
        required=False,
        instruction="Tombol centang putih dalam lingkaran hijau pada kotak Victory! misi Grade A.",
        default_threshold=0.84,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="npc_assassin_leader_purple",
        title="A9. NPC Baju Ungu Babak Terakhir",
        required=False,
        instruction="Orang berbaju ungu di tengah hutan pada babak terakhir (diklik untuk masuk battle 3 musuh).",
        default_threshold=0.72,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="enemy_assassin_leader",
        title="A10. Boss Babak Terakhir 'Assassin Leader'",
        required=False,
        instruction="Label nama 'Assassin Leader' pada battle 3 musuh (memicu rotasi full 8 Jutsu: Toad -> Hellfire -> dst.).",
        default_threshold=0.78,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="mission_success_banner",
        title="A11a. Layar 'Mission Success!'",
        required=False,
        instruction="Judul 'Mission Success!' setelah menyelesaikan misi Grade A.",
        default_threshold=0.68,
        default_brightness_tolerance=0.45,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="btn_mission_success_ok",
        title="A11b. Centang Hijau 'Mission Success!'",
        required=False,
        instruction="Tombol centang putih dalam lingkaran hijau pada layar 'Mission Success!' untuk kembali ke desa utama.",
        default_threshold=0.76,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="hud_cp_icon",
        title="A12. Ikon Spiral Biru CP/Mana (Auto-Charge)",
        required=False,
        instruction="Ikon spiral biru kecil di kiri bar Mana/CP untuk mendeteksi saat Mana < 200 (otomatis klik Charge).",
        default_threshold=0.80,
        default_brightness_tolerance=0.30,
        default_check_color=True,
    ),
    # --- Grade A Mission: Blacksmith's Trouble ---
    TemplateCatalogItem(
        name="mission_blacksmith_trouble",
        title="B1. Misi 'Blacksmith's Trouble' (Halaman 2)",
        required=False,
        instruction="Baris misi 'Blacksmith's Trouble' pada halaman 2/7 Grade A Mission.",
        default_threshold=0.80,
        default_brightness_tolerance=0.30,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="npc_battle_dog",
        title="B2. Musuh Anjing 'Battle Dog' (Hutan)",
        required=False,
        instruction="Anjing hitam di tengah hutan misi Blacksmith's Trouble (bot klik sisi kanan agar karakter berjalan masuk battle).",
        default_threshold=0.72,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    # --- Grade A Mission: Request from the Rock Village ---
    TemplateCatalogItem(
        name="mission_rock_village",
        title="C1. Misi 'Request from the Rock Village' (Halaman 1)",
        required=False,
        instruction="Baris misi 'Request from the Rock Village' pada halaman 1/7 Grade A Mission.",
        default_threshold=0.80,
        default_brightness_tolerance=0.30,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="npc_rock_red",
        title="C2. Musuh Ninja Merah (Request from the Rock Village)",
        required=False,
        instruction="Musuh berbaju merah di map hutan malam misi Request from the Rock Village.",
        default_threshold=0.72,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="npc_rock_brown",
        title="C3. Musuh Ninja Coklat (Request from the Rock Village)",
        required=False,
        instruction="Musuh berbaju coklat di map hutan malam misi Request from the Rock Village.",
        default_threshold=0.72,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    # --- Grade A Mission: Fierce Cats Gone Wild ---
    TemplateCatalogItem(
        name="mission_fierce_cats",
        title="D1. Misi 'Fierce Cats Gone Wild' (Halaman 4)",
        required=False,
        instruction="Baris misi 'Fierce Cats Gone Wild' pada halaman 4/7 Grade A Mission.",
        default_threshold=0.80,
        default_brightness_tolerance=0.30,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="npc_cat_blue",
        title="D2. Musuh Kucing Biru (Fierce Cats Gone Wild)",
        required=False,
        instruction="Musuh kucing biru di map hutan malam misi Fierce Cats Gone Wild.",
        default_threshold=0.72,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="npc_cat_orange",
        title="D3. Musuh Kucing Oranye (Fierce Cats Gone Wild)",
        required=False,
        instruction="Musuh kucing oranye di map hutan malam misi Fierce Cats Gone Wild.",
        default_threshold=0.72,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="enemy_fierce_evil_cat",
        title="D4. Label Nama 'Fierce Evil Cat' (Singa Biru)",
        required=False,
        instruction="Label nama 'Lv60 Fierce Evil Cat' di arena battle untuk aturan script per musuh.",
        default_threshold=0.84,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="enemy_fierce_cat",
        title="D5. Label Nama 'Fierce Cat' (Singa Merah)",
        required=False,
        instruction="Label nama 'Lv60 Fierce Cat' di arena battle untuk aturan script per musuh.",
        default_threshold=0.86,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    # --- Grade A Mission: Save the temple! ---
    TemplateCatalogItem(
        name="mission_save_the_temple",
        title="D6. Misi 'Save the temple!' (Halaman 5)",
        required=False,
        instruction="Baris misi 'Save the temple!' pada halaman 5/7 Grade A Mission.",
        default_threshold=0.80,
        default_brightness_tolerance=0.30,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="npc_temple_scout",
        title="D7. Musuh Lokasi 1 (Save the temple!)",
        required=False,
        instruction="Musuh bertopi jerami & baju hitam di lokasi 1 misi Save the temple!.",
        default_threshold=0.68,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="arrow_go_right",
        title="D8. Panah 'Go!' Kanan (Save the temple!)",
        required=False,
        instruction="Panah oranye berkedip 'Go!' di lokasi 1 untuk pindah ke lokasi 2 Save the temple!.",
        default_threshold=0.72,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="npc_temple_white",
        title="D9. Musuh Baju Putih Lokasi 2 - WAJIB PERTAMA (Save the temple!)",
        required=False,
        instruction="Musuh baju putih-biru tombak trisula di lokasi 2 Save the temple! (harus didekati lebih dulu).",
        default_threshold=0.68,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="npc_temple_black",
        title="D10. Musuh Baju Hitam Lokasi 2 (Save the temple!)",
        required=False,
        instruction="Musuh baju hitam kalung merah tombak sabit di lokasi 2 Save the temple!.",
        default_threshold=0.68,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    # --- Grade A Mission: The Legendary Weapon (Lv 78) ---
    TemplateCatalogItem(
        name="mission_legendary_weapon",
        title="D11. Misi 'The Legendary Weapon' (Halaman 7)",
        required=False,
        instruction="Baris misi 'The Legendary Weapon' (Lv 78, 76,840 XP) pada halaman 7/7 Grade A Mission.",
        default_threshold=0.80,
        default_brightness_tolerance=0.30,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="npc_toxic_loc1",
        title="D12. Musuh Lokasi 1 (The Legendary Weapon)",
        required=False,
        instruction="Ninja berkerudung hijau-gelap dual sawblade di lokasi 1 The Legendary Weapon.",
        default_threshold=0.74,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="arrow_toxic_go",
        title="D13. Panah 'Go!' Kanan (The Legendary Weapon)",
        required=False,
        instruction="Panah oranye berkedip 'Go!' di lokasi 1 untuk masuk ke gua lokasi 2 The Legendary Weapon.",
        default_threshold=0.72,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="npc_toxic_cave_brown",
        title="D14. Musuh Baju Coklat Bawah Lokasi 2 - WAJIB PERTAMA (The Legendary Weapon)",
        required=False,
        instruction="Ninja baju coklat bawah di gua lokasi 2 The Legendary Weapon (harus didekati lebih dulu).",
        default_threshold=0.74,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="npc_toxic_jounin",
        title="D15. Bos Toxic Village Jounin Atas Lokasi 2 (The Legendary Weapon)",
        required=False,
        instruction="Bos Toxic Village Jounin berambut ungu tabung racun hijau di atas kanan gua lokasi 2 The Legendary Weapon.",
        default_threshold=0.74,
        default_brightness_tolerance=0.40,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="enemy_turkey",
        title="4-alt1. Kartu Musuh Turkey (Event Thanksgiving)",
        required=False,
        instruction="Gambar kartu bos Turkey di layar Event Thanksgiving.",
        default_threshold=0.72,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="enemy_fairy",
        title="4-alt3. Kartu Musuh Fairy Merah (Event Thanksgiving)",
        required=False,
        instruction="Gambar kartu bos Fairy Merah di layar Event Thanksgiving.",
        default_threshold=0.72,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="enemy_yam",
        title="4-alt4. Kartu Musuh Ubi Ungu (Event Thanksgiving)",
        required=False,
        instruction="Gambar kartu bos Ubi Ungu (Yams) di layar Event Thanksgiving.",
        default_threshold=0.72,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="enemy_corn",
        title="4-alt5. Kartu Musuh Monster Corn (Event Thanksgiving)",
        required=False,
        instruction="Gambar kartu bos Monster Corn di layar Event Thanksgiving.",
        default_threshold=0.72,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_hunting_house",
        title="E1. Tombol Hunting House (Menu Desa)",
        required=False,
        instruction="Papan nama 'Hunting House' di layar utama desa Ninja Saga.",
        default_threshold=0.80,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_eudemon_garden",
        title="E2. Tombol Eudemon Garden (Menu Hunting House)",
        required=False,
        instruction="Tombol hijau 'Eudemon Garden' di dalam popup Hunting House.",
        default_threshold=0.80,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="eudemon_garden_header",
        title="E3a. Header 'Eudemon Garden'",
        required=False,
        instruction="Ikon + judul 'Eudemon Garden' di pojok kiri atas jendela Eudemon Garden.",
        default_threshold=0.80,
        default_brightness_tolerance=0.28,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_eudemon_page_next",
        title="E3b. Panah '>' Halaman Eudemon Garden",
        required=False,
        instruction="Tombol panah '>' di sebelah tulisan 1/2 untuk pindah ke halaman 2/2.",
        default_threshold=0.78,
        default_brightness_tolerance=0.30,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="eudemon_kamaitachi",
        title="E3c-1. Monster Kamaitachi (Lv 10 · C)",
        required=False,
        instruction="Teks nama monster 'Kamaitachi Level:10' di daftar kiri Eudemon Garden.",
        default_threshold=0.80,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="eudemon_hell_horse",
        title="E3c-2. Monster Hell Horse (Lv 20 · C)",
        required=False,
        instruction="Teks nama monster 'Hell Horse Level:20' di daftar kiri Eudemon Garden.",
        default_threshold=0.80,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="eudemon_kabutomushi_musha",
        title="E3c-3. Monster Kabutomushi Musha (Lv 25 · B)",
        required=False,
        instruction="Teks nama monster 'Kabutomushi Musha' di daftar kiri Eudemon Garden.",
        default_threshold=0.80,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="eudemon_kinkaku_ginkaku",
        title="E3c-4. Monster Kinkaku & Ginkaku (Lv 30 · B)",
        required=False,
        instruction="Teks nama monster 'Kinkaku & Ginkaku' di daftar kiri Eudemon Garden.",
        default_threshold=0.80,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="eudemon_thunder_eagle",
        title="E3c-5. Monster Thunder Eagle (Lv 40 · A)",
        required=False,
        instruction="Teks nama monster 'Thunder Eagle Level:40' di daftar kiri Eudemon Garden.",
        default_threshold=0.80,
        default_brightness_tolerance=0.35,
        default_check_color=False,
    ),
    TemplateCatalogItem(
        name="btn_eudemon_battle",
        title="E4. Tombol Battle Hijau (Eudemon Garden)",
        required=False,
        instruction="Tombol 'Battle' berwarna hijau (aktif, bukan abu-abu x0) di kanan bawah Eudemon Garden.",
        default_threshold=0.80,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="popup_mission_success",
        title="E5. Judul Popup 'Mission Success!'",
        required=False,
        instruction="Tulisan 'Mission Success!' di bagian atas jendela hasil kemenangan.",
        default_threshold=0.78,
        default_brightness_tolerance=0.32,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="popup_select_character",
        title="00c. Banner 'Select Character' (Slot 1-6)",
        required=False,
        instruction="Banner judul 'Select Character' pada layar pemilihan 6 slot karakter.",
        default_threshold=0.78,
        default_brightness_tolerance=0.30,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_play_character",
        title="00d. Tombol 'Play' Select Character (Slot 1-6)",
        required=False,
        instruction="Tombol hijau 'Play' di bawah kotak pilihan 6 slot karakter.",
        default_threshold=0.78,
        default_brightness_tolerance=0.30,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_exam_senior_tutor",
        title="Exam · Ikon Senior Ninja Tutor (Banner Desa)",
        required=False,
        instruction="Ikon heksagon merah 'Senior Ninja Tutor' di kanan banner merah 'Take the exam now!' pada layar Village.",
        default_threshold=0.76,
        default_brightness_tolerance=0.30,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_exam_stage_start",
        title="Exam · Tombol Hijau 'Start' (Road to Ninja Tutor)",
        required=False,
        instruction="Tombol hijau 'Start' di pojok kanan bawah modal Road to Ninja Tutor (Stage 1-1 Attack of Nemesis).",
        default_threshold=0.80,
        default_brightness_tolerance=0.30,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="btn_weight_play",
        title="Exam · Tombol Merah 'Play' (Intro Ujian Special Tutor)",
        required=False,
        instruction="Tombol merah 'Play' di bagian bawah tengah modal intro ujian Special Tutor (bukan tombol buy T 30).",
        default_threshold=0.80,
        default_brightness_tolerance=0.30,
        default_check_color=True,
    ),
    TemplateCatalogItem(
        name="target_yinyang_red",
        title="Exam · Bola YinYang Merah (Ujian Klik YinYang Merah)",
        required=False,
        instruction="Template bola merah glossy berbingkai hitam dengan simbol YinYang putih untuk Ujian Klik YinYang Merah (100% mengabaikan bola biru).",
        default_threshold=0.80,
        default_brightness_tolerance=0.25,
        default_check_color=True,
    ),
)

CATALOG_BY_NAME: dict[str, TemplateCatalogItem] = {item.name: item for item in TEMPLATE_CATALOG}

JUTSU_ACTIONS = (
    "jutsu_purple",
    "jutsu_2",
    "jutsu_3",
    "jutsu_4",
    "jutsu_5",
    "jutsu_6",
    "jutsu_7",
    "jutsu_8",
)

DEFAULT_COMBAT_PRIORITY: tuple[str, ...] = (*JUTSU_ACTIONS, "attack", "charge")

VALID_COMBAT_ACTIONS = (*JUTSU_ACTIONS, "attack", "charge")

SLOT_ACTIONS: tuple[str, ...] = (
    "slot_1",
    "slot_2",
    "slot_3",
    "slot_4",
    "slot_5",
    "slot_6",
    "slot_7",
    "slot_8",
)

MANUAL_ATTACK_MAX_STEPS = 8

VALID_MANUAL_ATTACK_MODES: tuple[str, ...] = ("slot", "name")

TALENT_MANUAL_ACTIONS: tuple[str, ...] = tuple(f"talent_{i}" for i in range(1, 9))

MANUAL_ATTACK_OPTIONS: tuple[str, ...] = (
    "auto",
    *SLOT_ACTIONS,
    *TALENT_MANUAL_ACTIONS,
    "class_skill",
    "attack",
    "charge",
)

MANUAL_ATTACK_LABELS: dict[str, str] = {
    "auto": "Auto (Otomatis)",
    "slot_1": "Slot 1",
    "slot_2": "Slot 2",
    "slot_3": "Slot 3",
    "slot_4": "Slot 4",
    "slot_5": "Slot 5",
    "slot_6": "Slot 6",
    "slot_7": "Slot 7",
    "slot_8": "Slot 8",
    "talent_1": "Talent 1",
    "talent_2": "Talent 2",
    "talent_3": "Talent 3",
    "talent_4": "Talent 4",
    "talent_5": "Talent 5",
    "talent_6": "Talent 6",
    "talent_7": "Talent 7",
    "talent_8": "Talent 8",
    "class_skill": "Special Class",
    "attack": "Attack Biasa",
    "charge": "Charge",
}

DEFAULT_MANUAL_ATTACK_ORDER: tuple[str, ...] = ("slot_8", "slot_4", "attack")


def is_valid_manual_attack_item(item: str) -> bool:
    """Validate whether a manual attack entry is a known slot/action or name/talent token."""
    raw = str(item or "").strip()
    if raw in MANUAL_ATTACK_OPTIONS:
        return True
    if raw.startswith("name:") and bool(raw[5:].strip()):
        return True
    if raw.startswith("talent_name:") and bool(raw[12:].strip()):
        return True
    return False


def format_manual_attack_item(item: str) -> str:
    """Format a manual attack entry into a concise human-readable label."""
    raw = str(item or "").strip()
    if raw.startswith("name:") and raw[5:].strip():
        return raw[5:].strip()
    if raw.startswith("talent_name:") and raw[12:].strip():
        return f"[Talent] {raw[12:].strip()}"
    return MANUAL_ATTACK_LABELS.get(raw, raw or "Auto (Otomatis)")

DEFAULT_RECRUIT_FRIENDS: tuple[str, ...] = ("Wyz", "emdiphi")

RECRUIT_MODES: tuple[str, ...] = ("smart", "manual")

MISSION_MODES: tuple[str, ...] = (
    "turkey_pumpkin",
    "eudemon_garden",
    "hunting_house",
    "daily_tp_routine",
    "full_daily_chain",
    "senior_tutor_weight",
    "senior_tutor_red_orb",
    "senior_tutor_pipe",
    "assassins_plot",
    "blacksmith_trouble",
    "rock_village",
    "fierce_cats",
    "save_the_temple",
    "the_legendary_weapon",
)

MISSION_MODE_LABELS: dict[str, str] = {
    "turkey_pumpkin": "Event Turkey Boss",
    "eudemon_garden": "Hunting House - Eudemon Garden",
    "hunting_house": "Hunting House (Auto-Sweep)",
    "daily_tp_routine": "Daily TP Routine (Semua 5 Misi TP)",
    "full_daily_chain": "Full Daily Chain (Hunting → Eudemon → Daily TP → Auto-Farm)",
    "senior_tutor_weight": "Ujian Hitung Berat Senjata",
    "senior_tutor_red_orb": "Ujian Klik YinYang Merah",
    "senior_tutor_pipe": "Ujian Sambung Ujung",
    "assassins_plot": "Grade A (Lv 54) - The Assassins' Plot",
    "blacksmith_trouble": "Grade A (Lv 52) - Blacksmith's Trouble",
    "rock_village": "Grade A (Lv 44) - Request from the Rock Village",
    "fierce_cats": "Grade A (Lv 60) - Fierce Cats Gone Wild",
    "save_the_temple": "Grade A (Lv 70) - Save the temple!",
    "the_legendary_weapon": "Grade A (Lv 78) - The Legendary Weapon",
}

DAILY_TP_ROUTINE_KEYS: tuple[str, ...] = (
    "cat_msn170",
    "cat_msn171",
    "cat_msn172",
    "cat_msn173",
    "cat_msn174",
)

THANKSGIVING_ENEMIES: tuple[tuple[str, str, str, int], ...] = (
    ("turkey", "1. Turkey", "enemy_turkey", 0),
    ("pumpkin", "2. Monster Pumpkin", "enemy_pumpkin", 1),
    ("fairy", "3. Fairy Merah", "enemy_fairy", 2),
    ("yam", "4. Ubi Ungu (Yams)", "enemy_yam", 3),
    ("corn", "5. Monster Corn", "enemy_corn", 4),
)
THANKSGIVING_ENEMY_BY_KEY: dict[str, tuple[str, str, str, int]] = {
    key: (key, label, tmpl, idx) for key, label, tmpl, idx in THANKSGIVING_ENEMIES
}
VALID_THANKSGIVING_ENEMIES: tuple[str, ...] = tuple(item[0] for item in THANKSGIVING_ENEMIES)

# All 10 Eudemon Garden bosses across Page 1/2 (rows 0..4) and Page 2/2 (rows 0..4).
# Tuple format: (key, display_label, template_name, page_num, row_idx)
EUDEMON_MONSTERS: tuple[tuple[str, str, str, int, int], ...] = (
    ("kamaitachi", "1. Kamaitachi (Lv 10 · C)", "eudemon_kamaitachi", 1, 0),
    ("hell_horse", "2. Hell Horse (Lv 20 · C)", "eudemon_hell_horse", 1, 1),
    ("kabutomushi_musha", "3. Kabutomushi Musha (Lv 25 · B)", "eudemon_kabutomushi_musha", 1, 2),
    ("kinkaku_ginkaku", "4. Kinkaku & Ginkaku (Lv 30 · B)", "eudemon_kinkaku_ginkaku", 1, 3),
    ("thunder_eagle", "5. Thunder Eagle (Lv 40 · A)", "eudemon_thunder_eagle", 1, 4),
    ("mammoth_king", "6. Mammoth King (Lv 50 · A) [Hal 2]", "eudemon_mammoth_king", 2, 0),
    ("oceans_queen", "7. Oceans Queen (Lv 55 · S) [Hal 2]", "eudemon_oceans_queen", 2, 1),
    ("ghost_soldier", "8. Ghost Soldier (Lv 60 · S) [Hal 2]", "eudemon_ghost_soldier", 2, 2),
    ("battle_angel", "9. Battle Angel (Lv 70 · S) [Hal 2]", "eudemon_battle_angel", 2, 3),
    ("infernal_chimera", "10. Infernal Chimera (Lv 80 · S) [Hal 2]", "eudemon_infernal_chimera", 2, 4),
)
EUDEMON_MONSTER_BY_KEY: dict[str, tuple[str, str, str, int, int]] = {
    key: (key, label, tmpl, page_num, row_idx)
    for key, label, tmpl, page_num, row_idx in EUDEMON_MONSTERS
}
VALID_EUDEMON_MONSTERS: tuple[str, ...] = tuple(item[0] for item in EUDEMON_MONSTERS)

VALID_COMBAT_SKILL_MODES: tuple[str, ...] = ("classic", "universal", "smart_ai")
VALID_AI_TARGET_PRIORITIES: tuple[str, ...] = ("smart", "lowest_hp", "highest_hp")
AI_TARGET_PRIORITY_CHOICES: tuple[tuple[str, str], ...] = (
    ("smart", "Smart AI (Otomatis)"),
    ("lowest_hp", "HP Terendah (Focus)"),
    ("highest_hp", "HP Tertinggi (Boss)"),
)
BASIC_SLOT_IDS: tuple[str, ...] = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8")
TALENT_SLOT_IDS: tuple[str, ...] = ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8")
TALENT_RING_LABELS: dict[str, str] = {
    "T1": "T1 (Atas-Kiri)",
    "T2": "T2 (Atas-Kanan)",
    "T3": "T3 (Kiri-Atas)",
    "T4": "T4 (Kanan-Atas)",
    "T5": "T5 (Kiri-Bawah)",
    "T6": "T6 (Kanan-Bawah)",
    "T7": "T7 (Bawah-Kiri)",
    "T8": "T8 (Bawah-Kanan)",
}
PRIORITY_SKILL_CHOICES: tuple[tuple[str, str], ...] = (
    ("AUTO", "Auto (Slot 1-8 + Talent)"),
    ("NONE", "Kosong (-)"),
    ("T1", TALENT_RING_LABELS["T1"]),
    ("T2", TALENT_RING_LABELS["T2"]),
    ("T3", TALENT_RING_LABELS["T3"]),
    ("T4", TALENT_RING_LABELS["T4"]),
    ("T5", TALENT_RING_LABELS["T5"]),
    ("T6", TALENT_RING_LABELS["T6"]),
    ("T7", TALENT_RING_LABELS["T7"]),
    ("T8", TALENT_RING_LABELS["T8"]),
    ("T_ANY", "Talent (Semua T1-T8)"),
    ("B1", "Slot 1 (B1)"),
    ("B2", "Slot 2 (B2)"),
    ("B3", "Slot 3 (B3)"),
    ("B4", "Slot 4 (B4)"),
    ("B5", "Slot 5 (B5)"),
    ("B6", "Slot 6 (B6)"),
    ("B7", "Slot 7 (B7)"),
    ("B8", "Slot 8 (B8)"),
    ("B_ANY", "Slot 1-8 (Mana Saja)"),
)
VALID_PRIORITY_SKILLS: tuple[str, ...] = tuple(code for code, _ in PRIORITY_SKILL_CHOICES)
DEFAULT_PRIORITY_SKILLS: tuple[str, str, str] = ("T1", "B1", "B2")

UNIVERSAL_JUTSU_CHOICES: tuple[tuple[str, str], ...] = (
    ("B_ANY", "Auto (AT1-AT8)"),
    ("NONE", "Kosong (-)"),
    ("B1", "AT1"),
    ("B2", "AT2"),
    ("B3", "AT3"),
    ("B4", "AT4"),
    ("B5", "AT5"),
    ("B6", "AT6"),
    ("B7", "AT7"),
    ("B8", "AT8"),
    ("attack", "Attack Biasa"),
)
UNIVERSAL_TALENT_CHOICES: tuple[tuple[str, str], ...] = (
    ("T_ANY", "Auto (T1-T8)"),
    ("NONE", "Kosong (-)"),
    ("T1", TALENT_RING_LABELS["T1"]),
    ("T2", TALENT_RING_LABELS["T2"]),
    ("T3", TALENT_RING_LABELS["T3"]),
    ("T4", TALENT_RING_LABELS["T4"]),
    ("T5", TALENT_RING_LABELS["T5"]),
    ("T6", TALENT_RING_LABELS["T6"]),
    ("T7", TALENT_RING_LABELS["T7"]),
    ("T8", TALENT_RING_LABELS["T8"]),
)
DEFAULT_UNIVERSAL_JUTSU_PRIORITY: tuple[str, str, str] = ("B1", "B2", "B_ANY")
DEFAULT_UNIVERSAL_TALENT_PRIORITY: tuple[str, str, str] = ("T1", "T2", "T_ANY")


def normalize_thanksgiving_enemy(value: str | None) -> str:
    text = str(value or "pumpkin").strip().lower()
    if text in THANKSGIVING_ENEMY_BY_KEY:
        return text
    for key, label, _tmpl, idx in THANKSGIVING_ENEMIES:
        if text == label.lower() or text == str(idx + 1) or key in text:
            return key
    return "pumpkin"


def normalize_eudemon_monster(value: str | None) -> str:
    text = str(value or "kamaitachi").strip().lower()
    if text in EUDEMON_MONSTER_BY_KEY:
        return text
    slug = text.replace("-", "_").replace("&", " ").replace("  ", " ").replace(" ", "_")
    if slug in EUDEMON_MONSTER_BY_KEY:
        return slug
    aliases = {
        "kabuto": "kabutomushi_musha",
        "kabutomushi": "kabutomushi_musha",
        "musha": "kabutomushi_musha",
        "kinkaku": "kinkaku_ginkaku",
        "ginkaku": "kinkaku_ginkaku",
        "eagle": "thunder_eagle",
        "thunder": "thunder_eagle",
        "horse": "hell_horse",
        "hell": "hell_horse",
        "mammoth": "mammoth_king",
        "ocean": "oceans_queen",
        "oceans": "oceans_queen",
        "queen": "oceans_queen",
        "ghost": "ghost_soldier",
        "soldier": "ghost_soldier",
        "angel": "battle_angel",
        "chimera": "infernal_chimera",
        "infernal": "infernal_chimera",
    }
    for alias, key in aliases.items():
        if alias in text:
            return key
    for idx, (key, label, _tmpl, _pg, _row) in enumerate(EUDEMON_MONSTERS):
        if text == label.lower() or text == str(idx + 1) or key in slug:
            return key
    return "kamaitachi"


def normalize_priority_skill(value: str | None) -> str:
    text = str(value or "AUTO").strip().upper()
    if text in ("ATTACK", "ATTACK BIASA", "BASIC ATTACK"):
        return "attack"
    if len(text) == 3 and text.startswith("AT") and text[2].isdigit() and "1" <= text[2] <= "8":
        return f"B{text[2]}"
    if text in VALID_PRIORITY_SKILLS:
        return text
    for code, label in PRIORITY_SKILL_CHOICES:
        if text == label.upper():
            return code
    for code, label in UNIVERSAL_JUTSU_CHOICES:
        if text == label.upper():
            return code
    return "AUTO"


@dataclass
class GameRegion:
    """Screen bounding box restricting vision matching to the browser game area."""

    left: int
    top: int
    width: int
    height: int

    def to_mss_monitor(self) -> dict[str, int]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
        }

    def to_dict(self) -> dict[str, int]:
        return self.to_mss_monitor()

    def contains(self, x: int, y: int) -> bool:
        return (
            self.left <= x < self.left + self.width
            and self.top <= y < self.top + self.height
        )


@dataclass
class TemplateSpec:
    """Configuration for one template image."""

    name: str
    filename: str
    threshold: float = 0.85
    brightness_tolerance: float = 0.25
    check_color: bool = True


@dataclass
class BotConfig:
    """Top-level configuration for Event Boss MissionRunner and Macro Recorder."""

    mission_name: str = "Event Turkey Boss"
    mission_mode: str = "turkey_pumpkin"
    templates_dir: str = "templates"
    recordings_dir: str = "recordings"
    game_region: GameRegion | None = None
    match_threshold: float = 0.85
    brightness_tolerance: float = 0.25
    check_color: bool = True
    max_runs: int | None = None
    target_level: int | None = None
    allow_token_refill: bool = True
    max_token_refills: int | None = None
    auto_recruit_friends: bool = True
    recruit_mode: str = "smart"
    recruit_friends: tuple[str, ...] = DEFAULT_RECRUIT_FRIENDS
    low_cp_charge_ratio: float = 0.095
    combat_priority: tuple[str, ...] = DEFAULT_COMBAT_PRIORITY
    manual_attack_override: bool = False
    manual_attack_mode: str = "slot"
    manual_attack_order: tuple[str, ...] = DEFAULT_MANUAL_ATTACK_ORDER
    poll_interval_seconds: float = 0.015
    click_delay_range: tuple[float, float] = (0.002, 0.006)
    post_action_wait_seconds: float = 0.02
    turn_action_retry_seconds: float = 0.38
    max_battle_seconds: float | None = 600.0
    max_unknown_seconds: float | None = 180.0
    target_select_mode: str = "auto"
    enemy_click_point: tuple[int, int] | None = None
    input_mode: str = "desktop"
    browser_cdp_port: int = 9222
    browser_profile_dir: str = "browser_profile"
    browser_url: str = "https://ninjasaga.cc/play"
    browser_prefer_monitor: str = "secondary"
    discord_webhook_url: str = ""
    discord_inactivity_seconds: float = 60.0
    discord_report_interval_seconds: float = 300.0
    discord_bot_token: str = ""
    discord_channel_id: str = ""
    discord_allowed_user_ids: tuple[str, ...] = ()
    character_name: str = "edgaar"
    auto_refresh_minutes: float = 120.0
    auto_recover_stuck_seconds: float = 150.0
    max_session_minutes: float | None = None
    auto_crop_game_area: bool = False
    low_resource_browser_mode: bool = True
    auto_switch_mission_enabled: bool = False
    auto_switch_at_level: int = 56
    auto_switch_to_mission: str = "assassins_plot"
    auto_shutdown_on_complete: bool = False
    auto_login_enabled: bool = True
    login_username: str = ""
    login_password: str = ""
    login_history: list[dict[str, str]] = field(default_factory=list)
    thanksgiving_enemy: str = "pumpkin"
    eudemon_monster: str = "kamaitachi"
    combat_skill_mode: str = "classic"
    ai_target_priority: str = "smart"
    priority_skills: tuple[str, str, str] = DEFAULT_PRIORITY_SKILLS
    universal_use_jutsu: bool = True
    universal_use_talent: bool = True
    universal_jutsu_priority: tuple[str, str, str] = DEFAULT_UNIVERSAL_JUTSU_PRIORITY
    universal_talent_priority: tuple[str, str, str] = DEFAULT_UNIVERSAL_TALENT_PRIORITY
    remaining_skills_random: bool = True
    interleave_talent_basic: bool = True
    smart_hp_cp_awareness: bool = True
    low_cp_threshold: float = 0.18
    low_hp_threshold: float = 0.35
    browser_monitor_index: int | None = None
    browser_maximized: bool = False
    character_slot: int = 1
    combat_scripts_dir: str = "combat_scripts"
    combat_script_file: str = "default.md"
    career_autopilot_enabled: bool = False
    fleet_char_slots: tuple[int, ...] = ()
    passive_shadow_learn: bool = True
    proactive_antilag_refresh: bool = True
    afk_keep_awake: bool = True
    shadow_teach_enabled: bool = False
    smart_finisher_enabled: bool = True
    smart_finisher_hp_threshold: float = 0.18
    auto_sage_mode_enabled: bool = False
    auto_sage_min_sp: float = 0.85
    daily_chain_autofarm_mission: str = "the_legendary_weapon"
    templates: dict[str, TemplateSpec] = field(default_factory=dict)

    def resolve_templates_dir(self, base_dir: Path) -> Path:
        path = Path(self.templates_dir)
        return path if path.is_absolute() else (base_dir / path)

    def resolve_recordings_dir(self, base_dir: Path) -> Path:
        path = Path(self.recordings_dir)
        return path if path.is_absolute() else (base_dir / path)

    def resolve_browser_profile_dir(self, base_dir: Path) -> Path:
        path = Path(self.browser_profile_dir)
        return path if path.is_absolute() else (base_dir / path)

    def resolve_combat_scripts_dir(self, base_dir: Path) -> Path:
        path = Path(self.combat_scripts_dir)
        return path if path.is_absolute() else (base_dir / path)


def default_templates_dict() -> dict[str, TemplateSpec]:
    return {
        item.name: TemplateSpec(
            name=item.name,
            filename=f"{item.name}.png",
            threshold=item.default_threshold,
            brightness_tolerance=item.default_brightness_tolerance,
            check_color=item.default_check_color,
        )
        for item in TEMPLATE_CATALOG
    }


def _parse_region(raw: dict[str, Any] | None) -> GameRegion | None:
    if not raw:
        return None
    width = int(raw["width"])
    height = int(raw["height"])
    if width <= 0 or height <= 0:
        raise ValueError("game_region width dan height harus > 0")
    return GameRegion(
        left=int(raw["left"]),
        top=int(raw["top"]),
        width=width,
        height=height,
    )


def _parse_point(raw: list[Any] | tuple[Any, ...] | None) -> tuple[int, int] | None:
    if not raw:
        return None
    if len(raw) != 2:
        raise ValueError("enemy_click_point harus [x, y]")
    return (int(raw[0]), int(raw[1]))


def _parse_combat_priority(raw: Any) -> tuple[str, ...]:
    if not raw:
        return DEFAULT_COMBAT_PRIORITY
    cleaned = tuple(str(item) for item in raw if str(item) in VALID_COMBAT_ACTIONS)
    return cleaned or DEFAULT_COMBAT_PRIORITY


def _parse_manual_attack_order(raw: Any) -> tuple[str, ...]:
    defaults = DEFAULT_MANUAL_ATTACK_ORDER
    if not isinstance(raw, (list, tuple)):
        return defaults
    parsed: list[str] = []
    for item in list(raw)[:MANUAL_ATTACK_MAX_STEPS]:
        s = str(item or "").strip()
        if is_valid_manual_attack_item(s):
            parsed.append(s)
    while parsed and parsed[-1] == "auto":
        parsed.pop()
    return tuple(parsed)


def _parse_priority_skills(raw: Any) -> tuple[str, str, str]:
    defaults = DEFAULT_PRIORITY_SKILLS
    if not isinstance(raw, (list, tuple)):
        return defaults
    parsed = [normalize_priority_skill(str(item)) for item in list(raw)[:3]]
    while len(parsed) < 3:
        parsed.append(defaults[len(parsed)])
    return (parsed[0], parsed[1], parsed[2])


def _parse_universal_jutsu_priority(raw: Any) -> tuple[str, str, str]:
    valid = {code for code, _ in UNIVERSAL_JUTSU_CHOICES}
    defaults = DEFAULT_UNIVERSAL_JUTSU_PRIORITY
    if not isinstance(raw, (list, tuple)):
        return defaults
    parsed: list[str] = []
    for item in list(raw)[:3]:
        norm = normalize_priority_skill(str(item))
        if norm == "AUTO":
            norm = "B_ANY"
        parsed.append(norm if norm in valid else defaults[len(parsed)])
    while len(parsed) < 3:
        parsed.append(defaults[len(parsed)])
    return (parsed[0], parsed[1], parsed[2])


def _parse_universal_talent_priority(raw: Any) -> tuple[str, str, str]:
    valid = {code for code, _ in UNIVERSAL_TALENT_CHOICES}
    defaults = DEFAULT_UNIVERSAL_TALENT_PRIORITY
    if not isinstance(raw, (list, tuple)):
        return defaults
    parsed: list[str] = []
    for item in list(raw)[:3]:
        norm = normalize_priority_skill(str(item))
        if norm == "AUTO":
            norm = "T_ANY"
        parsed.append(norm if norm in valid else defaults[len(parsed)])
    while len(parsed) < 3:
        parsed.append(defaults[len(parsed)])
    return (parsed[0], parsed[1], parsed[2])


def _parse_recruit_friends(raw: Any) -> tuple[str, ...]:
    if not raw:
        return DEFAULT_RECRUIT_FRIENDS
    cleaned = tuple(str(item).strip() for item in raw if str(item).strip())
    return cleaned or DEFAULT_RECRUIT_FRIENDS


def _parse_login_history(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        user = str(item.get("username", "")).strip()
        pwd = str(item.get("password", ""))
        key = user.lower()
        if user and key not in seen:
            seen.add(key)
            out.append({"username": user, "password": pwd})
    return out


def upsert_login_history(
    history: list[dict[str, str]],
    username: str,
    password: str,
    max_entries: int = 10,
) -> list[dict[str, str]]:
    """Insert or update a saved account credential in `history` (most recent first)."""
    user = username.strip()
    if not user:
        return [dict(item) for item in history]
    key = user.lower()
    cleaned = [
        {"username": str(item.get("username", "")).strip(), "password": str(item.get("password", ""))}
        for item in history
        if isinstance(item, dict)
        and str(item.get("username", "")).strip()
        and str(item.get("username", "")).strip().lower() != key
    ]
    return [{"username": user, "password": password}, *cleaned][:max_entries]


def load_config(config_path: Path) -> BotConfig:
    """Load BotConfig from JSON file, filling defaults for omitted fields."""
    raw: dict[str, Any] = {}
    if config_path.exists():
        try:
            parsed = json.loads(config_path.read_text(encoding="utf-8-sig"))
            if isinstance(parsed, dict):
                raw = parsed
            else:
                raise json.JSONDecodeError("Root config harus berupa objek JSON", "", 0)
        except json.JSONDecodeError as exc:
            bak_path = config_path.with_name(config_path.name + ".corrupt.bak")
            try:
                shutil.copy2(config_path, bak_path)
            except OSError:
                pass
            _logger.warning(
                "File config rusak (%s) — di-backup ke %s dan memakai pengaturan default: %s",
                config_path.name,
                bak_path.name,
                exc,
            )
            raw = {}

    default_threshold = float(raw.get("match_threshold", 0.85))
    default_brightness = float(raw.get("brightness_tolerance", 0.25))
    default_color = bool(raw.get("check_color", True))

    templates = default_templates_dict()
    for name, entry in raw.get("templates", {}).items():
        if not isinstance(entry, dict):
            continue
        catalog_item = CATALOG_BY_NAME.get(name)
        templates[name] = TemplateSpec(
            name=name,
            filename=str(entry.get("filename", f"{name}.png")),
            threshold=float(
                entry.get(
                    "threshold",
                    catalog_item.default_threshold if catalog_item else default_threshold,
                )
            ),
            brightness_tolerance=float(
                entry.get(
                    "brightness_tolerance",
                    catalog_item.default_brightness_tolerance
                    if catalog_item
                    else default_brightness,
                )
            ),
            check_color=bool(
                entry.get(
                    "check_color",
                    catalog_item.default_check_color if catalog_item else default_color,
                )
            ),
        )

    delay_raw = raw.get("click_delay_range", [0.005, 0.015])
    delay_range = (float(delay_raw[0]), float(delay_raw[1]))
    if delay_range[0] > delay_range[1]:
        delay_range = (delay_range[1], delay_range[0])

    target_mode = str(raw.get("target_select_mode", "auto"))
    if target_mode not in {"auto", "click_enemy", "ai"}:
        raise ValueError(f"target_select_mode tidak valid: {target_mode}")

    raw_runs = raw.get("max_runs", None)
    parsed_runs = int(raw_runs) if raw_runs is not None else None
    if parsed_runs is not None and parsed_runs <= 0:
        parsed_runs = None

    raw_target_lv = raw.get("target_level", None)
    parsed_target_lv = int(raw_target_lv) if raw_target_lv is not None else None
    if parsed_target_lv is not None and parsed_target_lv <= 0:
        parsed_target_lv = None

    raw_refills = raw.get("max_token_refills", None)
    parsed_refills = max(0, int(raw_refills)) if raw_refills is not None else None

    input_mode = str(raw.get("input_mode", "desktop"))
    if input_mode not in {"desktop", "browser_cdp"}:
        raise ValueError(f"input_mode tidak valid: {input_mode}")

    prefer_monitor = str(raw.get("browser_prefer_monitor", "secondary"))
    if prefer_monitor not in {"secondary", "primary"}:
        raise ValueError(f"browser_prefer_monitor tidak valid: {prefer_monitor}")

    mission_mode = str(raw.get("mission_mode", "turkey_pumpkin"))
    if mission_mode == "cat_msn219":
        mission_mode = "save_the_temple"
    elif mission_mode == "cat_msn223":
        mission_mode = "the_legendary_weapon"
    if mission_mode not in MISSION_MODES and not mission_mode.startswith(("custom_", "cat_")):
        raise ValueError(f"mission_mode tidak valid: {mission_mode}")

    recruit_mode = str(raw.get("recruit_mode", "smart"))
    if recruit_mode not in RECRUIT_MODES:
        raise ValueError(f"recruit_mode tidak valid: {recruit_mode}")

    raw_battle_sec = raw.get("max_battle_seconds", 600.0)
    parsed_battle_sec = (
        None if raw_battle_sec is None or float(raw_battle_sec) <= 0 else max(10.0, float(raw_battle_sec))
    )
    raw_unknown_sec = raw.get("max_unknown_seconds", 180.0)
    parsed_unknown_sec = (
        None if raw_unknown_sec is None or float(raw_unknown_sec) <= 0 else max(3.0, float(raw_unknown_sec))
    )

    raw_sess_min = raw.get("max_session_minutes", None)
    parsed_sess_min = (
        None if raw_sess_min is None or float(raw_sess_min) <= 0 else float(raw_sess_min)
    )
    auto_switch_target = str(raw.get("auto_switch_to_mission", "assassins_plot"))
    if auto_switch_target == "cat_msn219":
        auto_switch_target = "save_the_temple"
    elif auto_switch_target == "cat_msn223":
        auto_switch_target = "the_legendary_weapon"
    if auto_switch_target not in MISSION_MODES and not auto_switch_target.startswith(("custom_", "cat_")):
        auto_switch_target = "assassins_plot"

    combat_skill_mode = str(raw.get("combat_skill_mode", "classic")).strip().lower()
    if combat_skill_mode not in VALID_COMBAT_SKILL_MODES:
        combat_skill_mode = "classic"

    ai_target_priority = str(raw.get("ai_target_priority", "smart")).strip().lower()
    if ai_target_priority not in VALID_AI_TARGET_PRIORITIES:
        ai_target_priority = "smart"

    raw_mon_idx = raw.get("browser_monitor_index", None)
    parsed_mon_idx = int(raw_mon_idx) if raw_mon_idx is not None else None
    if parsed_mon_idx is not None and parsed_mon_idx < 0:
        parsed_mon_idx = None

    return BotConfig(
        mission_name=str(raw.get("mission_name", MISSION_MODE_LABELS.get(mission_mode, "Event Turkey Boss"))),
        mission_mode=mission_mode,
        templates_dir=str(raw.get("templates_dir", "templates")),
        recordings_dir=str(raw.get("recordings_dir", "recordings")),
        game_region=_parse_region(raw.get("game_region")),
        match_threshold=default_threshold,
        brightness_tolerance=default_brightness,
        check_color=default_color,
        max_runs=parsed_runs,
        target_level=parsed_target_lv,
        allow_token_refill=bool(raw.get("allow_token_refill", True)),
        max_token_refills=parsed_refills,
        auto_recruit_friends=bool(raw.get("auto_recruit_friends", True)),
        recruit_mode=recruit_mode,
        recruit_friends=_parse_recruit_friends(raw.get("recruit_friends")),
        low_cp_charge_ratio=max(0.0, min(0.5, float(raw.get("low_cp_charge_ratio", 0.095)))),
        combat_priority=_parse_combat_priority(raw.get("combat_priority")),
        manual_attack_override=bool(raw.get("manual_attack_override", False)),
        manual_attack_mode=(
            str(raw.get("manual_attack_mode", "slot")).strip().lower()
            if str(raw.get("manual_attack_mode", "slot")).strip().lower() in VALID_MANUAL_ATTACK_MODES
            else "slot"
        ),
        manual_attack_order=_parse_manual_attack_order(raw.get("manual_attack_order")),
        poll_interval_seconds=max(0.015, float(raw.get("poll_interval_seconds", 0.025))),
        click_delay_range=delay_range,
        post_action_wait_seconds=max(0.02, float(raw.get("post_action_wait_seconds", 0.04))),
        turn_action_retry_seconds=max(0.35, float(raw.get("turn_action_retry_seconds", 0.55))),
        max_battle_seconds=parsed_battle_sec,
        max_unknown_seconds=parsed_unknown_sec,
        target_select_mode=target_mode,
        enemy_click_point=_parse_point(raw.get("enemy_click_point")),
        input_mode=input_mode,
        browser_cdp_port=max(1024, int(raw.get("browser_cdp_port", 9222))),
        browser_profile_dir=str(raw.get("browser_profile_dir", "browser_profile")),
        browser_url=str(raw.get("browser_url", "https://ninjasaga.cc/play")),
        browser_prefer_monitor=prefer_monitor,
        discord_webhook_url=str(raw.get("discord_webhook_url", "")).strip(),
        discord_inactivity_seconds=max(10.0, float(raw.get("discord_inactivity_seconds", 60.0))),
        discord_report_interval_seconds=max(0.0, float(raw.get("discord_report_interval_seconds", 300.0))),
        discord_bot_token=str(raw.get("discord_bot_token", "")).strip(),
        discord_channel_id=str(raw.get("discord_channel_id", "")).strip(),
        discord_allowed_user_ids=tuple(
            str(u).strip() for u in (raw.get("discord_allowed_user_ids") or ()) if str(u).strip()
        ),
        character_name=str(raw.get("character_name", "edgaar")).strip() or "edgaar",
        auto_refresh_minutes=max(0.0, float(raw.get("auto_refresh_minutes", 120.0))),
        auto_recover_stuck_seconds=max(0.0, float(raw.get("auto_recover_stuck_seconds", 150.0))),
        max_session_minutes=parsed_sess_min,
        auto_crop_game_area=bool(raw.get("auto_crop_game_area", False)),
        low_resource_browser_mode=bool(raw.get("low_resource_browser_mode", True)),
        auto_switch_mission_enabled=bool(raw.get("auto_switch_mission_enabled", False)),
        auto_switch_at_level=max(1, min(100, int(raw.get("auto_switch_at_level", 56)))),
        auto_switch_to_mission=auto_switch_target,
        auto_shutdown_on_complete=bool(raw.get("auto_shutdown_on_complete", False)),
        auto_login_enabled=bool(raw.get("auto_login_enabled", True)),
        login_username=str(raw.get("login_username", "")).strip(),
        login_password=str(raw.get("login_password", "")),
        login_history=_parse_login_history(raw.get("login_history")),
        thanksgiving_enemy=normalize_thanksgiving_enemy(raw.get("thanksgiving_enemy")),
        eudemon_monster=normalize_eudemon_monster(raw.get("eudemon_monster")),
        combat_skill_mode=combat_skill_mode,
        ai_target_priority=ai_target_priority,
        priority_skills=_parse_priority_skills(raw.get("priority_skills")),
        universal_use_jutsu=bool(raw.get("universal_use_jutsu", True)),
        universal_use_talent=bool(raw.get("universal_use_talent", True)),
        universal_jutsu_priority=_parse_universal_jutsu_priority(raw.get("universal_jutsu_priority")),
        universal_talent_priority=_parse_universal_talent_priority(raw.get("universal_talent_priority")),
        remaining_skills_random=bool(raw.get("remaining_skills_random", True)),
        interleave_talent_basic=bool(raw.get("interleave_talent_basic", True)),
        smart_hp_cp_awareness=bool(raw.get("smart_hp_cp_awareness", True)),
        low_cp_threshold=max(0.0, min(0.8, float(raw.get("low_cp_threshold", 0.18)))),
        low_hp_threshold=max(0.0, min(0.8, float(raw.get("low_hp_threshold", 0.35)))),
        browser_monitor_index=parsed_mon_idx,
        browser_maximized=bool(raw.get("browser_maximized", False)),
        character_slot=min(6, max(1, int(raw.get("character_slot", 1)))),
        combat_scripts_dir=str(raw.get("combat_scripts_dir", "combat_scripts")).strip() or "combat_scripts",
        combat_script_file=str(raw.get("combat_script_file", "default.md")).strip(),
        career_autopilot_enabled=bool(raw.get("career_autopilot_enabled", False)),
        fleet_char_slots=tuple(
            int(s)
            for s in (raw.get("fleet_char_slots") or ())
            if str(s).strip().isdigit() and 1 <= int(s) <= 6
        ),
        passive_shadow_learn=bool(raw.get("passive_shadow_learn", True)),
        proactive_antilag_refresh=bool(raw.get("proactive_antilag_refresh", True)),
        afk_keep_awake=bool(raw.get("afk_keep_awake", True)),
        shadow_teach_enabled=bool(raw.get("shadow_teach_enabled", False)),
        smart_finisher_enabled=bool(raw.get("smart_finisher_enabled", True)),
        smart_finisher_hp_threshold=max(0.05, min(0.50, float(raw.get("smart_finisher_hp_threshold", 0.18)))),
        auto_sage_mode_enabled=bool(raw.get("auto_sage_mode_enabled", False)),
        auto_sage_min_sp=max(0.20, min(1.0, float(raw.get("auto_sage_min_sp", 0.85)))),
        daily_chain_autofarm_mission=str(raw.get("daily_chain_autofarm_mission", "the_legendary_weapon")).strip() or "the_legendary_weapon",
        templates=templates,
    )


def save_config(config: BotConfig, config_path: Path) -> None:
    """Persist BotConfig cleanly to JSON."""
    payload: dict[str, Any] = {
        "mission_name": config.mission_name,
        "mission_mode": config.mission_mode,
        "templates_dir": config.templates_dir,
        "recordings_dir": config.recordings_dir,
        "game_region": config.game_region.to_dict() if config.game_region else None,
        "match_threshold": config.match_threshold,
        "brightness_tolerance": config.brightness_tolerance,
        "check_color": config.check_color,
        "max_runs": config.max_runs,
        "target_level": config.target_level,
        "allow_token_refill": config.allow_token_refill,
        "max_token_refills": config.max_token_refills,
        "auto_recruit_friends": config.auto_recruit_friends,
        "recruit_mode": config.recruit_mode,
        "recruit_friends": list(config.recruit_friends),
        "low_cp_charge_ratio": config.low_cp_charge_ratio,
        "combat_priority": list(config.combat_priority),
        "manual_attack_override": config.manual_attack_override,
        "manual_attack_mode": config.manual_attack_mode,
        "manual_attack_order": list(config.manual_attack_order),
        "poll_interval_seconds": config.poll_interval_seconds,
        "click_delay_range": [config.click_delay_range[0], config.click_delay_range[1]],
        "post_action_wait_seconds": config.post_action_wait_seconds,
        "turn_action_retry_seconds": config.turn_action_retry_seconds,
        "max_battle_seconds": config.max_battle_seconds,
        "max_unknown_seconds": config.max_unknown_seconds,
        "target_select_mode": config.target_select_mode,
        "enemy_click_point": list(config.enemy_click_point) if config.enemy_click_point else None,
        "input_mode": config.input_mode,
        "browser_cdp_port": config.browser_cdp_port,
        "browser_profile_dir": config.browser_profile_dir,
        "browser_url": config.browser_url,
        "browser_prefer_monitor": config.browser_prefer_monitor,
        "discord_webhook_url": config.discord_webhook_url,
        "discord_inactivity_seconds": config.discord_inactivity_seconds,
        "discord_report_interval_seconds": config.discord_report_interval_seconds,
        "discord_bot_token": config.discord_bot_token,
        "discord_channel_id": config.discord_channel_id,
        "discord_allowed_user_ids": list(config.discord_allowed_user_ids),
        "character_name": config.character_name,
        "auto_refresh_minutes": config.auto_refresh_minutes,
        "auto_recover_stuck_seconds": config.auto_recover_stuck_seconds,
        "max_session_minutes": config.max_session_minutes,
        "auto_crop_game_area": config.auto_crop_game_area,
        "low_resource_browser_mode": config.low_resource_browser_mode,
        "auto_switch_mission_enabled": config.auto_switch_mission_enabled,
        "auto_switch_at_level": config.auto_switch_at_level,
        "auto_switch_to_mission": config.auto_switch_to_mission,
        "auto_shutdown_on_complete": config.auto_shutdown_on_complete,
        "auto_login_enabled": config.auto_login_enabled,
        "login_username": config.login_username,
        "login_password": config.login_password,
        "login_history": [
            {"username": str(item.get("username", "")), "password": str(item.get("password", ""))}
            for item in config.login_history
            if isinstance(item, dict) and str(item.get("username", "")).strip()
        ],
        "thanksgiving_enemy": normalize_thanksgiving_enemy(config.thanksgiving_enemy),
        "eudemon_monster": normalize_eudemon_monster(config.eudemon_monster),
        "combat_skill_mode": config.combat_skill_mode,
        "ai_target_priority": config.ai_target_priority,
        "priority_skills": list(config.priority_skills),
        "universal_use_jutsu": config.universal_use_jutsu,
        "universal_use_talent": config.universal_use_talent,
        "universal_jutsu_priority": list(config.universal_jutsu_priority),
        "universal_talent_priority": list(config.universal_talent_priority),
        "remaining_skills_random": config.remaining_skills_random,
        "interleave_talent_basic": config.interleave_talent_basic,
        "smart_hp_cp_awareness": config.smart_hp_cp_awareness,
        "low_cp_threshold": config.low_cp_threshold,
        "low_hp_threshold": config.low_hp_threshold,
        "browser_monitor_index": config.browser_monitor_index,
        "browser_maximized": config.browser_maximized,
        "character_slot": min(6, max(1, int(config.character_slot))),
        "combat_scripts_dir": config.combat_scripts_dir,
        "combat_script_file": config.combat_script_file,
        "career_autopilot_enabled": config.career_autopilot_enabled,
        "fleet_char_slots": list(config.fleet_char_slots),
        "passive_shadow_learn": config.passive_shadow_learn,
        "proactive_antilag_refresh": config.proactive_antilag_refresh,
        "afk_keep_awake": config.afk_keep_awake,
        "shadow_teach_enabled": config.shadow_teach_enabled,
        "smart_finisher_enabled": config.smart_finisher_enabled,
        "smart_finisher_hp_threshold": config.smart_finisher_hp_threshold,
        "auto_sage_mode_enabled": config.auto_sage_mode_enabled,
        "auto_sage_min_sp": config.auto_sage_min_sp,
        "daily_chain_autofarm_mission": config.daily_chain_autofarm_mission,
        "templates": {
            name: {
                "filename": spec.filename,
                "threshold": spec.threshold,
                "brightness_tolerance": spec.brightness_tolerance,
                "check_color": spec.check_color,
            }
            for name, spec in config.templates.items()
        },
    }
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def find_missing_required_templates(config: BotConfig, base_dir: Path) -> list[TemplateCatalogItem]:
    """Return required templates whose image files are missing on disk."""
    templates_dir = config.resolve_templates_dir(base_dir)
    missing: list[TemplateCatalogItem] = []
    for item in TEMPLATE_CATALOG:
        if not item.required:
            continue
        spec = config.templates.get(item.name)
        filename = spec.filename if spec else f"{item.name}.png"
        if not (templates_dir / filename).exists():
            missing.append(item)
    return missing


def find_missing_heart_templates(config: BotConfig, base_dir: Path) -> list[str]:
    """Return names of Step 3 heart-refill templates that are missing when refill is enabled."""
    if not config.allow_token_refill:
        return []
    templates_dir = config.resolve_templates_dir(base_dir)

    def _exists(name: str) -> bool:
        spec = config.templates.get(name)
        filename = spec.filename if spec else f"{name}.png"
        return (templates_dir / filename).exists()

    missing: list[str] = []
    if not (_exists("heart_filled") or _exists("heart_empty")):
        missing.append("heart_filled")
    for name in ("btn_heart_plus", "btn_token_ok"):
        if not _exists(name):
            missing.append(name)
    return missing
