"""Configuration loader, template catalog, and safety bounds for Event Boss macro."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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
        name="btn_recruit_error_ok",
        title="0f. Centang Hijau Popup Error Recruit",
        required=False,
        instruction="Tombol centang hijau di popup 'You cannot recruit new teammate while you are in team with friends or NPC.'",
        default_threshold=0.84,
        default_brightness_tolerance=0.28,
        default_check_color=True,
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
        default_threshold=0.84,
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

MANUAL_ATTACK_OPTIONS: tuple[str, ...] = (*SLOT_ACTIONS, "attack")

MANUAL_ATTACK_LABELS: dict[str, str] = {
    "slot_1": "Slot 1",
    "slot_2": "Slot 2",
    "slot_3": "Slot 3",
    "slot_4": "Slot 4",
    "slot_5": "Slot 5",
    "slot_6": "Slot 6",
    "slot_7": "Slot 7",
    "slot_8": "Slot 8",
    "attack": "Attack Biasa",
}

DEFAULT_MANUAL_ATTACK_ORDER: tuple[str, str, str] = ("slot_8", "slot_4", "attack")

DEFAULT_RECRUIT_FRIENDS: tuple[str, ...] = ("Wyz", "emdiphi")

RECRUIT_MODES: tuple[str, ...] = ("smart", "manual")

MISSION_MODES: tuple[str, ...] = ("turkey_pumpkin", "assassins_plot", "blacksmith_trouble", "rock_village")

MISSION_MODE_LABELS: dict[str, str] = {
    "turkey_pumpkin": "Event Turkey Boss - Labu (Pumpkin)",
    "assassins_plot": "Grade A - The Assassins' Plot",
    "blacksmith_trouble": "Grade A - Blacksmith's Trouble",
    "rock_village": "Grade A - Request from the Rock Village",
}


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

    mission_name: str = "Event Turkey Boss - Labu (Pumpkin)"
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
    manual_attack_order: tuple[str, str, str] = DEFAULT_MANUAL_ATTACK_ORDER
    poll_interval_seconds: float = 0.025
    click_delay_range: tuple[float, float] = (0.005, 0.015)
    post_action_wait_seconds: float = 0.04
    turn_action_retry_seconds: float = 0.55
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


def _parse_manual_attack_order(raw: Any) -> tuple[str, str, str]:
    defaults = DEFAULT_MANUAL_ATTACK_ORDER
    if not isinstance(raw, (list, tuple)):
        return defaults
    parsed = [str(item) for item in raw if str(item) in MANUAL_ATTACK_OPTIONS]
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
        raw = json.loads(config_path.read_text(encoding="utf-8"))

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
    if target_mode not in {"auto", "click_enemy"}:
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
    if mission_mode not in MISSION_MODES:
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
    if auto_switch_target not in MISSION_MODES:
        auto_switch_target = "assassins_plot"

    return BotConfig(
        mission_name=str(raw.get("mission_name", MISSION_MODE_LABELS.get(mission_mode, "Event Turkey Boss - Labu (Pumpkin)"))),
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
