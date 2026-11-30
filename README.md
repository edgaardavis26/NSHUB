# NSHUB

Automasi Ninja Saga berbasis **Chrome CDP + Smart Computer Vision** dengan normalisasi skala stage otomatis (`960px` / `1.0x`) sehingga stabil lintas PC, monitor ganda, maupun laptop (DPI 100% / 125% / 150%).

## Mulai Cepat

1. **Install pertama kali (cukup sekali):**
   Klik 2x **`Install.bat`** (membuat `config.json` pribadi dari `config.example.json` + menyiapkan `.venv`).
2. **Jalankan aplikasi:**
   Klik 2x **`NSHUB.bat`** — membuka browser khusus + panel HUD **NSHUB** 3-Tab (auto-fit & scrollable untuk layar laptop).
3. **Kolaborasi Update GitHub:**
   Gunakan tombol **`⬇ Update`** dan **`⬆ Upload`** langsung di pojok kanan bawah HUD (atau lewat `tools/UPDATE_TERBARU.bat` & `tools/UPLOAD_UPDATE.bat`). Data pribadi (`config.json` & `browser_profile/`) selalu dilindungi `.gitignore`.

## Struktur Folder

- **`NSHUB.bat`** — Launcher utama aplikasi.
- **`Install.bat`** — Installer otomatis sekali klik.
- **`bot/`** — Kode inti (`runner.py`, `browser_cdp.py`, `combat_slots.py`, `combat_script.py`, `overlay.py`, `progress.py`, `discord_remote.py`, `git_sync.py`, dll.).
- **`combat_scripts/`** — Skrip rotasi combat (`.md`) yang bisa diedit langsung dari HUD.
- **`templates/`** — Aset template visual universal.
- **`tools/`** — Utilitas tambahan (`1_setup_dan_rekam.bat`, `2_test_dry_run.bat`, `3_run_smart_macro.bat`, `4_rekam_gerakan.bat`, `5_buat_paket_zip_untuk_teman.bat`, `UPDATE_TERBARU.bat`, `UPLOAD_UPDATE.bat`).
- **`deploy/`** — Konfigurasi deployment cloud (`Dockerfile`, `railway.toml`, `entrypoint.sh`).
- **`tests/`** — Automated unit tests (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`).

## Credits

Dikembangkan dan dikolaborasikan oleh **edgaar**, **emdiphi**, dan **Wyz23**.
