# Ninja Saga Event Boss Smart Macro & Recorder (Turkey -> Labu)

Program automasi browser Windows yang menggabungkan **Smart Vision (deteksi gambar layar)** dengan **Action Recorder (rekam gerakan & klik mouse)** untuk spam misi bos **Event Turkey -> Labu (Pumpkin)**.

## Fitur Utama (Sesuai Alur 10 Langkah)

1. **Menu Kiri (`btn_event_turkey`)**: Klik ikon Turkey di kiri menu desa.
2. **Event Screen (`btn_battle_orange`)**: Klik tombol Battle berwarna oranye.
3. **Cek Heart & Isi Ulang 30 Token (`heart_filled` + `btn_heart_plus` -> `popup_token_confirm` + `btn_token_ok`)**:
   - Hanya beli jika tidak ada Heart merah tersisa di bar (`0` Heart).
   - Jika masih ada Heart, langsung lanjut memilih musuh Labu.
   - Dilengkapi toggle `allow_token_refill`, dan secara default `max_runs` serta `max_token_refills` diset **tanpa batas (`null` / ∞)** (bisa diatur ulang lewat wizard atau `config.json`).
4. **Pilih Bos Labu (`enemy_pumpkin`)**: Klik kartu musuh Labu sebelum memulai pertarungan.
5. **Mulai Bertarung (`btn_battle_green`)**: Klik tombol Battle berwarna hijau.
6. **Prioritas Semua Jutsu Tersedia Sebelum Attack Biasa:**
   - Bot otomatis memilih Jutsu siap pakai dengan urutan:
     1. Advanced Toad Skill (`btn_jutsu_purple` — Slot 8, 700 dmg)
     2. Kinjutsu: Hell Fire III (`btn_jutsu_2` — Slot 4, 492 dmg + Burn)
     3. Martial Fire Combo (`btn_jutsu_3` — Slot 1, 540 dmg) $\rightarrow$ Dual Fire Wave (`btn_jutsu_4` — Slot 2, 516 dmg) $\rightarrow$ Bursted Lightning Slash (`btn_jutsu_5` — Slot 5, 495 dmg) $\rightarrow$ Starfire Explosion (`btn_jutsu_6` — Slot 3, 492 dmg) $\rightarrow$ Lightning Energy Burst (`btn_jutsu_7` — Slot 6, 473 dmg) $\rightarrow$ Lightning Flash Cry (`btn_jutsu_8` — Slot 7, 451 dmg).
7. **Tahan Restriction, Cooldown, & Dodge:**
   - Jutsu yang cooldown, kurang chakra, atau terkena *Restriction* otomatis dilewati ke Jutsu lain yang masih tersedia.
   - Jika semua Jutsu tidak tersedia -> otomatis pakai **Attack Biasa** (`btn_attack`).
   - Jika Attack biasa juga tidak bisa -> otomatis klik **Charge** (`btn_charge`).
   - Jika musuh *Dodge* dan muncul giliran lagi: bot mengecek ulang dari Jutsu prioritas #1.
8. **Serang Hingga Mati, Tutup Layar Menang (`btn_win_close`), & Level Up (`btn_level_up_ok` / `level_up_banner`):** Hanya menekan tombol `X` merah saat fase bertarung sudah terjadi, lalu klik notifikasi Level Up sampai kembali ke menu dan mengulang.

## Kontrol Toggle ON/OFF & Berhenti
- **Floating Toggle HUD (Selalu di Atas Layar):** Klik tombol **`MACRO: ON` / `MACRO: OFF`** untuk jeda/lanjut tanpa menutup aplikasi, atau klik **`STOP`** untuk keluar.
- **Hotkey Global ON / OFF:** Tekan **`Alt + X`**, **`Ctrl + Alt + M`**, atau **`F8`** (atau geser mouse ke pojok `(0, 0)` untuk menjeda ke OFF).
- **Hotkey Stop Total:** Tekan **`Ctrl + Alt + Q`** (atau tombol `STOP` di HUD).
- Otomatis berhenti jika mendeteksi `popup_captcha` (tidak pernah melewati CAPTCHA) atau `popup_defeat`.

## Cara Pakai Cepat

1. **Seluruh 21 template sudah lengkap otomatis** (8 Jutsu, Attack, Charge, Turkey, Battle Oranye/Hijau, Labu, Heart & Popup 30 Token, Level Up, dan X Menang).
2. Jika ingin membatasi area scan hanya ke kotak browser game atau merekam putaran manual: buka **`1_setup_dan_rekam.bat`** lalu klik **Pilih Area Browser (Jeda 2s)**.
3. Uji deteksi tanpa klik mouse lewat **`2_test_dry_run.bat`**.
4. Jalankan automasi penuh di monitor utama lewat **`3_run_smart_macro.bat`** — jendela **Toggle ON/OFF** akan langsung muncul mengambang di pojok kiri layar.
5. **Mode Tanpa Mengganggu Kursor (Monitor Kanan):** Jalankan **`4_run_monitor_kanan_tanpa_kursor.bat`**.
   - Membuka jendela Chrome/Edge khusus (profil terpisah di `browser_profile/`) di monitor kanan dengan koneksi CDP.
   - Login Ninja Saga sekali di jendela kanan, lalu klik **`MACRO: ON`** di HUD (atau tekan `Alt+X` / `F8`). Kursormu bebas dipakai untuk bekerja di layar utama tanpa terganggu.

## Menjalankan Unit Test

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```
