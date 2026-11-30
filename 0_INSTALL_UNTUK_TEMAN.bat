@echo off
cd /d "%~dp0"
echo ============================================================
echo   Ninja Saga Macro - Installer Otomatis (Sekali Pakai)
echo ============================================================
echo.

set "PY_CMD="
py -3 --version >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    python --version >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [GAGAL] Python 3.10+ belum terinstall atau belum masuk PATH.
    echo.
    echo Langkah install Python:
    echo   1. Buka https://www.python.org/downloads/
    echo   2. Download Python 3.10 atau lebih baru
    echo   3. PENTING: Centang "Add Python to PATH" di layar pertama installer
    echo   4. Setelah selesai, jalankan ulang file ini.
    echo.
    pause
    exit /b 1
)

if not exist "config.json" (
    if exist "config.example.json" (
        copy /Y "config.example.json" "config.json" >nul
        echo [INFO] Membuat config.json default dari config.example.json...
    )
)

echo [1/2] Menyiapkan environment Python (.venv) memakai %PY_CMD%...
if not exist ".venv\Scripts\python.exe" (
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [GAGAL] Tidak bisa membuat .venv.
        pause
        exit /b 1
    )
)

echo [2/2] Menginstall library yang dibutuhkan (requirements.txt)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [GAGAL] Install library gagal. Pastikan koneksi internet aktif.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   SELESAI! Macro siap digunakan.
echo ============================================================
echo   Langkah berikutnya:
echo     1. Pastikan Google Chrome / Edge sudah terinstall.
echo     2. Jalankan: 4_run_monitor_kanan_tanpa_kursor.bat
echo     3. Di HUD Macro: atur Misi + Attack 1-3 (Slot 1-8)
echo        dengan mode Attack: MANUAL tetap aktif.
echo     4. Isi User ^& Pass Login (opsional) lalu klik ON.
echo ============================================================
echo.
pause
exit /b 0
