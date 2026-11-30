@echo off
cd /d "%~dp0"
echo ============================================================
echo   NSHUB - Installer Otomatis (Sekali Pakai)
echo   Credits: edgaar, emdiphi ^& Wyz23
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
    winget --version >nul 2>&1
    if %errorlevel%==0 (
        echo [INFO] Python belum terpasang. Mencoba install otomatis Python 3.12 via WinGet...
        winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
        py -3 --version >nul 2>&1
        if %errorlevel%==0 (
            set "PY_CMD=py -3"
        ) else (
            python --version >nul 2>&1
            if %errorlevel%==0 (
                set "PY_CMD=python"
            ) else (
                for /d %%D in ("%LocalAppData%\Programs\Python\Python3*") do (
                    if exist "%%~fD\python.exe" set "PY_CMD=%%~fD\python.exe"
                )
            )
        )
    )
)

if "%PY_CMD%"=="" (
    echo [GAGAL] Python 3.10+ belum terinstall atau belum masuk PATH.
    echo.
    echo Langkah install Python:
    echo   1. Buka https://www.python.org/downloads/
    echo   2. Download Python 3.10 atau lebih baru
    echo   3. PENTING: Centang "Add Python to PATH" di layar pertama installer
    echo   4. Setelah selesai, jalankan ulang Install.bat.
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
    "%PY_CMD%" -m venv .venv
    if errorlevel 1 (
        %PY_CMD% -m venv .venv
    )
    if errorlevel 1 (
        echo [GAGAL] Tidak bisa membuat .venv.
        pause
        exit /b 1
    )
)

echo [2/2] Menginstall library yang dibutuhkan (requirements.txt)...
".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade pip
".venv\Scripts\python.exe" -m pip install --no-cache-dir -r requirements.txt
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
echo     2. Jalankan: NSHUB.bat
echo     3. Atur Misi, Attack/Combat Script ^& Login di HUD lalu klik ON.
echo ============================================================
echo.
pause
exit /b 0
