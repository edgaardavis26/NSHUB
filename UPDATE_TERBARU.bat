@echo off
cd /d "%~dp0"
echo ============================================================
echo   Ninja Saga Macro - Tarik Update Terbaru (Git Pull)
echo ============================================================
echo.

git --version >nul 2>&1
if errorlevel 1 (
    echo [GAGAL] Git belum terinstall di PC ini.
    echo Download dan install Git dari https://git-scm.com/downloads
    echo lalu jalankan ulang file ini.
    pause
    exit /b 1
)

if not exist ".git" (
    echo [GAGAL] Folder ini belum terhubung ke repository GitHub ^(.git tidak ada^).
    echo Cara menghubungkan untuk teman baru:
    echo   git clone URL_REPO_GITHUB_PRIVATE_KAMU
    pause
    exit /b 1
)

echo [1/3] Mengambil update terbaru dari GitHub...
git pull --rebase --autostash
if errorlevel 1 (
    echo.
    echo [GAGAL] Gagal menarik update. Kemungkinan:
    echo   - Belum login GitHub / belum punya akses ke repo private, atau
    echo   - Internet mati, atau ada konflik editan file yang sama.
    pause
    exit /b 1
)

echo [2/3] Memastikan config.json lokal aman ^(tidak menimpa punya kamu^)...
if not exist "config.json" (
    if exist "config.example.json" (
        copy /Y "config.example.json" "config.json" >nul
        echo [INFO] config.json default dibuat dari config.example.json.
    )
)

if exist ".venv\Scripts\python.exe" (
    echo [3/3] Memeriksa library Python terbaru ^(requirements.txt^)...
    ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
) else (
    echo [3/3] .venv belum ada — jalankan 0_INSTALL_UNTUK_TEMAN.bat sekali dulu.
)

echo.
echo ============================================================
echo   UPDATE SELESAI! Versi aktif sekarang:
git log -1 --oneline
echo ============================================================
echo.
pause
exit /b 0
