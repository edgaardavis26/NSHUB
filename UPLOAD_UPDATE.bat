@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
echo ============================================================
echo   Ninja Saga Macro - Upload Update ke GitHub ^(Git Push^)
echo ============================================================
echo.

git --version >nul 2>&1
if errorlevel 1 (
    echo [GAGAL] Git belum terinstall. Download di https://git-scm.com/downloads
    pause
    exit /b 1
)

if not exist ".git" (
    echo [GAGAL] Folder ini belum berupa repository Git.
    pause
    exit /b 1
)

git remote get-url origin >nul 2>&1
if errorlevel 1 (
    echo [GAGAL] Remote GitHub ^(origin^) belum diset.
    echo Hubungkan dulu sekali dengan perintah:
    echo   git remote add origin URL_REPO_PRIVATE_GITHUB_KAMU
    pause
    exit /b 1
)

echo Perubahan yang akan di-upload ^(config.json ^& login dijamin tidak ikut^):
git status --short
echo.

set "COMMIT_MSG="
set /p COMMIT_MSG=Ketik catatan perubahan ^(Enter = "Update macro"^): 
if "!COMMIT_MSG!"=="" set "COMMIT_MSG=Update macro"

git add -A
git reset -- config.json >nul 2>&1

git diff --cached --quiet
if %errorlevel%==0 (
    echo.
    echo [INFO] Tidak ada perubahan kode baru untuk di-upload.
    pause
    exit /b 0
)

git commit -m "!COMMIT_MSG!"
if errorlevel 1 (
    echo [GAGAL] Commit gagal. Pastikan git user.name dan user.email sudah diset:
    echo   git config --global user.name "NamaKamu"
    echo   git config --global user.email "email@kamu.com"
    pause
    exit /b 1
)

echo.
echo [1/2] Sinkronisasi dengan update teman terlebih dahulu...
git pull --rebase --autostash
if errorlevel 1 (
    echo [GAGAL] Konflik saat sinkronisasi. Selesaikan konflik lalu push ulang.
    pause
    exit /b 1
)

echo [2/2] Mengirim ke GitHub...
git push -u origin HEAD
if errorlevel 1 (
    echo [GAGAL] Push ke GitHub gagal. Cek akses akun GitHub / internet kamu.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   BERHASIL! Perubahan sudah di-upload ke GitHub.
echo   Temanmu tinggal klik 2x UPDATE_TERBARU.bat untuk mengambilnya.
echo ============================================================
echo.
pause
exit /b 0
