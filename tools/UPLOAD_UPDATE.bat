@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0.."
echo ============================================================
echo   Ninja Saga Macro - Upload Update ke GitHub ^(Git Push^)
echo ============================================================
echo.

set "COMMIT_MSG="
set /p COMMIT_MSG=Ketik catatan perubahan ^(Enter = "Update macro"^): 
if "!COMMIT_MSG!"=="" set "COMMIT_MSG=Update macro"

echo.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m bot.git_sync push "!COMMIT_MSG!"
) else (
    python -m bot.git_sync push "!COMMIT_MSG!"
)

echo.
pause
exit /b 0
