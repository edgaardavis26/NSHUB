@echo off
cd /d "%~dp0.."
echo ============================================================
echo   Ninja Saga Macro - Tarik Update Terbaru ^(Git Pull^)
echo ============================================================
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m bot.git_sync pull
) else (
    python -m bot.git_sync pull
)

echo.
pause
exit /b 0
