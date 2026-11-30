@echo off
cd /d "%~dp0.."
echo ============================================================
echo   NSHUB - Tarik Update Terbaru ^(Otomatis Tanpa Git^)
echo ============================================================
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m bot.git_sync pull
) else (
    py -3 --version >nul 2>&1
    if %errorlevel%==0 (
        py -3 -m bot.git_sync pull
    ) else (
        python -m bot.git_sync pull
    )
)

echo.
pause
exit /b 0
