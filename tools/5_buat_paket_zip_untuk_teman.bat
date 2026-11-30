@echo off
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" export_untuk_teman.py
) else (
    python export_untuk_teman.py
)
echo.
pause
exit /b 0
