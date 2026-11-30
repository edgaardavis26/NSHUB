@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" run_bot.py --browser-bg --start-paused --debug-frames
) else (
    start "" ".venv\Scripts\python.exe" run_bot.py --browser-bg --start-paused --debug-frames
)
exit /b 0
