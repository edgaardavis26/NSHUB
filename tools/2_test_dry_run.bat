@echo off
cd /d "%~dp0.."
".venv\Scripts\python.exe" run_bot.py --dry-run --duration 45 --debug-frames
pause
