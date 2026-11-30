@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" run_bot.py --browser-bg --start-paused --debug-frames
    exit /b 0
)
if exist ".venv\Scripts\python.exe" (
    start "" ".venv\Scripts\python.exe" run_bot.py --browser-bg --start-paused --debug-frames
    exit /b 0
)
echo [INFO] Environment .venv belum terpasang. Menjalankan Install.bat sekali dulu...
call "%~dp0Install.bat"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" run_bot.py --browser-bg --start-paused --debug-frames
)
exit /b 0
