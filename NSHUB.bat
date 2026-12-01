@echo off
cd /d "%~dp0"
set "VENV_OK=0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" --version >nul 2>&1
    if errorlevel 1 (
        echo [INFO] Folder .venv rusak atau berasal dari PC lain. Mereset ulang .venv...
        rmdir /s /q ".venv"
    ) else (
        ".venv\Scripts\python.exe" -c "import cv2, mss, PIL, pyautogui, tkinter" >nul 2>&1
        if not errorlevel 1 set "VENV_OK=1"
    )
)

if "%VENV_OK%"=="0" (
    echo [INFO] Menyiapkan / memperbaiki environment .venv otomatis...
    call "%~dp0Install.bat"
    if exist ".venv\Scripts\python.exe" (
        ".venv\Scripts\python.exe" -c "import cv2, mss, PIL, pyautogui, tkinter" >nul 2>&1
        if not errorlevel 1 set "VENV_OK=1"
    )
)

if "%VENV_OK%"=="0" (
    echo.
    echo [GAGAL] Environment Python .venv belum siap. Jalankan Install.bat dan cek error yang muncul.
    pause
    exit /b 1
)

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" run_bot.py --browser-bg --start-paused
    exit /b 0
)
start "" ".venv\Scripts\python.exe" run_bot.py --browser-bg --start-paused
exit /b 0
