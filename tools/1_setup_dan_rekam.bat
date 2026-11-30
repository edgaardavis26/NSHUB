@echo off
cd /d "%~dp0.."
".venv\Scripts\python.exe" setup_wizard.py
if errorlevel 1 pause
