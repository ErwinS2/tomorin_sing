@echo off
title tomorin_sing - Web Studio
setlocal DisableDelayedExpansion
set "song=%~f1"
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Missing .venv\Scripts\pythonw.exe. Run setup.bat first.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -B "webstudio.py" "%song%"
if errorlevel 1 pause
