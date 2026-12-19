@echo off
title tomorin_sing - Audio Import
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv\Scripts\python.exe. Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -B -m training.bilibili
pause
