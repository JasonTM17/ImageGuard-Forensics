@echo off
title ImageGuard - Phat video Deepfake len OBS Virtual Camera (Meet)
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo ========================================================
echo   ImageGuard - Deepfake video -^> OBS Virtual Camera
echo ========================================================
echo.
if not exist ".venv\Scripts\python.exe" (
    echo [LOI] Khong tim thay .venv\Scripts\python.exe
    pause
    exit /b 1
)
echo Phat clip deepfake o 24 fps (khong qua live-swap, do lag thap).
echo Trong Google Meet: camera -^> OBS Virtual Camera.
echo Nhan Ctrl+C de dung.
echo.
".venv\Scripts\python.exe" -u scripts\send_deepfake_camera.py --fps 24
pause
