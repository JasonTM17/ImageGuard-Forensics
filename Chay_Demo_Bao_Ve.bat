@echo off
title ImageGuard Forensics - Khoi dong Trinh dien Bao ve
chcp 65001 >nul
set PYTHONUTF8=1
if not defined IMAGEGUARD_SWAP_PROVIDER set IMAGEGUARD_SWAP_PROVIDER=auto
if not defined IMAGEGUARD_LIVE_3D_PIPELINE set IMAGEGUARD_LIVE_3D_PIPELINE=v2
cd /d "%~dp0"
echo ========================================================
echo    ImageGuard Forensics - Kiem tra va Khoi dong Demo
echo ========================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [LOI] Khong tim thay moi truong ao .venv\Scripts\python.exe
    pause
    exit /b 1
)

echo Dang kiem tra Camera va mo hinh ONNX (doi 3-5 giay)...
".venv\Scripts\python.exe" -u scripts\demo_preflight.py
if errorlevel 1 (
    echo.
    echo [CANH BAO] Tien kiem tra demo_preflight phat hien loi. Vui long kiem tra lai truoc khi mo GUI!
    pause
    exit /b 1
)
echo.
echo Dang mo giao dien Desktop ImageGuard Forensics...
".venv\Scripts\python.exe" -u -m imageguard gui

if errorlevel 1 (
    echo.
    echo [THONG BAO] Ung dung da dong hoac gap su co khoi dong.
    pause
)
