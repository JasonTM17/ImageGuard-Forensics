@echo off
title ImageGuard Forensics - Giam sat hop truc tuyen (Meeting Guard)
chcp 65001 >nul
set PYTHONUTF8=1
if not defined IMAGEGUARD_SWAP_PROVIDER set IMAGEGUARD_SWAP_PROVIDER=auto
if not defined IMAGEGUARD_LIVE_3D_PIPELINE set IMAGEGUARD_LIVE_3D_PIPELINE=v2
cd /d "%~dp0"
echo ========================================================
echo   ImageGuard - Giam sat hop truc tuyen (Meeting Guard)
echo ========================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [LOI] Khong tim thay .venv\Scripts\python.exe
    pause
    exit /b 1
)

set "DEMO_MP4=data\meeting_guard_demo\meeting_demo_deepfake.mp4"
if not exist "%DEMO_MP4%" (
    echo Chua co video mo phong - dang sinh bang chung ^(co the mat 30-60 giay^)...
    ".venv\Scripts\python.exe" -u scripts\demo_meeting_guard.py
    if errorlevel 1 (
        echo.
        echo [CANH BAO] Khong sinh duoc bang chung meeting. Kiem tra models/ va thu lai.
        pause
        exit /b 1
    )
)

echo.
echo Mo video mo phong nguoi tham gia bat camera...
start "" "%DEMO_MP4%"
echo.
echo Trong ImageGuard:
echo   1) Tab Phan tich -^> Giam sat hop truc tuyen ^(Ctrl+Shift+M^)
echo   2) Nguon: Man hinh cuoc hop  ^(hoac Camera truc tiep neu dung OBS virtual camera^)
echo   3) Bam Bat dau giam sat
echo.
echo Dang mo giao dien ImageGuard...
".venv\Scripts\python.exe" -u -m imageguard gui

if errorlevel 1 (
    echo.
    echo [THONG BAO] Ung dung da dong hoac gap su co khoi dong.
    pause
)
