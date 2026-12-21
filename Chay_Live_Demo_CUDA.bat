@echo off
title ImageGuard - Live Demo CUDA (fail-closed: khong am tham chay CPU)
chcp 65001 >nul
set PYTHONUTF8=1
rem W6 (18/12/2026): mode "cuda" TUONG MINH — khac mode "auto" o cho:
rem   auto: CUDA loi -> chi log warning roi AM THAM chay CPU (~500ms/gen
rem         → texture cu ~7 khung → mat tre/lech khi quay dau, UI khong biet).
rem   cuda: CUDA loi -> RAISE loi ro trong app, KHONG tu ha xuong CPU.
rem Do webcam that 18/12: CPU gen p50 461-655ms vs CUDA 35-61ms (≈7x).
set IMAGEGUARD_SWAP_PROVIDER=cuda
if not defined IMAGEGUARD_LIVE_3D_PIPELINE set IMAGEGUARD_LIVE_3D_PIPELINE=v2
cd /d "%~dp0"
echo ========================================================
echo   ImageGuard - Live Demo voi CUDA bat buoc (fail-closed)
echo   Neu CUDA khong khoi tao duoc, app se BAO LOI thay vi
echo   am tham chay CPU (mat se tre/lech khi quay dau).
echo   Trong Live Demo (Ctrl+Shift+D) co san:
echo     - Pipeline 3D Toan Mat (v2) mac dinh (co the doi v1/v2)
echo     - Nhan EP that tren HUD va thanh trang thai (CUDA/CPU)
echo     - O chon Tang toc GPU (Auto / CUDA bat buoc / TensorRT)
echo     - Cong 'Chong lech khi quay nhanh' (PoseDeltaGate)
echo ========================================================
echo.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m imageguard
) else (
    echo [LOI] Khong tim thay .venv\Scripts\python.exe
    pause
    exit /b 1
)
if errorlevel 1 (
    echo.
    echo [THONG BAO] Ung dung dong hoac gap loi khoi dong.
    echo Neu loi lien quan CUDA/provider: kiem tra driver GPU + DLL CUDA/cuDNN,
    echo hoac chay ".venv\Scripts\python.exe scripts\verify_env.py".
    pause
)
