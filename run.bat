@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Seikou Translator - Full pipeline

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [LOI] Chua co moi truong .venv. Hay chay:
    echo     python -m venv .venv
    echo     .venv\Scripts\pip.exe install -r requirements.txt
    goto :end
)

echo ============================================
echo   SEIKOU TRANSLATOR - CHAY FULL PIPELINE
echo ============================================
echo.

:ask_name
set "CHAP="
set /p "CHAP=Nhap ten thu muc luu chap (vd: chap01): "
if not defined CHAP (
    echo [!] Ten thu muc khong duoc de trong.
    goto :ask_name
)
rem Bo dau ngoac kep neu nguoi dung lo nhap
set "CHAP=%CHAP:"=%"
if not defined CHAP goto :ask_name

set "RAW_DIR=input\%CHAP%"
set "OUT_DIR=output\%CHAP%"

if exist "%RAW_DIR%\*" (
    echo.
    echo [!] Thu muc "%RAW_DIR%" da ton tai, du lieu cu co the bi ghi de.
    choice /c YN /m "Tiep tuc"
    if errorlevel 2 goto :ask_name
)

echo.
echo Anh chup se luu vao : %RAW_DIR%
echo Panel se luu vao    : %OUT_DIR%
echo.
echo Mo san chuong truyen tren trinh duyet/app, cuon len DAU chuong.
echo Sau khi bam phim bat ky, man hinh se toi lai: KEO CHUOT de chon khung truyen.
echo (Esc de huy. Khi dang chup: NHAN GIU Esc hoac dua chuot ve goc tren-trai man hinh de dung.)
echo.
set "MARKER_ARG="
if exist "assets\end_marker.png" (
    set "MARKER_ARG=--end-marker assets\end_marker.png"
    echo Se tu dung khi thay thanh cuoi chap ^(assets\end_marker.png^).
) else (
    echo [Goi y] Luu anh thanh cuoi chap vao assets\end_marker.png de tu dung dung cho.
)
echo.
pause

"%PY%" step1.py -o "%RAW_DIR%" --select-mode drag --run-step2 --panels-output "%OUT_DIR%" %MARKER_ARG% %*
if errorlevel 1 (
    echo.
    echo [LOI] Pipeline that bai hoac da bi huy.
    goto :end
)

echo.
echo ============================================
echo   HOAN TAT! Panel nam trong: %OUT_DIR%
echo ============================================

:end
echo.
pause
endlocal
