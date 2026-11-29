@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Seikou Translator - Full pipeline

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] .venv not found. Please run:
    echo     python -m venv .venv
    echo     .venv\Scripts\pip.exe install -r requirements.txt
    goto :end
)

echo ============================================
echo   SEIKOU TRANSLATOR - FULL PIPELINE
echo ============================================
echo.

:ask_name
set "CHAP="
set /p "CHAP=Chapter folder name (e.g. chap01): "
if not defined CHAP (
    echo [!] Folder name cannot be empty.
    goto :ask_name
)
rem Strip quotes in case the user typed them
set "CHAP=%CHAP:"=%"
if not defined CHAP goto :ask_name

rem Layout: result\<chap>\step1 (screenshots), result\<chap>\step2 (panels), ...
set "CHAP_DIR=result\%CHAP%"
set "RAW_DIR=%CHAP_DIR%\step1"
set "OUT_DIR=%CHAP_DIR%\step2"

if exist "%CHAP_DIR%\*" (
    echo.
    echo [!] Folder "%CHAP_DIR%" already exists, old files may be overwritten.
    choice /c YN /m "Continue"
    if errorlevel 2 goto :ask_name
)

echo.
echo Step 1 (screenshots) : %RAW_DIR%
echo Step 2 (panels)      : %OUT_DIR%
echo.
echo Open the chapter in your browser/app and scroll to the TOP of the chapter.
echo After pressing any key the screen dims: DRAG to select the comic area.
echo (Right-click to reset, Esc to cancel. While capturing: HOLD Esc or move the mouse to the top-left corner to stop.)
echo.
set "MARKER_ARG="
if exist "assets\end_marker.png" (
    set "MARKER_ARG=--end-marker assets\end_marker.png"
    echo Will stop automatically at the end-of-chapter bar ^(assets\end_marker.png^).
) else (
    echo [Tip] Save a screenshot of the end-of-chapter bar as assets\end_marker.png to stop at the right place.
)
echo.
pause

"%PY%" step1.py -o "%RAW_DIR%" --select-mode drag --run-step2 --panels-output "%OUT_DIR%" %MARKER_ARG% %*
if errorlevel 1 (
    echo.
    echo [ERROR] Pipeline failed or was cancelled.
    goto :end
)

echo.
echo ============================================
echo   DONE! Results are in: %CHAP_DIR%
echo ============================================

:end
echo.
pause
endlocal
