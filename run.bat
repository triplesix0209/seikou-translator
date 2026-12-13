@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Seikou Translator - Pipeline

rem ---------------------------------------------------------------------- admin
rem Press F5 at startup to relaunch this script as Administrator (needed when
rem the reader app, e.g. Androws, itself runs as Administrator).
rem SEIKOU_NO_ADMIN=1 forces a normal (non-elevated) run, so the Vietnamese IME
rem keeps working in Steps 4-5.
if defined SEIKOU_NO_ADMIN goto :elevation_done
set "IS_ADMIN="
for /f %%A in ('powershell -NoProfile -ExecutionPolicy Bypass -Command "([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)" 2^>nul') do set "IS_ADMIN=%%A"
if /i "%IS_ADMIN%"=="True" goto :elevation_done

rem When started by VS Code (F5 on run.bat via Batch Runner), stay non-admin:
rem an elevated process cannot use the Vietnamese IME. Use the Administrator
rem launch configuration when the reader app itself needs Administrator.
set "FROM_VSCODE="
if /i "%TERM_PROGRAM%"=="vscode" set "FROM_VSCODE=1"
if defined VSCODE_INJECTION set "FROM_VSCODE=1"
if defined VSCODE_IPC_HOOK_CLI set "FROM_VSCODE=1"
if defined VSCODE_GIT_ASKPASS_NODE set "FROM_VSCODE=1"
if defined VSCODE_PID set "FROM_VSCODE=1"
if defined FROM_VSCODE (
    echo.
    echo   VS Code terminal - running without Administrator. Vietnamese IME works.
    echo   For Androws, use the "Run Seikou Translator - Administrator" launch config.
    goto :elevation_done
)

echo.
echo   F5 = Administrator (needed for Androws; may disable the Vietnamese IME)
echo   Any other key = normal mode (Vietnamese IME works)
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $k = [Console]::ReadKey($true); if ($k.Key -eq 'F5') { exit 0 } } catch {}; exit 1"
if errorlevel 1 goto :elevation_done

:do_elevate
set "SELF=%~f0"
set "SEIKOU_ARGS=%*"
echo Relaunching with Administrator rights...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p = @{ FilePath = $env:SELF; Verb = 'RunAs'; WorkingDirectory = (Split-Path -Parent $env:SELF) }; if ($env:SEIKOU_ARGS) { $p['ArgumentList'] = $env:SEIKOU_ARGS }; try { Start-Process @p -ErrorAction Stop } catch { Write-Host $_.Exception.Message; exit 1 }"
if errorlevel 1 (
    echo [ERROR] Administrator launch was cancelled or failed - continuing without it.
    pause
    goto :elevation_done
)
exit /b
:elevation_done

rem Extra arguments (e.g. run.bat --interval 1.0) are passed to Step 1.
set "STEP1_ARGS=%*"
set "LAST_STEP=6"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] .venv not found. Please run:
    echo     python -m venv .venv
    echo     .venv\Scripts\pip.exe install -r requirements.txt
    goto :end
)

echo ============================================
echo   SEIKOU TRANSLATOR - PIPELINE
echo ============================================
echo   Step 1 : capture (auto-scroll screenshots)
echo   Step 2 : stitch ^& split panels
echo   Step 3 : pick panels, OCR, confirm ^& erase text in bubbles (brush extra areas)
echo   Step 4 : rough translation (Gemini / Ollama / Google free) + review
echo   Step 5 : typeset translations into the images + adjust (add free text)
echo   Step 6 : split the very long chapter at chosen cut lines
echo ============================================
echo.

rem ---------------------------------------------------------------- mode
choice /c NE /m "N = new chapter, E = existing chapter"
if errorlevel 2 goto :existing

:new_chapter
echo.
set "CHAP="
set /p "CHAP=New chapter folder name (e.g. chap01): "
if not defined CHAP goto :empty_new
set "CHAP=%CHAP:"=%"
if not defined CHAP goto :empty_new
if exist "result\%CHAP%\*" (
    echo [!] "result\%CHAP%" already exists.
    choice /c YN /m "Overwrite it"
    if errorlevel 2 goto :new_chapter
)
set "FROM=1"
goto :ask_to

:empty_new
echo [!] Folder name cannot be empty.
goto :new_chapter

:existing
echo.
if not exist "result\*" (
    echo [!] No chapters in "result" yet - starting a new chapter instead.
    goto :new_chapter
)
echo Existing chapters:
for /d %%D in ("result\*") do echo    %%~nxD
echo.
:ask_existing
set "CHAP="
set /p "CHAP=Chapter folder name: "
if not defined CHAP goto :ask_existing
set "CHAP=%CHAP:"=%"
if not defined CHAP goto :ask_existing
if not exist "result\%CHAP%\*" (
    echo [!] "result\%CHAP%" not found.
    goto :ask_existing
)
echo.
choice /c 123456 /m "Start from step"
set "FROM=%errorlevel%"

rem ---------------------------------------------------------------- to-step
:ask_to
if "%FROM%"=="%LAST_STEP%" (
    set "TO=%LAST_STEP%"
    goto :check
)
if "%FROM%"=="1" choice /c 123456 /m "Run until step"
if "%FROM%"=="2" choice /c 23456 /m "Run until step"
if "%FROM%"=="3" choice /c 3456 /m "Run until step"
if "%FROM%"=="4" choice /c 456 /m "Run until step"
if "%FROM%"=="5" choice /c 56 /m "Run until step"
set /a "TO=FROM + %errorlevel% - 1"

rem ---------------------------------------------------------------- paths & checks
:check
set "CHAP_DIR=result\%CHAP%"
set "RAW_DIR=%CHAP_DIR%\step1"
set "OUT_DIR=%CHAP_DIR%\step2"
set "CLEAN_DIR=%CHAP_DIR%\step3"
set "TRANS_DIR=%CHAP_DIR%\step4"
set "FINAL_DIR=%CHAP_DIR%\step5"
set "SPLIT_DIR=%CHAP_DIR%\step6"

if %FROM% GEQ 2 if not exist "%RAW_DIR%\capture.json" (
    echo [ERROR] "%RAW_DIR%" has no Step 1 result - start from step 1.
    goto :end
)
if %FROM% GEQ 3 if not exist "%OUT_DIR%\panels.json" (
    echo [ERROR] "%OUT_DIR%" has no Step 2 result - start from step 2.
    goto :end
)
if %FROM% GEQ 4 if not exist "%CLEAN_DIR%\dialogues.json" (
    echo [ERROR] "%CLEAN_DIR%" has no Step 3 result - start from step 3.
    goto :end
)
if %FROM% GEQ 5 if not exist "%TRANS_DIR%\translations.json" (
    echo [ERROR] "%TRANS_DIR%" has no Step 4 result - start from step 4.
    goto :end
)
if %FROM% GEQ 6 if not exist "%FINAL_DIR%\chapter*.jpg" (
    echo [ERROR] "%FINAL_DIR%" has no stitched chapter - start from step 5.
    goto :end
)

echo.
echo Chapter : %CHAP_DIR%
echo Steps   : %FROM% to %TO%
echo.

if %FROM% LEQ 1 call :step1 || goto :failed
if %FROM% LEQ 2 if %TO% GEQ 2 call :step2 || goto :failed
if %FROM% LEQ 3 if %TO% GEQ 3 call :step3 || goto :failed
if %FROM% LEQ 4 if %TO% GEQ 4 call :step4 || goto :failed
if %FROM% LEQ 5 if %TO% GEQ 5 call :step5 || goto :failed
if %FROM% LEQ 6 if %TO% GEQ 6 call :step6 || goto :failed

echo.
echo ============================================
echo   DONE! Results are in: %CHAP_DIR%
if %TO% EQU 3 echo   Dialogue script: %CLEAN_DIR%\script.txt
if %TO% EQU 4 echo   Translation script: %TRANS_DIR%\script.txt
if %TO% EQU 5 echo   Final chapter: %FINAL_DIR%\chapter.jpg
if %TO% GEQ 6 echo   Split chapter parts: %SPLIT_DIR%
echo ============================================
goto :end

rem ---------------------------------------------------------------- steps
:step1
echo [Step 1] Screenshots -^> %RAW_DIR%
echo Open the chapter in your browser/app and scroll to the TOP of the chapter.
echo After pressing any key the screen dims: hover a window and CLICK to take it (mouse wheel = inner/outer area), or DRAG to select the comic area by hand.
echo If the reader app runs as administrator (e.g. Androws), start run.bat with Administrator rights (press F5 at the first screen).
echo (Right-click to reset, Esc to cancel. While capturing: press Esc or move the mouse to the top-left corner to stop.)
set "MARKER_ARG="
if exist "assets\end_marker.png" set "MARKER_ARG=--end-marker assets\end_marker.png"
if defined MARKER_ARG echo Will stop automatically at the end-of-chapter bar (assets\end_marker.png).
if not defined MARKER_ARG echo [Tip] Save a screenshot of the end-of-chapter bar as assets\end_marker.png to stop at the right place.
echo.
pause
"%PY%" step1.py -o "%RAW_DIR%" --select-mode drag %MARKER_ARG% %STEP1_ARGS%
exit /b %errorlevel%

:step2
echo.
echo [Step 2] Panels -^> %OUT_DIR%
"%PY%" step2.py "%RAW_DIR%" -o "%OUT_DIR%"
exit /b %errorlevel%

:step3
echo.
echo [Step 3] 1) Tick the panels to erase text from (green tick = selected), then press Enter.
echo          2) Confirm the text regions to erase (click to toggle, Space = preview).
echo             Press B to paint extra areas to erase, E to remove strokes, Ctrl+Z to undo.
echo             Then press Enter.
"%PY%" step3.py "%OUT_DIR%" -o "%CLEAN_DIR%" --select --review
exit /b %errorlevel%

:step4
echo.
echo [Step 4] Rough translation -^> %TRANS_DIR%
if not defined GEMINI_API_KEY if not exist ".env" echo [Tip] Put GEMINI_API_KEY=... or OLLAMA_MODEL=qwen3.5:9b in a .env file for better, context-aware translation (using Google free now).
echo Then review/edit the translations in the window (Ctrl+S = save ^& finish).
"%PY%" step4.py "%CLEAN_DIR%" -o "%TRANS_DIR%" --review
exit /b %errorlevel%

:step5
echo.
echo [Step 5] Typesetting -^> %FINAL_DIR%
echo Adjust text: click = select, drag = move, +/- = font size, T = add free text, Del = delete it.
echo Left/Right = panel, Ctrl+S = save.
"%PY%" step5.py "%TRANS_DIR%" -o "%FINAL_DIR%" --review
exit /b %errorlevel%

:step6
echo.
echo [Step 6] Split the long chapter at Step 5 panel boundaries -^> %SPLIT_DIR%
echo Use Left/Right or Prev/Next to go through the panels.
echo Space/checkbox = cut after this panel; click the ruler near an edge = cut there.
echo Auto split keeps each part under N px; Enter saves (no cuts = keep the chapter whole).
"%PY%" step6.py "%FINAL_DIR%" -o "%SPLIT_DIR%" --review
exit /b %errorlevel%

:failed
echo.
echo [ERROR] A step failed or was cancelled.

:end
echo.
pause
endlocal
