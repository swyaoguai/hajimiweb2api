@echo off
rem Gemini Proxy - Stop Service (ASCII only, safe for any codepage)
title Gemini Proxy - Stop
cd /d "%~dp0"

set "PY=python"
where python >nul 2>nul
if errorlevel 1 (
    where py >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python not found. Please install Python 3.10+ from https://www.python.org/downloads/
        pause
        exit /b 1
    )
    set "PY=py -3"
)

%PY% launcher.py stop
echo.
pause
