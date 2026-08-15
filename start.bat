@echo off
rem Gemini Proxy - One-Click Start (ASCII only, safe for any codepage)
title Gemini Proxy - One-Click Start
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

%PY% launcher.py %*
if errorlevel 1 pause
