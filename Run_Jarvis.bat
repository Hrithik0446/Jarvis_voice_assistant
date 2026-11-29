@echo off
setlocal
title Jarvis Personal Voice Assistant

set "PROJECT_DIR=C:\Users\Hrithik\Jarvis project"
if exist "%~dp0main.py" (
    set "PROJECT_DIR=%~dp0"
)
cd /d "%PROJECT_DIR%"

echo ============================================================
echo   STARTING JARVIS VOICE ASSISTANT (Wake Word: Hey Jarvis)
echo ============================================================
echo Project Folder: %CD%
echo.

set "VENV_PYTHON=C:\Users\Hrithik\Jarvis project\.venv\Scripts\python.exe"
if not exist "%VENV_PYTHON%" (
    if exist ".venv\Scripts\python.exe" (
        set "VENV_PYTHON=.venv\Scripts\python.exe"
    ) else (
        set "VENV_PYTHON=python"
    )
)

"%VENV_PYTHON%" main.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [Jarvis stopped with code %ERRORLEVEL%]
)
pause
