@echo off
setlocal
title Jarvis Personal Voice Assistant

set "PROJECT_DIR=C:\Users\Hrithik\Jarvis project"
if exist "%~dp0main.py" (
    set "PROJECT_DIR=%~dp0"
)
cd /d "%PROJECT_DIR%"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" main.py
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py
) else (
    pythonw main.py
)
