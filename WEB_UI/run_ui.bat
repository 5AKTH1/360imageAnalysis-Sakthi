@echo off
title MUMMAS 360 AI Studio Launcher
echo =====================================================================
echo  Starting MUMMAS 360 AI & Traffic Analytics Web Studio
echo =====================================================================
echo.

cd /d "%~dp0"
set PROJECT_ROOT=%~dp0..
set VENV_PY=%PROJECT_ROOT%\.venv\Scripts\python.exe

if not exist "%VENV_PY%" (
    echo [WARNING] Virtual environment python not found at %VENV_PY%
    echo Falling back to system python...
    set VENV_PY=python
)

echo [INFO] Launching Web UI Server on http://127.0.0.1:8000 ...
echo [INFO] Opening default browser...
start http://127.0.0.1:8000

"%VENV_PY%" -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
pause
