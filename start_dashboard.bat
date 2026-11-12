@echo off
REM ================================================================
REM  PrintBarber Air - Live Sensor Dashboard
REM  Double-click this file to open the live sensor window.
REM  (Close Thonny's connection to the Pico first: Run -> Disconnect.)
REM ================================================================
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo First time on this PC: setting up the Python environment...
    python -m venv .venv
    if errorlevel 1 (
        echo.
        echo Python was not found. Install Python 3 from python.org, then try again.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

".venv\Scripts\python.exe" tools\live_dashboard_ui.py
if errorlevel 1 pause
