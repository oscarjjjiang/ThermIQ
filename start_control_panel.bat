@echo off
REM ================================================================
REM  PrintBarber Air - Control Panel
REM  Double-click this file to switch every part on and off from the laptop.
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

".venv\Scripts\python.exe" tools\control_panel_ui.py
if errorlevel 1 pause
