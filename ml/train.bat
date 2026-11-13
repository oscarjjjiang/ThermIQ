@echo off
REM ================================================================
REM  PrintBarber Air - Train the motion classifier
REM  train.bat = your data in data\raw.  train.bat --data data\synthetic\raw = fake data.
REM ================================================================
cd /d "%~dp0"
REM The Python environment is shared with the rest of the project (..\.venv)
set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo First time on this PC: setting up the Python environment...
    python -m venv "%~dp0..\.venv"
    if errorlevel 1 (
        echo Python was not found. Install Python 3 from python.org, then try again.
        pause
        exit /b 1
    )
    "%PY%" -m pip install -r "%~dp0..\requirements.txt"
)
"%PY%" training\train.py --open %*
pause
