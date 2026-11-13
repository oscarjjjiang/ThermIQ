@echo off
REM ================================================================
REM  PrintBarber Air - Demo on synthetic data
REM  Makes 3 fake participants, trains on them, opens the report.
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
"%PY%" training\make_synthetic.py || (pause & exit /b 1)
"%PY%" training\train.py --data data\synthetic\raw --open || (pause & exit /b 1)
pause
