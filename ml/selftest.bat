@echo off
REM ================================================================
REM  PrintBarber Air - Hardware self-test
REM  I2C scan on both buses + 5 s stream with the real sample rate.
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
"%PY%" -m mpremote run firmware\selftest.py
echo.
echo (If it says "no module named pb_sensors", run flash_logger.bat first.)
pause
