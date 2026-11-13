@echo off
REM ================================================================
REM  PrintBarber Air - Flash the LOGGING firmware
REM  Copies the ML logging firmware to the Pico (replaces main.py!). Close Thonny first.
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
echo This puts the DATA-LOGGING firmware on the Pico as main.py.
echo (Your normal firmware stays in firmware\ - put it back later with: python ..\tools\deploy.py)
echo.
"%PY%" -m mpremote cp firmware\pb_sensors.py :pb_sensors.py + cp firmware\features_pico.py :features_pico.py + cp firmware\selftest.py :selftest.py + cp firmware\runtime_example.py :runtime_example.py + cp firmware\logger\main.py :main.py + reset
if errorlevel 1 (
    echo.
    echo Copy FAILED. Is the Pico plugged in? Is Thonny still connected? Run -^> Disconnect in Thonny.
    pause
    exit /b 1
)
echo.
echo Done. The Pico now streams data at power-up. Next: selftest.bat
pause
