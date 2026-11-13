@echo off
REM ================================================================
REM  PrintBarber Air - Copy the trained model to the Pico
REM  copy_model.bat = models\model_pico.py.  copy_model.bat synthetic = the fake-data model.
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
set "MODEL=models\model_pico.py"
if /i "%~1"=="synthetic" set "MODEL=models\synthetic\model_pico.py"
if not exist "%MODEL%" (
    echo %MODEL% does not exist yet - run train.bat first.
    pause
    exit /b 1
)
"%PY%" -m mpremote cp "%MODEL%" :model_pico.py
if errorlevel 1 (echo Copy FAILED - close Thonny's connection first. & pause & exit /b 1)
echo Copied %MODEL%. Try it:  ..\.venv\Scripts\python.exe -m mpremote run firmware\runtime_example.py
pause
