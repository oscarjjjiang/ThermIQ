@echo off
REM ================================================================
REM  PrintBarber Air - Run all laptop tests
REM  Features Pico==laptop, exported model==scikit-learn, decision chain, logger window.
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
set FAILED=0
"%PY%" training\test_features_equivalence.py || set FAILED=1
if exist models\model_pico.py ("%PY%" models\test_model_pico.py || set FAILED=1)
if exist models\synthetic\model_pico.py ("%PY%" models\test_model_pico.py models\synthetic || set FAILED=1)
"%PY%" training\test_runtime_sim.py || set FAILED=1
"%PY%" logger\test_logger_ui.py || set FAILED=1
echo.
if %FAILED%==0 (echo ALL TESTS PASSED) else (echo SOME TESTS FAILED - see above)
pause
