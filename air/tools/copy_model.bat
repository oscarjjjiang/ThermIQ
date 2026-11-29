@echo off
REM ================================================================
REM  ThermIQ Air - copy the trained network to the Pico
REM    copy_model.bat            models\model_pico.py   (trained on your data)
REM    copy_model.bat synthetic  models\synthetic\model_pico.py  (fake data: testing only)
REM    copy_model.bat remove     delete it from the Pico (back to the fallback rules)
REM ================================================================
call "%~dp0_python.bat" || (pause & exit /b 1)
cd /d "%~dp0.."
if /i "%~1"=="remove" (
    "%PY%" -m mpremote rm :model_pico.py + reset
    echo Removed. The Pico uses the fallback rules now.
    pause
    exit /b 0
)
set "MODEL=models\model_pico.py"
if /i "%~1"=="synthetic" (
    set "MODEL=models\synthetic\model_pico.py"
    echo NOTE: this model was trained on FAKE data. Use it only to test that the network runs.
)
if not exist "%MODEL%" (
    echo %MODEL% does not exist yet - run train.bat first.
    pause
    exit /b 1
)
"%PY%" -m mpremote cp "%MODEL%" :model_pico.py + reset
if errorlevel 1 (echo Copy FAILED - close Thonny's connection first. & pause & exit /b 1)
echo Copied %MODEL%. The Pico restarted; its status lines now say "network".
pause
