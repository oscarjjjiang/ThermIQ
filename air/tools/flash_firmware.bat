@echo off
REM ================================================================
REM  ThermIQ Air - put the firmware on the Pico
REM  Copies boot.py, main.py, the modules and logger_fw.py.
REM  First saves the Pico's current main.py / boot.py to firmware\backup_from_pico\
REM  Close Thonny's connection first (Run -> Disconnect).
REM ================================================================
call "%~dp0_python.bat" || (pause & exit /b 1)
cd /d "%~dp0.."
for /f %%i in ('"%PY%" -c "import time;print(time.strftime('%%Y%%m%%d_%%H%%M%%S'))"') do set TS=%%i
if not exist firmware\backup_from_pico mkdir firmware\backup_from_pico
echo Saving what is on the Pico now (if anything) to firmware\backup_from_pico\ ...
"%PY%" -m mpremote cp :main.py firmware\backup_from_pico\main_%TS%.py 2>nul
"%PY%" -m mpremote cp :boot.py firmware\backup_from_pico\boot_%TS%.py 2>nul
"%PY%" -m mpremote cp :ThermIQ_main.py firmware\backup_from_pico\ThermIQ_main_%TS%.py 2>nul
echo.
echo Copying the firmware ...
cd firmware
"%PY%" -m mpremote cp boot.py :boot.py + cp config.py :config.py + cp imu.py :imu.py + cp tof.py :tof.py + cp features_pico.py :features_pico.py + cp rules.py :rules.py + cp control.py :control.py + cp outputs.py :outputs.py + cp logger_fw.py :logger_fw.py + cp main.py :main.py + reset
if errorlevel 1 (
    echo.
    echo Copy FAILED. Is the Pico plugged in? Is Thonny still connected? Thonny: Run -^> Disconnect.
    pause
    exit /b 1
)
echo.
echo Done. The Pico restarted and runs main.py:
echo   - keep the gun STILL for the first second (gyro calibration)
echo   - flip the switch OFF once (one white LED blinks until you do)
echo   - no model_pico.py on the Pico = fallback rules. Add one with copy_model.bat
pause
