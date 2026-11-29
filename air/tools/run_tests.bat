@echo off
REM ================================================================
REM  ThermIQ Air - all laptop tests (no Pico, no heater)
REM ================================================================
call "%~dp0_python.bat" || (pause & exit /b 1)
cd /d "%~dp0.."
set FAILED=0
"%PY%" training\test_features_equivalence.py || set FAILED=1
if exist models\model_pico.py ("%PY%" models\test_model_pico.py models || set FAILED=1)
if exist models\synthetic\model_pico.py ("%PY%" models\test_model_pico.py models\synthetic || set FAILED=1)
"%PY%" tests\test_firmware_sim.py || set FAILED=1
"%PY%" logger\test_logger_ui.py || set FAILED=1
echo.
if %FAILED%==0 (echo ALL TESTS PASSED) else (echo SOME TESTS FAILED - see above)
pause
