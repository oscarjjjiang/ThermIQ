@echo off
REM ================================================================
REM  ThermIQ Air - whole pipeline on FAKE data (no Pico needed)
REM  3 fake people -> train -> models\synthetic\model_pico.py -> report
REM ================================================================
call "%~dp0_python.bat" || (pause & exit /b 1)
cd /d "%~dp0.."
"%PY%" training\make_synthetic.py || (pause & exit /b 1)
"%PY%" training\train.py --data data\synthetic\raw --open
pause
