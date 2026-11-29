@echo off
REM ================================================================
REM  ThermIQ Air - train on data\raw, export models\model_pico.py, open the report
REM  train.bat --data data\synthetic\raw   = train on the fake data instead
REM ================================================================
call "%~dp0_python.bat" || (pause & exit /b 1)
cd /d "%~dp0.."
"%PY%" training\train.py --open %*
pause
