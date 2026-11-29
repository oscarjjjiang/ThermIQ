@echo off
REM ================================================================
REM  ThermIQ Air - make build\ThermIQ_main.py (everything in one file)
REM  Open it in Thonny and press Run. (Copy model_pico.py separately if you have one.)
REM ================================================================
call "%~dp0_python.bat" || (pause & exit /b 1)
cd /d "%~dp0.."
"%PY%" tools\build_single_file.py
pause
