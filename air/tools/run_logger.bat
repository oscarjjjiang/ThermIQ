@echo off
REM ================================================================
REM  ThermIQ Air - data logger (Record / Review / Dataset)
REM  run_logger.bat --quick 0.05   = every guided step 20x shorter (to try it out)
REM  Close Thonny's connection first (Run -> Disconnect).
REM ================================================================
call "%~dp0_python.bat" || (pause & exit /b 1)
cd /d "%~dp0.."
"%PY%" logger\app.py %*
if errorlevel 1 pause
