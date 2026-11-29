@echo off
REM Helper used by the other .bat files: finds the project's Python (..\..\.venv)
REM and sets PY. On a new PC it builds that environment once (local to the
REM project folder - nothing is installed system-wide).
set "PY=%~dp0..\..\.venv\Scripts\python.exe"
if exist "%PY%" exit /b 0
echo First time on this PC: setting up the project's Python environment...
python -m venv "%~dp0..\..\.venv"
if errorlevel 1 (
    echo Python was not found. Install Python 3 from python.org, then try again.
    exit /b 1
)
"%PY%" -m pip install -r "%~dp0..\..\requirements.txt"
