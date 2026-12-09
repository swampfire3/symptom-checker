@echo off
rem Set up and start the Educational Symptom Checker on Windows.
rem Double-click this file, or run it from Command Prompt or PowerShell.
rem First run: creates .venv, installs the pinned packages, and trains the
rem model (a few minutes). Later runs start the app straight away.

setlocal
cd /d "%~dp0"

rem Prefer the Python launcher (py) when it is installed.
where py >nul 2>nul
if %errorlevel%==0 (set "PY=py -3") else (set "PY=python")

%PY% -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>nul
if errorlevel 1 (
    echo Python 3.12 or newer is required. Install it from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during setup.
    goto :error
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the virtual environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto :error
)

echo Installing the pinned packages (fast when already installed) ...
".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r requirements.lock
if errorlevel 1 goto :error

if not exist "models\symptom_disease_model.joblib" (
    echo Training the model, this takes a few minutes the first time ...
    ".venv\Scripts\python.exe" train_model.py
    if errorlevel 1 goto :error
)

echo.
echo Symptom checker running at http://127.0.0.1:5000
echo Open that address in your browser. Press Ctrl+C here to stop.
echo.
".venv\Scripts\python.exe" -m flask --app app run
exit /b 0

:error
echo.
echo Setup failed. Read the message above, fix it, and run this file again.
pause
exit /b 1
