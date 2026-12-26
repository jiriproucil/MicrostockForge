@echo off
setlocal
cd /d "%~dp0"

if exist "venv\Scripts\python.exe" goto :runtime

set "PYTHON_CMD="
for %%V in (3.11 3.12 3.10) do (
  if not defined PYTHON_CMD (
    py -%%V -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PYTHON_CMD=py -%%V"
  )
)
if not defined PYTHON_CMD (
  python -c "import sys;exit(0 if sys.version_info[:2] in [(3,10),(3,11),(3,12)] else 1)" >nul 2>&1
  if not errorlevel 1 set "PYTHON_CMD=python"
)

if not defined PYTHON_CMD (
  echo Python 3.10, 3.11 or 3.12 was not found.
  echo Install 64-bit Python from https://www.python.org/downloads/ and enable "Add Python to PATH".
  pause
  exit /b 1
)

if not exist "venv\Scripts\python.exe" (
  echo Creating a private MicrostockForge environment...
  %PYTHON_CMD% -m venv venv
  if errorlevel 1 goto :failed
)

:runtime
if not exist ".microstockforge-3-runtime-ready" (
  "venv\Scripts\python.exe" install_dependencies.py
  if errorlevel 1 goto :failed
)

"venv\Scripts\python.exe" metadata_runtime.py
if errorlevel 1 goto :failed
"venv\Scripts\python.exe" app.py
if errorlevel 1 goto :failed
exit /b 0

:failed
echo.
echo MicrostockForge could not start. The error is shown above.
pause
exit /b 1

