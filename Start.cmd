@echo off
cd /d "%~dp0"
where python >nul 2>&1 || goto viewer
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import flask, PIL, numpy, scipy, sklearn" >nul 2>&1 || goto install
goto run
:install
python -m venv .venv || goto viewer
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt || goto viewer
:run
"%PY%" app.py --open
if errorlevel 1 goto viewer
exit /b
:viewer
echo Python setup unavailable. Opening the offline viewer.
start "" "docs\index.html"
pause

