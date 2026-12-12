@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
call .venv\Scripts\activate.bat || exit /b 1
python -m pip install -r research.txt || goto fail
python app.py --open
:fail
pause
