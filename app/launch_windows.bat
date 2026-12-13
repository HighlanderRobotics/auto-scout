@echo off
rem Start Auto Scout on Windows. Needs the project venv: python -m venv .venv
rem   .venv\Scripts\pip install -r requirements.txt -r requirements-app.txt
rem pywebview uses Microsoft Edge WebView2 (built into Windows 10/11).
cd /d "%~dp0.."
if not exist ".venv\Scripts\pythonw.exe" (
  echo Missing .venv. See DETAILS.md "Desktop app" for setup.
  pause
  exit /b 1
)
if not exist logs mkdir logs
start "" ".venv\Scripts\pythonw.exe" app\main.py
