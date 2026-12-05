@echo off
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" scripts\demo_13m.py
echo.
pause
