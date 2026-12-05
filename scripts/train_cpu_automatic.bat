@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0train_cpu_automatic.ps1"
if errorlevel 1 (
  echo.
  echo Automatic training stopped because of an error.
  pause
)
endlocal
