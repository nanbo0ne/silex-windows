@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0python-nuget\tools\python.exe" (
  echo MoET portable Python is unavailable.
  pause
  exit /b 1
)
"%~dp0python-nuget\tools\python.exe" -B "%~dp0panel.py" %*
if errorlevel 1 pause
