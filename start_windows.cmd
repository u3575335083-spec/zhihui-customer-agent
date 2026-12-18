@echo off
setlocal
cd /d "%~dp0"
title zhihui-customer-agent
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "RUNPY="
py -3 -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>&1
if not errorlevel 1 set "RUNPY=py -3"
for %%V in (315 314 313 312 311 310) do (
  if not defined RUNPY if exist "%LocalAppData%\Programs\Python\Python%%V\python.exe" set RUNPY="%LocalAppData%\Programs\Python\Python%%V\python.exe"
)
if not defined RUNPY (
  python -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>&1
  if not errorlevel 1 set "RUNPY=python"
)
if not defined RUNPY (
  echo Python 3.10 or newer is needed. See https://www.python.org/downloads/
  pause
  exit /b 1
)
echo Local address: http://127.0.0.1:8011/
echo Press Ctrl+C to stop the server.
if /i "%~1"=="--check" (
  %RUNPY% -B verify_demo.py
  exit /b
)
%RUNPY% -B open_demo.py
if errorlevel 1 pause
