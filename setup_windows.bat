@echo off
setlocal
cd /d "%~dp0"
set PADDLE_PDX_MODEL_SOURCE=BOS

echo =====================================================
echo AI Number Photo Sorter v3.1 - Windows Setup
echo CSV-only professional edition
echo =====================================================

py -3.11 --version >nul 2>nul
if %errorlevel%==0 (
  set PY=py -3.11
) else (
  set PY=python
)

%PY% --version
if errorlevel 1 (
  echo.
  echo Python was not found. Please install 64-bit Python 3.11 first.
  pause
  exit /b 1
)

if not exist .venv (
  echo Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 goto :fail
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :fail

echo.
echo Installing PaddlePaddle CPU edition from the official Paddle index...
python -m pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
if errorlevel 1 goto :fail

echo.
echo Installing application dependencies...
python -m pip install -r requirements.txt
if errorlevel 1 goto :fail

echo.
echo Setup complete.
echo Double-click run_windows.bat to start.
pause
exit /b 0

:fail
echo.
echo Installation failed. Scroll up to inspect the first error message.
pause
exit /b 1
