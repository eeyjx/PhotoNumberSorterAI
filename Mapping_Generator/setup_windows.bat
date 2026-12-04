@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys" >nul 2>nul
  if not errorlevel 1 goto existing
)
if defined MAPPING_PYTHON goto explicit
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 goto launcher
python -c "import sys" >nul 2>nul
if not errorlevel 1 goto fallback
echo No Python runtime found. Install standard Python 3.10-3.14 x64.
goto fail
:existing
".venv\Scripts\python.exe" setup_adaptive.py %*
goto result
:explicit
"%MAPPING_PYTHON%" setup_adaptive.py %*
goto result
:launcher
py -3 setup_adaptive.py %*
goto result
:fallback
python setup_adaptive.py %*
:result
if errorlevel 1 goto fail
pause
exit /b 0
:fail
echo Setup failed. Review the error above. Existing project files have not been deleted.
pause
exit /b 1
