@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run setup_windows.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean photo_sorter.spec
set "BUILD_EXIT=%errorlevel%"
if "%BUILD_EXIT%"=="0" echo Output: dist\AI_Number_Photo_Sorter_v3_1\AI_Number_Photo_Sorter_v3_1.exe
pause
exit /b %BUILD_EXIT%
