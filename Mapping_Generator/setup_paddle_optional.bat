@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto fail
.venv\Scripts\python.exe -m pip install paddlepaddle==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ || goto fail
.venv\Scripts\python.exe -m pip install "paddleocr==3.3.1" || goto fail
.venv\Scripts\python.exe -m pip check || goto fail
echo Optional Paddle adapter installed. Enable Paddle rescue in the source app.
pause
exit /b 0
:fail
echo Optional install failed. Main TrOCR and RapidOCR workflow does not require Paddle.
pause
exit /b 1
