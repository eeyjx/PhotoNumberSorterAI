@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto fail
set "PY=.venv\Scripts\python.exe"
"%PY%" -m unittest discover -v -s tests || goto fail
set "PADDLE_ARGS="
"%PY%" -c "import importlib.util,sys;sys.exit(0 if importlib.util.find_spec('paddleocr') and importlib.util.find_spec('paddle') else 1)"
if not errorlevel 1 set "PADDLE_ARGS=--collect-all paddle --collect-all paddleocr --collect-all paddlex"
"%PY%" -m PyInstaller --noconfirm --clean --onedir --windowed --noupx --name AI_Mapping_Generator --collect-all transformers --collect-all rapidocr --collect-all onnxruntime --collect-all pillow_heif --copy-metadata torch --copy-metadata torchvision --copy-metadata transformers --copy-metadata huggingface-hub --copy-metadata tokenizers --copy-metadata safetensors %PADDLE_ARGS% app.py || goto fail
echo Built: dist\AI_Mapping_Generator\AI_Mapping_Generator.exe
echo Keep the entire directory together. Model weights download on first use.
pause
exit /b 0
:fail
echo Build failed. Run setup_windows.bat and check the console error.
pause
exit /b 1
