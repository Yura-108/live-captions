@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Сначала запустите setup.bat & pause & exit /b 1)
echo Ставлю библиотеки CUDA (около 1 ГБ)...
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt || (pause & exit /b 1)
echo.
echo Проверяю видеокарту...
.venv\Scripts\python.exe -c "import asr, ctranslate2; print('Видеокарт NVIDIA:', ctranslate2.get_cuda_device_count()); m = asr._missing_cuda_dlls(); print('Не хватает DLL:', m) if m else print('Библиотеки CUDA на месте')"
pause
