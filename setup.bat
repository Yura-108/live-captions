@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Создаю виртуальное окружение на Python 3.12...
py -3.12 -m venv .venv || (echo Нужен Python 3.12: https://www.python.org/downloads/ & pause & exit /b 1)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt || (pause & exit /b 1)
echo.
echo Готово. Если есть видеокарта NVIDIA — запустите ещё setup-gpu.bat.
pause
