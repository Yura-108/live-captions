@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Окружение не установлено. Сначала запустите setup.bat ^(и setup-gpu.bat, если есть видеокарта NVIDIA^).
    pause
    exit /b 1
)
.venv\Scripts\python.exe main.py %*
if errorlevel 1 pause
