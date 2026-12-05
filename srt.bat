@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Перетащите на этот файл фильм, несколько фильмов или папку — рядом появятся .srt
if not exist .venv\Scripts\python.exe (
    echo Окружение не установлено. Сначала запустите setup.bat.
    if /i not "%~1"=="--srt-dir" pause
    exit /b 1
)
if /i "%~1"=="--srt-dir" goto directory_mode
if "%~1"=="" (
    echo Перетащите видеофайл или папку на srt.bat, либо: srt.bat "D:\Фильмы\фильм.mkv"
    pause
    exit /b 1
)
.venv\Scripts\python.exe main.py --srt %*
set "srt_exit_code=%errorlevel%"
pause
exit /b %srt_exit_code%

:directory_mode
.venv\Scripts\python.exe main.py %*
exit /b %errorlevel%
