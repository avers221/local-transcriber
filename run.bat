@echo off
rem run.bat - launch the GUI (gui.py) on Windows using the .venv
rem created by install.bat. Takes no arguments.
rem Re-run install.bat to update hf-xet and the version-bounded Hub progress adapter.
rem Comments are in English; messages printed to the user are in Russian
rem on purpose (the tool's audience is Russian-speaking).

chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :run
echo   Ошибка: не найдено виртуальное окружение .venv.
echo   Сначала выполните установку:  install.bat
pause
exit /b 1

:run
".venv\Scripts\python.exe" gui.py
if errorlevel 1 goto :crashed
exit /b 0

:crashed
echo.
echo   Программа завершилась с ошибкой.
echo   Если выше есть сообщение про отсутствующий модуль — запустите install.bat.
pause
exit /b 1
