@echo off
rem run.bat - launch the GUI (gui.py) on Windows using the .venv
rem created by install.bat. Takes no arguments.

chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :run
echo   Ошибка: не найдено виртуальное окружение .venv.
echo   Сначала выполните установку:  install.bat
pause
exit /b 1

:run
rem CTranslate2 opens cublas64_12.dll by name; on a CUDA build those DLLs
rem ship inside the nvidia-* pip packages, so put them on PATH first.
set "NVIDIA_LIBS="
for /f "delims=" %%L in ('.venv\Scripts\python.exe nvidia_path.py 2^>nul') do set "NVIDIA_LIBS=%%L"
if defined NVIDIA_LIBS set "PATH=%NVIDIA_LIBS%;%PATH%"
".venv\Scripts\python.exe" gui.py
if errorlevel 1 goto :crashed
exit /b 0

:crashed
echo.
echo   Программа завершилась с ошибкой.
echo   Если выше есть сообщение про отсутствующий модуль — запустите install.bat.
pause
exit /b 1
